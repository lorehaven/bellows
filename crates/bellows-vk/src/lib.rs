//! Minimal Vulkan compute for bellows.
//!
//! This is the only crate in bellows that uses `unsafe`: Vulkan is a C API, so calling it is FFI.
//! Everything else talks to the GPU through the safe types here:
//!
//! * [`Context`]: the loaded library, one device and one compute queue.
//! * [`Buffer`] / [`BufferSlice`]: device memory, or host-visible memory for staging.
//! * [`Kernel`]: a compute pipeline from SPIR-V, with N storage-buffer bindings and push constants.
//! * [`Recorder`]: one command buffer of dispatches, copies and fills, submitted and waited on.
//!
//! # The `unsafe` contract
//!
//! * The library is opened once with `dlopen` and never closed; entry points are loaded once
//!   and checked for null.
//! * Every handle is owned by exactly one Rust value and destroyed in its `Drop`, after the
//!   device is idle where the GPU might still use it. Buffers and kernels hold an `Arc` to the
//!   device, so the device outlives them.
//! * Mapped memory is only read or written inside bounds checked against the buffer's size.
//! * Recorded commands borrow the buffers and kernels they use for the recorder's lifetime, and
//!   [`Recorder::submit`] waits for completion, so nothing is freed or read while the GPU uses it.
//! * Descriptors are pushed (`VK_KHR_push_descriptor`), so there are no descriptor pools to manage.

mod ffi;

use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Errors from the Vulkan layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The Vulkan loader library could not be opened.
    Library(String),
    /// An entry point is missing from the driver.
    Missing(&'static str),
    /// A Vulkan call returned a failure code.
    Vk { call: &'static str, code: i32 },
    /// No usable device (or the requested index does not exist).
    NoDevice(String),
    /// The caller passed something that does not fit (sizes, bindings, alignment).
    Usage(String),
    /// A submission did not finish within [`ContextOptions::timeout`]; the device is unusable.
    Timeout(std::time::Duration),
}

impl Error {
    /// Whether the device is gone (lost or hung): every later call fails too, so the process
    /// should exit and be restarted.
    pub fn is_fatal(&self) -> bool {
        matches!(
            self,
            Self::Timeout(_)
                | Self::Vk {
                    code: ffi::ERROR_DEVICE_LOST,
                    ..
                }
        )
    }
}

/// Scheduling priority of bellows' queue against other GPU users (the desktop, other models),
/// from `VK_KHR_global_priority`. Drivers ignore it where they do not support it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Priority {
    /// Below the desktop: interactive programs get the GPU first.
    #[default]
    Low,
    /// The driver's default.
    Medium,
    /// Above the default; usually needs privileges (falls back to the default without them).
    High,
}

impl Priority {
    const fn vk(self) -> u32 {
        match self {
            Self::Low => 128,
            Self::Medium => 256,
            Self::High => 512,
        }
    }
}

/// How a [`Context`] is opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextOptions {
    /// Device index; None for `BELLOWS_DEVICE`, else the first discrete GPU, else the first
    /// integrated GPU, else device 0.
    pub device: Option<usize>,
    pub priority: Priority,
    /// Longest wait for one submission before the device is declared hung.
    pub timeout: std::time::Duration,
    /// Which queue family runs the work; `BELLOWS_QUEUE=compute|graphics` overrides it.
    pub queue: QueueKind,
}

/// The queue family a context submits to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QueueKind {
    /// A compute-only family (AMD's async compute queues) when the device has one, so the
    /// desktop's graphics queue does not wait behind long compute submissions; else the first
    /// family with compute.
    #[default]
    Compute,
    /// The first family with graphics and compute (where the desktop renders).
    Graphics,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            device: None,
            priority: Priority::Low,
            timeout: std::time::Duration::from_secs(60),
            queue: QueueKind::Compute,
        }
    }
}

/// Device-local memory as the driver accounts it now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Size of the heap.
    pub heap: u64,
    /// What this process may hold in total (its own usage included); other processes' use is
    /// already subtracted.
    pub budget: u64,
    /// What this process holds now.
    pub usage: u64,
}

impl MemoryBudget {
    /// Bytes this process can still allocate.
    pub const fn available(&self) -> u64 {
        self.budget.saturating_sub(self.usage)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Library(m) => write!(f, "cannot open the Vulkan library: {m}"),
            Self::Missing(name) => write!(f, "the Vulkan driver has no {name}"),
            Self::Vk {
                call,
                code: ffi::ERROR_DEVICE_LOST,
            } => write!(f, "{call}: the GPU device was lost"),
            Self::Vk { call, code } => write!(f, "{call} failed with VkResult {code}"),
            Self::Timeout(d) => write!(f, "the GPU did not finish a submission within {d:?}"),
            Self::NoDevice(m) => write!(f, "no usable Vulkan device: {m}"),
            Self::Usage(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn check(call: &'static str, code: ffi::Result) -> Result<()> {
    if code == ffi::SUCCESS {
        Ok(())
    } else {
        Err(Error::Vk { call, code })
    }
}

/// Optional device features bellows enables when present.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)] // one flag per Vulkan feature
struct Features {
    float16: bool,
    int8: bool,
    storage16: bool,
    storage8: bool,
    coop: bool,
    /// `VK_EXT_shader_float8` with float8 cooperative matrices.
    float8_coop: bool,
    /// `shaderIntegerDotProduct` (`VK_KHR_shader_integer_dot_product`).
    integer_dot: bool,
}

/// What a device is and what it allows, read once when the context is created.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // one flag per optional extension or feature
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub discrete: bool,
    /// Vulkan version as `major.minor.patch`.
    pub api_version: String,
    pub max_shared_memory: u32,
    pub max_workgroup_count: [u32; 3],
    pub max_workgroup_invocations: u32,
    pub max_storage_buffer_range: u32,
    pub max_push_constants: u32,
    /// `VK_EXT_memory_budget`: live per-process accounting of device memory.
    pub memory_budget: bool,
    /// Queue global priority (KHR or EXT extension), as granted when the device was created.
    pub priority: Option<Priority>,
    /// The queue family used, and whether it lacks graphics (a compute-only family).
    pub queue_family: u32,
    pub compute_only_queue: bool,
    pub storage_offset_alignment: u64,
    /// Size of the largest device-local heap, in bytes.
    pub device_local_bytes: u64,
    pub push_descriptor: bool,
    /// `VK_KHR_cooperative_matrix` (WMMA on RDNA3+).
    pub cooperative_matrix: bool,
    /// The driver offers `VK_KHR_shader_bfloat16`. Not enabled on the device (no kernel uses
    /// it), so SPIR-V that needs it is refused.
    pub bfloat16: bool,
    /// `VK_KHR_shader_integer_dot_product` is enabled on the device and packed 4 x int8 dot
    /// products (`OpSDot` with `PackedVectorFormat4x8Bit`) run on dedicated instructions
    /// (`v_dot4_i32_i8` on RDNA). Without acceleration the feature is left off.
    pub integer_dot: bool,
    /// f16 arithmetic in shaders (`shaderFloat16`).
    pub float16: bool,
    /// 8-bit integers in shaders (`shaderInt8`).
    pub int8: bool,
    /// 16-bit and 8-bit types in storage buffers.
    pub storage16: bool,
    pub storage8: bool,
    /// Subgroup (wave) size of compute shaders.
    pub subgroup_size: u32,
    /// Subgroup-scope matrix shapes with f16 inputs and f32 accumulation, as `[m, n, k]`
    /// (empty without `VK_KHR_cooperative_matrix`).
    pub coop_f16: Vec<[u32; 3]>,
    /// Subgroup-scope matrix shapes with float8 e4m3 inputs and f32 accumulation (empty
    /// without `VK_EXT_shader_float8` and its cooperative-matrix feature, which are then
    /// enabled on the device). RDNA4 has them.
    pub coop_fp8: Vec<[u32; 3]>,
}

/// Where a buffer lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryKind {
    /// Device-local, not mapped. Filled with [`Context::upload`], read with [`Context::download`].
    Device,
    /// Host-visible and coherent, for writing from the CPU.
    Upload,
    /// Host-visible, cached if the device offers it, for reading on the CPU.
    Readback,
}

// --- library and instance -------------------------------------------------------------------

struct Library {
    get_instance_proc_addr: ffi::GetInstanceProcAddr,
}

fn open_library() -> Result<Library> {
    let mut names: Vec<String> = Vec::new();
    if let Ok(custom) = std::env::var("BELLOWS_VULKAN_LIBRARY") {
        names.push(custom);
    }
    names.push("libvulkan.so.1".into());
    names.push("libvulkan.so".into());
    for name in &names {
        let Ok(cname) = std::ffi::CString::new(name.as_str()) else {
            continue;
        };
        // SAFETY: `cname` is a valid NUL-terminated string; dlopen has no other preconditions.
        let handle = unsafe { ffi::dlopen(cname.as_ptr(), ffi::RTLD_NOW) };
        if handle.is_null() {
            continue;
        }
        // SAFETY: `handle` is a live library handle and the symbol name is NUL-terminated.
        let sym = unsafe { ffi::dlsym(handle, c"vkGetInstanceProcAddr".as_ptr()) };
        if sym.is_null() {
            return Err(Error::Missing("vkGetInstanceProcAddr"));
        }
        // SAFETY: the loader exports vkGetInstanceProcAddr with exactly this signature.
        let get_instance_proc_addr =
            unsafe { std::mem::transmute::<*mut c_void, ffi::GetInstanceProcAddr>(sym) };
        // The library stays loaded for the life of the process (never dlclose'd).
        return Ok(Library {
            get_instance_proc_addr,
        });
    }
    Err(Error::Library(format!("tried {}", names.join(", "))))
}

/// Loads one entry point through `$get(handle, name)` and casts it to the field's type.
macro_rules! load {
    ($get:expr, $handle:expr, $name:literal) => {{
        let name: &CStr = match CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()) {
            Ok(n) => n,
            Err(_) => return Err(Error::Missing($name)),
        };
        // SAFETY: `$handle` is live and `name` is NUL-terminated.
        match unsafe { $get($handle, name.as_ptr()) } {
            // SAFETY: the Vulkan spec fixes this entry point's signature, which the target
            // field type spells out; fn pointers of all types have the same size.
            Some(f) => unsafe { std::mem::transmute::<unsafe extern "system" fn(), _>(f) },
            None => return Err(Error::Missing($name)),
        }
    }};
}

struct InstanceHandle {
    raw: ffi::Instance,
    fns: ffi::InstanceFns,
}

impl InstanceHandle {
    fn create() -> Result<Self> {
        let lib = open_library()?;
        let gipa = lib.get_instance_proc_addr;
        let create: ffi::CreateInstance = load!(gipa, ptr::null_mut(), "vkCreateInstance");
        let app = ffi::ApplicationInfo {
            s_type: ffi::ST_APPLICATION_INFO,
            p_next: ptr::null(),
            application_name: c"bellows".as_ptr(),
            application_version: 1,
            engine_name: c"bellows".as_ptr(),
            engine_version: 1,
            api_version: ffi::API_VERSION_1_2,
        };
        let info = ffi::InstanceCreateInfo {
            s_type: ffi::ST_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            application_info: &raw const app,
            enabled_layer_count: 0,
            enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            enabled_extension_names: ptr::null(),
        };
        let mut raw: ffi::Instance = ptr::null_mut();
        // SAFETY: `info` and `app` outlive the call; `raw` is a valid out-pointer.
        check("vkCreateInstance", unsafe {
            create(&raw const info, ptr::null(), &raw mut raw)
        })?;
        let destroy_instance = load!(gipa, raw, "vkDestroyInstance");
        let fns = (|| -> Result<ffi::InstanceFns> {
            Ok(ffi::InstanceFns {
                destroy_instance,
                enumerate_physical_devices: load!(gipa, raw, "vkEnumeratePhysicalDevices"),
                get_physical_device_properties: load!(gipa, raw, "vkGetPhysicalDeviceProperties"),
                get_physical_device_queue_family_properties: load!(
                    gipa,
                    raw,
                    "vkGetPhysicalDeviceQueueFamilyProperties"
                ),
                get_physical_device_memory_properties: load!(
                    gipa,
                    raw,
                    "vkGetPhysicalDeviceMemoryProperties"
                ),
                enumerate_device_extension_properties: load!(
                    gipa,
                    raw,
                    "vkEnumerateDeviceExtensionProperties"
                ),
                create_device: load!(gipa, raw, "vkCreateDevice"),
                get_device_proc_addr: load!(gipa, raw, "vkGetDeviceProcAddr"),
                get_physical_device_features2: load!(gipa, raw, "vkGetPhysicalDeviceFeatures2"),
                get_physical_device_properties2: load!(gipa, raw, "vkGetPhysicalDeviceProperties2"),
                get_physical_device_memory_properties2: load!(
                    gipa,
                    raw,
                    "vkGetPhysicalDeviceMemoryProperties2"
                ),
                // SAFETY: `raw` is live and the name is NUL-terminated; a missing entry point is
                // None. The transmute target is the spec's signature for this name.
                get_cooperative_matrix_properties: unsafe {
                    gipa(
                        raw,
                        c"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR".as_ptr(),
                    )
                    .map(|f| std::mem::transmute::<unsafe extern "system" fn(), _>(f))
                },
            })
        })();
        match fns {
            Ok(fns) => Ok(Self { raw, fns }),
            Err(e) => {
                // SAFETY: `raw` was created above and nothing else refers to it yet.
                unsafe { destroy_instance(raw, ptr::null()) };
                Err(e)
            }
        }
    }

    fn physical_devices(&self) -> Result<Vec<ffi::PhysicalDevice>> {
        let mut count = 0u32;
        // SAFETY: a null array pointer asks for the count only.
        check("vkEnumeratePhysicalDevices", unsafe {
            (self.fns.enumerate_physical_devices)(self.raw, &raw mut count, ptr::null_mut())
        })?;
        let mut devices = vec![ptr::null_mut(); count as usize];
        // SAFETY: `devices` has room for `count` handles.
        let code = unsafe {
            (self.fns.enumerate_physical_devices)(self.raw, &raw mut count, devices.as_mut_ptr())
        };
        if code != ffi::INCOMPLETE {
            check("vkEnumeratePhysicalDevices", code)?;
        }
        devices.truncate(count as usize);
        Ok(devices)
    }

    fn properties(&self, pd: ffi::PhysicalDevice) -> ffi::PhysicalDeviceProperties {
        let mut props = std::mem::MaybeUninit::<ffi::PhysicalDeviceProperties>::zeroed();
        // SAFETY: `pd` came from this instance; the struct layout is size-checked in `ffi`.
        unsafe {
            (self.fns.get_physical_device_properties)(pd, props.as_mut_ptr());
            props.assume_init()
        }
    }

    fn memory_properties(&self, pd: ffi::PhysicalDevice) -> ffi::PhysicalDeviceMemoryProperties {
        let mut props = std::mem::MaybeUninit::<ffi::PhysicalDeviceMemoryProperties>::zeroed();
        // SAFETY: as above.
        unsafe {
            (self.fns.get_physical_device_memory_properties)(pd, props.as_mut_ptr());
            props.assume_init()
        }
    }

    fn queue_families(&self, pd: ffi::PhysicalDevice) -> Vec<ffi::QueueFamilyProperties> {
        let mut count = 0u32;
        // SAFETY: null array pointer: count only.
        unsafe {
            (self.fns.get_physical_device_queue_family_properties)(
                pd,
                &raw mut count,
                ptr::null_mut(),
            );
        }
        let empty = ffi::QueueFamilyProperties {
            queue_flags: 0,
            queue_count: 0,
            timestamp_valid_bits: 0,
            min_image_transfer_granularity: [0; 3],
        };
        let mut families = vec![empty; count as usize];
        // SAFETY: `families` has room for `count` entries.
        unsafe {
            (self.fns.get_physical_device_queue_family_properties)(
                pd,
                &raw mut count,
                families.as_mut_ptr(),
            );
        }
        families.truncate(count as usize);
        families
    }

    fn has_extension(&self, pd: ffi::PhysicalDevice, wanted: &CStr) -> Result<bool> {
        let mut count = 0u32;
        // SAFETY: null array pointer: count only.
        check("vkEnumerateDeviceExtensionProperties", unsafe {
            (self.fns.enumerate_device_extension_properties)(
                pd,
                ptr::null(),
                &raw mut count,
                ptr::null_mut(),
            )
        })?;
        let mut props: Vec<ffi::ExtensionProperties> = (0..count)
            .map(|_| ffi::ExtensionProperties {
                extension_name: [0; 256],
                spec_version: 0,
            })
            .collect();
        // SAFETY: `props` has room for `count` entries.
        let code = unsafe {
            (self.fns.enumerate_device_extension_properties)(
                pd,
                ptr::null(),
                &raw mut count,
                props.as_mut_ptr(),
            )
        };
        if code != ffi::INCOMPLETE {
            check("vkEnumerateDeviceExtensionProperties", code)?;
        }
        Ok(props
            .iter()
            .take(count as usize)
            .any(|p| c_name(&p.extension_name) == wanted.to_str().unwrap_or("")))
    }

    /// Optional features, each true only if the device supports it (and, for the cooperative
    /// matrix, has the extension).
    fn features(&self, pd: ffi::PhysicalDevice) -> Result<Features> {
        let mut coop = ffi::CooperativeMatrixFeatures {
            s_type: ffi::ST_COOPERATIVE_MATRIX_FEATURES,
            p_next: ptr::null_mut(),
            cooperative_matrix: 0,
            robust_buffer_access: 0,
        };
        let has_coop = self.has_extension(pd, ffi::COOPERATIVE_MATRIX_EXTENSION)?;
        let has_float8 = has_coop && self.has_extension(pd, ffi::FLOAT8_EXTENSION)?;
        let mut f8 = ffi::Float8Features {
            s_type: ffi::ST_SHADER_FLOAT8_FEATURES,
            p_next: ptr::null_mut(),
            shader_float8: 0,
            shader_float8_cooperative_matrix: 0,
        };
        if has_float8 {
            coop.p_next = (&raw mut f8).cast();
        }
        let mut s8 = ffi::Storage8Features {
            s_type: ffi::ST_8BIT_STORAGE_FEATURES,
            p_next: if has_coop {
                (&raw mut coop).cast()
            } else {
                ptr::null_mut()
            },
            storage_buffer: 0,
            uniform_and_storage_buffer: 0,
            push_constant: 0,
        };
        let mut s16 = ffi::Storage16Features {
            s_type: ffi::ST_16BIT_STORAGE_FEATURES,
            p_next: (&raw mut s8).cast(),
            storage_buffer: 0,
            uniform_and_storage_buffer: 0,
            push_constant: 0,
            input_output: 0,
        };
        let has_dot = self.has_extension(pd, ffi::INTEGER_DOT_EXTENSION)?;
        let mut dot = ffi::IntegerDotFeatures {
            s_type: ffi::ST_INTEGER_DOT_FEATURES,
            p_next: (&raw mut s16).cast(),
            shader_integer_dot_product: 0,
        };
        let mut f16 = ffi::Float16Int8Features {
            s_type: ffi::ST_FLOAT16_INT8_FEATURES,
            p_next: if has_dot {
                (&raw mut dot).cast()
            } else {
                (&raw mut s16).cast()
            },
            shader_float16: 0,
            shader_int8: 0,
        };
        let mut f2 = ffi::PhysicalDeviceFeatures2 {
            s_type: ffi::ST_PHYSICAL_DEVICE_FEATURES_2,
            p_next: (&raw mut f16).cast(),
            features: [0; 55],
        };
        // SAFETY: every struct in the chain is a live local with the right sType; the driver
        // only writes the booleans.
        unsafe { (self.fns.get_physical_device_features2)(pd, &raw mut f2) };
        Ok(Features {
            float16: f16.shader_float16 != 0,
            int8: f16.shader_int8 != 0,
            storage16: s16.storage_buffer != 0,
            storage8: s8.storage_buffer != 0,
            coop: has_coop && coop.cooperative_matrix != 0,
            float8_coop: has_float8
                && f8.shader_float8 != 0
                && f8.shader_float8_cooperative_matrix != 0,
            integer_dot: has_dot
                && dot.shader_integer_dot_product != 0
                && self.subgroup_and_dot(pd).1,
        })
    }

    fn subgroup_size(&self, pd: ffi::PhysicalDevice) -> u32 {
        self.subgroup_and_dot(pd).0
    }

    /// The subgroup size, and whether packed signed 4 x int8 dot products are accelerated
    /// (read with the subgroup properties; false without the extension, whose struct the
    /// driver then leaves untouched).
    fn subgroup_and_dot(&self, pd: ffi::PhysicalDevice) -> (u32, bool) {
        let mut dot = ffi::IntegerDotProperties {
            s_type: ffi::ST_INTEGER_DOT_PROPERTIES,
            p_next: ptr::null_mut(),
            accelerated: [0; 30],
        };
        let mut sub = ffi::SubgroupProperties {
            s_type: ffi::ST_SUBGROUP_PROPERTIES,
            p_next: (&raw mut dot).cast(),
            subgroup_size: 0,
            supported_stages: 0,
            supported_operations: 0,
            quad_operations_in_all_stages: 0,
        };
        let mut p2 = ffi::PhysicalDeviceProperties2 {
            s_type: ffi::ST_PHYSICAL_DEVICE_PROPERTIES_2,
            p_next: (&raw mut sub).cast(),
            // SAFETY: plain data; the driver overwrites it.
            properties: unsafe { std::mem::zeroed() },
        };
        // SAFETY: every struct in the chain is a live local with its sType set.
        unsafe { (self.fns.get_physical_device_properties2)(pd, &raw mut p2) };
        (sub.subgroup_size, dot.accelerated[4] != 0)
    }

    /// Subgroup-scope matrix shapes with both inputs of `input` type and f32 accumulation.
    fn coop_shapes(&self, pd: ffi::PhysicalDevice, input: u32) -> Vec<[u32; 3]> {
        let Some(get) = self.fns.get_cooperative_matrix_properties else {
            return Vec::new();
        };
        let mut count = 0u32;
        // SAFETY: null array pointer: count only.
        if unsafe { get(pd, &raw mut count, ptr::null_mut()) } != 0 {
            return Vec::new();
        }
        let blank = ffi::CooperativeMatrixProperties {
            s_type: ffi::ST_COOPERATIVE_MATRIX_PROPERTIES,
            p_next: ptr::null_mut(),
            m: 0,
            n: 0,
            k: 0,
            a_type: 0,
            b_type: 0,
            c_type: 0,
            result_type: 0,
            saturating_accumulation: 0,
            scope: 0,
        };
        let mut props = vec![blank; count as usize];
        // SAFETY: `props` has `count` entries with sType set.
        let code = unsafe { get(pd, &raw mut count, props.as_mut_ptr()) };
        if code != 0 && code != ffi::INCOMPLETE {
            return Vec::new();
        }
        props.truncate(count as usize);
        props
            .iter()
            .filter(|p| {
                p.scope == ffi::SCOPE_SUBGROUP
                    && p.a_type == input
                    && p.b_type == input
                    && p.c_type == ffi::COMPONENT_FLOAT32
                    && p.result_type == ffi::COMPONENT_FLOAT32
            })
            .map(|p| [p.m, p.n, p.k])
            .collect()
    }

    fn describe(&self, index: usize, pd: ffi::PhysicalDevice) -> Result<DeviceInfo> {
        let feat = self.features(pd)?;
        let p = self.properties(pd);
        let mem = self.memory_properties(pd);
        let l = &p.limits;
        let device_local_bytes = mem.memory_heaps[..mem.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags & 1 != 0)
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        Ok(DeviceInfo {
            index,
            name: c_name(&p.device_name),
            vendor_id: p.vendor_id,
            device_id: p.device_id,
            discrete: p.device_type == ffi::PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            api_version: format!(
                "{}.{}.{}",
                (p.api_version >> 22) & 0x7f, // bits 29-31 are the variant
                (p.api_version >> 12) & 0x3ff,
                p.api_version & 0xfff
            ),
            max_shared_memory: l.mid[38],
            max_workgroup_count: [l.mid[39], l.mid[40], l.mid[41]],
            max_workgroup_invocations: l.mid[42],
            max_storage_buffer_range: l.head[7],
            max_push_constants: l.head[8],
            storage_offset_alignment: l.offset_alignments[2],
            device_local_bytes,
            memory_budget: self.has_extension(pd, ffi::MEMORY_BUDGET_EXTENSION)?,
            priority: None,
            queue_family: 0,
            compute_only_queue: false,
            push_descriptor: self.has_extension(pd, ffi::PUSH_DESCRIPTOR_EXTENSION)?,
            cooperative_matrix: feat.coop,
            bfloat16: self.has_extension(pd, ffi::BFLOAT16_EXTENSION)?,
            integer_dot: feat.integer_dot,
            float16: feat.float16,
            int8: feat.int8,
            storage16: feat.storage16,
            storage8: feat.storage8,
            coop_f16: if feat.coop {
                self.coop_shapes(pd, ffi::COMPONENT_FLOAT16)
            } else {
                Vec::new()
            },
            coop_fp8: if feat.coop && feat.float8_coop {
                self.coop_shapes(pd, ffi::COMPONENT_FLOAT8_E4M3)
            } else {
                Vec::new()
            },
            subgroup_size: self.subgroup_size(pd),
        })
    }
}

impl Drop for InstanceHandle {
    fn drop(&mut self) {
        // SAFETY: every device created from this instance is destroyed before it (field order
        // in `Shared`), and nothing else refers to the instance.
        unsafe { (self.fns.destroy_instance)(self.raw, ptr::null()) };
    }
}

fn c_name(raw: &[c_char]) -> String {
    let bytes: Vec<u8> = raw
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c.cast_unsigned())
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Lists the Vulkan devices on this machine.
pub fn devices() -> Result<Vec<DeviceInfo>> {
    let instance = InstanceHandle::create()?;
    instance
        .physical_devices()?
        .into_iter()
        .enumerate()
        .map(|(i, pd)| instance.describe(i, pd))
        .collect()
}

// --- device ---------------------------------------------------------------------------------

struct Shared {
    device: ffi::Device,
    fns: ffi::DeviceFns,
    queue: Mutex<ffi::Queue>,
    queue_family: u32,
    info: DeviceInfo,
    memory: ffi::PhysicalDeviceMemoryProperties,
    /// Bytes of device-local memory held by live buffers.
    allocated: AtomicU64,
    /// Set once a submission timed out or the device was lost.
    lost: AtomicBool,
    /// Valid bits of queue timestamps (0: no timestamps) and nanoseconds per tick.
    timestamp_bits: u32,
    timestamp_period: f32,
    profile: Mutex<Profile>,
    /// Longest wait on a fence.
    timeout: std::time::Duration,
    physical: ffi::PhysicalDevice,
    // Dropped last: the device must go before the instance. `None` only while being leaked.
    instance_handle: Option<InstanceHandle>,
}

// SAFETY: Vulkan handles may be used from any thread. The one object that needs external
// synchronisation, the queue, is behind a mutex; command pools are created per recorder and
// never shared.
unsafe impl Send for Shared {}
// SAFETY: see `Send`.
unsafe impl Sync for Shared {}

impl Shared {
    /// Whether a submission timed out or the device was lost. From then on nothing is
    /// destroyed: the GPU may still be using it.
    fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }

    /// Passes a result through, remembering a fatal error (see [`Context::is_lost`]).
    fn note<T>(&self, r: Result<T>) -> Result<T> {
        if let Err(e) = &r
            && e.is_fatal()
        {
            self.lost.store(true, Ordering::Relaxed);
        }
        r
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if self.is_lost() {
            // A hung or lost device may never go idle, and work may still be queued on it:
            // leak the device and the instance rather than wait or free under the GPU.
            std::mem::forget(self.instance_handle.take());
            return;
        }
        // SAFETY: buffers, kernels and recorders hold an `Arc<Shared>` or borrow the context, so
        // when this runs none of them is alive; waiting for idle covers any in-flight work.
        unsafe {
            (self.fns.device_wait_idle)(self.device);
            (self.fns.destroy_device)(self.device, ptr::null());
        }
    }
}

impl Shared {
    fn memory_type(&self, bits: u32, kind: MemoryKind) -> Result<u32> {
        let wanted: &[u32] = match kind {
            MemoryKind::Device => &[ffi::MEMORY_PROPERTY_DEVICE_LOCAL],
            MemoryKind::Upload => {
                &[ffi::MEMORY_PROPERTY_HOST_VISIBLE | ffi::MEMORY_PROPERTY_HOST_COHERENT]
            }
            MemoryKind::Readback => &[
                ffi::MEMORY_PROPERTY_HOST_VISIBLE
                    | ffi::MEMORY_PROPERTY_HOST_COHERENT
                    | ffi::MEMORY_PROPERTY_HOST_CACHED,
                ffi::MEMORY_PROPERTY_HOST_VISIBLE | ffi::MEMORY_PROPERTY_HOST_COHERENT,
            ],
        };
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        for flags in wanted {
            // Device memory: prefer a type that is not also host-visible (the large VRAM heap,
            // not the 256 MiB BAR window on boards without resizable BAR).
            let mut candidates = types
                .iter()
                .enumerate()
                .filter(|(i, t)| bits & (1 << i) != 0 && t.property_flags & flags == *flags);
            let pick = if kind == MemoryKind::Device {
                let all: Vec<_> = candidates.collect();
                all.iter()
                    .find(|(_, t)| t.property_flags & ffi::MEMORY_PROPERTY_HOST_VISIBLE == 0)
                    .or_else(|| all.first())
                    .map(|(i, _)| *i)
            } else {
                candidates.next().map(|(i, _)| i)
            };
            if let Some(i) = pick {
                return Ok(i as u32);
            }
        }
        Err(Error::Usage(format!("no memory type for {kind:?} buffers")))
    }
}

/// One Vulkan device with a compute queue. Cheap to clone (shared handle).
#[derive(Clone)]
pub struct Context {
    shared: Arc<Shared>,
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("device", &self.shared.info.name)
            .finish()
    }
}

impl Context {
    /// Opens a device: `index` if given, else `BELLOWS_DEVICE`, else the first discrete GPU,
    /// else the first integrated GPU, else device 0.
    ///
    /// Each call creates its own Vulkan instance and device: buffers of two contexts cannot be
    /// mixed, even on the same GPU. Clone a context to share it (clones share the device).
    pub fn new(index: Option<usize>) -> Result<Self> {
        Self::with_options(ContextOptions {
            device: index,
            ..ContextOptions::default()
        })
    }

    /// Opens a device as [`Context::new`], with a queue priority and a hang timeout.
    #[allow(clippy::too_many_lines)]
    pub fn with_options(options: ContextOptions) -> Result<Self> {
        let index = options.device;
        let instance = InstanceHandle::create()?;
        let pds = instance.physical_devices()?;
        if pds.is_empty() {
            return Err(Error::NoDevice("the driver lists no devices".into()));
        }
        let from_env = std::env::var("BELLOWS_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok());
        let chosen = match index.or(from_env) {
            Some(i) if i < pds.len() => i,
            Some(i) => return Err(Error::NoDevice(format!("device {i} of {}", pds.len()))),
            None => {
                let ty = |i: usize| instance.properties(pds[i]).device_type;
                (0..pds.len())
                    .find(|&i| ty(i) == ffi::PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
                    .or_else(|| {
                        (0..pds.len()).find(|&i| ty(i) == ffi::PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
                    })
                    .unwrap_or(0)
            }
        };
        let pd = pds[chosen];
        let mut info = instance.describe(chosen, pd)?;
        if !info.push_descriptor {
            return Err(Error::NoDevice(format!(
                "{} lacks VK_KHR_push_descriptor",
                info.name
            )));
        }
        let families = instance.queue_families(pd);
        // A compute-only family first (AMD's async compute queues), so the graphics queue stays
        // the desktop's; measured on RADV (7900 XTX): the same throughput as the graphics
        // family. Else the first family with compute.
        let compute = |q: &ffi::QueueFamilyProperties| {
            q.queue_flags & ffi::QUEUE_COMPUTE_BIT != 0 && q.queue_count > 0
        };
        let graphics =
            |q: &ffi::QueueFamilyProperties| q.queue_flags & ffi::QUEUE_GRAPHICS_BIT != 0;
        let kind = match std::env::var("BELLOWS_QUEUE").ok().as_deref() {
            Some("graphics") => QueueKind::Graphics,
            Some("compute") => QueueKind::Compute,
            _ => options.queue,
        };
        let preferred = match kind {
            QueueKind::Compute => families.iter().position(|q| compute(q) && !graphics(q)),
            QueueKind::Graphics => families.iter().position(|q| compute(q) && graphics(q)),
        };
        let queue_family = preferred
            .or_else(|| families.iter().position(compute))
            .ok_or_else(|| Error::NoDevice(format!("{} has no compute queue", info.name)))?
            as u32;
        info.queue_family = queue_family;
        info.compute_only_queue = !graphics(&families[queue_family as usize]);
        let timestamp_bits = families[queue_family as usize].timestamp_valid_bits;
        let timestamp_period = f32::from_bits(instance.properties(pd).limits.tail[22]);
        let priority = 1.0f32;
        let global_priority_ext =
            if instance.has_extension(pd, ffi::GLOBAL_PRIORITY_KHR_EXTENSION)? {
                Some(ffi::GLOBAL_PRIORITY_KHR_EXTENSION)
            } else if instance.has_extension(pd, ffi::GLOBAL_PRIORITY_EXT_EXTENSION)? {
                Some(ffi::GLOBAL_PRIORITY_EXT_EXTENSION)
            } else {
                None
            };
        let global_priority = ffi::QueueGlobalPriorityCreateInfo {
            s_type: ffi::ST_QUEUE_GLOBAL_PRIORITY_CREATE_INFO,
            p_next: ptr::null(),
            global_priority: options.priority.vk(),
        };
        let mut queue_info = ffi::DeviceQueueCreateInfo {
            s_type: ffi::ST_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: queue_family,
            queue_count: 1,
            queue_priorities: &raw const priority,
        };
        let feat = instance.features(pd)?;
        let mut extensions = vec![ffi::PUSH_DESCRIPTOR_EXTENSION.as_ptr()];
        if info.memory_budget {
            extensions.push(ffi::MEMORY_BUDGET_EXTENSION.as_ptr());
        }
        let b = u32::from;
        let mut coop = ffi::CooperativeMatrixFeatures {
            s_type: ffi::ST_COOPERATIVE_MATRIX_FEATURES,
            p_next: ptr::null_mut(),
            cooperative_matrix: 1,
            robust_buffer_access: 0,
        };
        let mut s8 = ffi::Storage8Features {
            s_type: ffi::ST_8BIT_STORAGE_FEATURES,
            p_next: ptr::null_mut(),
            storage_buffer: b(feat.storage8),
            uniform_and_storage_buffer: 0,
            push_constant: 0,
        };
        let mut f8 = ffi::Float8Features {
            s_type: ffi::ST_SHADER_FLOAT8_FEATURES,
            p_next: ptr::null_mut(),
            shader_float8: 1,
            shader_float8_cooperative_matrix: 1,
        };
        if feat.coop {
            extensions.push(ffi::COOPERATIVE_MATRIX_EXTENSION.as_ptr());
            if !info.coop_fp8.is_empty() {
                extensions.push(ffi::FLOAT8_EXTENSION.as_ptr());
                coop.p_next = (&raw mut f8).cast();
            }
            s8.p_next = (&raw mut coop).cast();
        }
        let mut s16 = ffi::Storage16Features {
            s_type: ffi::ST_16BIT_STORAGE_FEATURES,
            p_next: (&raw mut s8).cast(),
            storage_buffer: b(feat.storage16),
            uniform_and_storage_buffer: 0,
            push_constant: 0,
            input_output: 0,
        };
        let mut dot = ffi::IntegerDotFeatures {
            s_type: ffi::ST_INTEGER_DOT_FEATURES,
            p_next: (&raw mut s16).cast(),
            shader_integer_dot_product: 1,
        };
        if feat.integer_dot {
            extensions.push(ffi::INTEGER_DOT_EXTENSION.as_ptr());
        }
        let f16 = ffi::Float16Int8Features {
            s_type: ffi::ST_FLOAT16_INT8_FEATURES,
            p_next: if feat.integer_dot {
                (&raw mut dot).cast()
            } else {
                (&raw mut s16).cast()
            },
            shader_float16: b(feat.float16),
            shader_int8: b(feat.int8),
        };
        let mut device_info = ffi::DeviceCreateInfo {
            s_type: ffi::ST_DEVICE_CREATE_INFO,
            p_next: (&raw const f16).cast(),
            flags: 0,
            queue_create_info_count: 1,
            queue_create_infos: &raw const queue_info,
            enabled_layer_count: 0,
            enabled_layer_names: ptr::null(),
            enabled_extension_count: extensions.len() as u32,
            enabled_extension_names: extensions.as_ptr(),
            enabled_features: ptr::null(),
        };
        let mut device: ffi::Device = ptr::null_mut();
        // With a priority extension, ask for the priority first; a refusal (NOT_PERMITTED for
        // High without privileges) falls back to a device without it.
        let base_extensions = extensions.len();
        if let Some(ext) = global_priority_ext {
            extensions.push(ext.as_ptr());
            queue_info.p_next = (&raw const global_priority).cast();
            device_info.queue_create_infos = &raw const queue_info;
            device_info.enabled_extension_count = extensions.len() as u32;
            device_info.enabled_extension_names = extensions.as_ptr();
            // SAFETY: all pointers in `device_info` point at locals that outlive the call.
            let code = unsafe {
                (instance.fns.create_device)(
                    pd,
                    &raw const device_info,
                    ptr::null(),
                    &raw mut device,
                )
            };
            // Any refusal (NOT_PERMITTED without privileges; some drivers answer
            // INITIALIZATION_FAILED for a priority the queue family lacks) falls back to a device
            // without a priority below, which reports a real error if there is one.
            if code == ffi::SUCCESS {
                info.priority = Some(options.priority);
            }
        }
        if device.is_null() {
            extensions.truncate(base_extensions);
            queue_info.p_next = ptr::null();
            device_info.queue_create_infos = &raw const queue_info;
            device_info.enabled_extension_count = extensions.len() as u32;
            device_info.enabled_extension_names = extensions.as_ptr();
            // SAFETY: as above.
            check("vkCreateDevice", unsafe {
                (instance.fns.create_device)(
                    pd,
                    &raw const device_info,
                    ptr::null(),
                    &raw mut device,
                )
            })?;
        }
        let fns = match load_device_fns(instance.fns.get_device_proc_addr, device) {
            Ok(fns) => fns,
            Err(e) => {
                if let Ok(destroy) = load_destroy(instance.fns.get_device_proc_addr, device) {
                    // SAFETY: the device was just created and nothing uses it.
                    unsafe { destroy(device, ptr::null()) };
                }
                return Err(e);
            }
        };
        let mut queue: ffi::Queue = ptr::null_mut();
        // SAFETY: family and index were requested in `queue_info`.
        unsafe { (fns.get_device_queue)(device, queue_family, 0, &raw mut queue) };
        let memory = instance.memory_properties(pd);
        Ok(Self {
            shared: Arc::new(Shared {
                device,
                fns,
                queue: Mutex::new(queue),
                queue_family,
                info,
                memory,
                allocated: AtomicU64::new(0),
                lost: AtomicBool::new(false),
                timestamp_bits,
                timestamp_period,
                profile: Mutex::new(Profile::default()),
                timeout: options.timeout,
                physical: pd,
                instance_handle: Some(instance),
            }),
        })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.shared.info
    }

    /// Whether a submission timed out or the device was lost: nothing on this context works any
    /// more, and the process should exit.
    pub fn is_lost(&self) -> bool {
        self.shared.lost.load(Ordering::Relaxed)
    }

    /// The device-local heap's live budget (`VK_EXT_memory_budget`), counting what other
    /// processes hold; None when the driver lacks the extension.
    pub fn memory_budget(&self) -> Option<MemoryBudget> {
        if !self.shared.info.memory_budget {
            return None;
        }
        let mut budget = ffi::MemoryBudgetProperties {
            s_type: ffi::ST_MEMORY_BUDGET_PROPERTIES,
            p_next: ptr::null_mut(),
            heap_budget: [0; 16],
            heap_usage: [0; 16],
        };
        let mut props = ffi::PhysicalDeviceMemoryProperties2 {
            s_type: ffi::ST_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
            p_next: (&raw mut budget).cast(),
            memory_properties: self.shared.memory,
        };
        // The instance is only taken while the context is dropped.
        let instance = self.shared.instance_handle.as_ref()?;
        // SAFETY: the physical device belongs to the live instance; both structs are valid
        // out-parameters chained as the spec describes and outlive the call.
        unsafe {
            (instance.fns.get_physical_device_memory_properties2)(
                self.shared.physical,
                &raw mut props,
            );
        };
        let m = &props.memory_properties;
        (0..m.memory_heap_count as usize)
            .filter(|&i| m.memory_heaps[i].flags & 1 != 0)
            .max_by_key(|&i| m.memory_heaps[i].size)
            .map(|i| MemoryBudget {
                heap: m.memory_heaps[i].size,
                budget: budget.heap_budget[i],
                usage: budget.heap_usage[i],
            })
    }

    /// Turns GPU timing of recorded commands on or off (off by default; it costs a query pool
    /// per command buffer). Fails if the queue has no timestamps.
    pub fn set_profiling(&self, on: bool) -> Result<()> {
        if on && self.shared.timestamp_bits == 0 {
            return Err(Error::Usage(format!(
                "{} has no queue timestamps",
                self.shared.info.name
            )));
        }
        self.shared
            .profile
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .enabled = on;
        Ok(())
    }

    /// GPU time per command name since the last call (most expensive first), and clears it.
    ///
    /// Each command's time runs from the previous timestamp to the one written after it (at
    /// bottom of pipe, after its barrier), so it includes the barrier wait; the first command
    /// of a submission also counts the time since the submission's start stamp. Good for
    /// ranking kernels, not for exact per-kernel latency.
    pub fn take_profile(&self) -> Vec<KernelTime> {
        let mut p = self
            .shared
            .profile
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut out: Vec<KernelTime> = std::mem::take(&mut p.totals)
            .into_iter()
            .map(|(name, (ns, count))| KernelTime {
                name,
                total: std::time::Duration::from_nanos(ns as u64),
                count,
            })
            .collect();
        out.sort_by_key(|k| std::cmp::Reverse(k.total));
        out
    }

    /// Device-local bytes held by this context's live buffers (staging buffers not included).
    pub fn allocated_bytes(&self) -> u64 {
        self.shared.allocated.load(Ordering::Relaxed)
    }

    /// Allocates a buffer of at least `size` bytes (contents undefined).
    pub fn buffer(&self, size: u64, kind: MemoryKind) -> Result<Buffer> {
        Buffer::new(&self.shared, size, kind)
    }

    /// A device buffer filled with `data`.
    pub fn buffer_from(&self, data: &[u8]) -> Result<Buffer> {
        let buf = self.buffer(data.len() as u64, MemoryKind::Device)?;
        self.upload(&buf, 0, data)?;
        Ok(buf)
    }

    /// Copies `data` into `dst` at `offset`, through a staging buffer when `dst` is not mapped.
    pub fn upload(&self, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        const CHUNK: usize = 64 << 20;
        dst.check_range(offset, data.len() as u64)?;
        if dst.kind != MemoryKind::Device {
            return dst.write_mapped(offset, data);
        }
        let staging = self.buffer(data.len().min(CHUNK) as u64, MemoryKind::Upload)?;
        for (i, chunk) in data.chunks(CHUNK).enumerate() {
            staging.write_mapped(0, chunk)?;
            let mut rec = self.record()?;
            rec.copy(
                staging.slice(0, chunk.len() as u64)?,
                dst.slice(offset + (i * CHUNK) as u64, chunk.len() as u64)?,
            )?;
            rec.submit()?;
        }
        Ok(())
    }

    /// Reads `len` bytes of `src` from `offset`.
    pub fn download(&self, src: &Buffer, offset: u64, len: u64) -> Result<Vec<u8>> {
        src.check_range(offset, len)?;
        if src.kind != MemoryKind::Device {
            return src.read_mapped(offset, len);
        }
        let staging = self.buffer(len, MemoryKind::Readback)?;
        let mut rec = self.record()?;
        rec.copy(src.slice(offset, len)?, staging.slice(0, len)?)?;
        rec.submit()?;
        staging.read_mapped(0, len)
    }

    /// Builds a compute kernel from SPIR-V with `bindings` storage buffers (bindings 0..n of
    /// set 0), `push_size` bytes of push constants, and specialization constants
    /// `0..spec.len()` set to `spec`.
    pub fn kernel(
        &self,
        name: &str,
        spirv: &[u8],
        bindings: u32,
        push_size: u32,
        spec: &[u32],
    ) -> Result<Kernel> {
        Kernel::new(&self.shared, name, spirv, bindings, push_size, spec)
    }

    /// Starts recording a command buffer.
    pub fn record(&self) -> Result<Recorder<'_>> {
        Recorder::new(&self.shared)
    }
}

fn load_destroy(
    gdpa: unsafe extern "system" fn(ffi::Device, *const c_char) -> ffi::VoidFunction,
    device: ffi::Device,
) -> Result<unsafe extern "system" fn(ffi::Device, *const c_void)> {
    Ok(load!(gdpa, device, "vkDestroyDevice"))
}

fn load_device_fns(
    gdpa: unsafe extern "system" fn(ffi::Device, *const c_char) -> ffi::VoidFunction,
    d: ffi::Device,
) -> Result<ffi::DeviceFns> {
    Ok(ffi::DeviceFns {
        destroy_device: load!(gdpa, d, "vkDestroyDevice"),
        get_device_queue: load!(gdpa, d, "vkGetDeviceQueue"),
        device_wait_idle: load!(gdpa, d, "vkDeviceWaitIdle"),
        create_buffer: load!(gdpa, d, "vkCreateBuffer"),
        destroy_buffer: load!(gdpa, d, "vkDestroyBuffer"),
        get_buffer_memory_requirements: load!(gdpa, d, "vkGetBufferMemoryRequirements"),
        allocate_memory: load!(gdpa, d, "vkAllocateMemory"),
        free_memory: load!(gdpa, d, "vkFreeMemory"),
        bind_buffer_memory: load!(gdpa, d, "vkBindBufferMemory"),
        map_memory: load!(gdpa, d, "vkMapMemory"),
        unmap_memory: load!(gdpa, d, "vkUnmapMemory"),
        create_shader_module: load!(gdpa, d, "vkCreateShaderModule"),
        destroy_shader_module: load!(gdpa, d, "vkDestroyShaderModule"),
        create_descriptor_set_layout: load!(gdpa, d, "vkCreateDescriptorSetLayout"),
        destroy_descriptor_set_layout: load!(gdpa, d, "vkDestroyDescriptorSetLayout"),
        create_pipeline_layout: load!(gdpa, d, "vkCreatePipelineLayout"),
        destroy_pipeline_layout: load!(gdpa, d, "vkDestroyPipelineLayout"),
        create_compute_pipelines: load!(gdpa, d, "vkCreateComputePipelines"),
        destroy_pipeline: load!(gdpa, d, "vkDestroyPipeline"),
        create_command_pool: load!(gdpa, d, "vkCreateCommandPool"),
        destroy_command_pool: load!(gdpa, d, "vkDestroyCommandPool"),
        allocate_command_buffers: load!(gdpa, d, "vkAllocateCommandBuffers"),
        begin_command_buffer: load!(gdpa, d, "vkBeginCommandBuffer"),
        end_command_buffer: load!(gdpa, d, "vkEndCommandBuffer"),
        cmd_bind_pipeline: load!(gdpa, d, "vkCmdBindPipeline"),
        cmd_push_constants: load!(gdpa, d, "vkCmdPushConstants"),
        cmd_push_descriptor_set: load!(gdpa, d, "vkCmdPushDescriptorSetKHR"),
        cmd_dispatch: load!(gdpa, d, "vkCmdDispatch"),
        cmd_pipeline_barrier: load!(gdpa, d, "vkCmdPipelineBarrier"),
        cmd_copy_buffer: load!(gdpa, d, "vkCmdCopyBuffer"),
        cmd_fill_buffer: load!(gdpa, d, "vkCmdFillBuffer"),
        queue_submit: load!(gdpa, d, "vkQueueSubmit"),
        create_fence: load!(gdpa, d, "vkCreateFence"),
        destroy_fence: load!(gdpa, d, "vkDestroyFence"),
        wait_for_fences: load!(gdpa, d, "vkWaitForFences"),
        create_query_pool: load!(gdpa, d, "vkCreateQueryPool"),
        destroy_query_pool: load!(gdpa, d, "vkDestroyQueryPool"),
        cmd_reset_query_pool: load!(gdpa, d, "vkCmdResetQueryPool"),
        cmd_write_timestamp: load!(gdpa, d, "vkCmdWriteTimestamp"),
        get_query_pool_results: load!(gdpa, d, "vkGetQueryPoolResults"),
    })
}

// --- buffers --------------------------------------------------------------------------------

/// A Vulkan buffer with its own memory allocation.
pub struct Buffer {
    shared: Arc<Shared>,
    handle: ffi::Handle,
    memory: ffi::Handle,
    size: u64,
    kind: MemoryKind,
    /// Bytes added to `Shared::allocated` (device buffers only).
    accounted: u64,
    /// Persistent mapping for host-visible kinds, null for `Device`.
    mapped: *mut u8,
    /// Held for every copy through `mapped`, so copies from two threads never overlap.
    map_lock: Mutex<()>,
}

// SAFETY: the mapping is only touched through bounds-checked copies made while `map_lock` is
// held, so two threads never copy into or out of it at once; the GPU does not use a buffer
// during a copy because recorders submit synchronously.
unsafe impl Send for Buffer {}
// SAFETY: see `Send`.
unsafe impl Sync for Buffer {}

impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Buffer")
            .field("size", &self.size)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

impl Buffer {
    fn new(shared: &Arc<Shared>, size: u64, kind: MemoryKind) -> Result<Self> {
        let size = size.max(4).next_multiple_of(4);
        let s = shared.as_ref();
        let info = ffi::BufferCreateInfo {
            s_type: ffi::ST_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size,
            usage: ffi::BUFFER_USAGE_STORAGE_BUFFER
                | ffi::BUFFER_USAGE_TRANSFER_SRC
                | ffi::BUFFER_USAGE_TRANSFER_DST,
            sharing_mode: ffi::SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            queue_family_indices: ptr::null(),
        };
        let mut handle = 0;
        // SAFETY: `info` outlives the call; `handle` is a valid out-pointer.
        shared.note(check("vkCreateBuffer", unsafe {
            (s.fns.create_buffer)(s.device, &raw const info, ptr::null(), &raw mut handle)
        }))?;
        let mut buffer = Self {
            shared: shared.clone(),
            handle,
            memory: 0,
            size,
            kind,
            accounted: 0,
            mapped: ptr::null_mut(),
            map_lock: Mutex::new(()),
        };
        let mut req = ffi::MemoryRequirements::default();
        // SAFETY: `handle` is the buffer just created.
        unsafe { (s.fns.get_buffer_memory_requirements)(s.device, handle, &raw mut req) };
        let alloc = ffi::MemoryAllocateInfo {
            s_type: ffi::ST_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: req.size,
            memory_type_index: s.memory_type(req.memory_type_bits, kind)?,
        };
        // SAFETY: `alloc` outlives the call. On error `buffer`'s Drop frees the buffer only.
        shared.note(check("vkAllocateMemory", unsafe {
            (s.fns.allocate_memory)(
                s.device,
                &raw const alloc,
                ptr::null(),
                &raw mut buffer.memory,
            )
        }))?;
        // SAFETY: memory was allocated with this buffer's requirements; offset 0 is aligned.
        shared.note(check("vkBindBufferMemory", unsafe {
            (s.fns.bind_buffer_memory)(s.device, handle, buffer.memory, 0)
        }))?;
        if kind == MemoryKind::Device {
            buffer.accounted = req.size;
            s.allocated.fetch_add(req.size, Ordering::Relaxed);
        } else {
            let mut p: *mut c_void = ptr::null_mut();
            // SAFETY: the memory type is host-visible; the whole allocation is mapped once.
            shared.note(check("vkMapMemory", unsafe {
                (s.fns.map_memory)(s.device, buffer.memory, 0, req.size, 0, &raw mut p)
            }))?;
            buffer.mapped = p.cast();
        }
        Ok(buffer)
    }

    /// Size in bytes (rounded up to a multiple of 4).
    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn kind(&self) -> MemoryKind {
        self.kind
    }

    fn check_range(&self, offset: u64, len: u64) -> Result<()> {
        if offset.checked_add(len).is_none_or(|end| end > self.size) {
            return Err(Error::Usage(format!(
                "range {offset}+{len} is outside a buffer of {} bytes",
                self.size
            )));
        }
        Ok(())
    }

    fn write_mapped(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.check_range(offset, data.len() as u64)?;
        if self.mapped.is_null() {
            return Err(Error::Usage("buffer is not host-visible".into()));
        }
        let _guard = self.map_lock.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the mapping covers `size` bytes and the range was checked; the GPU does not
        // use the buffer now because recorders submit synchronously.
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), self.mapped.add(offset as usize), data.len());
        }
        Ok(())
    }

    fn read_mapped(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        self.check_range(offset, len)?;
        if self.mapped.is_null() {
            return Err(Error::Usage("buffer is not host-visible".into()));
        }
        let mut out = vec![0u8; len as usize];
        let _guard = self.map_lock.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: as in `write_mapped`.
        unsafe {
            ptr::copy_nonoverlapping(
                self.mapped.add(offset as usize),
                out.as_mut_ptr(),
                out.len(),
            );
        }
        Ok(out)
    }

    /// Reads `count` f32 values at byte `offset` of a host-visible buffer, without an
    /// intermediate byte vector.
    pub fn read_f32(&self, offset: u64, count: usize) -> Result<Vec<f32>> {
        let len = count as u64 * 4;
        self.check_range(offset, len)?;
        if self.mapped.is_null() {
            return Err(Error::Usage("buffer is not host-visible".into()));
        }
        let mut out = vec![0f32; count];
        let _guard = self.map_lock.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: as in `write_mapped`; `out` holds `len` bytes and every bit pattern is a
        // valid f32.
        unsafe {
            ptr::copy_nonoverlapping(
                self.mapped.add(offset as usize),
                out.as_mut_ptr().cast::<u8>(),
                len as usize,
            );
        }
        Ok(out)
    }

    /// A byte range of this buffer, to bind or copy.
    pub fn slice(&self, offset: u64, len: u64) -> Result<BufferSlice<'_>> {
        self.check_range(offset, len)?;
        if len == 0 {
            return Err(Error::Usage("empty buffer slice".into()));
        }
        Ok(BufferSlice {
            buffer: self,
            offset,
            len,
        })
    }

    /// The whole buffer.
    pub fn all(&self) -> BufferSlice<'_> {
        BufferSlice {
            buffer: self,
            offset: 0,
            len: self.size,
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let s = &self.shared;
        s.allocated.fetch_sub(self.accounted, Ordering::Relaxed);
        if s.is_lost() {
            return; // a timed-out submission may still use it: leak
        }
        // SAFETY: recorders borrow buffers and wait for completion, so the GPU is done with it
        // (after a timeout the context is lost and we returned above).
        unsafe {
            if !self.mapped.is_null() {
                (s.fns.unmap_memory)(s.device, self.memory);
            }
            (s.fns.destroy_buffer)(s.device, self.handle, ptr::null());
            if self.memory != 0 {
                (s.fns.free_memory)(s.device, self.memory, ptr::null());
            }
        }
    }
}

/// A byte range of a [`Buffer`].
#[derive(Debug, Clone, Copy)]
pub struct BufferSlice<'a> {
    buffer: &'a Buffer,
    offset: u64,
    len: u64,
}

impl<'a> BufferSlice<'a> {
    /// The first `len` bytes of this slice.
    pub fn prefix(&self, len: u64) -> Result<BufferSlice<'a>> {
        if len > self.len {
            return Err(Error::Usage(format!(
                "prefix of {len} bytes from a {}-byte slice",
                self.len
            )));
        }
        self.buffer.slice(self.offset, len)
    }

    /// The bytes from `start` (relative to this slice) to its end.
    pub fn suffix(&self, start: u64) -> Result<BufferSlice<'a>> {
        if start >= self.len {
            return Err(Error::Usage(format!(
                "suffix from byte {start} of a {}-byte slice",
                self.len
            )));
        }
        self.buffer.slice(self.offset + start, self.len - start)
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Always false: empty slices are refused when created.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

// --- kernels --------------------------------------------------------------------------------

/// A compute pipeline.
pub struct Kernel {
    shared: Arc<Shared>,
    name: String,
    module: ffi::Handle,
    set_layout: ffi::Handle,
    layout: ffi::Handle,
    pipeline: ffi::Handle,
    bindings: u32,
    push_size: u32,
}

impl fmt::Debug for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Kernel")
            .field("name", &self.name)
            .field("bindings", &self.bindings)
            .finish_non_exhaustive()
    }
}

impl Kernel {
    #[allow(clippy::too_many_lines)]
    fn new(
        shared: &Arc<Shared>,
        name: &str,
        spirv: &[u8],
        bindings: u32,
        push_size: u32,
        spec: &[u32],
    ) -> Result<Self> {
        if spirv.len() < 20
            || !spirv.len().is_multiple_of(4)
            || spirv[..4] != [0x03, 0x02, 0x23, 0x07]
        {
            return Err(Error::Usage(format!("{name}: not SPIR-V")));
        }
        if !push_size.is_multiple_of(4) || push_size > shared.info.max_push_constants {
            return Err(Error::Usage(format!(
                "{name}: push constants of {push_size} bytes"
            )));
        }
        // Vulkan guarantees 32 push descriptors (`maxPushDescriptors`); no kernel needs more.
        if bindings > 32 {
            return Err(Error::Usage(format!(
                "{name}: {bindings} storage buffers (32 at most)"
            )));
        }
        let words: Vec<u32> = spirv
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let s = shared.as_ref();
        let mut k = Self {
            shared: shared.clone(),
            name: name.to_string(),
            module: 0,
            set_layout: 0,
            layout: 0,
            pipeline: 0,
            bindings,
            push_size,
        };
        let module_info = ffi::ShaderModuleCreateInfo {
            s_type: ffi::ST_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: spirv.len(),
            code: words.as_ptr(),
        };
        // SAFETY: `words` holds `code_size` bytes of SPIR-V and outlives the call. On any error
        // below, `k`'s Drop destroys whatever was created so far (zero handles are skipped).
        shared.note(check("vkCreateShaderModule", unsafe {
            (s.fns.create_shader_module)(
                s.device,
                &raw const module_info,
                ptr::null(),
                &raw mut k.module,
            )
        }))?;
        let binding_list: Vec<ffi::DescriptorSetLayoutBinding> = (0..bindings)
            .map(|b| ffi::DescriptorSetLayoutBinding {
                binding: b,
                descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: ffi::SHADER_STAGE_COMPUTE,
                immutable_samplers: ptr::null(),
            })
            .collect();
        let set_info = ffi::DescriptorSetLayoutCreateInfo {
            s_type: ffi::ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: ffi::DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
            binding_count: bindings,
            bindings: binding_list.as_ptr(),
        };
        // SAFETY: `binding_list` outlives the call.
        shared.note(check("vkCreateDescriptorSetLayout", unsafe {
            (s.fns.create_descriptor_set_layout)(
                s.device,
                &raw const set_info,
                ptr::null(),
                &raw mut k.set_layout,
            )
        }))?;
        let range = ffi::PushConstantRange {
            stage_flags: ffi::SHADER_STAGE_COMPUTE,
            offset: 0,
            size: push_size,
        };
        let layout_info = ffi::PipelineLayoutCreateInfo {
            s_type: ffi::ST_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            set_layouts: &raw const k.set_layout,
            push_constant_range_count: u32::from(push_size > 0),
            push_constant_ranges: &raw const range,
        };
        // SAFETY: the set layout and range outlive the call.
        shared.note(check("vkCreatePipelineLayout", unsafe {
            (s.fns.create_pipeline_layout)(
                s.device,
                &raw const layout_info,
                ptr::null(),
                &raw mut k.layout,
            )
        }))?;
        let entries: Vec<ffi::SpecializationMapEntry> = (0..spec.len())
            .map(|i| ffi::SpecializationMapEntry {
                constant_id: i as u32,
                offset: (i * 4) as u32,
                size: 4,
            })
            .collect();
        let spec_info = ffi::SpecializationInfo {
            map_entry_count: spec.len() as u32,
            map_entries: entries.as_ptr(),
            data_size: spec.len() * 4,
            data: spec.as_ptr().cast(),
        };
        let pipeline_info = ffi::ComputePipelineCreateInfo {
            s_type: ffi::ST_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: ffi::PipelineShaderStageCreateInfo {
                s_type: ffi::ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: ffi::SHADER_STAGE_COMPUTE,
                module: k.module,
                name: c"main".as_ptr(),
                specialization_info: if spec.is_empty() {
                    ptr::null()
                } else {
                    &raw const spec_info
                },
            },
            layout: k.layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        // SAFETY: everything `pipeline_info` points at lives until the call returns.
        shared.note(check("vkCreateComputePipelines", unsafe {
            (s.fns.create_compute_pipelines)(
                s.device,
                0,
                1,
                &raw const pipeline_info,
                ptr::null(),
                &raw mut k.pipeline,
            )
        }))?;
        Ok(k)
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        let s = &self.shared;
        if s.is_lost() {
            return; // a timed-out submission may still use it: leak
        }
        // SAFETY: recorders borrow kernels and wait for completion (after a timeout the context
        // is lost and we returned above); zero handles were never created and are skipped.
        unsafe {
            if self.pipeline != 0 {
                (s.fns.destroy_pipeline)(s.device, self.pipeline, ptr::null());
            }
            if self.layout != 0 {
                (s.fns.destroy_pipeline_layout)(s.device, self.layout, ptr::null());
            }
            if self.set_layout != 0 {
                (s.fns.destroy_descriptor_set_layout)(s.device, self.set_layout, ptr::null());
            }
            if self.module != 0 {
                (s.fns.destroy_shader_module)(s.device, self.module, ptr::null());
            }
        }
    }
}

// --- profiling ------------------------------------------------------------------------------

/// Accumulated GPU time of one command name (a kernel, `copy` or `fill`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelTime {
    pub name: String,
    pub total: std::time::Duration,
    pub count: u64,
}

#[derive(Debug, Default)]
struct Profile {
    enabled: bool,
    /// name -> (nanoseconds, count)
    totals: std::collections::HashMap<String, (f64, u64)>,
}

/// Timestamps per profiled command buffer; commands beyond this are not timed.
const PROFILE_QUERIES: u32 = 8192;

// --- recording ------------------------------------------------------------------------------

/// One command buffer. Every command is followed by a full compute/transfer barrier, so
/// commands see each other's results in order.
pub struct Recorder<'a> {
    shared: &'a Shared,
    pool: ffi::Handle,
    cb: ffi::CommandBuffer,
    fence: ffi::Handle,
    commands: usize,
    /// Timestamp pool when profiling, with one label per timed command.
    queries: ffi::Handle,
    labels: Vec<String>,
    /// Submitted and not yet seen finished: the GPU may still use the pool and the fence.
    pending: bool,
    _uses: PhantomData<&'a ()>,
}

impl fmt::Debug for Recorder<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Recorder")
            .field("commands", &self.commands)
            .finish()
    }
}

impl<'a> Recorder<'a> {
    fn new(shared: &'a Shared) -> Result<Self> {
        let s = shared;
        let mut rec = Self {
            shared,
            pool: 0,
            cb: ptr::null_mut(),
            fence: 0,
            commands: 0,
            queries: 0,
            labels: Vec::new(),
            pending: false,
            _uses: PhantomData,
        };
        let pool_info = ffi::CommandPoolCreateInfo {
            s_type: ffi::ST_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: ffi::COMMAND_POOL_CREATE_TRANSIENT,
            queue_family_index: s.queue_family,
        };
        // SAFETY: `pool_info` outlives the call; on error Drop cleans up what exists.
        shared.note(check("vkCreateCommandPool", unsafe {
            (s.fns.create_command_pool)(
                s.device,
                &raw const pool_info,
                ptr::null(),
                &raw mut rec.pool,
            )
        }))?;
        let alloc = ffi::CommandBufferAllocateInfo {
            s_type: ffi::ST_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: rec.pool,
            level: ffi::COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        // SAFETY: one command buffer from the pool just created.
        shared.note(check("vkAllocateCommandBuffers", unsafe {
            (s.fns.allocate_command_buffers)(s.device, &raw const alloc, &raw mut rec.cb)
        }))?;
        let fence_info = ffi::FenceCreateInfo {
            s_type: ffi::ST_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        // SAFETY: plain fence creation.
        shared.note(check("vkCreateFence", unsafe {
            (s.fns.create_fence)(
                s.device,
                &raw const fence_info,
                ptr::null(),
                &raw mut rec.fence,
            )
        }))?;
        let begin = ffi::CommandBufferBeginInfo {
            s_type: ffi::ST_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: ffi::COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT,
            inheritance_info: ptr::null(),
        };
        // SAFETY: the command buffer is in the initial state.
        shared.note(check("vkBeginCommandBuffer", unsafe {
            (s.fns.begin_command_buffer)(rec.cb, &raw const begin)
        }))?;
        if s.profile
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .enabled
        {
            let info = ffi::QueryPoolCreateInfo {
                s_type: ffi::ST_QUERY_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                query_type: ffi::QUERY_TYPE_TIMESTAMP,
                query_count: PROFILE_QUERIES,
                pipeline_statistics: 0,
            };
            // SAFETY: plain query pool creation; Drop destroys it.
            shared.note(check("vkCreateQueryPool", unsafe {
                (s.fns.create_query_pool)(
                    s.device,
                    &raw const info,
                    ptr::null(),
                    &raw mut rec.queries,
                )
            }))?;
            // SAFETY: the command buffer is recording and the pool has PROFILE_QUERIES queries.
            unsafe {
                (s.fns.cmd_reset_query_pool)(rec.cb, rec.queries, 0, PROFILE_QUERIES);
                (s.fns.cmd_write_timestamp)(
                    rec.cb,
                    ffi::PIPELINE_STAGE_TOP_OF_PIPE,
                    rec.queries,
                    0,
                );
            }
        }
        Ok(rec)
    }

    fn same_device(&self, buffer: &Buffer) -> Result<()> {
        if ptr::eq(buffer.shared.as_ref(), self.shared) {
            Ok(())
        } else {
            Err(Error::Usage("buffer belongs to another device".into()))
        }
    }

    fn barrier(&mut self, dst_stage: u32, dst_access: u32) {
        let barrier = ffi::MemoryBarrier {
            s_type: ffi::ST_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: ffi::ACCESS_SHADER_WRITE | ffi::ACCESS_TRANSFER_WRITE,
            dst_access_mask: dst_access,
        };
        // SAFETY: the command buffer is recording; `barrier` outlives the call.
        unsafe {
            (self.shared.fns.cmd_pipeline_barrier)(
                self.cb,
                ffi::PIPELINE_STAGE_COMPUTE_SHADER | ffi::PIPELINE_STAGE_TRANSFER,
                dst_stage,
                0,
                1,
                &raw const barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    fn command_done(&mut self, label: &str) {
        self.commands += 1;
        self.barrier(
            ffi::PIPELINE_STAGE_COMPUTE_SHADER | ffi::PIPELINE_STAGE_TRANSFER,
            ffi::ACCESS_SHADER_READ
                | ffi::ACCESS_SHADER_WRITE
                | ffi::ACCESS_TRANSFER_READ
                | ffi::ACCESS_TRANSFER_WRITE,
        );
        if self.queries != 0 && (self.labels.len() as u32) + 1 < PROFILE_QUERIES {
            self.labels.push(label.to_string());
            // SAFETY: recording; the query index is below PROFILE_QUERIES and was reset.
            unsafe {
                (self.shared.fns.cmd_write_timestamp)(
                    self.cb,
                    ffi::PIPELINE_STAGE_BOTTOM_OF_PIPE,
                    self.queries,
                    self.labels.len() as u32,
                );
            }
        }
    }

    /// Records `kernel` over `groups` workgroups with `buffers` bound to bindings 0.. in order.
    pub fn dispatch(
        &mut self,
        kernel: &'a Kernel,
        buffers: &[BufferSlice<'a>],
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<()> {
        let info = &self.shared.info;
        if !ptr::eq(kernel.shared.as_ref(), self.shared) {
            return Err(Error::Usage("kernel belongs to another device".into()));
        }
        if buffers.len() != kernel.bindings as usize {
            return Err(Error::Usage(format!(
                "{}: {} buffers for {} bindings",
                kernel.name,
                buffers.len(),
                kernel.bindings
            )));
        }
        if push.len() != kernel.push_size as usize {
            return Err(Error::Usage(format!(
                "{}: {} push bytes, expected {}",
                kernel.name,
                push.len(),
                kernel.push_size
            )));
        }
        for (i, g) in groups.iter().enumerate() {
            if *g == 0 || *g > info.max_workgroup_count[i] {
                return Err(Error::Usage(format!(
                    "{}: {groups:?} workgroups",
                    kernel.name
                )));
            }
        }
        let mut infos = Vec::with_capacity(buffers.len());
        for b in buffers {
            self.same_device(b.buffer)?;
            if !b.offset.is_multiple_of(info.storage_offset_alignment) {
                return Err(Error::Usage(format!(
                    "{}: unaligned slice offset {}",
                    kernel.name, b.offset
                )));
            }
            if b.len > u64::from(info.max_storage_buffer_range) {
                return Err(Error::Usage(format!(
                    "{}: slice of {} bytes is too large",
                    kernel.name, b.len
                )));
            }
            infos.push(ffi::DescriptorBufferInfo {
                buffer: b.buffer.handle,
                offset: b.offset,
                range: b.len,
            });
        }
        let writes: Vec<ffi::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, bi)| ffi::WriteDescriptorSet {
                s_type: ffi::ST_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: 0,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: ffi::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                image_info: ptr::null(),
                buffer_info: bi,
                texel_buffer_view: ptr::null(),
            })
            .collect();
        let f = &self.shared.fns;
        // SAFETY: the command buffer is recording; the pipeline, layout and buffers are alive for
        // 'a (borrowed), and `writes`/`infos`/`push` outlive the calls that read them.
        unsafe {
            (f.cmd_bind_pipeline)(self.cb, ffi::PIPELINE_BIND_POINT_COMPUTE, kernel.pipeline);
            if !writes.is_empty() {
                (f.cmd_push_descriptor_set)(
                    self.cb,
                    ffi::PIPELINE_BIND_POINT_COMPUTE,
                    kernel.layout,
                    0,
                    writes.len() as u32,
                    writes.as_ptr(),
                );
            }
            if !push.is_empty() {
                (f.cmd_push_constants)(
                    self.cb,
                    kernel.layout,
                    ffi::SHADER_STAGE_COMPUTE,
                    0,
                    push.len() as u32,
                    push.as_ptr().cast(),
                );
            }
            (f.cmd_dispatch)(self.cb, groups[0], groups[1], groups[2]);
        }
        self.command_done(&kernel.name);
        Ok(())
    }

    /// Copies `src` into `dst` (same length).
    pub fn copy(&mut self, src: BufferSlice<'a>, dst: BufferSlice<'a>) -> Result<()> {
        self.same_device(src.buffer)?;
        self.same_device(dst.buffer)?;
        if src.len != dst.len {
            return Err(Error::Usage(format!(
                "copy of {} bytes into {}",
                src.len, dst.len
            )));
        }
        // Vulkan leaves a copy between overlapping ranges of one buffer undefined.
        if std::ptr::eq(src.buffer, dst.buffer)
            && src.offset < dst.offset + dst.len
            && dst.offset < src.offset + src.len
        {
            return Err(Error::Usage(
                "copy between overlapping ranges of one buffer".into(),
            ));
        }
        let region = ffi::BufferCopy {
            src_offset: src.offset,
            dst_offset: dst.offset,
            size: src.len,
        };
        // SAFETY: both buffers are alive for 'a and the ranges were checked when slicing.
        unsafe {
            (self.shared.fns.cmd_copy_buffer)(
                self.cb,
                src.buffer.handle,
                dst.buffer.handle,
                1,
                &raw const region,
            );
        };
        self.command_done("copy");
        Ok(())
    }

    /// Fills `dst` with the 32-bit `value` (offset and length must be multiples of 4).
    pub fn fill(&mut self, dst: BufferSlice<'a>, value: u32) -> Result<()> {
        self.same_device(dst.buffer)?;
        if !dst.offset.is_multiple_of(4) || !dst.len.is_multiple_of(4) {
            return Err(Error::Usage("fill range must be 4-byte aligned".into()));
        }
        // SAFETY: the buffer is alive for 'a and the range was checked when slicing.
        unsafe {
            (self.shared.fns.cmd_fill_buffer)(
                self.cb,
                dst.buffer.handle,
                dst.offset,
                dst.len,
                value,
            );
        };
        self.command_done("fill");
        Ok(())
    }

    /// Number of commands recorded so far.
    pub fn len(&self) -> usize {
        self.commands
    }

    pub fn is_empty(&self) -> bool {
        self.commands == 0
    }

    /// Submits what was recorded, waits for it, and continues in a new command buffer whose
    /// commands see everything written so far. Long work (a large prefill) is split this way so
    /// no single submission runs into the driver's GPU hang timeout (amdgpu resets a ring
    /// after a few seconds).
    pub fn resubmit(self) -> Result<Recorder<'a>> {
        let shared = self.shared;
        self.submit()?;
        let mut next = Recorder::new(shared)?;
        next.barrier(
            ffi::PIPELINE_STAGE_COMPUTE_SHADER | ffi::PIPELINE_STAGE_TRANSFER,
            ffi::ACCESS_SHADER_READ
                | ffi::ACCESS_SHADER_WRITE
                | ffi::ACCESS_TRANSFER_READ
                | ffi::ACCESS_TRANSFER_WRITE,
        );
        Ok(next)
    }

    /// Ends the command buffer, submits it and waits for it to finish.
    pub fn submit(mut self) -> Result<()> {
        self.barrier(ffi::PIPELINE_STAGE_HOST, ffi::ACCESS_HOST_READ);
        let s = self.shared;
        // SAFETY: the command buffer is recording.
        s.note(check("vkEndCommandBuffer", unsafe {
            (s.fns.end_command_buffer)(self.cb)
        }))?;
        let submit = ffi::SubmitInfo {
            s_type: ffi::ST_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            wait_semaphores: ptr::null(),
            wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            command_buffers: &raw const self.cb,
            signal_semaphore_count: 0,
            signal_semaphores: ptr::null(),
        };
        {
            let queue = s.queue.lock().unwrap_or_else(PoisonError::into_inner);
            // SAFETY: the queue is externally synchronised by the mutex; `submit` outlives the call.
            let code = unsafe { (s.fns.queue_submit)(*queue, 1, &raw const submit, self.fence) };
            s.note(check("vkQueueSubmit", code))?;
            self.pending = true;
        }
        let timeout = u64::try_from(s.timeout.as_nanos()).unwrap_or(u64::MAX);
        // SAFETY: waits on our own fence.
        let code =
            unsafe { (s.fns.wait_for_fences)(s.device, 1, &raw const self.fence, 1, timeout) };
        if code == ffi::TIMEOUT {
            return s.note(Err(Error::Timeout(s.timeout)));
        }
        s.note(check("vkWaitForFences", code))?;
        self.pending = false;
        // The work is done: a failure to read the timestamps loses only the profile.
        if let Err(e) = self.collect_profile() {
            eprintln!("bellows-vk: profile of a submission lost: {e}");
        }
        Ok(())
    }

    /// Adds the timed commands of a finished command buffer to the context's profile.
    fn collect_profile(&mut self) -> Result<()> {
        if self.queries == 0 || self.labels.is_empty() {
            return Ok(());
        }
        let s = self.shared;
        let n = self.labels.len() + 1;
        let mut stamps = vec![0u64; n];
        // SAFETY: the fence was waited on, so all n queries are written; `stamps` holds n u64s.
        s.note(check("vkGetQueryPoolResults", unsafe {
            (s.fns.get_query_pool_results)(
                s.device,
                self.queries,
                0,
                n as u32,
                n * 8,
                stamps.as_mut_ptr().cast(),
                8,
                ffi::QUERY_RESULT_64 | ffi::QUERY_RESULT_WAIT,
            )
        }))?;
        let mask = if s.timestamp_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << s.timestamp_bits) - 1
        };
        let period = f64::from(s.timestamp_period);
        let mut profile = s.profile.lock().unwrap_or_else(PoisonError::into_inner);
        for (i, label) in self.labels.iter().enumerate() {
            let ticks = stamps[i + 1].wrapping_sub(stamps[i]) & mask;
            let entry = profile.totals.entry(label.clone()).or_insert((0.0, 0));
            entry.0 += ticks as f64 * period;
            entry.1 += 1;
        }
        Ok(())
    }
}

impl Drop for Recorder<'_> {
    fn drop(&mut self) {
        let s = self.shared;
        if self.pending || s.is_lost() {
            return; // the GPU may still run the command buffer or signal the fence: leak
        }
        // SAFETY: either `submit` waited on the fence, or the buffer was never submitted; in both
        // cases the GPU no longer uses the pool. Destroying the pool frees its command buffer.
        unsafe {
            if self.fence != 0 {
                (s.fns.destroy_fence)(s.device, self.fence, ptr::null());
            }
            if self.queries != 0 {
                (s.fns.destroy_query_pool)(s.device, self.queries, ptr::null());
            }
            if self.pool != 0 {
                (s.fns.destroy_command_pool)(s.device, self.pool, ptr::null());
            }
        }
    }
}
