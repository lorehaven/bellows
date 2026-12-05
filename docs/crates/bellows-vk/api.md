---
title: API reference
parent: bellows-vk
grand_parent: Crates
nav_order: 2
---

Every public item of `bellows_vk` (`crates/bellows-vk/src/lib.rs`), in source order. The crate has one private module, `ffi` (the hand-written Vulkan declarations); nothing from it is re-exported. There are no public modules, macros, constants or traits, no `unsafe fn`, and no feature gates. No item carries `#[must_use]` (the crate allows `clippy::must_use_candidate`).

Thread safety at a glance:

| Type | `Send` | `Sync` | `Clone` | Notes |
|---|---|---|---|---|
| `Context` | yes | yes | yes (shares the device) | holds an `Arc` of the device state |
| `Buffer` | yes | yes | no | `unsafe impl`; see [Buffer](#buffer) |
| `BufferSlice<'a>` | yes | yes | `Copy` | borrows its `Buffer` |
| `Kernel` | yes | yes | no | |
| `Recorder<'a>` | **no** | **no** | no | holds a raw command buffer pointer; record and submit on one thread |
| `Error`, `DeviceInfo`, `KernelTime`, `MemoryBudget`, `ContextOptions`, `Priority`, `MemoryKind` | yes | yes | yes | plain data |

## `Error`

```rust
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

impl fmt::Display for Error;
impl std::error::Error for Error {}
```

Display texts (exact):

| Variant | Text |
|---|---|
| `Library(m)` | `cannot open the Vulkan library: {m}` |
| `Missing(name)` | `the Vulkan driver has no {name}` |
| `Vk { call, code: -4 }` (`VK_ERROR_DEVICE_LOST`) | `{call}: the GPU device was lost` |
| `Vk { call, code }` | `{call} failed with VkResult {code}` |
| `Timeout(d)` | `the GPU did not finish a submission within {d:?}` (e.g. `60s`) |
| `NoDevice(m)` | `no usable Vulkan device: {m}` |
| `Usage(m)` | `{m}` |

`code` is the raw `VkResult` (negative for errors). Every place each variant is produced is listed on the [Errors](errors.md) page. `Error` has no `source()`.

### `Error::is_fatal`

```rust
pub fn is_fatal(&self) -> bool
```

"Whether the device is gone (lost or hung): every later call fails too, so the process should exit and be restarted." True for `Timeout(_)` and for `Vk { code: VK_ERROR_DEVICE_LOST (-4), .. }`; false for everything else.

## `Priority`

```rust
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
```

"Scheduling priority of bellows' queue against other GPU users (the desktop, other models), from `VK_KHR_global_priority`. Drivers ignore it where they do not support it." Mapped to `VK_QUEUE_GLOBAL_PRIORITY_LOW` (128), `MEDIUM` (256), `HIGH` (512). `REALTIME` is not offered. How the request is made and when it falls back: [Internals](internals.md#queue-priority). The granted value is in [`DeviceInfo::priority`](#deviceinfo).

## `ContextOptions`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextOptions {
    /// Device index; None for `BELLOWS_DEVICE`, else the first discrete GPU.
    pub device: Option<usize>,
    pub priority: Priority,
    /// Longest wait for one submission before the device is declared hung.
    pub timeout: std::time::Duration,
    /// Which queue family runs the work; `BELLOWS_QUEUE=compute|graphics` overrides it.
    pub queue: QueueKind,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self { device: None, priority: Priority::Low, timeout: std::time::Duration::from_secs(60), queue: QueueKind::Compute }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QueueKind {
    /// A compute-only family when the device has one; else the first family with compute.
    #[default]
    Compute,
    /// The first family with graphics and compute (where the desktop renders).
    Graphics,
}
```

"How a [`Context`] is opened." Fields:

* `device`: index into the list `devices()` returns. `None` means: `BELLOWS_DEVICE` if it is set and parses as `usize`, else the first discrete GPU, else the first integrated GPU, else device 0 (the field's doc comment stops at "the first discrete GPU"; the code continues as listed).
* `priority`: the queue's global priority request (default `Low`).
* `timeout`: how long `Recorder::submit` waits on its fence (default 60 s). Converted to nanoseconds, saturating at `u64::MAX`.

All fields are public; build with struct update syntax:

```rust
use bellows_vk::{ContextOptions, Priority};
let opts = ContextOptions { priority: Priority::Medium, timeout: std::time::Duration::from_secs(10), ..ContextOptions::default() };
```

## `MemoryBudget`

```rust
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
```

"Device-local memory as the driver accounts it now." All values in bytes, for the largest device-local heap, as reported by `VK_EXT_memory_budget` (`heapBudget`, `heapUsage`). Returned by [`Context::memory_budget`](#contextmemory_budget).

### `MemoryBudget::available`

```rust
pub const fn available(&self) -> u64
```

"Bytes this process can still allocate": `budget.saturating_sub(usage)`.

## `Result`

```rust
pub type Result<T> = std::result::Result<T, Error>;
```

## `DeviceInfo`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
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
```

"What a device is and what it allows, read once when the context is created." Where each field comes from:

| Field | Source |
|---|---|
| `index` | position in `vkEnumeratePhysicalDevices` |
| `name`, `vendor_id`, `device_id` | `VkPhysicalDeviceProperties` (`deviceName` decoded lossily as UTF-8) |
| `discrete` | `deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU` |
| `api_version` | `apiVersion` as `{>>22 & 0x7f}.{>>12 & 0x3ff}.{& 0xfff}` (the variant bits 29-31 are masked out) |
| `max_shared_memory` | `limits.maxComputeSharedMemorySize` |
| `max_workgroup_count` | `limits.maxComputeWorkGroupCount` |
| `max_workgroup_invocations` | `limits.maxComputeWorkGroupInvocations` |
| `max_storage_buffer_range` | `limits.maxStorageBufferRange` |
| `max_push_constants` | `limits.maxPushConstantsSize` |
| `storage_offset_alignment` | `limits.minStorageBufferOffsetAlignment` |
| `device_local_bytes` | largest heap with `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT` |
| `memory_budget`, `push_descriptor` | the device lists the extension |
| `bfloat16` | the device lists the extension; it is **not** enabled on the device, so this is information only |
| `integer_dot` | the device lists `VK_KHR_shader_integer_dot_product`, reports `shaderIntegerDotProduct`, and `VkPhysicalDeviceShaderIntegerDotProductProperties::integerDotProduct4x8BitPackedSignedAccelerated` (read in the same `vkGetPhysicalDeviceProperties2` call as the subgroup size); then the feature and extension are enabled on the device |
| `cooperative_matrix` | the device lists `VK_KHR_cooperative_matrix` **and** reports the `cooperativeMatrix` feature |
| `float16`, `int8` | `VkPhysicalDeviceShaderFloat16Int8Features` |
| `storage16`, `storage8` | `storageBuffer16BitAccess`, `storageBuffer8BitAccess` |
| `subgroup_size` | `VkPhysicalDeviceSubgroupProperties::subgroupSize` |
| `coop_f16` | `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, entries with subgroup scope, A/B f16, C/result f32 |
| `coop_fp8` | the same query, A/B `VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT`, C/result f32; only when `cooperative_matrix` holds and the device lists `VK_EXT_shader_float8` with both `shaderFloat8` and `shaderFloat8CooperativeMatrix` |
| `priority` | `None` from `devices()`; from `Context::info()`, `Some(requested)` when the device was created with the global priority extension, `None` when the driver has neither extension or refused the priority (any error from the first `vkCreateDevice`) |

What is enabled on the device (as opposed to only reported): `shaderFloat16`, `shaderInt8`, `storageBuffer16BitAccess`, `storageBuffer8BitAccess` and `cooperativeMatrix` when supported, `shaderFloat8` and `shaderFloat8CooperativeMatrix` when `coop_fp8` is not empty, and the extensions `VK_KHR_push_descriptor`, `VK_EXT_memory_budget`, `VK_KHR_cooperative_matrix`, `VK_EXT_shader_float8` (with `coop_fp8`), `VK_KHR_shader_integer_dot_product` with `shaderIntegerDotProduct` (with `integer_dot`) and one global priority extension when present. `VK_KHR_shader_bfloat16` is **reported but not enabled**: `bfloat16` says the driver has it, not that shaders may use it on this context. lorien's 7900 XTX and ossiriand's R9700 both have `integer_dot`.

Values on lorien's 7900 XTX (RADV): `max_shared_memory` 65536, `max_workgroup_count` `[4294967295, 65535, 65535]`, `max_workgroup_invocations` 1024, `max_storage_buffer_range` 4294967295, `max_push_constants` 256, `storage_offset_alignment` 4, `subgroup_size` 64, `coop_f16` `[[16, 16, 16]]`, `coop_fp8` `[]`, `bfloat16` false. On ossiriand's Radeon AI PRO R9700 (RADV GFX1201, Mesa 26.3): `coop_f16` and `coop_fp8` both `[[16, 16, 16]]`, `bfloat16` true; the driver also lists bf16 x bf16 and int8 matrices, which bellows does not read.

## `MemoryKind`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryKind {
    /// Device-local, not mapped. Filled with [`Context::upload`], read with [`Context::download`].
    Device,
    /// Host-visible and coherent, for writing from the CPU.
    Upload,
    /// Host-visible, cached if the device offers it, for reading on the CPU.
    Readback,
}
```

"Where a buffer lives." Memory type choice (first match in the device's memory type order):

| Kind | Required property flags | Preference |
|---|---|---|
| `Device` | `DEVICE_LOCAL` | a type that is **not** also `HOST_VISIBLE` (the large VRAM heap rather than the BAR window), else the first match |
| `Upload` | `HOST_VISIBLE \| HOST_COHERENT` | first match |
| `Readback` | `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED`, then `HOST_VISIBLE \| HOST_COHERENT` | first match of the first set that has one |

`Upload` and `Readback` buffers are mapped for their whole life; both are coherent, so no flush or invalidate is needed. Only `Device` buffers count towards [`Context::allocated_bytes`](#contextallocated_bytes).

## `devices`

```rust
pub fn devices() -> Result<Vec<DeviceInfo>>
```

"Lists the Vulkan devices on this machine." Creates a temporary instance, describes every physical device (index order), and destroys the instance. `priority` is always `None` here. Errors: `Library`, `Missing`, `Vk` (instance creation, enumeration, extension queries). A device without `VK_KHR_push_descriptor` is still listed (`push_descriptor: false`).

On lorien the list includes the integrated GPU of the Ryzen CPU as device 1 (`discrete: false`), next to the 7900 XTX as device 0.

## `Context`

```rust
#[derive(Clone)]
pub struct Context { /* Arc of the device state */ }

impl fmt::Debug for Context;   // Context { device: "<name>" }
```

"One Vulkan device with a compute queue. Cheap to clone (shared handle)." Clones share the device, the queue, the memory counter, the lost flag and the profile. The device (and its instance) is destroyed when the last clone and the last `Buffer`/`Kernel` made from it are dropped; destruction first calls `vkDeviceWaitIdle`.

### `Context::new`

```rust
pub fn new(index: Option<usize>) -> Result<Self>
```

"Opens a device: `index` if given, else `BELLOWS_DEVICE`, else the first discrete GPU, else the first integrated GPU, else device 0. Each call creates its own Vulkan instance and device: buffers of two contexts cannot be mixed, even on the same GPU. Clone a context to share it (clones share the device)." Same as `with_options(ContextOptions { device: index, ..ContextOptions::default() })`, so the queue priority is `Low` and the timeout 60 s.

### `Context::with_options`

```rust
pub fn with_options(options: ContextOptions) -> Result<Self>
```

"Opens a device as [`Context::new`], with a queue priority and a hang timeout." Steps (details in [Internals](internals.md#opening-a-device)): open the loader, create an instance (API 1.2, no layers, no instance extensions), choose the device, require `VK_KHR_push_descriptor` and a queue family with the compute bit, create the device with one queue (priority 1.0), the optional features and extensions, and the global priority if available, then load the device entry points.

Errors:

* `NoDevice("the driver lists no devices")`
* `NoDevice("device {i} of {n}")`: the index (from `options.device` or `BELLOWS_DEVICE`) is out of range.
* `NoDevice("{name} lacks VK_KHR_push_descriptor")`
* `NoDevice("{name} has no compute queue")`
* `Library`, `Missing`, `Vk { call: "vkCreateInstance" | "vkEnumeratePhysicalDevices" | "vkEnumerateDeviceExtensionProperties" | "vkCreateDevice", .. }`.

A `BELLOWS_DEVICE` value that does not parse as `usize` is ignored silently.

### `Context::info`

```rust
pub fn info(&self) -> &DeviceInfo
```

The description read at creation, with `priority` as granted.

### `Context::is_lost`

```rust
pub fn is_lost(&self) -> bool
```

"Whether a submission timed out or the device was lost: nothing on this context works any more, and the process should exit." Set (and never cleared) when a fence wait times out or any call on the device returns `VK_ERROR_DEVICE_LOST`. From then on nothing of the context is destroyed (it is leaked on drop). Shared by all clones.

### `Context::memory_budget`

```rust
pub fn memory_budget(&self) -> Option<MemoryBudget>
```

"The device-local heap's live budget (`VK_EXT_memory_budget`), counting what other processes hold; None when the driver lacks the extension." Queries `vkGetPhysicalDeviceMemoryProperties2` with a `VkPhysicalDeviceMemoryBudgetPropertiesEXT` in the chain on every call (no caching) and reports the largest device-local heap. Also `None` if the device has no device-local heap. Cheap enough to call before each large allocation.

### `Context::set_profiling`

```rust
pub fn set_profiling(&self, on: bool) -> Result<()>
```

"Turns GPU timing of recorded commands on or off (off by default; it costs a query pool per command buffer). Fails if the queue has no timestamps." Error: `Usage("{name} has no queue timestamps")` when `on` and the queue family's `timestampValidBits` is 0. The setting is read when a `Recorder` is created: recorders that already exist keep their state. Affects all clones.

### `Context::take_profile`

```rust
pub fn take_profile(&self) -> Vec<KernelTime>
```

"GPU time per command name since the last call (most expensive first), and clears it. Each command's time runs from the previous timestamp to the one written after it (at bottom of pipe, after its barrier), so it includes the barrier wait; the first command of a submission also counts the time since the submission's start stamp. Good for ranking kernels, not for exact per-kernel latency." Commands are named by `Kernel::name`, or `"copy"` / `"fill"`. Totals are summed over all recorders submitted on this context (and its clones). Returns an empty vector if nothing was profiled. How times are measured: [Internals](internals.md#profiling).

### `Context::allocated_bytes`

```rust
pub fn allocated_bytes(&self) -> u64
```

"Device-local bytes held by this context's live buffers (staging buffers not included)." Precisely: the sum of `VkMemoryRequirements::size` of all live `MemoryKind::Device` buffers of this device. `Upload` and `Readback` buffers (staging or not) are never counted. The driver's requirement can be larger than the buffer: on RADV a 4-byte buffer counts 16 bytes.

### `Context::buffer`

```rust
pub fn buffer(&self, size: u64, kind: MemoryKind) -> Result<Buffer>
```

"Allocates a buffer of at least `size` bytes (contents undefined)." The size is raised to at least 4 and rounded up to a multiple of 4 (`size.max(4).next_multiple_of(4)`). Usage flags: storage buffer, transfer source, transfer destination; exclusive sharing. One `vkAllocateMemory` per buffer (no sub-allocation). Host-visible kinds are mapped at once.

Errors: `Vk { call: "vkCreateBuffer" | "vkAllocateMemory" | "vkBindBufferMemory" | "vkMapMemory", .. }` (out of device memory is `vkAllocateMemory` with code -2, `VK_ERROR_OUT_OF_DEVICE_MEMORY`), `Usage("no memory type for {kind:?} buffers")`. Allocations larger than the driver's `maxMemoryAllocationSize` fail in the driver; the crate does not check.

### `Context::buffer_from`

```rust
pub fn buffer_from(&self, data: &[u8]) -> Result<Buffer>
```

"A device buffer filled with `data`." `buffer(data.len(), MemoryKind::Device)` followed by `upload(&buf, 0, data)`. Bytes past `data.len()` (up to the multiple of 4) are undefined.

### `Context::upload`

```rust
pub fn upload(&self, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()>
```

"Copies `data` into `dst` at `offset`, through a staging buffer when `dst` is not mapped."

* Range check first: `Usage("range {offset}+{len} is outside a buffer of {size} bytes")`.
* `Upload`/`Readback` destination: a direct copy into the mapping.
* `Device` destination: allocates one `Upload` staging buffer of `min(len, 64 MiB)`, then for each 64 MiB chunk writes it into the staging buffer, records one copy, and submits and waits. Blocking; each chunk is its own submission. Empty `data` does nothing (after allocating a 4-byte staging buffer).
* Errors from the submissions (including `Timeout`) are returned as they are.

### `Context::download`

```rust
pub fn download(&self, src: &Buffer, offset: u64, len: u64) -> Result<Vec<u8>>
```

"Reads `len` bytes of `src` from `offset`." Mapped buffers are read directly. A `Device` buffer is copied into a new `Readback` buffer of `len` bytes in one submission, which is waited on, then read. Errors: the range check as in `upload`; `Usage("empty buffer slice")` when `len == 0` and `src` is a `Device` buffer (a mapped buffer returns an empty vector instead).

### `Context::kernel`

```rust
pub fn kernel(
    &self,
    name: &str,
    spirv: &[u8],
    bindings: u32,
    push_size: u32,
    spec: &[u32],
) -> Result<Kernel>
```

"Builds a compute kernel from SPIR-V with `bindings` storage buffers (bindings 0..n of set 0), `push_size` bytes of push constants, and specialization constants `0..spec.len()` set to `spec`."

* `name`: used in error texts and as the profile label. Not checked for uniqueness.
* `spirv`: little-endian SPIR-V words; the entry point must be called `main`. Checked: at least 20 bytes, a multiple of 4, and the magic `03 02 23 07` at the start; otherwise `Usage("{name}: not SPIR-V")`. Big-endian SPIR-V is refused.
* `bindings`: binding `i` (for `i in 0..bindings`) of set 0 is a `STORAGE_BUFFER` visible to the compute stage. The set layout is created with the push-descriptor flag. At most 32 (the `maxPushDescriptors` minimum Vulkan guarantees), otherwise `Usage("{name}: {bindings} storage buffers (32 at most)")`.
* `push_size`: must be a multiple of 4 and at most `max_push_constants`, otherwise `Usage("{name}: push constants of {push_size} bytes")`. 0 means no push-constant range.
* `spec`: `spec[i]` is a 4-byte specialization constant with `constant_id = i`. Constants are always 32-bit.

Errors also: `Vk { call: "vkCreateShaderModule" | "vkCreateDescriptorSetLayout" | "vkCreatePipelineLayout" | "vkCreateComputePipelines", .. }`. Compilation happens here (pipeline creation), not at dispatch. No pipeline cache is used.

### `Context::record`

```rust
pub fn record(&self) -> Result<Recorder<'_>>
```

"Starts recording a command buffer." Creates a transient command pool, one primary command buffer and a fence, and begins the buffer for one-time submission. With profiling on, also a timestamp query pool of 8192 queries. The `Recorder` borrows the context. Errors: `Vk { call: "vkCreateCommandPool" | "vkAllocateCommandBuffers" | "vkCreateFence" | "vkBeginCommandBuffer" | "vkCreateQueryPool", .. }`.

## `Buffer`

```rust
pub struct Buffer { /* device handle, memory, size, kind, mapping */ }

impl fmt::Debug for Buffer;   // Buffer { size: .., kind: .. }
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}
impl Drop for Buffer;
```

"A Vulkan buffer with its own memory allocation." Created by `Context::buffer` and `Context::buffer_from`. Keeps the device alive. Drop unmaps, destroys the buffer, frees the memory and subtracts its share from `allocated_bytes`; it does not wait for the GPU (the borrow rules make sure no recorder that uses it is alive). On a lost context it destroys nothing and leaks the buffer: a timed-out submission may still use it (see [Internals](internals.md#lifetimes-and-hazards)).

`Send`/`Sync`: the mapping is touched only by bounds-checked copies, each made while holding the buffer's lock, so copies from two threads (two `upload` calls on overlapping ranges of a mapped buffer) run one after the other and never overlap.

### `Buffer::size`

```rust
pub fn size(&self) -> u64
```

"Size in bytes (rounded up to a multiple of 4)." This is the size asked for after rounding, not the driver's allocation size.

### `Buffer::kind`

```rust
pub fn kind(&self) -> MemoryKind
```

### `Buffer::read_f32`

```rust
pub fn read_f32(&self, offset: u64, count: usize) -> Result<Vec<f32>>
```

"Reads `count` f32 values at byte `offset` of a host-visible buffer, without an intermediate byte vector." Native byte order (little-endian on every supported target). `offset` need not be 4-aligned. Errors: the range check (`Usage("range ... is outside a buffer of ... bytes")`), `Usage("buffer is not host-visible")` for a `Device` buffer. There is no `write_*` counterpart: write through `Context::upload`.

### `Buffer::slice`

```rust
pub fn slice(&self, offset: u64, len: u64) -> Result<BufferSlice<'_>>
```

"A byte range of this buffer, to bind or copy." Errors: the range check, `Usage("empty buffer slice")` when `len == 0`. Alignment is checked later, by `Recorder::dispatch` and `Recorder::fill`.

### `Buffer::all`

```rust
pub fn all(&self) -> BufferSlice<'_>
```

"The whole buffer": offset 0, length `size()` (the rounded size; the padding bytes are part of it). Infallible.

## `BufferSlice`

```rust
#[derive(Debug, Clone, Copy)]
pub struct BufferSlice<'a> { /* &'a Buffer, offset, len */ }
```

"A byte range of a [`Buffer`]." Never empty. Borrowing the buffer for `'a` is what keeps a buffer alive while a recorder uses it.

### `BufferSlice::prefix`

```rust
pub fn prefix(&self, len: u64) -> Result<BufferSlice<'a>>
```

"The first `len` bytes of this slice." Errors: `Usage("prefix of {len} bytes from a {self.len}-byte slice")` when `len > self.len`; `Usage("empty buffer slice")` when `len == 0`.

### `BufferSlice::suffix`

```rust
pub fn suffix(&self, start: u64) -> Result<BufferSlice<'a>>
```

"The bytes from `start` (relative to this slice) to its end." Error: `Usage("suffix from byte {start} of a {self.len}-byte slice")` when `start >= self.len`.

### `BufferSlice::len`

```rust
pub fn len(&self) -> u64
```

### `BufferSlice::offset`

```rust
pub fn offset(&self) -> u64
```

Byte offset in the buffer (not relative to a parent slice).

### `BufferSlice::is_empty`

```rust
pub fn is_empty(&self) -> bool
```

"Always false: empty slices are refused when created." Present for `clippy::len_without_is_empty`.

## `Kernel`

```rust
pub struct Kernel { /* device, name, shader module, set layout, pipeline layout, pipeline, bindings, push size */ }

impl fmt::Debug for Kernel;   // Kernel { name: .., bindings: .. }
impl Drop for Kernel;
```

"A compute pipeline." Created by `Context::kernel`. Keeps the device alive. Drop destroys the pipeline, the pipeline layout, the set layout and the shader module without waiting (recorders borrow the kernel); on a lost context it destroys nothing. Not `Clone`; share it by reference (it is `Sync`).

### `Kernel::name`

```rust
pub fn name(&self) -> &str
```

## `KernelTime`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelTime {
    pub name: String,
    pub total: std::time::Duration,
    pub count: u64,
}
```

"Accumulated GPU time of one command name (a kernel, `copy` or `fill`)." `total` is the sum over `count` timed commands. Returned by `Context::take_profile`.

## `Recorder`

```rust
pub struct Recorder<'a> { /* &'a device state, pool, command buffer, fence, query pool, labels */ }

impl fmt::Debug for Recorder<'_>;   // Recorder { commands: .. }
impl Drop for Recorder<'_>;
```

"One command buffer. Every command is followed by a full compute/transfer barrier, so commands see each other's results in order." Created by `Context::record`. `'a` is the borrow of the context; every kernel and buffer slice recorded must live at least as long. A recorder that is dropped without `submit` is discarded (nothing runs). Not `Send`: record and submit on the thread that created it. Several recorders on one context (on different threads, from clones) may exist and submit concurrently; the queue is behind a mutex.

### `Recorder::dispatch`

```rust
pub fn dispatch(
    &mut self,
    kernel: &'a Kernel,
    buffers: &[BufferSlice<'a>],
    push: &[u8],
    groups: [u32; 3],
) -> Result<()>
```

"Records `kernel` over `groups` workgroups with `buffers` bound to bindings 0.. in order." Binds the pipeline, pushes the descriptors (one storage buffer per slice, at the slice's offset and length), pushes the constants, dispatches, and adds the barrier. Checks, in this order (nothing is recorded when one fails):

| Check | Error text |
|---|---|
| the kernel belongs to this context's device | `kernel belongs to another device` |
| `buffers.len() == bindings` | `{name}: {n} buffers for {bindings} bindings` |
| `push.len() == push_size` | `{name}: {n} push bytes, expected {push_size}` |
| each of `groups` is ≥ 1 and ≤ `max_workgroup_count[i]` | `{name}: {groups:?} workgroups` |
| each buffer belongs to this device | `buffer belongs to another device` |
| each slice offset is a multiple of `storage_offset_alignment` | `{name}: unaligned slice offset {offset}` |
| each slice length ≤ `max_storage_buffer_range` | `{name}: slice of {len} bytes is too large` |

All are `Error::Usage`. The push bytes are passed as they are (write them little-endian, e.g. with `bellows_core::u32_bytes`). A zero-sized dispatch is an error, not a no-op.

### `Recorder::copy`

```rust
pub fn copy(&mut self, src: BufferSlice<'a>, dst: BufferSlice<'a>) -> Result<()>
```

"Copies `src` into `dst` (same length)." `vkCmdCopyBuffer` with one region, then the barrier. Errors: `Usage("buffer belongs to another device")`, `Usage("copy of {src} bytes into {dst}")`, `Usage("copy between overlapping ranges of one buffer")` (Vulkan leaves such a copy undefined; disjoint ranges of one buffer are fine).

### `Recorder::fill`

```rust
pub fn fill(&mut self, dst: BufferSlice<'a>, value: u32) -> Result<()>
```

"Fills `dst` with the 32-bit `value` (offset and length must be multiples of 4)." `vkCmdFillBuffer`, then the barrier. Errors: `Usage("buffer belongs to another device")`, `Usage("fill range must be 4-byte aligned")`.

### `Recorder::len`

```rust
pub fn len(&self) -> usize
```

"Number of commands recorded so far" in this command buffer (dispatches, copies and fills; a `resubmit` starts again at 0).

### `Recorder::is_empty`

```rust
pub fn is_empty(&self) -> bool
```

`len() == 0`.

### `Recorder::resubmit`

```rust
pub fn resubmit(self) -> Result<Recorder<'a>>
```

"Submits what was recorded, waits for it, and continues in a new command buffer whose commands see everything written so far. Long work (a large prefill) is split this way so no single submission runs into the driver's GPU hang timeout (amdgpu resets a ring after a few seconds)." Equivalent to `submit()` followed by a new recorder on the same context that starts with a full barrier. The borrows of `'a` carry over, so buffers and kernels recorded before stay borrowed. Errors: those of `submit` and of `Context::record`.

```rust
use bellows_vk::{Context, MemoryKind};

let ctx = Context::new(None)?;
let acc = ctx.buffer(16, MemoryKind::Device)?;
let mut rec = ctx.record()?;
for i in 0..10u32 {
    rec.fill(acc.all(), i)?;
    if rec.len() >= 4 {
        rec = rec.resubmit()?;        // bounded GPU time per submission
    }
}
assert_eq!(rec.len(), 2);             // the count restarts after each resubmit
rec.submit()?;
assert_eq!(ctx.download(&acc, 0, 4)?, 9u32.to_le_bytes());   // later commands saw earlier writes
# Ok::<(), bellows_vk::Error>(())
```

bellows-model splits its forward pass the same way (`crates/bellows-model/src/dense.rs`, `rec = rec.resubmit()?` around line 964).

### `Recorder::submit`

```rust
pub fn submit(self) -> Result<()>
```

"Ends the command buffer, submits it and waits for it to finish." Adds a final barrier that makes all compute and transfer writes visible to the host, ends the buffer, submits it on the queue under the queue mutex, and waits on the fence for at most `ContextOptions::timeout`. When profiling, reads the timestamps and adds them to the context's profile; a failure there loses only the profile (a line on stderr), not the finished submission. Consumes the recorder; its pool, fence and query pool are destroyed on return.

Errors: `Vk { call: "vkEndCommandBuffer" | "vkQueueSubmit" | "vkWaitForFences", .. }`, `Timeout(timeout)`. A `Timeout` or a `VK_ERROR_DEVICE_LOST` marks the context lost ([`Context::is_lost`](#contextis_lost)). After a failed wait the recorder's fence, command pool and query pool are leaked, not destroyed: the GPU may still be running the command buffer.

An empty recorder can be submitted (it runs only the final barrier).
