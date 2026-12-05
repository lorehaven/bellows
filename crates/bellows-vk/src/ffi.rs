//! Hand-written Vulkan declarations: only what compute needs.
//!
//! Layouts follow `vulkan_core.h` (Vulkan 1.2 + `VK_KHR_push_descriptor`). The structs that are
//! easy to get wrong (`PhysicalDeviceProperties`, `PhysicalDeviceMemoryProperties`) carry
//! compile-time size checks against the C header's sizes on 64-bit targets.

#![allow(non_camel_case_types, clippy::upper_case_acronyms)]

use std::ffi::{c_char, c_void};

pub type Result = i32;
pub const SUCCESS: Result = 0;
pub const TIMEOUT: Result = 2;
pub const ERROR_DEVICE_LOST: Result = -4;
pub const INCOMPLETE: Result = 5;

// Dispatchable handles are pointers, the others 64-bit integers.
pub type Instance = *mut c_void;
pub type PhysicalDevice = *mut c_void;
pub type Device = *mut c_void;
pub type Queue = *mut c_void;
pub type CommandBuffer = *mut c_void;
pub type Handle = u64;

pub type VoidFunction = Option<unsafe extern "system" fn()>;

pub const API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);

// Structure types.
pub const ST_APPLICATION_INFO: u32 = 0;
pub const ST_INSTANCE_CREATE_INFO: u32 = 1;
pub const ST_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const ST_DEVICE_CREATE_INFO: u32 = 3;
pub const ST_SUBMIT_INFO: u32 = 4;
pub const ST_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const ST_FENCE_CREATE_INFO: u32 = 8;
pub const ST_QUERY_POOL_CREATE_INFO: u32 = 11;
pub const ST_BUFFER_CREATE_INFO: u32 = 12;
pub const ST_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const ST_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const ST_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const ST_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const ST_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const ST_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const ST_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const ST_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const ST_MEMORY_BARRIER: u32 = 46;

// Flags and enums.
pub const QUEUE_GRAPHICS_BIT: u32 = 0x1;
pub const QUEUE_COMPUTE_BIT: u32 = 0x2;
pub const MEMORY_PROPERTY_DEVICE_LOCAL: u32 = 0x1;
pub const MEMORY_PROPERTY_HOST_VISIBLE: u32 = 0x2;
pub const MEMORY_PROPERTY_HOST_COHERENT: u32 = 0x4;
pub const MEMORY_PROPERTY_HOST_CACHED: u32 = 0x8;
pub const BUFFER_USAGE_TRANSFER_SRC: u32 = 0x1;
pub const BUFFER_USAGE_TRANSFER_DST: u32 = 0x2;
pub const BUFFER_USAGE_STORAGE_BUFFER: u32 = 0x20;
pub const SHARING_MODE_EXCLUSIVE: u32 = 0;
pub const DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const SHADER_STAGE_COMPUTE: u32 = 0x20;
pub const PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT: u32 = 0x1;
pub const COMMAND_POOL_CREATE_TRANSIENT: u32 = 0x1;
pub const COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT: u32 = 0x1;
pub const PIPELINE_STAGE_COMPUTE_SHADER: u32 = 0x800;
pub const PIPELINE_STAGE_TRANSFER: u32 = 0x1000;
pub const PIPELINE_STAGE_HOST: u32 = 0x4000;
pub const PIPELINE_STAGE_TOP_OF_PIPE: u32 = 0x1;
pub const PIPELINE_STAGE_BOTTOM_OF_PIPE: u32 = 0x2000;
pub const QUERY_TYPE_TIMESTAMP: u32 = 2;
pub const QUERY_RESULT_64: u32 = 1;
pub const QUERY_RESULT_WAIT: u32 = 2;

pub const ST_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
pub const ST_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
pub const ST_SUBGROUP_PROPERTIES: u32 = 1_000_094_000;

/// `VkPhysicalDeviceProperties2`.
#[repr(C)]
pub struct PhysicalDeviceProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub properties: PhysicalDeviceProperties,
}

/// `VkPhysicalDeviceSubgroupProperties`.
#[repr(C)]
pub struct SubgroupProperties {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub subgroup_size: u32,
    pub supported_stages: u32,
    pub supported_operations: u32,
    pub quad_operations_in_all_stages: u32,
}
pub const ST_FLOAT16_INT8_FEATURES: u32 = 1_000_082_000;
pub const ST_INTEGER_DOT_FEATURES: u32 = 1_000_280_000;
pub const ST_INTEGER_DOT_PROPERTIES: u32 = 1_000_280_001;
pub const ST_16BIT_STORAGE_FEATURES: u32 = 1_000_083_000;
pub const ST_8BIT_STORAGE_FEATURES: u32 = 1_000_177_000;
pub const ST_COOPERATIVE_MATRIX_FEATURES: u32 = 1_000_506_000;
pub const ST_COOPERATIVE_MATRIX_PROPERTIES: u32 = 1_000_506_001;
pub const COMPONENT_FLOAT16: u32 = 0;
pub const COMPONENT_FLOAT32: u32 = 1;
/// `VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT`.
pub const COMPONENT_FLOAT8_E4M3: u32 = 1_000_491_002;
pub const ST_SHADER_FLOAT8_FEATURES: u32 = 1_000_567_000;
pub const SCOPE_SUBGROUP: u32 = 3;

/// `VkPhysicalDeviceFeatures2` (the 55 core feature booleans kept as an array).
#[repr(C)]
pub struct PhysicalDeviceFeatures2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub features: [u32; 55],
}

/// `VkPhysicalDeviceShaderIntegerDotProductFeatures`.
#[repr(C)]
pub struct IntegerDotFeatures {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub shader_integer_dot_product: u32,
}

/// `VkPhysicalDeviceShaderIntegerDotProductProperties`: 30 `VkBool32`s, which dot products run
/// on dedicated instructions. Index 4 is `integerDotProduct4x8BitPackedSignedAccelerated`.
#[repr(C)]
pub struct IntegerDotProperties {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub accelerated: [u32; 30],
}

/// `VkPhysicalDeviceShaderFloat16Int8Features`.
#[repr(C)]
pub struct Float16Int8Features {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub shader_float16: u32,
    pub shader_int8: u32,
}

/// `VkPhysicalDevice16BitStorageFeatures`.
#[repr(C)]
pub struct Storage16Features {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub storage_buffer: u32,
    pub uniform_and_storage_buffer: u32,
    pub push_constant: u32,
    pub input_output: u32,
}

/// `VkPhysicalDevice8BitStorageFeatures`.
#[repr(C)]
pub struct Storage8Features {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub storage_buffer: u32,
    pub uniform_and_storage_buffer: u32,
    pub push_constant: u32,
}

/// `VkPhysicalDeviceCooperativeMatrixFeaturesKHR`.
#[repr(C)]
pub struct CooperativeMatrixFeatures {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub cooperative_matrix: u32,
    pub robust_buffer_access: u32,
}

/// `VkPhysicalDeviceShaderFloat8FeaturesEXT`.
#[repr(C)]
pub struct Float8Features {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub shader_float8: u32,
    pub shader_float8_cooperative_matrix: u32,
}

/// `VkCooperativeMatrixPropertiesKHR`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CooperativeMatrixProperties {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_type: u32,
    pub b_type: u32,
    pub c_type: u32,
    pub result_type: u32,
    pub saturating_accumulation: u32,
    pub scope: u32,
}

#[repr(C)]
pub struct QueryPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub query_type: u32,
    pub query_count: u32,
    pub pipeline_statistics: u32,
}
pub const ACCESS_SHADER_READ: u32 = 0x20;
pub const ACCESS_SHADER_WRITE: u32 = 0x40;
pub const ACCESS_TRANSFER_READ: u32 = 0x800;
pub const ACCESS_TRANSFER_WRITE: u32 = 0x1000;
pub const ACCESS_HOST_READ: u32 = 0x2000;
pub const PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;

pub const PUSH_DESCRIPTOR_EXTENSION: &std::ffi::CStr = c"VK_KHR_push_descriptor";
pub const COOPERATIVE_MATRIX_EXTENSION: &std::ffi::CStr = c"VK_KHR_cooperative_matrix";
pub const BFLOAT16_EXTENSION: &std::ffi::CStr = c"VK_KHR_shader_bfloat16";
pub const FLOAT8_EXTENSION: &std::ffi::CStr = c"VK_EXT_shader_float8";
pub const INTEGER_DOT_EXTENSION: &std::ffi::CStr = c"VK_KHR_shader_integer_dot_product";
pub const MEMORY_BUDGET_EXTENSION: &std::ffi::CStr = c"VK_EXT_memory_budget";
pub const GLOBAL_PRIORITY_KHR_EXTENSION: &std::ffi::CStr = c"VK_KHR_global_priority";
pub const GLOBAL_PRIORITY_EXT_EXTENSION: &std::ffi::CStr = c"VK_EXT_global_priority";

#[repr(C)]
pub struct ApplicationInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub application_name: *const c_char,
    pub application_version: u32,
    pub engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
pub struct InstanceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub application_info: *const ApplicationInfo,
    pub enabled_layer_count: u32,
    pub enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub enabled_extension_names: *const *const c_char,
}

/// `VkPhysicalDeviceLimits`, with runs of 4-byte fields kept as arrays; the indices used are
/// named by the accessors in `lib.rs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceLimits {
    /// `maxImageDimension1D` .. `maxSamplerAllocationCount`.
    pub head: [u32; 11],
    pub buffer_image_granularity: u64,
    pub sparse_address_space_size: u64,
    /// `maxBoundDescriptorSets` .. `viewportSubPixelBits`.
    pub mid: [u32; 59],
    pub min_memory_map_alignment: usize,
    /// texel, uniform and storage buffer offset alignments.
    pub offset_alignments: [u64; 3],
    /// `minTexelOffset` .. `standardSampleLocations`.
    pub tail: [u32; 35],
    pub copy_alignments_and_atom: [u64; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub device_name: [c_char; 256],
    pub pipeline_cache_uuid: [u8; 16],
    pub limits: PhysicalDeviceLimits,
    pub sparse_properties: [u32; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryType {
    pub property_flags: u32,
    pub heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryHeap {
    pub size: u64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(clippy::struct_field_names)] // the C struct's field names
pub struct PhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [MemoryType; 32],
    pub memory_heap_count: u32,
    pub memory_heaps: [MemoryHeap; 16],
}

const _: () = assert!(size_of::<PhysicalDeviceLimits>() == 504);
const _: () = assert!(size_of::<PhysicalDeviceProperties>() == 824);
const _: () = assert!(size_of::<PhysicalDeviceMemoryProperties>() == 520);

pub const ST_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2: u32 = 1_000_059_006;
pub const ST_MEMORY_BUDGET_PROPERTIES: u32 = 1_000_237_000;
pub const ST_QUEUE_GLOBAL_PRIORITY_CREATE_INFO: u32 = 1_000_174_000;

/// `VkPhysicalDeviceMemoryProperties2`.
#[repr(C)]
pub struct PhysicalDeviceMemoryProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub memory_properties: PhysicalDeviceMemoryProperties,
}

/// `VkPhysicalDeviceMemoryBudgetPropertiesEXT`: per heap, what this process may use in total
/// (its own usage included) and what it uses now.
#[repr(C)]
pub struct MemoryBudgetProperties {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub heap_budget: [u64; 16],
    pub heap_usage: [u64; 16],
}

/// `VkDeviceQueueGlobalPriorityCreateInfoKHR` (same layout as the EXT one).
#[repr(C)]
pub struct QueueGlobalPriorityCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub global_priority: u32,
}
const _: () = assert!(size_of::<QueueFamilyProperties>() == 24);

#[repr(C)]
pub struct ExtensionProperties {
    pub extension_name: [c_char; 256],
    pub spec_version: u32,
}

#[repr(C)]
pub struct DeviceQueueCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub queue_priorities: *const f32,
}

#[repr(C)]
pub struct DeviceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_create_info_count: u32,
    pub queue_create_infos: *const DeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub enabled_extension_names: *const *const c_char,
    pub enabled_features: *const c_void,
}

#[repr(C)]
pub struct BufferCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default)]
pub struct MemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

#[repr(C)]
pub struct MemoryAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub allocation_size: u64,
    pub memory_type_index: u32,
}

#[repr(C)]
pub struct ShaderModuleCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub code_size: usize,
    pub code: *const u32,
}

#[repr(C)]
pub struct DescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: u32,
    pub immutable_samplers: *const c_void,
}

#[repr(C)]
pub struct DescriptorSetLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub binding_count: u32,
    pub bindings: *const DescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct PushConstantRange {
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct PipelineLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub set_layout_count: u32,
    pub set_layouts: *const Handle,
    pub push_constant_range_count: u32,
    pub push_constant_ranges: *const PushConstantRange,
}

#[repr(C)]
pub struct SpecializationMapEntry {
    pub constant_id: u32,
    pub offset: u32,
    pub size: usize,
}

#[repr(C)]
pub struct SpecializationInfo {
    pub map_entry_count: u32,
    pub map_entries: *const SpecializationMapEntry,
    pub data_size: usize,
    pub data: *const c_void,
}

#[repr(C)]
pub struct PipelineShaderStageCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: Handle,
    pub name: *const c_char,
    pub specialization_info: *const SpecializationInfo,
}

#[repr(C)]
pub struct ComputePipelineCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: PipelineShaderStageCreateInfo,
    pub layout: Handle,
    pub base_pipeline_handle: Handle,
    pub base_pipeline_index: i32,
}

#[repr(C)]
pub struct CommandPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
}

#[repr(C)]
pub struct CommandBufferAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub command_pool: Handle,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[repr(C)]
pub struct CommandBufferBeginInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub inheritance_info: *const c_void,
}

#[repr(C)]
pub struct DescriptorBufferInfo {
    pub buffer: Handle,
    pub offset: u64,
    pub range: u64,
}

#[repr(C)]
pub struct WriteDescriptorSet {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub dst_set: Handle,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: u32,
    pub image_info: *const c_void,
    pub buffer_info: *const DescriptorBufferInfo,
    pub texel_buffer_view: *const c_void,
}

#[repr(C)]
pub struct MemoryBarrier {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_access_mask: u32,
    pub dst_access_mask: u32,
}

#[repr(C)]
pub struct BufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[repr(C)]
pub struct SubmitInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub wait_semaphores: *const Handle,
    pub wait_dst_stage_mask: *const u32,
    pub command_buffer_count: u32,
    pub command_buffers: *const CommandBuffer,
    pub signal_semaphore_count: u32,
    pub signal_semaphores: *const Handle,
}

#[repr(C)]
pub struct FenceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

type Alloc = *const c_void;

pub type GetInstanceProcAddr = unsafe extern "system" fn(Instance, *const c_char) -> VoidFunction;
pub type CreateInstance =
    unsafe extern "system" fn(*const InstanceCreateInfo, Alloc, *mut Instance) -> Result;

/// Instance-level entry points.
#[derive(Clone, Copy)]
pub struct InstanceFns {
    pub destroy_instance: unsafe extern "system" fn(Instance, Alloc),
    pub enumerate_physical_devices:
        unsafe extern "system" fn(Instance, *mut u32, *mut PhysicalDevice) -> Result,
    pub get_physical_device_properties:
        unsafe extern "system" fn(PhysicalDevice, *mut PhysicalDeviceProperties),
    pub get_physical_device_queue_family_properties:
        unsafe extern "system" fn(PhysicalDevice, *mut u32, *mut QueueFamilyProperties),
    pub get_physical_device_memory_properties:
        unsafe extern "system" fn(PhysicalDevice, *mut PhysicalDeviceMemoryProperties),
    pub enumerate_device_extension_properties: unsafe extern "system" fn(
        PhysicalDevice,
        *const c_char,
        *mut u32,
        *mut ExtensionProperties,
    ) -> Result,
    pub create_device: unsafe extern "system" fn(
        PhysicalDevice,
        *const DeviceCreateInfo,
        Alloc,
        *mut Device,
    ) -> Result,
    pub get_device_proc_addr: unsafe extern "system" fn(Device, *const c_char) -> VoidFunction,
    pub get_physical_device_features2:
        unsafe extern "system" fn(PhysicalDevice, *mut PhysicalDeviceFeatures2),
    pub get_physical_device_properties2:
        unsafe extern "system" fn(PhysicalDevice, *mut PhysicalDeviceProperties2),
    pub get_physical_device_memory_properties2:
        unsafe extern "system" fn(PhysicalDevice, *mut PhysicalDeviceMemoryProperties2),
    /// `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, when the driver has it.
    pub get_cooperative_matrix_properties: Option<
        unsafe extern "system" fn(
            PhysicalDevice,
            *mut u32,
            *mut CooperativeMatrixProperties,
        ) -> Result,
    >,
}

/// Device-level entry points.
#[derive(Clone, Copy)]
pub struct DeviceFns {
    pub destroy_device: unsafe extern "system" fn(Device, Alloc),
    pub get_device_queue: unsafe extern "system" fn(Device, u32, u32, *mut Queue),
    pub device_wait_idle: unsafe extern "system" fn(Device) -> Result,
    pub create_buffer:
        unsafe extern "system" fn(Device, *const BufferCreateInfo, Alloc, *mut Handle) -> Result,
    pub destroy_buffer: unsafe extern "system" fn(Device, Handle, Alloc),
    pub get_buffer_memory_requirements:
        unsafe extern "system" fn(Device, Handle, *mut MemoryRequirements),
    pub allocate_memory:
        unsafe extern "system" fn(Device, *const MemoryAllocateInfo, Alloc, *mut Handle) -> Result,
    pub free_memory: unsafe extern "system" fn(Device, Handle, Alloc),
    pub bind_buffer_memory: unsafe extern "system" fn(Device, Handle, Handle, u64) -> Result,
    pub map_memory:
        unsafe extern "system" fn(Device, Handle, u64, u64, u32, *mut *mut c_void) -> Result,
    pub unmap_memory: unsafe extern "system" fn(Device, Handle),
    pub create_shader_module: unsafe extern "system" fn(
        Device,
        *const ShaderModuleCreateInfo,
        Alloc,
        *mut Handle,
    ) -> Result,
    pub destroy_shader_module: unsafe extern "system" fn(Device, Handle, Alloc),
    pub create_descriptor_set_layout: unsafe extern "system" fn(
        Device,
        *const DescriptorSetLayoutCreateInfo,
        Alloc,
        *mut Handle,
    ) -> Result,
    pub destroy_descriptor_set_layout: unsafe extern "system" fn(Device, Handle, Alloc),
    pub create_pipeline_layout: unsafe extern "system" fn(
        Device,
        *const PipelineLayoutCreateInfo,
        Alloc,
        *mut Handle,
    ) -> Result,
    pub destroy_pipeline_layout: unsafe extern "system" fn(Device, Handle, Alloc),
    pub create_compute_pipelines: unsafe extern "system" fn(
        Device,
        Handle,
        u32,
        *const ComputePipelineCreateInfo,
        Alloc,
        *mut Handle,
    ) -> Result,
    pub destroy_pipeline: unsafe extern "system" fn(Device, Handle, Alloc),
    pub create_command_pool: unsafe extern "system" fn(
        Device,
        *const CommandPoolCreateInfo,
        Alloc,
        *mut Handle,
    ) -> Result,
    pub destroy_command_pool: unsafe extern "system" fn(Device, Handle, Alloc),
    pub allocate_command_buffers: unsafe extern "system" fn(
        Device,
        *const CommandBufferAllocateInfo,
        *mut CommandBuffer,
    ) -> Result,
    pub begin_command_buffer:
        unsafe extern "system" fn(CommandBuffer, *const CommandBufferBeginInfo) -> Result,
    pub end_command_buffer: unsafe extern "system" fn(CommandBuffer) -> Result,
    pub cmd_bind_pipeline: unsafe extern "system" fn(CommandBuffer, u32, Handle),
    pub cmd_push_constants:
        unsafe extern "system" fn(CommandBuffer, Handle, u32, u32, u32, *const c_void),
    pub cmd_push_descriptor_set:
        unsafe extern "system" fn(CommandBuffer, u32, Handle, u32, u32, *const WriteDescriptorSet),
    pub cmd_dispatch: unsafe extern "system" fn(CommandBuffer, u32, u32, u32),
    pub cmd_pipeline_barrier: unsafe extern "system" fn(
        CommandBuffer,
        u32,
        u32,
        u32,
        u32,
        *const MemoryBarrier,
        u32,
        *const c_void,
        u32,
        *const c_void,
    ),
    pub cmd_copy_buffer:
        unsafe extern "system" fn(CommandBuffer, Handle, Handle, u32, *const BufferCopy),
    pub cmd_fill_buffer: unsafe extern "system" fn(CommandBuffer, Handle, u64, u64, u32),
    pub queue_submit: unsafe extern "system" fn(Queue, u32, *const SubmitInfo, Handle) -> Result,
    pub create_fence:
        unsafe extern "system" fn(Device, *const FenceCreateInfo, Alloc, *mut Handle) -> Result,
    pub destroy_fence: unsafe extern "system" fn(Device, Handle, Alloc),
    pub wait_for_fences: unsafe extern "system" fn(Device, u32, *const Handle, u32, u64) -> Result,
    pub create_query_pool:
        unsafe extern "system" fn(Device, *const QueryPoolCreateInfo, Alloc, *mut Handle) -> Result,
    pub destroy_query_pool: unsafe extern "system" fn(Device, Handle, Alloc),
    pub cmd_reset_query_pool: unsafe extern "system" fn(CommandBuffer, Handle, u32, u32),
    pub cmd_write_timestamp: unsafe extern "system" fn(CommandBuffer, u32, Handle, u32),
    pub get_query_pool_results:
        unsafe extern "system" fn(Device, Handle, u32, u32, usize, *mut c_void, u64, u32) -> Result,
}

// The dynamic loader (glibc >= 2.34 exports these from libc itself).
unsafe extern "C" {
    pub fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
pub const RTLD_NOW: i32 = 2;
