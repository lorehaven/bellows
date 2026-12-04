---
title: Errors
parent: bellows-vk
grand_parent: Crates
nav_order: 4
---

Every fallible call returns `bellows_vk::Result<T>` = `Result<T, bellows_vk::Error>`. The enum and its display texts are on the [API page](api.md#error). Nothing in the public API panics on bad input; misuse is `Error::Usage`.

## Where each variant comes from

| Variant | Produced by | When |
|---|---|---|
| `Library("tried {names}")` | `devices`, `Context::new`/`with_options` | none of `BELLOWS_VULKAN_LIBRARY`, `libvulkan.so.1`, `libvulkan.so` opens |
| `Missing("vkGetInstanceProcAddr")` | same | the first library that opens does not export it |
| `Missing("vk...")` | same | an instance or device entry point is missing; the name is the Vulkan function name (for example `"vkCmdPushDescriptorSetKHR"`). `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` is optional and never reported |
| `Vk { call: "vkCreateInstance", code }` | same | instance creation fails (e.g. `-9` `VK_ERROR_INCOMPATIBLE_DRIVER` when there is no ICD) |
| `Vk { call: "vkEnumeratePhysicalDevices" \| "vkEnumerateDeviceExtensionProperties", .. }` | same | enumeration fails |
| `Vk { call: "vkCreateDevice", .. }` | `Context::new`/`with_options` | device creation without a global priority fails (a refusal of the priority itself falls back to that) |
| `NoDevice("the driver lists no devices")` | `Context::new`/`with_options` | zero physical devices |
| `NoDevice("device {i} of {n}")` | same | requested or `BELLOWS_DEVICE` index ≥ `n` |
| `NoDevice("{name} lacks VK_KHR_push_descriptor")` | same | the chosen device lacks the extension |
| `NoDevice("{name} has no compute queue")` | same | no queue family with the compute bit |
| `Vk { call: "vkCreateBuffer" \| "vkAllocateMemory" \| "vkBindBufferMemory" \| "vkMapMemory", .. }` | `Context::buffer`, `buffer_from`, `upload`, `download` | allocation fails; out of VRAM is `vkAllocateMemory` with `-2` |
| `Usage("no memory type for {kind:?} buffers")` | same | the device has no memory type with the required flags |
| `Usage("range {offset}+{len} is outside a buffer of {size} bytes")` | `upload`, `download`, `Buffer::slice`, `Buffer::read_f32` | offset + length past the (rounded) size, or overflows `u64` |
| `Usage("empty buffer slice")` | `Buffer::slice`, `BufferSlice::prefix`, `download` of a `Device` buffer with `len == 0` | zero length |
| `Usage("prefix of {len} bytes from a {n}-byte slice")` | `BufferSlice::prefix` | `len > n` |
| `Usage("suffix from byte {start} of a {n}-byte slice")` | `BufferSlice::suffix` | `start >= n` |
| `Usage("buffer is not host-visible")` | `Buffer::read_f32` | a `Device` buffer |
| `Usage("{name}: not SPIR-V")` | `Context::kernel` | shorter than 20 bytes, not a multiple of 4, or wrong magic |
| `Usage("{name}: push constants of {n} bytes")` | `Context::kernel` | not a multiple of 4, or above `max_push_constants` |
| `Vk { call: "vkCreateShaderModule" \| "vkCreateDescriptorSetLayout" \| "vkCreatePipelineLayout" \| "vkCreateComputePipelines", .. }` | `Context::kernel` | the driver rejects the shader or layout |
| `Vk { call: "vkCreateCommandPool" \| "vkAllocateCommandBuffers" \| "vkCreateFence" \| "vkBeginCommandBuffer" \| "vkCreateQueryPool", .. }` | `Context::record`, `Recorder::resubmit` | |
| `Usage("kernel belongs to another device")`, `Usage("buffer belongs to another device")` | `Recorder::dispatch`, `copy`, `fill` | an object of a different `Context` (not a clone) |
| `Usage("{name}: {n} buffers for {b} bindings")` | `Recorder::dispatch` | slice count ≠ bindings |
| `Usage("{name}: {n} push bytes, expected {p}")` | `Recorder::dispatch` | push length ≠ push size |
| `Usage("{name}: {groups:?} workgroups")` | `Recorder::dispatch` | a count is 0 or above `max_workgroup_count` |
| `Usage("{name}: unaligned slice offset {o}")` | `Recorder::dispatch` | offset not a multiple of `storage_offset_alignment` |
| `Usage("{name}: slice of {n} bytes is too large")` | `Recorder::dispatch` | length above `max_storage_buffer_range` |
| `Usage("copy of {a} bytes into {b}")` | `Recorder::copy` | lengths differ |
| `Usage("copy between overlapping ranges of one buffer")` | `Recorder::copy` | source and destination overlap in one buffer |
| `Usage("{name}: {n} storage buffers (32 at most)")` | `Context::kernel` | more bindings than Vulkan guarantees push descriptors for |
| `Usage("fill range must be 4-byte aligned")` | `Recorder::fill` | offset or length not a multiple of 4 |
| `Usage("{name} has no queue timestamps")` | `Context::set_profiling(true)` | `timestampValidBits` is 0 |
| `Vk { call: "vkEndCommandBuffer" \| "vkQueueSubmit" \| "vkWaitForFences", .. }` | `Recorder::submit`, `resubmit`, and through them `upload`/`download` | submission or wait fails |
| `Timeout(d)` | same | the fence did not signal within `ContextOptions::timeout` |

## Fatal errors

`Error::is_fatal()` is true for `Timeout(_)` and `Vk { code: -4, .. }` (`VK_ERROR_DEVICE_LOST`), whatever the call. Every device-level call records them on the context: a timeout, or `VK_ERROR_DEVICE_LOST` from any call on the device (submission, fence wait, buffer and memory creation, kernel creation, command-buffer recording), sets `Context::is_lost()` for good. Calls before a device exists (instance creation, device enumeration) have no context to mark.

There is no recovery path: no device re-creation, no reset. The intended reaction is to fail outstanding work and exit; the `bellows` binary exits with code 70 when the engine reports a lost device (`crates/bellows/src/main.rs:274`).

Once a context is lost, nothing on it is destroyed any more: buffers, kernels, recorders and the device itself are leaked, because a timed-out submission may still be using them, and dropping the context returns at once instead of waiting for a hung GPU. See [Internals](internals.md#lifetimes-and-hazards).

## Error codes worth knowing

| `code` | Vulkan name | Typical cause |
|---|---|---|
| -1 | `VK_ERROR_OUT_OF_HOST_MEMORY` | |
| -2 | `VK_ERROR_OUT_OF_DEVICE_MEMORY` | VRAM full (`vkAllocateMemory`) |
| -3 | `VK_ERROR_INITIALIZATION_FAILED` | driver could not create the device or queue |
| -4 | `VK_ERROR_DEVICE_LOST` | GPU reset (amdgpu ring timeout), driver crash; fatal |
| -7 | `VK_ERROR_EXTENSION_NOT_PRESENT` | |
| -9 | `VK_ERROR_INCOMPATIBLE_DRIVER` | no ICD for the loader |
| -1000174001 | `VK_ERROR_NOT_PERMITTED` | global priority refused; handled internally by falling back (as is any other error of the attempt with a priority) |

The crate does not translate codes to names; the display text shows the number.
