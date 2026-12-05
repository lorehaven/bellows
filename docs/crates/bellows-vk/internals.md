---
title: Internals
parent: bellows-vk
grand_parent: Crates
nav_order: 5
---

How the crate reaches Vulkan and what it guarantees. The private `ffi` module (`src/ffi.rs`) is not part of the API; this page describes it so that users know what the safe layer relies on.

## The hand-written FFI layer

`ffi.rs` declares only what compute needs, following `vulkan_core.h` (Vulkan 1.2 plus `VK_KHR_push_descriptor` and the optional extensions below):

* **Handles.** Dispatchable handles (`VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`, `VkCommandBuffer`) are `*mut c_void`; non-dispatchable ones are `u64`.
* **Structs** are `#[repr(C)]` with the C field order. `VkPhysicalDeviceLimits` keeps runs of 4-byte fields as arrays (`head: [u32; 11]`, `mid: [u32; 59]`, `tail: [u32; 35]`) and `lib.rs` reads the fields it needs by index (for example `mid[38]` is `maxComputeSharedMemorySize`, `tail[22]` is `timestampPeriod`). `VkPhysicalDeviceFeatures2` keeps the 55 core booleans as `[u32; 55]`.
* **Size checks.** The layouts that are easy to get wrong are checked at compile time against the C header's sizes on 64-bit targets: `PhysicalDeviceLimits` 504 bytes, `PhysicalDeviceProperties` 824, `PhysicalDeviceMemoryProperties` 520, `QueueFamilyProperties` 24. A 32-bit target fails to compile.
* **Constants** (`VkResult` codes, `sType` values, flag bits, extension names as `&CStr`) are copied from the header.
* **Entry points** are function-pointer fields in two tables, `InstanceFns` and `DeviceFns`, filled at run time.
* **The dynamic loader**: `dlopen` and `dlsym` are declared in an `unsafe extern "C"` block, resolved from the C library at link time ("glibc >= 2.34 exports these from libc itself"). `RTLD_NOW` is `2`.

### Loading

1. `open_library` builds the name list (`BELLOWS_VULKAN_LIBRARY` if set, then `libvulkan.so.1`, then `libvulkan.so`) and `dlopen`s each with `RTLD_NOW` until one opens. The handle is never `dlclose`d: the library stays loaded for the life of the process, so loaded function pointers never dangle.
2. `dlsym(handle, "vkGetInstanceProcAddr")` gives the only symbol taken from the library directly. A null result is `Error::Missing("vkGetInstanceProcAddr")`.
3. `vkCreateInstance` is loaded through `vkGetInstanceProcAddr(NULL, ...)`; the instance is created with `apiVersion` 1.2, application and engine name `"bellows"`, no layers and no instance extensions.
4. The instance table is loaded with `vkGetInstanceProcAddr(instance, ...)`: enumeration, properties, features, memory properties (also the `2` variants), extension enumeration, `vkCreateDevice`, `vkGetDeviceProcAddr`, and, optionally, `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` (`None` when absent). If any required entry point is missing, the instance is destroyed and `Missing(name)` returned.
5. After `vkCreateDevice`, the device table (40 entry points, `vkDestroyDevice` to `vkGetQueryPoolResults`, including `vkCmdPushDescriptorSetKHR`) is loaded with `vkGetDeviceProcAddr`. If one is missing, the device is destroyed (when `vkDestroyDevice` itself can be loaded) and `Missing(name)` returned.

The `load!` macro does each lookup: it NUL-terminates the literal name, calls the getter, maps a null result to `Missing`, and transmutes the generic `PFN_vkVoidFunction` to the field's function-pointer type. This is why the crate allows `clippy::missing_transmute_annotations`: the target type is inferred from the field.

`devices()` and every `Context` creation repeat steps 1 to 4 (each `Context` owns its own instance). `dlopen` of an already loaded library only bumps its reference count.

## Opening a device

`Context::with_options`:

1. Enumerate physical devices; none → `NoDevice("the driver lists no devices")`.
2. Choose: `options.device`, else `BELLOWS_DEVICE` (parsed as `usize`, ignored if it does not parse), else the first `DISCRETE_GPU`, else the first `INTEGRATED_GPU`, else 0. An out-of-range explicit index → `NoDevice("device {i} of {n}")`.
3. Describe it (`DeviceInfo`). Without `VK_KHR_push_descriptor` → `NoDevice`.
4. With `QueueKind::Compute` (the default; `BELLOWS_QUEUE` overrides the option), pick a queue family with `VK_QUEUE_COMPUTE_BIT`, at least one queue and no `VK_QUEUE_GRAPHICS_BIT` (a compute-only family: on RADV family 1, the 4 async compute queues), so the graphics queue stays the desktop's; without one, the first family with the compute bit. On lorien (7900 XTX, RADV) both families gave the same `bellows bench` throughput (Llama-3.2-1B Q4_K_M: prefill 16.1-16.3k tok/s, decode 385-388 tok/s at batch 1, 1681-1689 at batch 8, two runs each), and all vk and kernel tests pass on the compute family. Its `timestampValidBits` and the device's `timestampPeriod` are kept for profiling. With `QueueKind::Graphics`, the first family with both bits. Why the compute family matters on a desktop: On lorien (7900 XTX, RADV) the example `latency_probe` (a 4 KiB fill every 4 ms on the graphics queue at default priority, as a desktop client) measured, during a `bellows bench` of Qwen3.5-9B IQ4_XS (2048-token prompts, batch 1 and 8): idle p50 0.45 / p99 0.50 / max 1.0 ms; bellows on the compute-only queue p99 0.50 / max 1.4 ms, no wait over 16.7 ms; bellows on the graphics queue p99 41.5 / max 79.6 ms, 212 waits over 16.7 ms in 15 s (dropped desktop frames; longer submissions of bigger models reached the driver's ring timeout and a graphics ring reset). Bellows' own throughput was the same on both queues.
5. Build the feature chain `VkPhysicalDeviceShaderFloat16Int8Features → (ShaderIntegerDotProductFeatures, with `DeviceInfo::integer_dot`) → 16BitStorage → 8BitStorage → (CooperativeMatrixFeaturesKHR → (ShaderFloat8FeaturesEXT))`, each boolean set only if the device supports it (`storageBuffer16BitAccess`, `storageBuffer8BitAccess`, `shaderFloat16`, `shaderInt8`; `cooperativeMatrix = 1` only when supported; `shaderFloat8` and `shaderFloat8CooperativeMatrix` = 1 only when `DeviceInfo::coop_fp8` is not empty). No core `VkPhysicalDeviceFeatures` are enabled (`pEnabledFeatures` is null).
6. Extensions: `VK_KHR_push_descriptor` always; `VK_EXT_memory_budget` and `VK_KHR_cooperative_matrix` when present; `VK_EXT_shader_float8`, with `VkPhysicalDeviceShaderFloat8FeaturesEXT` (both features on) chained after the cooperative-matrix features, when `DeviceInfo::coop_fp8` is not empty; one global priority extension when present (below). `VK_KHR_shader_integer_dot_product` with `DeviceInfo::integer_dot`. `VK_KHR_shader_bfloat16` is detected for `DeviceInfo` but not enabled.
7. One queue, queue priority 1.0.
8. Load the device table and get queue 0 of the family.

The `Context` holds an `Arc` of the shared state: the device, its table, the queue behind a `Mutex`, the memory properties, the `allocated` counter (`AtomicU64`), the `lost` flag (`AtomicBool`), the profile (`Mutex`), the timeout, and the instance. Field order makes the instance drop after the device.

## Queue priority

With `VK_KHR_global_priority` (preferred) or `VK_EXT_global_priority` listed by the device, `VkDeviceQueueGlobalPriorityCreateInfoKHR` (same layout as the EXT struct) is chained to the queue create info with the requested value (`Low` 128, `Medium` 256, `High` 512), and the extension is enabled.

* `VK_SUCCESS`: `DeviceInfo::priority = Some(requested)`.
* `VK_ERROR_NOT_PERMITTED` (typical for `High` without privileges): the extension and the chain are removed and the device is created again, with no global priority (the driver's default). `DeviceInfo::priority` stays `None`.
* Any other failure: returned as `Vk { call: "vkCreateDevice", .. }`; there is no retry without the priority.

Neither extension: the device is created without a priority, `priority` is `None`. The crate does not query `VkQueueFamilyGlobalPriorityPropertiesKHR` first.

`Low` is the default so that a desktop compositor sharing the GPU (lorien) keeps its frames; the plan reports no decode speed cost on an otherwise idle GPU.

## Memory

* **One allocation per buffer.** `Buffer::new` creates the buffer (size rounded up to a multiple of 4, minimum 4; usage storage + transfer src + transfer dst; exclusive), asks for its memory requirements, allocates exactly `req.size` from the chosen type, binds at offset 0, and maps the whole allocation for host-visible kinds. There is no sub-allocator, so the driver's `maxMemoryAllocationCount` bounds the number of live buffers (the crate does not read or check that limit). The engine allocates its buffers at start-up and none per request (`docs/plan.md`, "Resource guards").
* **Memory type choice** is described under [`MemoryKind`](api.md#memorykind). `Device` avoids types that are also host-visible, so on boards without resizable BAR the 256 MiB BAR window is not used up by weights.
* **Accounting.** `allocated` counts `req.size` of `Device` buffers only; it is decremented in `Drop`.
* **Live budget.** `Context::memory_budget` calls `vkGetPhysicalDeviceMemoryProperties2` with `VkPhysicalDeviceMemoryBudgetPropertiesEXT` chained, on every call, and reports `heapBudget` / `heapUsage` of the largest device-local heap. `heapBudget` is the driver's estimate of what this process may use, with other processes' use already subtracted; on RADV it moves as the desktop and other programs allocate. The extension must be enabled on the device for the values to be valid, which `with_options` does when the device lists it.
* **Coherence.** Upload and readback memory is always `HOST_COHERENT`, so the crate never calls `vkFlushMappedMemoryRanges` or `vkInvalidateMappedMemoryRanges`. Host reads of GPU results are made safe by the barrier to `HOST_READ` at the end of every submission plus the fence wait.

## Commands and the barrier model

A `Recorder` owns a transient command pool, one primary command buffer begun with `ONE_TIME_SUBMIT`, and a fence. Descriptors are pushed with `vkCmdPushDescriptorSetKHR` at each dispatch, so there are no descriptor pools or sets to manage, and set layouts carry `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR`.

After **every** command (dispatch, copy, fill) the recorder inserts one global memory barrier:

```text
srcStage  = COMPUTE_SHADER | TRANSFER        srcAccess = SHADER_WRITE | TRANSFER_WRITE
dstStage  = COMPUTE_SHADER | TRANSFER        dstAccess = SHADER_READ | SHADER_WRITE | TRANSFER_READ | TRANSFER_WRITE
```

So each command sees all writes of the commands before it, in recording order, whatever buffers they touch. This trades GPU overlap (independent dispatches cannot run concurrently) for simplicity and correctness: no per-buffer hazard tracking exists or is needed. `submit` adds a final barrier from `COMPUTE_SHADER | TRANSFER` writes to `HOST` / `HOST_READ`. `resubmit` starts the next command buffer with the full barrier again (the fence wait already orders the two submissions; the barrier makes the memory dependency explicit).

Submission takes the queue mutex only around `vkQueueSubmit`; the fence wait happens outside it, so several threads can have work in flight on one queue, executed in submission order.

## Hang detection and lost devices

`submit` waits on its fence with `vkWaitForFences(..., timeout)` where `timeout` is `ContextOptions::timeout` in nanoseconds (default 60 s).

* `VK_TIMEOUT`: the call returns `Error::Timeout(timeout)` and sets the context's `lost` flag.
* `VK_ERROR_DEVICE_LOST` from `vkQueueSubmit`, `vkWaitForFences` or any other call on the device (`Shared::note` wraps every device-level `check`): returned as `Vk { .. code: -4 }`, and `lost` is set.

The flag is never cleared. The engine above stops accepting work when `is_lost()` turns true and the `bellows` binary exits with code 70 for a restart.

Long work has to be split so that no submission comes near either limit. The amdgpu kernel driver resets a ring whose job runs too long (its `lockup_timeout`; the value on lorien and ossiriand was not checked for this page). `Recorder::resubmit` exists for this: bellows-model resubmits a forward pass every `SUBMIT_ROWS / rows` layers after a 27B 2048-row prefill (about 2.3 s in one submission) tripped the ring timeout (`docs/plan.md`).

## Profiling

When `set_profiling(true)` was called before `Context::record`:

* The recorder creates a `VK_QUERY_TYPE_TIMESTAMP` pool of 8192 queries, resets it in the command buffer, and writes timestamp 0 at `TOP_OF_PIPE`.
* After each command and its barrier it writes the next timestamp at `BOTTOM_OF_PIPE` and remembers the command's label (kernel name, `"copy"`, `"fill"`), up to 8191 labelled commands per command buffer.
* After the fence, `submit` reads all timestamps with `VK_QUERY_RESULT_64 | VK_QUERY_RESULT_WAIT`, masks each difference to `timestampValidBits`, multiplies by `timestampPeriod` (ns per tick), and adds `(ns, 1)` per label to the context's `HashMap<String, (f64, u64)>`.
* `take_profile` drains the map into `KernelTime`s sorted by total time, descending.

Each interval runs from the end of the previous command (or the start of the buffer) to the end of this command's barrier, so it includes pipeline bubbles and barrier cost. Because every command is followed by a full barrier, the intervals do not overlap and add up to the buffer's GPU time.

## The `unsafe` contract

From the crate documentation, with how the code meets each point:

| Promise | How |
|---|---|
| "The library is opened once with `dlopen` and never closed; entry points are loaded once and checked for null." | `open_library` never calls `dlclose`; `load!` turns null into `Error::Missing`. (The library is opened again for each instance, which only bumps the loader's reference count.) |
| "Every handle is owned by exactly one Rust value and destroyed in its `Drop`, after the device is idle where the GPU might still use it." | `Buffer`, `Kernel`, `Recorder` and the shared state each destroy their own handles; zero handles (never created) are skipped; the device is destroyed after `vkDeviceWaitIdle`. Once the context is lost (a timeout or device loss), nothing is destroyed: see below. |
| "Buffers and kernels hold an `Arc` to the device, so the device outlives them." | `Buffer` and `Kernel` keep an `Arc` of the shared state; `Recorder` borrows it. |
| "Mapped memory is only read or written inside bounds checked against the buffer's size." | `check_range` (with overflow check) before every copy into or out of the mapping. |
| "Recorded commands borrow the buffers and kernels they use for the recorder's lifetime, and `Recorder::submit` waits for completion, so nothing is freed or read while the GPU uses it." | `dispatch` takes `&'a Kernel` and `BufferSlice<'a>`; the borrow checker keeps them alive until the recorder is gone; `submit` consumes the recorder after the fence. |
| "Descriptors are pushed (`VK_KHR_push_descriptor`), so there are no descriptor pools to manage." | as stated. |

`Send`/`Sync` are implemented by hand for the shared device state ("Vulkan handles may be used from any thread. The one object that needs external synchronisation, the queue, is behind a mutex; command pools are created per recorder and never shared") and for `Buffer` (the mapping is touched only by bounds-checked copies made under the buffer's `map_lock`, so two threads never copy into or out of it at once). `Recorder` stays `!Send`, so a command pool is only used by the thread that created it.

The three mutexes (the queue, the profile, each buffer's `map_lock`) recover from poisoning (`PoisonError::into_inner`): what they guard (a queue handle, a map of totals, nothing) stays valid when another thread panics while holding them, so no call fails because of an unrelated panic.

### Lifetimes and hazards

* **After a timeout.** When the fence wait times out, `submit` returns while the GPU may still be executing the command buffer, and the caller may drop the buffers it used (in `upload`/`download`, the staging buffer is dropped inside the call). Vulkan forbids freeing objects in use by pending work, so a recorder remembers that its submission is `pending` until the fence is seen signalled, and once the context is lost every `Drop` (recorder, `Buffer`, `Kernel`) returns without destroying anything. The leaked objects go with the process, which is expected to exit (the `bellows` binary exits with code 70).
* **Dropping a lost context.** The shared state's `Drop` skips `vkDeviceWaitIdle` and `vkDestroyDevice` when the context is lost, and leaks the instance with it (it may not be destroyed before its device). So dropping returns at once even on a GPU that never goes idle. A healthy context still waits for idle before destroying the device.
* **Two contexts on one GPU** are independent Vulkan devices; their buffers cannot be mixed (checked by pointer identity, `Usage("buffer belongs to another device")`).
* **Host writes vs. pending work.** `upload` takes `&Buffer`. Writing a mapped buffer while a not-yet-submitted recorder references it is allowed and the GPU sees the new data at submission; writing it from another thread while a submission that reads it is running is a data race the crate does not prevent.
