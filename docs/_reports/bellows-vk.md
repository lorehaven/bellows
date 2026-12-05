# Gap report: bellows-vk

> **Fixed 2026-12-04** (the pages of the book describe the fixed behaviour; the text below is the original finding):
> * Resources freed after a timeout: a recorder whose submission is pending leaks its fence and pools, and once the context is lost no `Drop` (recorder, `Buffer`, `Kernel`) destroys anything.
> * `Drop for Shared` no longer blocks on a hung GPU: a lost context skips `vkDeviceWaitIdle`/`vkDestroyDevice` and leaks the instance with the device.
> * Lost flag: every device-level call goes through `Shared::note`, so `VK_ERROR_DEVICE_LOST` from any of them marks the context lost.
> * `Buffer` `Send`/`Sync`: copies through the mapping now hold a per-buffer lock; the SAFETY comment no longer cites documentation that did not exist.
> * `ContextOptions::device` doc names the integrated-GPU and device-0 fallbacks.
> * Item 4: `bfloat16` is documented as "offered, not enabled" (no kernel uses it). `integer_dot` is enabled since 2026-12-05, when it is accelerated: `matvec_gguf_q8` uses it.
> * Item 5: any error from the device creation with a priority falls back to a device without one (which reports a real error if there is one).
> * Item 7: `Recorder::copy` refuses overlapping ranges of one buffer.
> * Item 8: `Context::kernel` refuses more than 32 bindings (the guaranteed `maxPushDescriptors`).
> * Item 10: a failure to read the profile is printed and loses only the profile; `submit` returns `Ok`.
> * Item 11: the major version masks out the variant bits.
> * Item 12: every mutex recovers from poisoning (`PoisonError::into_inner`).
> * Item 6: `Context::new` now says each call has its own instance and device and that clones share one (one instance per process was not made: bellows opens one context per process).
> * Item 9: `take_profile` says what an interval covers (the barrier wait, and the submission start for the first command).
> * Item 13: a compute-only queue family is now preferred (RADV family 1), with the graphics family as fallback: same throughput on lorien (`bellows bench`, two alternating runs each), leaves the graphics queue to the desktop, as llama.cpp's Vulkan backend does. vk and kernel tests pass on it.
> * Desktop impact (user report: freezes and browser crashes on lorien): measured with the new `examples/latency_probe.rs`. On the graphics queue, desktop-like submissions waited up to 80 ms during a prefill (212 waits over a 60 Hz frame in 15 s); on the compute-only queue no change from idle. The 13:52 graphics ring resets in lorien's kernel log came from a 27B bench before passes were split into submissions. `ContextOptions::queue` (`QueueKind`) and `BELLOWS_QUEUE` now choose the family; `DeviceInfo` reports it.
> * Still open: nothing.
> * `README.md`: the glibc statement is replaced by the musl (dynamically linked) build the Dockerfile uses.

Written against the source of 2026-12-04 (`crates/bellows-vk`, version 0.1.0). Pages: `docs/crates/bellows-vk/` (index, usage, api, configuration, errors, internals, testing). `cargo test -p bellows-vk` (6 passed) and `cargo run --release -p bellows-vk --example budget` were run on lorien (7900 XTX, RADV). The usage and API snippets were compiled and run in a scratch crate outside the repository; values quoted in the pages come from those runs.

There were no earlier book pages for this crate. "Old docs" below are the crate's own doc comments, `README.md`, `docs/plan.md` and `Dockerfile`.

## 1. Stale or wrong statements found

* **`src/lib.rs:83`, `ContextOptions::device` doc**: "None for `BELLOWS_DEVICE`, else the first discrete GPU." The code (`lib.rs:724-737`) continues: else the first integrated GPU, else device 0. `Context::new`'s doc (`lib.rs:710-711`) is complete.
* **`src/lib.rs:15-16`, crate doc ("The `unsafe` contract")**: "Every handle ... destroyed in its `Drop`, after the device is idle where the GPU might still use it", and `lib.rs:19-20` "`Recorder::submit` waits for completion, so nothing is freed or read while the GPU uses it". Not true after `Error::Timeout`: see 3.1.
* **`src/lib.rs:1084-1086`, `unsafe impl Send for Buffer` SAFETY comment**: "`write_mapped` documents that buffers are written from one place at a time". `write_mapped` (`lib.rs:1170`) has no doc comment and says nothing of the kind; it is private, so no caller can read such a contract either.
* **`src/lib.rs:944`, `Context::allocated_bytes` doc**: "(staging buffers not included)". More precisely no `Upload`/`Readback` buffer is counted, staging or not (`lib.rs:1137-1139`), and the count is the driver's `req.size`, not the buffer size (a 4-byte buffer counts 16 bytes on RADV).
* **`src/lib.rs:164`, `DeviceInfo::priority` doc**: "as granted when the device was created". `devices()` (`lib.rs:594`) always reports `None`, since no device is created; only `Context::info()` carries the granted value. Not wrong, but easy to misread.
* **`src/lib.rs:170-175`, `DeviceInfo::bfloat16` / `integer_dot`**: documented as the extension names, which suggests they are usable. Both are detected only (`lib.rs:568-569`) and never enabled on the device (`lib.rs:773-794`); see 3.4.
* **`README.md:82`**: "The binary needs glibc (for `dlopen`), so container images are glibc-based with Mesa's RADV." The `Dockerfile` (header comment and `RUSTFLAGS="-C target-feature=-crt-static"`) builds against musl, linked dynamically, with an `alpine:edge` runtime; `docs/plan.md` ("Release prep") says the same. The README line is stale. `src/ffi.rs:703` ("glibc >= 2.34 exports these from libc itself") is incomplete rather than wrong (musl exports them too).
* **`README.md:80` and `docs/plan.md` ("The one `unsafe` crate")**: "Every other crate sets `unsafe_code = "forbid"`." True, but via `[lints] workspace = true`; bellows-vk does not inherit the workspace lints at all and repeats a different list (it does not allow `cast_precision_loss`, `cast_sign_loss`, `cast_possible_wrap`, `similar_names`, `many_single_char_names`). Documented on the index page.
* **`Cargo.toml` description** "hand-written FFI behind a safe API (the only unsafe crate)": accurate.

## 2. In the code but undocumented (now covered)

* The `BELLOWS_VULKAN_LIBRARY` search order and the fact that a library that opens but lacks `vkGetInstanceProcAddr` stops the search (`lib.rs:221-225`) instead of trying the next name. The README mentions the variable only.
* `BELLOWS_DEVICE` that does not parse is ignored silently (`lib.rs:724`); `devices()` ignores it.
* The memory-type selection rules per `MemoryKind`, including the preference for non-host-visible device memory (`lib.rs:659-694`).
* Buffer size rounding (`size.max(4).next_multiple_of(4)`, `lib.rs:1099`) and that `Buffer::all()` includes the padding.
* `Context::upload` stages in 64 MiB chunks with one submission per chunk (`lib.rs:967-978`); `download` allocates a fresh readback buffer per call.
* `download(.., len = 0)` fails for `Device` buffers (`empty buffer slice`) but returns an empty vector for mapped buffers (`lib.rs:982-991`).
* The complete list of `dispatch` validations and their error texts (`lib.rs:1611-1646`); that `Kernel::new` refuses big-endian SPIR-V and push sizes not a multiple of 4.
* The full barrier after every command and the final `HOST_READ` barrier (`lib.rs:1556-1601`, `1746`).
* Profiling details: per-recorder 8192-query pool, at most 8191 timed commands, intervals include the barrier, the setting is sampled at `record()` time (`lib.rs:1455`, `1526-1544`, `1589`).
* `Error` display texts, in particular the special text for `VK_ERROR_DEVICE_LOST`.
* Auto traits: `Recorder` is `!Send`/`!Sync` (raw command-buffer pointer); `Context`, `Buffer`, `BufferSlice`, `Kernel` are `Send + Sync` (checked by compiling in a scratch crate).
* `Priority::High` refused with `VK_ERROR_NOT_PERMITTED` falls back to **no** priority (not `Medium`); observed on lorien (`info().priority == None`).

## 3. Open questions and suspected bugs

1. **Resources freed while the GPU may still use them after a timeout** (`lib.rs:1767-1772`, `1811-1827`). When `vkWaitForFences` returns `VK_TIMEOUT`, `submit` returns `Error::Timeout` and the consumed `Recorder` is dropped, destroying its fence and command pool while the command buffer is still pending. The caller then usually drops the buffers the work used; in `Context::upload`/`download` the staging buffer is dropped inside the call (`lib.rs:968-978`, `987-991`). Vulkan requires that pending command buffers' pools and referenced memory are not freed. The test `a_submission_past_the_timeout_marks_the_device_lost` (`tests/device.rs:63-79`) does exactly this with a 1 ns timeout and passes, but the work it abandons is a real 256 MiB copy that may still be running. Options: leak the recorder (and its buffers) on timeout, or `vkDeviceWaitIdle`/wait-forever before dropping. The crate doc's `unsafe` contract claims this cannot happen.
2. **`Drop for Shared` may block forever on a hung GPU** (`lib.rs:647-655`): `vkDeviceWaitIdle` has no timeout. After an `Error::Timeout`, dropping the last `Context`/`Buffer`/`Kernel` waits until the kernel driver resets the ring. The `bellows` binary avoids this by `std::process::exit(70)` (`crates/bellows/src/main.rs:272-275`), but library users who unwind will block. Also the return value of `vkDeviceWaitIdle` is ignored.
3. **Lost flag set only on two calls** (`lib.rs:1765`, `1771-1773`): `VK_ERROR_DEVICE_LOST` from `vkEndCommandBuffer` (`lib.rs:1749`), `vkGetQueryPoolResults` (`lib.rs:1786`), buffer allocation, kernel creation or `Context::record` is returned (and `is_fatal()` is true) but `Context::is_lost()` stays false. Callers polling `is_lost()` alone can miss a lost device.
4. **`VK_KHR_shader_bfloat16` and `VK_KHR_shader_integer_dot_product` are reported but not enabled** (`lib.rs:568-569` vs `773-794`). A kernel that uses bf16 or integer dot-product SPIR-V capabilities on the strength of `DeviceInfo::bfloat16`/`integer_dot` would be invalid on this device. No current kernel seems to rely on them (`bellows-kernels` checks only `float16` and `coop_f16`), and the `bellows devices` command only prints them. Either enable them or document them as "available, not enabled".
5. **Global priority: only `NOT_PERMITTED` falls back** (`lib.rs:832-837`). Some drivers return `VK_ERROR_INITIALIZATION_FAILED` for a priority the queue family does not support; then `Context::with_options` fails instead of falling back. The code does not query `VkQueueFamilyGlobalPriorityPropertiesKHR`. Not observed on RADV.
6. **Instance created per context and per `devices()` call** (`lib.rs:595`, `719`). Every `Context` owns its own `VkInstance` and `VkDevice`; two `Context::new` calls on one GPU give two devices whose buffers cannot be mixed. Intended (clones share), but `Context::new` does not say so.
7. **`check_range` is a public-facing bounds check, but `Recorder::copy` does not check overlap** (`lib.rs:1695-1706`): copying between overlapping ranges of the same buffer is undefined in Vulkan. Minor.
8. **No device-limit checks in `Kernel::new`** (`lib.rs:1305-1408`): `bindings` is not checked against `maxPerStageDescriptorStorageBuffers` or `maxPushDescriptors`; the driver's error (or validation-layer complaint) is the only signal. Buffer sizes are not checked against `maxMemoryAllocationSize` either.
9. **Profiling interval semantics** (`lib.rs:1580-1600`): the timestamp is written after the barrier at `BOTTOM_OF_PIPE`, so each command's time includes the barrier and the first command's time includes everything since the `TOP_OF_PIPE` stamp at `record()` time (the query-pool reset). Probably intended; worth stating in the doc comment of `take_profile`.
10. **`collect_profile` can turn a completed submission into an error** (`lib.rs:1774`, `1786-1800`): if `vkGetQueryPoolResults` fails or the profile mutex is poisoned, `submit` returns `Err` although the GPU work finished. Callers may retry work that already ran.
11. **`DeviceInfo::api_version` decoding** (`lib.rs:551-556`) uses `api_version >> 22` for the major version without masking out the variant bits (29-31). Harmless for variant 0 (every real driver), noted for completeness.
12. **Mutex poisoning handled inconsistently**: `set_profiling` ignores a poisoned mutex and returns `Ok` (`lib.rs:927-929`), `take_profile` returns an empty vector (`lib.rs:935`), `submit` returns `Usage("... poisoned")` (`lib.rs:1762`, `1800`).
13. *Could not determine*: whether the queue family chosen (first with the compute bit, `lib.rs:744-748`) should prefer a compute-only family on AMD for better coexistence with the desktop. The code always takes the first match (the graphics+compute family on RADV).
