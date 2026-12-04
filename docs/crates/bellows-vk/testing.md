---
title: Testing
parent: bellows-vk
grand_parent: Crates
nav_order: 6
---

## The crate's own tests

All tests run against a real Vulkan device; there is no mock driver and no unit test in `src/`. One integration test file, `crates/bellows-vk/tests/device.rs`, default libtest harness:

```bash
cargo test -p bellows-vk
BELLOWS_SKIP_GPU=1 cargo test -p bellows-vk     # on a machine without a GPU: every test returns at once
```

Result at the time of writing on lorien (7900 XTX, RADV): 6 tests, all passing, in 0.07 s.

| Test | What it checks |
|---|---|
| `lists_devices` | `devices()` returns at least one device; each has a name and `max_push_constants >= 128` |
| `upload_and_download_round_trip` | 1 000 003 bytes through `buffer_from` and `download` (an odd length, so the rounding to 4 is exercised); a partial download at offset 1000 |
| `fill_and_copy` | `fill`, `copy` into a `Readback` buffer, `fill` of part of it; `Recorder::len`; command order is respected; a copy between overlapping ranges of one buffer is refused and one between disjoint ranges runs; a kernel with 33 bindings is refused |
| `rejects_out_of_range_and_bad_spirv` | `slice` past the end, an empty slice, an `upload` past the end, and 64 zero bytes as SPIR-V all fail |
| `a_submission_past_the_timeout_marks_the_device_lost` | a 256 MiB upload with a 1 ns timeout gives `Error::Timeout`, `is_fatal()`, and `is_lost()` |
| `the_memory_budget_counts_our_buffers` | `budget <= heap`, and a 512 MiB device buffer raises `usage` by at least 500 MiB (skipped without `VK_EXT_memory_budget`) |

`BELLOWS_SKIP_GPU` is read by the tests only; the library ignores it. Without it and without a device, the tests fail (most with the panic message `a Vulkan device: ...`; `lists_devices` on `unwrap()`).

The `a_submission_past_the_timeout_marks_the_device_lost` test can leave its timed-out copy running on the GPU while the recorder and staging buffer are freed (see [Internals](internals.md#lifetimes-and-hazards)); the context's drop waits for the device to go idle.

Not covered by the crate's tests: `Recorder::dispatch` and `Context::kernel` with real SPIR-V (covered indirectly by every kernel test in [bellows-kernels](../bellows-kernels/index.md)), `resubmit`, profiling (`set_profiling`, `take_profile`; exercised by the bellows-kernels benchmark examples), `read_f32`, `BufferSlice::prefix`/`suffix`, `allocated_bytes`, the priority fallback, `BELLOWS_DEVICE`, `BELLOWS_VULKAN_LIBRARY`, cross-device checks, and every `dispatch` validation error.

The example `examples/latency_probe.rs [SECONDS]` measures what bellows does to a desktop: run it while bellows works and compare the waits with an idle run (results in [Configuration](configuration.md)).

The example `examples/budget.rs` is a manual check of device selection, the granted priority and the budget:

```bash
cargo run --release -p bellows-vk --example budget
```

## Testing code built on the crate

* **Guard GPU tests** the same way the crate does, so CI machines without a GPU can run the rest:

```rust
fn context() -> Option<bellows_vk::Context> {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return None;
    }
    Some(bellows_vk::Context::new(None).expect("a Vulkan device"))
}

#[test]
fn my_kernel_matches_the_reference() {
    let Some(ctx) = context() else { return };
    // upload inputs, dispatch, download, compare with bellows_core::ops
    let _ = ctx;
}
```

* **Compare with the CPU reference** in [bellows-core](../bellows-core/index.md): `bellows_core::ops::max_abs_diff` with a tolerance suited to the kernel's storage precision.
* **Choose a device** with `BELLOWS_DEVICE=<index>` when a machine has several (lorien lists its integrated GPU as device 1).
* **Tests run in parallel threads** by default. Each test opening its own `Context` gets its own Vulkan device, which is safe but costs a few milliseconds per test (about 6 ms on lorien) and VRAM per context. Share one context through a `std::sync::OnceLock<Context>` if that matters; `Context` is `Sync`.
* **Timeouts in tests**: a short `ContextOptions::timeout` is the way to test hang handling, as the crate's own test does. Use a fresh context for it, because the context stays lost afterwards.
