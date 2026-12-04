---
title: Configuration
parent: bellows-vk
grand_parent: Crates
nav_order: 3
---

The crate reads two environment variables and takes one options struct. There are no config files and no features.

## Environment variables

| Variable | Read by | Type | Default | Meaning |
|---|---|---|---|---|
| `BELLOWS_VULKAN_LIBRARY` | `devices`, `Context::new`, `Context::with_options` (every instance creation) | path or file name | unset | Tried first with `dlopen(..., RTLD_NOW)`, before `libvulkan.so.1` and `libvulkan.so`. If it cannot be opened, the default names are still tried. A value with an interior NUL byte is skipped. |
| `BELLOWS_QUEUE` | `Context::new`, `Context::with_options` | `compute` or `graphics` | unset | Overrides `ContextOptions::queue`. Any other value is ignored. |
| `BELLOWS_DEVICE` | `Context::new`, `Context::with_options` | `usize` | unset | Device index used when `ContextOptions::device` is `None`. Ignored silently when it does not parse as `usize`. An index past the end is an error: `NoDevice("device {i} of {n}")`. `devices()` ignores it. |

All are read with `std::env::var` at each call, not cached.

Used by the crate's tests only (not by the library): `BELLOWS_SKIP_GPU` (any value) makes the tests in `tests/device.rs` return early; see [Testing](testing.md).

When `BELLOWS_VULKAN_LIBRARY` names a library that opens but does not export `vkGetInstanceProcAddr`, the result is `Error::Missing("vkGetInstanceProcAddr")` and the default names are **not** tried. When no name opens, the error is `Library("tried {names joined by \", \"}")`, for example:

```text
cannot open the Vulkan library: tried /opt/vk/libvulkan.so.1, libvulkan.so.1, libvulkan.so
```

The standard Vulkan loader variables (`VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_LOADER_DEBUG`, ...) and Mesa's (`RADV_DEBUG`, `RADV_PERFTEST`, `MESA_VK_DEVICE_SELECT`, ...) act inside the loader and driver as usual; the crate does not read or set them. *Unverified:* that `MESA_VK_DEVICE_SELECT` changes the enumeration order the crate's indices refer to was not tested.

## `ContextOptions`

```rust
pub struct ContextOptions {
    pub device: Option<usize>,
    pub priority: Priority,
    pub timeout: std::time::Duration,
}
```

| Field | Default | Valid range | Effect |
|---|---|---|---|
| `device` | `None` | `0..devices().len()` | Explicit device index; takes precedence over `BELLOWS_DEVICE`. `None`: `BELLOWS_DEVICE`, else first discrete GPU, else first integrated GPU, else 0. |
| `priority` | `Priority::Low` | `Low`, `Medium`, `High` | Global queue priority request (`VK_KHR_global_priority`, else `VK_EXT_global_priority`). Refused (any error from the attempt, typically `VK_ERROR_NOT_PERMITTED`, or `VK_ERROR_INITIALIZATION_FAILED` on drivers that cannot give the priority): created without a priority. No extension: ignored. |
| `queue` | `QueueKind::Compute` | `Compute`, `Graphics` | `Compute`: a compute-only queue family (AMD's async compute queues) when the device has one, else the first family with compute. `Graphics`: the first family with graphics and compute, where the desktop renders. On lorien (7900 XTX, RADV) the example `latency_probe` (a 4 KiB fill every 4 ms on the graphics queue at default priority, as a desktop client) measured, during a `bellows bench` of Qwen3.5-9B IQ4_XS (2048-token prompts, batch 1 and 8): idle p50 0.45 / p99 0.50 / max 1.0 ms; bellows on the compute-only queue p99 0.50 / max 1.4 ms, no wait over 16.7 ms; bellows on the graphics queue p99 41.5 / max 79.6 ms, 212 waits over 16.7 ms in 15 s (dropped desktop frames; longer submissions of bigger models reached the driver's ring timeout and a graphics ring reset). Bellows' own throughput was the same on both queues. |
| `timeout` | 60 s | any `Duration`; values above `u64::MAX` ns saturate | Longest wait for one submission's fence. On expiry: `Error::Timeout`, context marked lost. |

`Context::new(index)` is `with_options` with `device: index` and the other defaults.

The bellows command line maps its flags onto these (`crates/bellows/src/main.rs`, around line 251): `--gpu-priority low|medium|high` onto `priority`, `--gpu-timeout <seconds>` onto `timeout` (0 is refused there with `--gpu-timeout must be at least 1 second`).

## Runtime switches on a context

| Call | Default | Effect |
|---|---|---|
| `Context::set_profiling(bool)` | off | Recorders created while on get a timestamp query pool and time each command. |
