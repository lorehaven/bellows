---
title: bellows-vk
parent: Crates
nav_order: 9
has_children: true
permalink: /crates/bellows-vk/
---

`bellows-vk` (crate `bellows_vk`) is the minimal Vulkan compute layer under bellows: it opens the Vulkan loader at run time, picks one device with one compute queue, and exposes device memory, compute pipelines built from SPIR-V, and command buffers of dispatches, copies and fills behind a safe API. It replaces `ash`/`wgpu` (and, for the engine as a whole, ROCm/HIP): the Vulkan declarations it needs are written by hand in a private `ffi` module. It is the crate of the workspace that contains `unsafe` code (the only other is one call in [bellows-core](../bellows-core/api-cpu.md#the-one-unsafe-call)); every other crate reaches the GPU through the types here, mostly via [bellows-kernels](../bellows-kernels/index.md).

* Version: `0.4.0`. Edition 2024. MSRV (`rust-version`) 1.90. License MIT. Version from the crate's `Cargo.toml`, the rest from the workspace.
* No features. No dependencies, no dev-dependencies. At run time it needs `libvulkan.so.1` (the Vulkan loader) and a driver with `VK_KHR_push_descriptor`; it is developed and tested on Mesa's RADV.
* Linux only in practice: the loader is opened with `dlopen`/`dlsym` from the C library, by the file names `libvulkan.so.1` / `libvulkan.so`.
* Synchronous: every submission is waited for before `submit` returns. There are no semaphores, events or timeline values in the API.

## The `unsafe` exception

The workspace sets `unsafe_code = "forbid"` in `[workspace.lints.rust]`, and every other crate except bellows-core (which denies it and allows one call) inherits it with `[lints] workspace = true`. `bellows-vk` does **not** inherit the workspace lints; its `Cargo.toml` declares its own:

```toml
[lints.rust]
unsafe_code = "allow"
unsafe_op_in_unsafe_fn = "deny"
missing_debug_implementations = "deny"

[lints.clippy]
all = { level = "deny", priority = -1 }
pedantic = { level = "warn", priority = -1 }
missing_errors_doc = "allow"
missing_panics_doc = "allow"
undocumented_unsafe_blocks = "deny"
# Entry points are cast to the type of the struct field they are stored in (see `load!`).
missing_transmute_annotations = "allow"
must_use_candidate = "allow"
cast_possible_truncation = "allow"
```

`undocumented_unsafe_blocks = "deny"` makes every `unsafe` block carry a `// SAFETY:` comment. The public API has no `unsafe fn` and no `unsafe trait`; all `unsafe` is inside the crate (FFI calls, `transmute` of loaded entry points, copies into mapped memory, and `unsafe impl Send/Sync` for `Buffer` and the private shared device state). The contract the crate keeps is on the [Internals](internals.md#the-unsafe-contract) page.

Compared with the workspace list, the crate adds `unsafe_op_in_unsafe_fn = "deny"`, `undocumented_unsafe_blocks = "deny"` and `missing_transmute_annotations = "allow"`, and does not allow `cast_precision_loss`, `cast_sign_loss`, `cast_possible_wrap`, `similar_names` and `many_single_char_names`, which therefore stay at pedantic's warn level here.

## Install

```toml
[dependencies]
bellows-vk = { version = "0.1", registry = "ennor" }   # in the workspace: { workspace = true }
```

## Dependencies

None at build time: only `std` (`std::ffi`, `std::sync`). The `ffi` module declares `dlopen` and `dlsym` in an `unsafe extern "C"` block and relies on the C library exporting them (the `ffi` comment names glibc 2.34 and later; the workspace `Dockerfile` links the binary dynamically against musl, which exports them too). A fully static binary cannot use it. This follows the workspace policy: bellows crates depend on `std` and quench crates only (plus `tokio` in the server).

At run time:

| Needed | Why |
|---|---|
| Vulkan loader `libvulkan.so.1` (or `libvulkan.so`, or the file named by `BELLOWS_VULKAN_LIBRARY`) | entry point `vkGetInstanceProcAddr` |
| An ICD with Vulkan 1.1 core entry points (`vkGetPhysicalDeviceFeatures2`, `...Properties2`, `...MemoryProperties2`) | the instance asks for API 1.2 and loads these unconditionally |
| `VK_KHR_push_descriptor` on the device | required; `Context::new` fails with `Error::NoDevice` without it |
| Optional: `VK_EXT_memory_budget`, `VK_KHR_global_priority` / `VK_EXT_global_priority`, `VK_KHR_cooperative_matrix` | enabled when present |

## Where to go next

* [Usage](usage.md): worked examples from listing devices to profiling.
* [API reference](api.md): every public item.
* [Configuration](configuration.md): environment variables and `ContextOptions`.
* [Errors](errors.md): what fails, when, and which errors are fatal.
* [Internals](internals.md): loader, device selection, memory, barriers, priority, hang handling, profiling.
* [Testing](testing.md)
* The kernels that run on it: [bellows-kernels](../bellows-kernels/index.md). The CPU reference they are compared with: [bellows-core](../bellows-core/index.md). The crate overview: [Crates](../index.md).

## Minimal example

The crate's example `crates/bellows-vk/examples/budget.rs`, complete:

```rust
//! Prints the device, its queue priority and the live memory budget.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = bellows_vk::Context::with_options(bellows_vk::ContextOptions::default())?;
    let i = ctx.info();
    println!("{} priority {:?} memory_budget ext {}", i.name, i.priority, i.memory_budget);
    if let Some(b) = ctx.memory_budget() {
        let g = |v: u64| v as f64 / f64::from(1u32 << 30);
        println!("heap {:.2} GiB, budget {:.2} GiB, used by us {:.2} GiB, available {:.2} GiB", g(b.heap), g(b.budget), g(b.usage), g(b.available()));
    }
    Ok(())
}
```

```bash
cargo run --release -p bellows-vk --example budget
```

Output on lorien (7900 XTX, RADV, desktop running):

```text
AMD Radeon RX 7900 XTX (RADV NAVI31) priority Some(Low) memory_budget ext true
heap 23.98 GiB, budget 21.17 GiB, used by us 0.00 GiB, available 21.17 GiB
```
