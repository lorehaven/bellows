---
title: Usage
parent: bellows-vk
grand_parent: Crates
nav_order: 1
---

Worked examples, from listing devices to splitting long work and profiling. Each was run on lorien (7900 XTX, RADV) in a scratch crate; the outputs shown are from those runs. All snippets assume a function returning `Result<_, Box<dyn std::error::Error>>` or `bellows_vk::Result<_>`.

## 1. List the devices

Goal: see what the machine offers before opening one.

```rust
for d in bellows_vk::devices()? {
    println!("{}: {} discrete={} {} MiB push_descriptor={} coop_f16={:?}",
        d.index, d.name, d.discrete, d.device_local_bytes >> 20, d.push_descriptor, d.coop_f16);
}
```

```text
0: AMD Radeon RX 7900 XTX (RADV NAVI31) discrete=true 24560 MiB push_descriptor=true coop_f16=[[16, 16, 16]]
1: AMD Ryzen 9 9950X 16-Core Processor (RADV RAPHAEL_MENDOCINO) discrete=false 43475 MiB push_descriptor=true coop_f16=[]
```

`coop_fp8` lists the float8 (e4m3) matrix shapes the same way: empty on this RDNA3 card, `[[16, 16, 16]]` on an RDNA4 one (Radeon AI PRO R9700), where `Context::new` also enables `VK_EXT_shader_float8`.

Pitfalls:

* `devices()` creates and destroys its own Vulkan instance each call (about 14 ms in this run).
* `priority` is always `None` in this list; it is only filled in by `Context::info()`.
* The integrated GPU's "device-local" heap is system memory, and its size moves with free RAM.

## 2. Open a device

Goal: open the GPU with the defaults, or a specific one.

```rust
use bellows_vk::{Context, ContextOptions, Priority};

let ctx = Context::new(None)?;                      // BELLOWS_DEVICE, else first discrete GPU
println!("{:?}", ctx);                              // Context { device: "AMD Radeon RX 7900 XTX (RADV NAVI31)" }

let other = Context::with_options(ContextOptions {
    device: Some(0),
    priority: Priority::High,
    timeout: std::time::Duration::from_secs(10),
})?;
println!("{:?}", other.info().priority);            // None: High needs privileges, the device was made without it
```

Pitfalls:

* `Context::new(Some(99))` fails with `no usable Vulkan device: device 99 of 2`. A `BELLOWS_DEVICE` that is not a number is ignored without a warning.
* Opening the same GPU twice gives two independent devices; buffers of one cannot be used by recorders of the other (`buffer belongs to another device`). Clone a `Context` to share it instead.
* `Priority::High` usually needs privileges; when the driver refuses (`VK_ERROR_NOT_PERMITTED`, or `VK_ERROR_INITIALIZATION_FAILED` on some drivers) the device is created without any global priority (not with `Medium`), silently. Check `info().priority`.

## 3. Upload, download and fill

Goal: move bytes in and out of device memory.

```rust
use bellows_vk::{Context, MemoryKind};

let ctx = Context::new(None)?;
let data: Vec<u8> = (0..1_000_003u32).map(|i| (i * 7 % 251) as u8).collect();
let buf = ctx.buffer_from(&data)?;                       // MemoryKind::Device, staged upload
assert!(buf.size() >= data.len() as u64);                // 1_000_004: rounded up to 4
assert_eq!(ctx.download(&buf, 0, data.len() as u64)?, data);
assert_eq!(ctx.download(&buf, 1000, 10)?, &data[1000..1010]);

let a = ctx.buffer(64, MemoryKind::Device)?;
let b = ctx.buffer(64, MemoryKind::Readback)?;
let mut rec = ctx.record()?;
rec.fill(a.all(), 0xdead_beef)?;
rec.copy(a.slice(0, 32)?, b.slice(32, 32)?)?;
rec.fill(b.slice(0, 32)?, 0x0102_0304)?;
rec.submit()?;
let out = ctx.download(&b, 0, 64)?;                       // Readback: read from the mapping
assert_eq!(&out[..4], &0x0102_0304u32.to_le_bytes());
assert_eq!(&out[32..36], &0xdead_beefu32.to_le_bytes());
```

(From `tests/device.rs`.)

Pitfalls:

* `upload` and `download` on a `Device` buffer are synchronous: each allocates a staging buffer and waits for a submission. Uploads go in 64 MiB chunks, one submission each. For repeated small transfers keep an `Upload` or `Readback` buffer and copy with a recorder.
* `download(&buf, off, 0)` on a `Device` buffer is an error (`empty buffer slice`); on a mapped buffer it returns an empty vector.
* `buf.size()` is the rounded size. `buf.all()` covers the padding too, whose contents are undefined.

## 4. Run a compute kernel

Goal: run a SPIR-V kernel and check it against the CPU reference. This uses the `silu_mul` kernel of bellows-kernels (`crates/bellows-kernels/glsl/silu_mul.comp`, compiled to `spv/silu_mul.spv`): binding 0 is the fused `gate|up` input, binding 1 the output, and the push constants are `uint rows; uint inter;` (8 bytes); the local size is 256.

```rust
use bellows_core::{bytes_f32, f32_bytes, ops, u32_bytes};
use bellows_vk::{Context, MemoryKind};

let ctx = Context::new(None)?;
let spirv = std::fs::read("crates/bellows-kernels/spv/silu_mul.spv")?;
let kernel = ctx.kernel("silu_mul", &spirv, 2, 8, &[])?;          // 2 bindings, 8 push bytes, no spec constants

let (rows, inter) = (3u32, 1000u32);
let gu: Vec<f32> = (0..rows * inter * 2).map(|i| (i % 17) as f32 * 0.25 - 2.0).collect();
let input = ctx.buffer_from(&f32_bytes(&gu))?;
let output = ctx.buffer(u64::from(rows * inter) * 4, MemoryKind::Device)?;

let mut rec = ctx.record()?;
rec.dispatch(&kernel, &[input.all(), output.all()], &u32_bytes(&[rows, inter]), [inter.div_ceil(256), rows, 1])?;
rec.submit()?;

let got = bytes_f32(&ctx.download(&output, 0, output.size())?);
let want = ops::silu_mul(&gu, inter as usize);
println!("max abs diff {}", ops::max_abs_diff(&got, &want));      // max abs diff 0.00000011920929
```

Pitfalls:

* The number of slices must equal the kernel's `bindings` and the push bytes must equal its `push_size` exactly; both are checked (`silu_mul: 1 buffers for 2 bindings`, `silu_mul: 4 push bytes, expected 8`).
* Workgroup counts of 0 are refused (`silu_mul: [0, 1, 1] workgroups`): guard empty batches yourself.
* A slice bound to a kernel must start at a multiple of `info().storage_offset_alignment` (`silu_mul: unaligned slice offset 2`). On RADV the alignment is 4.
* Write push constants little-endian and laid out as the shader's `push_constant` block (std430-like: 4-byte scalars, no implicit padding between `uint`s).
* Kernels are compiled at `Context::kernel`, which can take noticeable time for large shaders; build them once at start-up.

## 5. Read results on the CPU without copies

Goal: get `f32` results into a `Vec<f32>` directly.

```rust
let host = ctx.buffer(u64::from(rows * inter) * 4, MemoryKind::Readback)?;
let mut rec = ctx.record()?;
rec.copy(output.all(), host.all())?;
rec.submit()?;                                   // the final barrier makes the writes host-visible
let values = host.read_f32(0, (rows * inter) as usize)?;
```

(Continues example 4.) `read_f32` works on `Upload` and `Readback` buffers; on a `Device` buffer it fails with `buffer is not host-visible`. Allocating the readback buffer once and reusing it avoids the per-call staging allocation of `download`; bellows-model reads its logits this way.

## 6. Split long work with `resubmit`

Goal: keep each submission short enough for the driver's hang detection (amdgpu resets a ring after a few seconds) and for `ContextOptions::timeout`.

```rust
let acc = ctx.buffer(16, MemoryKind::Device)?;
let mut rec = ctx.record()?;
for i in 0..10u32 {
    rec.fill(acc.all(), i)?;
    if rec.len() >= 4 {
        rec = rec.resubmit()?;
    }
}
rec.submit()?;
assert_eq!(ctx.download(&acc, 0, 4)?, 9u32.to_le_bytes());
```

`resubmit` waits for the work so far, then starts a fresh command buffer with a full barrier, so later commands see earlier results. Choose the split by expected GPU time, not by command count; bellows-model splits its prefill by rows times layers.

## 7. Check memory before allocating

Goal: refuse work that will not fit, counting what other processes (the desktop, another model) hold.

```rust
let need: u64 = 8 << 30;
match ctx.memory_budget() {
    Some(b) if b.available() < need => {
        return Err(format!("need {} GiB, {} GiB free (others hold {} GiB)",
            need >> 30, b.available() >> 30, (b.heap - b.budget) >> 30).into());
    }
    Some(_) => {}
    None => { /* no VK_EXT_memory_budget: fall back to info().device_local_bytes - allocated_bytes() */ }
}
println!("this context holds {} bytes in device buffers", ctx.allocated_bytes());
```

Pitfalls:

* `budget` already has other processes' usage subtracted; `heap - budget` is an estimate of what others hold plus the driver's reserve, not an exact figure.
* `allocated_bytes` counts only `Device` buffers of this context, at the driver's allocation sizes; `memory_budget().usage` counts everything the process holds on the heap.
* The budget changes from moment to moment; an allocation can still fail with `vkAllocateMemory failed with VkResult -2` after a check.

## 8. Handle a hung or lost GPU

Goal: notice a hang and exit, as the bellows server does.

```rust
use bellows_vk::{Context, ContextOptions, Error, MemoryKind};

let ctx = Context::with_options(ContextOptions {
    timeout: std::time::Duration::from_nanos(1),          // absurdly short, to force the timeout
    ..ContextOptions::default()
})?;
let data = vec![7u8; 256 << 20];
let buf = ctx.buffer(data.len() as u64, MemoryKind::Device)?;
let err = ctx.upload(&buf, 0, &data).unwrap_err();
assert!(matches!(err, Error::Timeout(_)));
assert!(err.is_fatal());
assert!(ctx.is_lost());
```

(From `tests/device.rs`.) After a fatal error the context stays marked lost; the intended reaction is to stop using the GPU and exit so a supervisor restarts the process (the server exits with code 70). Pitfall: after a timeout the GPU may still be running the timed-out work while the recorder's resources are freed; see [Internals](internals.md#lifetimes-and-hazards).

## 9. Profile kernels

Goal: GPU time per kernel name.

```rust
ctx.set_profiling(true)?;                  // fails if the queue has no timestamps
let mut rec = ctx.record()?;               // recorders created from now on are timed
rec.fill(b.all(), 1)?;
rec.fill(b.all(), 2)?;
rec.submit()?;
ctx.set_profiling(false)?;
for k in ctx.take_profile() {              // most expensive first; clears the totals
    println!("{:>12} {:>6} calls {:?}", k.name, k.count, k.total);
}
```

```text
        fill      2 calls 4.32µs
```

Pitfalls:

* Each timed command's time includes the barrier recorded after it, and for the first command, the time from the start of the command buffer.
* Only the first 8191 commands of one command buffer are timed; later ones are not counted.
* Profiling is per context (shared by clones); two threads profiling at once mix their numbers.
