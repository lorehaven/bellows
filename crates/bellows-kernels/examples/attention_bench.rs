//! Times decode attention (paged, split across workgroups) on a model-like shape:
//! `cargo run --release -p bellows-kernels --example attention_bench [rows] [keys]`.

use bellows_kernels::{AttentionShape, Kernels, KvFormat};
use bellows_vk::{Context, MemoryKind};

fn main() {
    let ctx = Context::new(None).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    let mut args = std::env::args().skip(1).map(|a| a.parse::<u32>().unwrap());
    let rows = args.next().unwrap_or(8);
    let keys = args.next().unwrap_or(2048);
    let (hq, hkv, dim, bs) = (16u32, 8u32, 128u32, 16u32);
    let blocks_per_seq = keys.div_ceil(bs);
    for kv in [KvFormat::F16, KvFormat::Fp8] {
        let pool = u64::from(rows * blocks_per_seq * bs * hkv * dim) * kv.bytes();
        let kp = ctx.buffer(pool, MemoryKind::Device).unwrap();
        let vp = ctx.buffer(pool, MemoryKind::Device).unwrap();
        let mut rec = ctx.record().unwrap();
        rec.fill(kp.all(), 0x3c00_3c00).unwrap();
        rec.fill(vp.all(), 0x3c00_3c00).unwrap();
        rec.submit().unwrap();
        let q = ctx
            .buffer(u64::from(rows * hq * dim) * 4, MemoryKind::Device)
            .unwrap();
        let out = ctx
            .buffer(u64::from(rows * hq * dim) * 4, MemoryKind::Device)
            .unwrap();
        let info: Vec<u32> = (0..rows).flat_map(|r| [r, keys - 1]).collect();
        let tables: Vec<u32> = (0..rows * blocks_per_seq).collect();
        let binfo = ctx.buffer_from(&bellows_core::u32_bytes(&info)).unwrap();
        let btables = ctx.buffer_from(&bellows_core::u32_bytes(&tables)).unwrap();
        let scratch = ctx
            .buffer(
                bellows_kernels::attention_scratch_bytes(hq, dim),
                MemoryKind::Device,
            )
            .unwrap();
        let shape = AttentionShape {
            rows,
            hq,
            hkv,
            dim,
            block_size: bs,
            max_blocks: blocks_per_seq,
            scale: 0.1,
            max_keys: keys,
            kv,
        };
        ctx.set_profiling(true).unwrap();
        let reps = 20;
        let mut rec = ctx.record().unwrap();
        for _ in 0..reps {
            k.paged_attention(
                &mut rec,
                q.all(),
                kp.all(),
                vp.all(),
                out.all(),
                binfo.all(),
                btables.all(),
                None,
                Some(scratch.all()),
                shape,
            )
            .unwrap();
        }
        rec.submit().unwrap();
        ctx.set_profiling(false).unwrap();
        let prof = ctx.take_profile();
        let bytes = 2.0 * f64::from(rows * keys * hkv * dim) * kv.bytes() as f64;
        for p in prof {
            let us = p.total.as_secs_f64() * 1e6 / f64::from(reps);
            println!(
                "{kv:?} rows {rows} keys {keys}: {:<20} {us:8.1} us  {:6.0} GB/s",
                p.name,
                if p.name.starts_with("paged") {
                    bytes / us / 1e3
                } else {
                    0.0
                }
            );
        }
    }
}
