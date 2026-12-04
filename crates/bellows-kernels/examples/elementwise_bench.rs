//! Times the small per-token kernels (`silu_mul`, rmsnorm) at decode and prefill row counts with
//! GPU timestamps: `cargo run --release -p bellows-kernels --example elementwise_bench`.

use bellows_kernels::Kernels;
use bellows_vk::{Context, MemoryKind};

fn main() {
    let ctx = Context::new(None).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    ctx.set_profiling(true).unwrap();
    let inter = 12288u32;
    let gu = ctx
        .buffer(4 * 8192 * 2 * u64::from(inter), MemoryKind::Device)
        .unwrap();
    let out = ctx
        .buffer(4 * 8192 * u64::from(inter), MemoryKind::Device)
        .unwrap();
    println!("{:>6} {:>9} {:>8}", "rows", "us", "GB/s");
    for rows in [1u32, 8, 64, 512, 2048] {
        let reps = 50usize;
        let mut rec = ctx.record().unwrap();
        for _ in 0..reps {
            k.silu_mul(&mut rec, gu.all(), out.all(), rows, inter)
                .unwrap();
        }
        rec.submit().unwrap();
        let prof = ctx.take_profile();
        let t = prof.iter().map(|p| p.total.as_secs_f64()).sum::<f64>() / reps as f64;
        let bytes = f64::from(rows) * f64::from(inter) * 12.0;
        println!(
            "{rows:>6} {:>9.1} {:>8.0}   silu_mul",
            t * 1e6,
            bytes / t / 1e9
        );
    }
}
