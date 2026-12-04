//! Times the matmul kernels on model-sized shapes with GPU timestamps:
//! `cargo run --release -p bellows-kernels --example matmul_bench [kind]`.

use bellows_kernels::{Kernels, MatmulKind};
use bellows_vk::{Context, MemoryKind};

fn main() {
    let ctx = Context::new(None).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    ctx.set_profiling(true).unwrap();
    let only = std::env::args().nth(1);
    // (n, k): Qwen3-1.7B q, kv, o, gate_up, down, lm_head; Qwen3-8B gate_up/down.
    let shapes = [
        (2048, 2048),
        (1024, 2048),
        (12288, 2048),
        (2048, 6144),
        (151_936, 2048),
        (24576, 4096),
        (4096, 12288),
    ];
    let rows = [1, 2, 4, 8, 16, 32, 64, 256, 1024];
    let kinds = [MatmulKind::Matvec, MatmulKind::Coop];
    let x = ctx.buffer(4 * 1024 * 12288, MemoryKind::Device).unwrap();
    let y = ctx.buffer(4 * 1024 * 151_936, MemoryKind::Device).unwrap();
    println!(
        "{:>7} {:>6} {:>5} {:>8} {:>9} {:>8} {:>8}",
        "n", "k", "m", "kernel", "us", "GB/s", "TFLOP/s"
    );
    for (n, kk) in shapes {
        // Enough copies of the weight to defeat the 96 MiB last-level cache, used in turn.
        let wbytes = u64::from(n) * u64::from(kk) * 2;
        let copies = (512u64 << 20).div_ceil(wbytes).clamp(1, 20) as usize;
        let ws: Vec<_> = (0..copies)
            .map(|_| ctx.buffer(wbytes, MemoryKind::Device).unwrap())
            .collect();
        for m in rows {
            for kind in kinds {
                if only
                    .as_deref()
                    .is_some_and(|o| !format!("{kind:?}").eq_ignore_ascii_case(o))
                {
                    continue;
                }
                if kind == MatmulKind::Coop && !k.has_coop() || kind == MatmulKind::Matvec && m > 64
                {
                    continue;
                }
                let reps = 20usize;
                let mut rec = ctx.record().unwrap();
                for i in 0..reps {
                    let w = &ws[i % copies];
                    k.matmul_with(kind, &mut rec, x.all(), w.all(), y.all(), m, n, kk, false)
                        .unwrap();
                }
                rec.submit().unwrap();
                let prof = ctx.take_profile();
                let t = prof.iter().map(|p| p.total.as_secs_f64()).sum::<f64>() / reps as f64;
                let bytes =
                    f64::from(n) * f64::from(kk) * 2.0 + f64::from(m) * f64::from(kk + n) * 4.0;
                let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(kk);
                println!(
                    "{n:>7} {kk:>6} {m:>5} {:>8} {:>9.1} {:>8.0} {:>8.2}",
                    format!("{kind:?}"),
                    t * 1e6,
                    bytes / t / 1e9,
                    flops / t / 1e12
                );
            }
        }
    }
}
