//! Times the GGUF matvec at decode-sized row counts on the 27B's shapes:
//! `cargo run --release -p bellows-kernels --example gguf_matvec_bench [type ...]`
//! (ggml type ids; default 18 = `IQ3_XXS`, 16 = `IQ2_XXS`, 23 = `IQ4_XS`, 14 = `Q6_K`). The weights are
//! random bytes: the timing does not depend on the values.

use bellows_kernels::{Kernels, MatmulKind, WeightFormat, WeightRef};
use bellows_vk::{Context, MemoryKind};

fn main() {
    let ctx = Context::new(None).unwrap();
    let mut k = Kernels::new(&ctx).unwrap();
    let types: Vec<u32> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let types = if types.is_empty() {
        vec![18, 16, 23, 14]
    } else {
        types
    };
    k.prepare_gguf(&types, false).unwrap();
    ctx.set_profiling(true).unwrap();
    // (n, k) of Qwen3.8-27B: gate|up, down, linear-attention projection.
    let shapes = [(34816u32, 5120u32), (5120, 17408), (16448, 5120)];
    let rows = [1u32, 2, 3, 4, 5, 6, 8];
    let x = ctx.buffer(4 * 8 * 17408, MemoryKind::Device).unwrap();
    let y = ctx.buffer(4 * 8 * 34816, MemoryKind::Device).unwrap();
    println!(
        "{:>4} {:>6} {:>6} {:>3} {:>9} {:>8} {:>10}",
        "type", "n", "k", "m", "us", "GB/s", "us/row"
    );
    for &ty in &types {
        let (qk, slot) = bellows_kernels::GGUF_TYPES
            .iter()
            .find(|t| t.0 == ty)
            .map(|t| (t.1, t.2))
            .expect("type");
        for (n, kk) in shapes {
            let wbytes = u64::from(n) * u64::from(kk / qk) * u64::from(slot);
            let copies = (512u64 << 20).div_ceil(wbytes).clamp(1, 20) as usize;
            let mut seed = 0x1234_5678_9abc_def0u64;
            let ws: Vec<_> = (0..copies)
                .map(|_| {
                    let bytes: Vec<u8> = (0..wbytes)
                        .map(|_| {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            // Keep f16 scales finite: no exponent of all ones.
                            (seed as u8) & 0x7b
                        })
                        .collect();
                    ctx.buffer_from(&bytes).unwrap()
                })
                .collect();
            let mut one = 0.0;
            // The first pass warms the clocks and caches; only the second is printed.
            for (pass, m) in std::iter::once(1).chain(rows).enumerate() {
                let reps = 40usize;
                let mut rec = ctx.record().unwrap();
                for i in 0..reps {
                    let w = WeightRef {
                        data: ws[i % copies].all(),
                        scales: None,
                        format: WeightFormat::Gguf { ty },
                        bias: None,
                    };
                    k.matmul_with(
                        MatmulKind::Matvec,
                        &mut rec,
                        x.all(),
                        w,
                        y.all(),
                        m,
                        n,
                        kk,
                        false,
                    )
                    .unwrap();
                }
                rec.submit().unwrap();
                let t = ctx
                    .take_profile()
                    .iter()
                    .map(|p| p.total.as_secs_f64())
                    .sum::<f64>()
                    / reps as f64;
                if pass == 0 {
                    continue;
                }
                if m == 1 {
                    one = t;
                }
                println!(
                    "{ty:>4} {n:>6} {kk:>6} {m:>3} {:>9.1} {:>8.0} {:>10.2}",
                    t * 1e6,
                    wbytes as f64 / t / 1e9,
                    t / one
                );
            }
        }
    }
}
