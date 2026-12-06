//! Times the mixture-of-experts matmul at decode-sized batches on Qwen3.5-35B-A3B's shapes
//! (256 experts, top 8, hidden 2048, expert width 512): gate|up in `Q4_K`, down in `Q6_K`,
//! as the `Q4_K_M` file (or both int4 in groups of 32, with the argument `int4`).
//! `cargo run --release -p bellows-kernels --example moe_bench [int4]`.
//! The weights are random bytes and every repetition routes differently (random router
//! logits), so the experts read change as they would from token to token.

use bellows_kernels::{Kernels, MoeShape, WeightFormat, WeightRef};
use bellows_vk::{Buffer, Context, MemoryKind};

const EXPERTS: u32 = 256;
const TOP_K: u32 = 8;
const HIDDEN: u32 = 2048;
const INTER: u32 = 512;
const ROUTINGS: usize = 16;

fn random_bytes(n: u64, seed: &mut u64, mask: u8) -> Vec<u8> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed as u8) & mask
        })
        .collect()
}

/// Every expert's stacked weight, random, for each matrix `(name, ggml type or 0 for int4, n, k)`:
/// the data and, for int4, the scales.
fn weights(
    ctx: &Context,
    mats: &[(&str, u32, u32, u32)],
    seed: &mut u64,
) -> Vec<(Buffer, Option<Buffer>)> {
    mats.iter()
        .map(|&(_, ty, n, kk)| {
            if ty == 0 {
                let en = u64::from(EXPERTS * n);
                let data = random_bytes(en * u64::from(kk) / 2, seed, 0xff);
                // packHalf2x16(scale 0.01, zero 8) per group of 32.
                let word = 0x4800_211fu32.to_le_bytes();
                let scales: Vec<u8> = (0..en * u64::from(kk) / 32).flat_map(|_| word).collect();
                return (
                    ctx.buffer_from(&data).unwrap(),
                    Some(ctx.buffer_from(&scales).unwrap()),
                );
            }
            let (qk, slot) = bellows_kernels::GGUF_TYPES
                .iter()
                .find(|t| t.0 == ty)
                .map(|t| (t.1, t.2))
                .expect("type");
            let bytes = u64::from(EXPERTS * n) * u64::from(kk / qk) * u64::from(slot);
            // Keep f16 scales finite: no exponent of all ones.
            (
                ctx.buffer_from(&random_bytes(bytes, seed, 0x7b)).unwrap(),
                None,
            )
        })
        .collect()
}

/// `ROUTINGS` routings of `shape.rows` tokens from random router logits: the lists and counts.
fn routes(ctx: &Context, k: &Kernels, shape: MoeShape, seed: &mut u64) -> Vec<(Buffer, Buffer)> {
    let rows = shape.rows;
    (0..ROUTINGS)
        .map(|_| {
            let logits: Vec<u8> = random_bytes(u64::from(rows * EXPERTS), seed, 0xff)
                .iter()
                .flat_map(|b| (f32::from(*b) / 64.0).to_le_bytes())
                .collect();
            let logits = ctx.buffer_from(&logits).unwrap();
            let dev = |bytes: u32| ctx.buffer(u64::from(bytes), MemoryKind::Device).unwrap();
            let (w, lists, counts) = (
                dev(rows * TOP_K * 4),
                dev(EXPERTS * rows * 4),
                dev((2 * EXPERTS + rows * TOP_K + 8) * 4),
            );
            let mut rec = ctx.record().unwrap();
            k.moe_route(
                &mut rec,
                logits.all(),
                w.all(),
                lists.all(),
                counts.all(),
                shape,
                true,
            )
            .unwrap();
            rec.submit().unwrap();
            (lists, counts)
        })
        .collect()
}

fn main() {
    let ctx = Context::new(None).unwrap();
    let mut k = Kernels::new(&ctx).unwrap();
    k.prepare_gguf(&[12, 14], true).unwrap();
    let mut seed = 0x1234_5678_9abc_def0u64;
    // (name, ggml type or 0 for int4, n, k): per expert.
    let mats = if std::env::args().any(|a| a == "int4") {
        [
            ("gate_up int4", 0u32, 2 * INTER, HIDDEN),
            ("down int4", 0, HIDDEN, INTER),
        ]
    } else {
        [
            ("gate_up q4_k", 12, 2 * INTER, HIDDEN),
            ("down q6_k", 14, HIDDEN, INTER),
        ]
    };
    let weights = weights(&ctx, &mats, &mut seed);
    let max_rows = 512u32;
    let pairs_max = u64::from(max_rows * TOP_K);
    let io = || {
        let bytes = 4 * pairs_max * u64::from(2 * INTER.max(HIDDEN));
        ctx.buffer(bytes, MemoryKind::Device).unwrap()
    };
    let (x, y) = (io(), io());
    ctx.set_profiling(true).unwrap();
    println!(
        "{:>4} {:>14} {:>9} {:>11}",
        "rows", "matrix", "us", "us/pair"
    );
    for (pass, rows) in std::iter::once(1u32)
        .chain([1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512])
        .enumerate()
    {
        let shape = MoeShape {
            rows,
            experts: EXPERTS,
            top_k: TOP_K,
            cap: rows,
        };
        let pairs = rows * TOP_K;
        let routes = routes(&ctx, &k, shape, &mut seed);
        ctx.take_profile();
        for (mi, &(name, ty, n, kk)) in mats.iter().enumerate() {
            let reps = 4 * ROUTINGS;
            let mut rec = ctx.record().unwrap();
            for i in 0..reps {
                let (lists, counts) = &routes[i % ROUTINGS];
                let w = WeightRef {
                    data: weights[mi].0.all(),
                    scales: weights[mi].1.as_ref().map(Buffer::all),
                    format: if ty == 0 {
                        WeightFormat::Int4 { group: 32 }
                    } else {
                        WeightFormat::Gguf { ty }
                    },
                    bias: None,
                };
                // gate|up reads the token rows (xdiv = top k), down the pairs' own rows.
                let xdiv = if mi == 0 { TOP_K } else { 1 };
                k.moe_matmul(
                    &mut rec,
                    x.all(),
                    w,
                    y.all(),
                    [lists.all(), counts.all()],
                    shape,
                    n,
                    kk,
                    xdiv,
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
            if pass > 0 {
                println!(
                    "{rows:>4} {name:>14} {:>9.1} {:>11.2}",
                    t * 1e6,
                    t * 1e6 / f64::from(pairs)
                );
            }
        }
    }
}
