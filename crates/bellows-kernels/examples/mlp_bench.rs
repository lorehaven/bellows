//! Times one dense MLP block at decode and prefill row counts with FP8 (per output channel)
//! weights shaped like Qwen3.5-9B (hidden 4096, intermediate 12288): `gate_up`, `silu_mul`, down,
//! with GPU timestamps per command. `cargo run --release -p bellows-kernels --example mlp_bench`.

use bellows_kernels::{Kernels, MatmulKind, WeightFormat, WeightRef};
use bellows_vk::{Context, MemoryKind};

#[allow(clippy::too_many_lines)]
fn main() {
    let ctx = Context::new(None).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    ctx.set_profiling(true).unwrap();
    let (h, inter) = (4096u32, 12288u32);
    let rows_max = 2048u64;
    let x = ctx
        .buffer(4 * rows_max * u64::from(h), MemoryKind::Device)
        .unwrap();
    let gu = ctx
        .buffer(4 * rows_max * 2 * u64::from(inter), MemoryKind::Device)
        .unwrap();
    let act = ctx
        .buffer(4 * rows_max * u64::from(inter), MemoryKind::Device)
        .unwrap();
    let y = ctx
        .buffer(4 * rows_max * u64::from(h), MemoryKind::Device)
        .unwrap();
    // Two layers' worth of weights, used in turn, so the 64 MiB cache cannot hold them.
    let layers: Vec<_> = (0..4)
        .map(|_| {
            let wgu = ctx
                .buffer(u64::from(2 * inter) * u64::from(h), MemoryKind::Device)
                .unwrap();
            let sgu = ctx
                .buffer(4 * u64::from(2 * inter), MemoryKind::Device)
                .unwrap();
            let wd = ctx
                .buffer(u64::from(h) * u64::from(inter), MemoryKind::Device)
                .unwrap();
            let sd = ctx.buffer(4 * u64::from(h), MemoryKind::Device).unwrap();
            (wgu, sgu, wd, sd)
        })
        .collect();
    let skip_silu = std::env::var_os("NO_SILU").is_some();
    let twice = std::env::var_os("TWICE").is_some();
    let norm = ctx.buffer(4 * u64::from(h), MemoryKind::Device).unwrap();
    let y2 = ctx
        .buffer(4 * rows_max * u64::from(h), MemoryKind::Device)
        .unwrap();
    for rows in [1u32, 8, 64, 512, 2048] {
        let reps = 16usize;
        let mut rec = ctx.record().unwrap();
        for i in 0..reps {
            let (wgu, sgu, wd, sd) = &layers[i % layers.len()];
            let w_gu = WeightRef {
                data: wgu.all(),
                scales: Some(sgu.all()),
                format: WeightFormat::Fp8 { bn: 1, bk: h },
                bias: None,
            };
            let w_down = WeightRef {
                data: wd.all(),
                scales: Some(sd.all()),
                format: WeightFormat::Fp8 { bn: 1, bk: inter },
                bias: None,
            };
            let kind = if std::env::var_os("MATVEC").is_some() && rows <= 64 {
                MatmulKind::Matvec
            } else {
                MatmulKind::Auto
            };
            k.matmul_with(
                kind,
                &mut rec,
                x.all(),
                w_gu,
                gu.all(),
                rows,
                2 * inter,
                h,
                false,
            )
            .unwrap();
            if std::env::var_os("NORM_FIRST").is_some() {
                k.rmsnorm(&mut rec, y.all(), norm.all(), y2.all(), rows, h, 1e-6)
                    .unwrap();
            }
            if !skip_silu {
                k.silu_mul(&mut rec, gu.all(), act.all(), rows, inter)
                    .unwrap();
            }
            if twice {
                k.rmsnorm(&mut rec, y.all(), norm.all(), y2.all(), rows, h, 1e-6)
                    .unwrap();
                k.silu_mul(&mut rec, gu.all(), act.all(), rows, inter)
                    .unwrap();
            }
            k.matmul(&mut rec, act.all(), w_down, y.all(), rows, h, inter, false)
                .unwrap();
        }
        rec.submit().unwrap();
        let prof = ctx.take_profile();
        let total: f64 = prof.iter().map(|p| p.total.as_secs_f64()).sum::<f64>() / reps as f64;
        let parts: Vec<String> = prof
            .iter()
            .map(|p| {
                format!(
                    "{} {:.1}us",
                    p.name,
                    p.total.as_secs_f64() * 1e6 / p.count as f64
                )
            })
            .collect();
        println!(
            "rows {rows:>5}: block {:>8.1} us  [{}]",
            total * 1e6,
            parts.join(", ")
        );
    }
}
