//! TEMP: times FP8 `gate_up` (24576 x 4096) and down (4096 x 12288) at small M.
use std::fmt::Write;

use bellows_kernels::{Kernels, MatmulKind, WeightFormat, WeightRef};
use bellows_vk::{Context, MemoryKind};

fn main() {
    let ctx = Context::new(None).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    eprintln!("subgroup size {}", ctx.info().subgroup_size);
    ctx.set_profiling(true).unwrap();
    let x = ctx.buffer(4 * 4096 * 12288, MemoryKind::Device).unwrap();
    let y = ctx.buffer(4 * 4096 * 24576, MemoryKind::Device).unwrap();
    let q = ctx.buffer(4096 * 12288, MemoryKind::Device).unwrap();
    let qs = ctx.buffer(4 * 4096, MemoryKind::Device).unwrap();
    for (n, kk) in [(24576u32, 4096u32), (4096, 12288)] {
        let ws: Vec<_> = (0..6)
            .map(|_| {
                (
                    ctx.buffer(u64::from(n) * u64::from(kk), MemoryKind::Device)
                        .unwrap(),
                    ctx.buffer(4 * u64::from(n), MemoryKind::Device).unwrap(),
                )
            })
            .collect();
        let mut line = format!("{n:>6}x{kk:<6}");
        let ms: Vec<u32> = std::env::var("MS")
            .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
            .unwrap_or(vec![16, 32, 64, 128]);
        for &m in &ms {
            let kind = match std::env::var("KIND").as_deref() {
                Ok("coop") => MatmulKind::Coop,
                Ok("matvec") => MatmulKind::Matvec,
                _ => MatmulKind::Auto,
            };
            let reps = 24usize;
            let f8 = std::env::var_os("F8").is_some();
            // A warm-up submission (the GPU may be waking from runtime suspend, its clocks low),
            // then the best of three.
            let mut best = f64::MAX;
            let mut prof = Vec::new();
            for round in 0..4 {
                let mut rec = ctx.record().unwrap();
                for i in 0..reps {
                    let (w, s) = &ws[i % ws.len()];
                    let wr = WeightRef {
                        data: w.all(),
                        scales: Some(s.all()),
                        format: WeightFormat::Fp8 { bn: 1, bk: kk },
                        bias: None,
                    };
                    if f8 {
                        if i == 0 {
                            k.quant_fp8(&mut rec, x.all(), q.all(), qs.all(), m, kk)
                                .unwrap();
                        }
                        k.matmul_fp8_act(&mut rec, q.all(), qs.all(), wr, y.all(), m, n, kk, false)
                            .unwrap();
                    } else {
                        k.matmul_with(kind, &mut rec, x.all(), wr, y.all(), m, n, kk, false)
                            .unwrap();
                    }
                }
                rec.submit().unwrap();
                prof = ctx.take_profile();
                let t = prof
                    .iter()
                    .filter(|p| p.name != "quant_fp8")
                    .map(|p| p.total.as_secs_f64())
                    .sum::<f64>()
                    / reps as f64;
                if round > 0 {
                    best = best.min(t);
                }
            }
            let t = best;
            let name = prof
                .iter()
                .find(|p| p.name != "quant_fp8")
                .map(|p| {
                    p.name
                        .replace("matmul_coop_fp8_", "")
                        .replace("matmul_coop_f8_", "F8")
                        .replace("matvec_fp8", "mv")
                })
                .unwrap_or_default();
            let _ = write!(
                line,
                "  m{m}:{:>6.0}us {:>4.0}GB/s {name:<5}",
                t * 1e6,
                f64::from(n) * f64::from(kk) / t / 1e9
            );
        }
        println!("{line}");
    }
}
