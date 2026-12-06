//! Each kernel against the CPU reference in bellows-core, on the real device.
//! `BELLOWS_SKIP_GPU=1` skips them.

use bellows_core::{
    bf16_to_f32, bytes_f32, f8e4m3_to_f32, f16_to_f32, f32_bytes, f32_to_bf16, f32_to_f8e4m3,
    f32_to_f16, ops, u32_bytes,
};
use bellows_kernels::{AttentionShape, Kernels, KvFormat, MatmulKind, WeightFormat, WeightRef};
use bellows_vk::{Buffer, Context, MemoryKind};

struct Gpu {
    ctx: Context,
    k: Kernels,
}

fn gpu() -> Option<Gpu> {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return None;
    }
    let ctx = Context::new(None).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    Some(Gpu { ctx, k })
}

/// Deterministic pseudo-random values in [-1, 1).
fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// Rounds through bf16, returning (bytes for the GPU, values for the reference).
fn bf16(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let bits: Vec<u16> = values.iter().map(|v| f32_to_bf16(*v)).collect();
    (
        bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
        bits.iter().map(|b| bf16_to_f32(*b)).collect(),
    )
}

fn read(g: &Gpu, b: &Buffer, n: usize) -> Vec<f32> {
    bytes_f32(&g.ctx.download(b, 0, n as u64 * 4).unwrap())
}

#[test]
fn spv_matches_sources() {
    // Skipped without glslc; otherwise each checked-in .spv must equal a fresh compile.
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/glsl");
    let Ok(probe) = std::process::Command::new("glslc")
        .arg("--version")
        .output()
    else {
        return;
    };
    assert!(probe.status.success());
    let out_dir = std::env::temp_dir().join(format!("bellows-spv-{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();
    for (name, bytes) in bellows_kernels::SPIRV {
        let out = out_dir.join(format!("{name}.spv"));
        let status = std::process::Command::new("glslc")
            .args(["--target-env=vulkan1.2", "-O", "-I", dir, "-o"])
            .arg(&out)
            .arg(format!("{dir}/{name}.comp"))
            .status()
            .unwrap();
        assert!(status.success(), "{name}.comp does not compile");
        assert!(
            std::fs::read(&out).unwrap() == *bytes,
            "spv/{name}.spv is stale: run scripts/shaders.sh"
        );
    }
    let _ = std::fs::remove_dir_all(out_dir);
}

#[test]
fn matmul_matches_reference() {
    let Some(g) = gpu() else { return };
    for (m, n, k) in [
        (1, 37, 64),
        (5, 130, 96),
        (17, 9, 1024),
        (3, 151, 2),
        (24, 1, 128),
        (600, 1, 2048),
    ] {
        let x = values(m * k, 1);
        let (wb, wf) = bf16(&values(n * k, 2));
        let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
        let bw = g.ctx.buffer_from(&wb).unwrap();
        let by = g.ctx.buffer_from(&f32_bytes(&vec![1.0; m * n])).unwrap();
        let mut rec = g.ctx.record().unwrap();
        g.k.matmul(
            &mut rec,
            bx.all(),
            bw.all(),
            by.all(),
            m as u32,
            n as u32,
            k as u32,
            true,
        )
        .unwrap();
        rec.submit().unwrap();
        let mut want = ops::matmul_t(&x, &wf, m, n, k);
        for v in &mut want {
            *v += 1.0;
        }
        let diff = ops::max_abs_diff(&read(&g, &by, m * n), &want);
        let tol = matmul_tolerance(&g, MatmulKind::Auto, m, k, 1.0);
        assert!(diff < tol, "{m}x{n}x{k}: {diff} (tolerance {tol})");
    }
}

/// f32 kernels: 1e-3. The GEMM rounds its inputs to f16 (relative 2^-11), so its error grows
/// like sqrt(k) times the input magnitude.
fn matmul_tolerance(g: &Gpu, kind: MatmulKind, m: usize, k: usize, magnitude: f32) -> f32 {
    let coop = match kind {
        MatmulKind::Coop => true,
        MatmulKind::Auto => m > 8 && k.is_multiple_of(32) && g.k.has_coop(),
        _ => false,
    };
    if coop {
        1e-3 + 2e-3 * (k as f32).sqrt() * magnitude
    } else {
        1e-3
    }
}

#[test]
fn every_matmul_kernel_matches_reference() {
    let Some(g) = gpu() else { return };
    let mut kinds = vec![MatmulKind::Basic, MatmulKind::Matvec, MatmulKind::Auto];
    if g.k.has_coop() {
        kinds.push(MatmulKind::Coop);
    }
    // Shapes cover 1-8 rows (each matvec variant), row blocks past 8, tile edges in M and N,
    // and the f16 tiles of the GEMM (inputs up to 4 in magnitude).
    for (m, n, k) in [
        (1, 37, 64),
        (2, 64, 128),
        (3, 130, 96),
        (7, 5, 256),
        (8, 64, 64),
        (9, 70, 64),
        (17, 9, 1024),
        (64, 64, 32),
        (100, 129, 320),
    ] {
        let x: Vec<f32> = values(m * k, 1).iter().map(|v| v * 4.0).collect();
        let (wb, wf) = bf16(&values(n * k, 2));
        let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
        let bw = g.ctx.buffer_from(&wb).unwrap();
        let mut want = ops::matmul_t(&x, &wf, m, n, k);
        for v in &mut want {
            *v += 1.0;
        }
        for kind in &kinds {
            if *kind == MatmulKind::Coop && k % 32 != 0 {
                continue;
            }
            let by = g.ctx.buffer_from(&f32_bytes(&vec![1.0; m * n])).unwrap();
            let mut rec = g.ctx.record().unwrap();
            g.k.matmul_with(
                *kind,
                &mut rec,
                bx.all(),
                bw.all(),
                by.all(),
                m as u32,
                n as u32,
                k as u32,
                true,
            )
            .unwrap();
            rec.submit().unwrap();
            let got = read(&g, &by, m * n);
            // f16 inputs: relative error ~1e-3 of the magnitude of the products summed.
            let tol = matmul_tolerance(&g, *kind, m, k, 4.0);
            let diff = ops::max_abs_diff(&got, &want);
            assert!(diff < tol, "{kind:?} {m}x{n}x{k}: {diff} (tolerance {tol})");
        }
    }
}

/// float8 weights with per-tensor, per-channel and 128 x 128 block scales, through matvec and
/// the GEMM, against the dequantized weights on the CPU.
#[test]
fn fp8_matmul_matches_reference() {
    let Some(g) = gpu() else { return };
    let mut kinds = vec![MatmulKind::Matvec, MatmulKind::Auto];
    if g.k.has_coop() {
        kinds.push(MatmulKind::Coop);
    }
    for (m, n, k) in [
        (1, 37, 256),
        (3, 300, 384),
        (8, 64, 128),
        (20, 130, 256),
        (100, 257, 512),
    ] {
        // Every byte except the two NaNs.
        let mut seed = 99u32;
        let bytes: Vec<u8> = (0..n * k)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let b = (seed >> 16) as u8;
                if b & 0x7f == 0x7f { b ^ 1 } else { b }
            })
            .collect();
        let x: Vec<f32> = values(m * k, 7);
        let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
        let bw = g.ctx.buffer_from(&bytes).unwrap();
        for (bn, bk) in [(n as u32, k as u32), (1, k as u32), (128, 128)] {
            let (sn, sk) = (
                (n as u32).div_ceil(bn) as usize,
                (k as u32).div_ceil(bk) as usize,
            );
            let scales: Vec<f32> = (0..sn * sk)
                .map(|i| 0.002 + 0.0005 * (i % 7) as f32)
                .collect();
            let wf: Vec<f32> = (0..n * k)
                .map(|i| {
                    let (r, c) = (i / k, i % k);
                    f8e4m3_to_f32(bytes[i]) * scales[(r / bn as usize) * sk + c / bk as usize]
                })
                .collect();
            let want = ops::matmul_t(&x, &wf, m, n, k);
            let bs = g.ctx.buffer_from(&f32_bytes(&scales)).unwrap();
            let w = WeightRef {
                data: bw.all(),
                scales: Some(bs.all()),
                format: WeightFormat::Fp8 { bn, bk },
                bias: None,
            };
            for kind in &kinds {
                let by = g
                    .ctx
                    .buffer((m * n * 4) as u64, MemoryKind::Device)
                    .unwrap();
                let mut rec = g.ctx.record().unwrap();
                g.k.matmul_with(
                    *kind,
                    &mut rec,
                    bx.all(),
                    w,
                    by.all(),
                    m as u32,
                    n as u32,
                    k as u32,
                    false,
                )
                .unwrap();
                rec.submit().unwrap();
                let got = read(&g, &by, m * n);
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let diff = ops::max_abs_diff(&got, &want) / scale;
                // f16 staging in the GEMM; f32 in matvec.
                assert!(
                    diff < 2e-3,
                    "{kind:?} {m}x{n}x{k} blocks {bn}x{bk}: relative {diff}"
                );
            }
        }
    }
}

/// The float8 x float8 GEMM against a CPU reference that quantizes the rows the same way
/// (scale = max |row| / 448, round to nearest e4m3). Needs e4m3 cooperative matrices (RDNA4);
/// skipped elsewhere.
#[test]
#[allow(clippy::too_many_lines)]
fn fp8_act_matmul_matches_reference() {
    let Some(g) = gpu() else { return };
    if !g.k.has_fp8_act() {
        eprintln!("skipped: no float8 cooperative matrices");
        return;
    }
    for (m, n, k) in [
        (1, 64, 256),
        (20, 272, 512),
        (100, 128, 256),
        (300, 512, 1024),
    ] {
        let mut seed = 77u32;
        let bytes: Vec<u8> = (0..n * k)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let b = (seed >> 16) as u8;
                if b & 0x7f == 0x7f { b ^ 1 } else { b }
            })
            .collect();
        // A wide range of row magnitudes, one all-zero row.
        let mut x: Vec<f32> = values(m * k, 9);
        for r in 0..m {
            let f = if r == m / 2 {
                0.0
            } else {
                10f32.powi(r as i32 % 7 - 3)
            };
            x[r * k..(r + 1) * k].iter_mut().for_each(|v| *v *= f);
        }
        let bias = values(n, 3);
        let old = values(m * n, 4);
        let rows = Kernels::fp8_act_rows(m as u32) as usize;
        let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
        let bw = g.ctx.buffer_from(&bytes).unwrap();
        let bq = g.ctx.buffer((rows * k) as u64, MemoryKind::Device).unwrap();
        let bqs = g.ctx.buffer((rows * 4) as u64, MemoryKind::Device).unwrap();
        let bb = g.ctx.buffer_from(&f32_bytes(&bias)).unwrap();
        let mut rec = g.ctx.record().unwrap();
        g.k.quant_fp8(&mut rec, bx.all(), bq.all(), bqs.all(), m as u32, k as u32)
            .unwrap();
        rec.submit().unwrap();
        let q = g.ctx.download(&bq, 0, (rows * k) as u64).unwrap();
        let qs = read(&g, &bqs, rows);
        // The quantizer: scale = max |row| / 448; every byte the nearest e4m3 to x / scale, or
        // its neighbour (the GPU rounds through f16 first); padding rows zero.
        for r in 0..rows {
            if r >= m {
                assert!(
                    qs[r] == 0.0 && q[r * k..(r + 1) * k].iter().all(|&b| b == 0),
                    "padding row {r}"
                );
                continue;
            }
            let row = &x[r * k..(r + 1) * k];
            let amax = row.iter().fold(0f32, |a, v| a.max(v.abs()));
            let s = if amax > 0.0 { amax / 448.0 } else { 1.0 };
            assert!(
                (qs[r] - s).abs() <= s * 1e-6,
                "row {r}: scale {} for {s}",
                qs[r]
            );
            for (i, v) in row.iter().enumerate() {
                let (got, want) = (q[r * k + i], f32_to_f8e4m3(v / s));
                let near = got == want
                    || (got ^ want) & 0x80 == 0 && (got & 0x7f).abs_diff(want & 0x7f) == 1;
                assert!(
                    near || v.abs() / s < 1e-3,
                    "row {r} [{i}]: {v} / {s} gave {got:#x}, nearest {want:#x}"
                );
            }
        }
        // The GEMM, exactly from the quantized activations.
        let xq: Vec<f32> = (0..m * k)
            .map(|i| f8e4m3_to_f32(q[i]) * qs[i / k])
            .collect();
        for (bn, with_bias, accumulate) in [
            (1u32, false, false),
            (n as u32, true, false),
            (1, true, true),
        ] {
            let sn = if bn == 1 { n } else { 1 };
            let scales: Vec<f32> = (0..sn).map(|i| 0.002 + 0.0005 * (i % 7) as f32).collect();
            let wf: Vec<f32> = (0..n * k)
                .map(|i| f8e4m3_to_f32(bytes[i]) * scales[if bn == 1 { i / k } else { 0 }])
                .collect();
            let mut want = ops::matmul_t(&xq, &wf, m, n, k);
            for (i, v) in want.iter_mut().enumerate() {
                if with_bias {
                    *v += bias[i % n];
                }
                if accumulate {
                    *v += old[i];
                }
            }
            let bs = g.ctx.buffer_from(&f32_bytes(&scales)).unwrap();
            let by = g.ctx.buffer_from(&f32_bytes(&old)).unwrap();
            let w = WeightRef {
                data: bw.all(),
                scales: Some(bs.all()),
                format: WeightFormat::Fp8 { bn, bk: k as u32 },
                bias: with_bias.then(|| bb.all()),
            };
            let mut rec = g.ctx.record().unwrap();
            g.k.matmul_fp8_act(
                &mut rec,
                bq.all(),
                bqs.all(),
                w,
                by.all(),
                m as u32,
                n as u32,
                k as u32,
                accumulate,
            )
            .unwrap();
            rec.submit().unwrap();
            let got = read(&g, &by, m * n);
            // Per row: the rows differ in scale by up to 10^6.
            for r in 0..m {
                let (gr, wr) = (&got[r * n..(r + 1) * n], &want[r * n..(r + 1) * n]);
                let scale = wr.iter().fold(1e-30f32, |a, v| a.max(v.abs()));
                let diff = ops::max_abs_diff(gr, wr) / scale;
                assert!(diff < 1e-4, "{m}x{n}x{k} bn {bn} row {r}: relative {diff}");
            }
        }
    }
}

/// 4-bit weights with a scale and zero per group of k, as GPTQ/AWQ checkpoints load.
#[test]
fn int4_matmul_matches_reference() {
    let Some(g) = gpu() else { return };
    let mut kinds = vec![MatmulKind::Matvec, MatmulKind::Auto];
    if g.k.has_coop() {
        kinds.push(MatmulKind::Coop);
    }
    for (m, n, k) in [
        (1, 37, 256),
        (3, 300, 384),
        (8, 64, 128),
        (20, 130, 256),
        (100, 257, 512),
    ] {
        let mut seed = 5u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            seed >> 16
        };
        let q: Vec<u32> = (0..n * k).map(|_| next() & 15).collect();
        let packed: Vec<u32> = q
            .chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u32, |a, (i, v)| a | (v << (4 * i)))
            })
            .collect();
        let x: Vec<f32> = values(m * k, 7);
        let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
        let bw = g.ctx.buffer_from(&u32_bytes(&packed)).unwrap();
        for group in [32usize, 64, 128] {
            let groups = k / group;
            let sz: Vec<(f32, f32)> = (0..n * groups)
                .map(|_| (0.001 + 0.0001 * (next() % 50) as f32, (next() % 16) as f32))
                .collect();
            let words: Vec<u32> = sz
                .iter()
                .map(|&(s, z)| u32::from(f32_to_f16(s)) | (u32::from(f32_to_f16(z)) << 16))
                .collect();
            let wf: Vec<f32> = (0..n * k)
                .map(|i| {
                    let (r, c) = (i / k, i % k);
                    let (s, z) = sz[r * groups + c / group];
                    (q[i] as f32 - z) * f16_to_f32(f32_to_f16(s))
                })
                .collect();
            let want = ops::matmul_t(&x, &wf, m, n, k);
            let bs = g.ctx.buffer_from(&u32_bytes(&words)).unwrap();
            let w = WeightRef {
                data: bw.all(),
                scales: Some(bs.all()),
                format: WeightFormat::Int4 {
                    group: group as u32,
                },
                bias: None,
            };
            for kind in &kinds {
                let by = g
                    .ctx
                    .buffer((m * n * 4) as u64, MemoryKind::Device)
                    .unwrap();
                let mut rec = g.ctx.record().unwrap();
                g.k.matmul_with(
                    *kind,
                    &mut rec,
                    bx.all(),
                    w,
                    by.all(),
                    m as u32,
                    n as u32,
                    k as u32,
                    false,
                )
                .unwrap();
                rec.submit().unwrap();
                let got = read(&g, &by, m * n);
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let diff = ops::max_abs_diff(&got, &want) / scale;
                assert!(
                    diff < 2e-3,
                    "{kind:?} {m}x{n}x{k} group {group}: relative {diff}"
                );
            }
        }
    }
}

#[test]
fn embed_rmsnorm_silu_match_reference() {
    let Some(g) = gpu() else { return };
    let (vocab, dim, rows) = (50, 300, 4);
    let (tb, tf) = bf16(&values(vocab * dim, 3));
    let ids = [7u32, 0, 49, 7];
    let (wb, wf) = bf16(&values(dim, 4));
    let table = g.ctx.buffer_from(&tb).unwrap();
    let bids = g.ctx.buffer_from(&u32_bytes(&ids)).unwrap();
    let bw = g.ctx.buffer_from(&wb).unwrap();
    let x = g
        .ctx
        .buffer((rows * dim * 4) as u64, MemoryKind::Device)
        .unwrap();
    let y = g
        .ctx
        .buffer((rows * dim * 4) as u64, MemoryKind::Device)
        .unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.embed(
        &mut rec,
        bids.all(),
        table.all(),
        x.all(),
        rows as u32,
        dim as u32,
    )
    .unwrap();
    g.k.rmsnorm(
        &mut rec,
        x.all(),
        bw.all(),
        y.all(),
        rows as u32,
        dim as u32,
        1e-6,
    )
    .unwrap();
    rec.submit().unwrap();
    let emb: Vec<f32> = ids
        .iter()
        .flat_map(|&i| tf[i as usize * dim..][..dim].to_vec())
        .collect();
    assert_eq!(read(&g, &x, rows * dim), emb);
    let want = ops::rmsnorm(&emb, &wf, dim, 1e-6);
    assert!(ops::max_abs_diff(&read(&g, &y, rows * dim), &want) < 1e-5);

    let inter = 150;
    let gu = values(rows * inter * 2, 5);
    let bgu = g.ctx.buffer_from(&f32_bytes(&gu)).unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.silu_mul(&mut rec, bgu.all(), y.all(), rows as u32, inter as u32)
        .unwrap();
    rec.submit().unwrap();
    assert!(ops::max_abs_diff(&read(&g, &y, rows * inter), &ops::silu_mul(&gu, inter)) < 1e-6);
}

/// `gate_mul` per element (attention output gate, a column range of a wider row) and
/// `row_gate_mul` per row (the shared expert's gate).
#[test]
fn gate_mul_matches_reference() {
    let Some(g) = gpu() else { return };
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    let (rows, width, gstride, goff) = (5usize, 300usize, 700usize, 123usize);
    let x = values(rows * width, 11);
    let gv = values(rows * gstride, 12);
    let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
    let bg = g.ctx.buffer_from(&f32_bytes(&gv)).unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.gate_mul(
        &mut rec,
        bx.all(),
        bg.all(),
        rows as u32,
        width as u32,
        gstride as u32,
        goff as u32,
    )
    .unwrap();
    rec.submit().unwrap();
    let want: Vec<f32> = (0..rows * width)
        .map(|j| x[j] * sig(gv[j / width * gstride + goff + j % width]))
        .collect();
    assert!(ops::max_abs_diff(&read(&g, &bx, rows * width), &want) < 1e-6);

    let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.row_gate_mul(&mut rec, bx.all(), bg.all(), rows as u32, width as u32)
        .unwrap();
    rec.submit().unwrap();
    let want: Vec<f32> = (0..rows * width)
        .map(|j| x[j] * sig(gv[j / width]))
        .collect();
    assert!(ops::max_abs_diff(&read(&g, &bx, rows * width), &want) < 1e-6);
}

#[test]
fn rope_matches_reference() {
    let Some(g) = gpu() else { return };
    let (heads, dim, rows) = (8usize, 64usize, 5usize);
    let table = ops::rope_table(1024, dim, 1_000_000.0);
    let positions: Vec<u32> = (300..300 + rows as u32).collect();
    let mut q = values(rows * heads * dim, 6);
    let bq = g.ctx.buffer_from(&f32_bytes(&q)).unwrap();
    let bpos = g.ctx.buffer_from(&u32_bytes(&positions)).unwrap();
    let btab = g.ctx.buffer_from(&f32_bytes(&table)).unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.rope(
        &mut rec,
        bq.all(),
        bpos.all(),
        btab.all(),
        rows as u32,
        heads as u32,
        dim as u32,
    )
    .unwrap();
    rec.submit().unwrap();
    ops::rope(&mut q, &positions, heads, dim, &table);
    assert!(ops::max_abs_diff(&read(&g, &bq, q.len()), &q) < 1e-5);
}

/// A value as the KV cache stores it.
fn kv_round(x: f32, kv: KvFormat) -> f32 {
    match kv {
        KvFormat::F16 => f16_to_f32(f32_to_f16(x)),
        KvFormat::Fp8 => f8e4m3_to_f32(f32_to_f8e4m3(x)),
    }
}

/// The fused post-projection step against norm + rope + `kv_store` done one by one on the CPU.
#[test]
fn qkv_rope_store_matches_reference() {
    let Some(g) = gpu() else { return };
    for (hq, hkv, dim, norm, kv) in [
        (8usize, 2usize, 128usize, true, KvFormat::F16),
        (4, 4, 64, false, KvFormat::F16),
        (2, 1, 256, true, KvFormat::F16),
        (8, 2, 128, true, KvFormat::Fp8),
        (4, 4, 64, false, KvFormat::Fp8),
    ] {
        let rows = 5usize;
        let width = (hq + 2 * hkv) * dim;
        let table = ops::rope_table(1024, dim, 1_000_000.0);
        let positions: Vec<u32> = (300..300 + rows as u32).collect();
        let slots: Vec<u32> = (0..rows as u32).map(|r| 7 * r + 3).collect();
        let qkv = values(rows * width, 40);
        let (qnb, qnf) = bf16(&values(dim, 41));
        let (knb, knf) = bf16(&values(dim, 42));
        let pool_bytes = 64 * (hkv * dim) as u64 * kv.bytes();
        let bqkv = g.ctx.buffer_from(&f32_bytes(&qkv)).unwrap();
        let bpos = g.ctx.buffer_from(&u32_bytes(&positions)).unwrap();
        let btab = g.ctx.buffer_from(&f32_bytes(&table)).unwrap();
        let bslots = g.ctx.buffer_from(&u32_bytes(&slots)).unwrap();
        let bqn = g.ctx.buffer_from(&qnb).unwrap();
        let bkn = g.ctx.buffer_from(&knb).unwrap();
        let bq = g
            .ctx
            .buffer((rows * hq * dim * 4) as u64, MemoryKind::Device)
            .unwrap();
        let kpool = g.ctx.buffer(pool_bytes, MemoryKind::Device).unwrap();
        let vpool = g.ctx.buffer(pool_bytes, MemoryKind::Device).unwrap();
        let mut rec = g.ctx.record().unwrap();
        let norms = norm.then(|| (bqn.all(), bkn.all(), 1e-6));
        g.k.qkv_rope_store(
            &mut rec,
            bqkv.all(),
            bpos.all(),
            btab.all(),
            bslots.all(),
            norms,
            bq.all(),
            kpool.all(),
            vpool.all(),
            rows as u32,
            hq as u32,
            hkv as u32,
            dim as u32,
            kv,
        )
        .unwrap();
        rec.submit().unwrap();

        // CPU: split, norm, rope.
        let part = |from: usize, heads: usize| -> Vec<f32> {
            (0..rows)
                .flat_map(|r| qkv[r * width + from * dim..][..heads * dim].to_vec())
                .collect()
        };
        let (mut q, mut k, v) = (part(0, hq), part(hq, hkv), part(hq + hkv, hkv));
        if norm {
            q = ops::rmsnorm(&q, &qnf, dim, 1e-6);
            k = ops::rmsnorm(&k, &knf, dim, 1e-6);
        }
        ops::rope(&mut q, &positions, hq, dim, &table);
        ops::rope(&mut k, &positions, hkv, dim, &table);
        assert!(
            ops::max_abs_diff(&read(&g, &bq, q.len()), &q) < 1e-4,
            "q, dim {dim}"
        );
        let pool = |b: &Buffer| -> Vec<f32> {
            let bytes = g.ctx.download(b, 0, pool_bytes).unwrap();
            let vals: Vec<f32> = match kv {
                KvFormat::F16 => bytes
                    .chunks(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                KvFormat::Fp8 => bytes.iter().map(|b| f8e4m3_to_f32(*b)).collect(),
            };
            slots
                .iter()
                .flat_map(|&s| vals[s as usize * hkv * dim..][..hkv * dim].to_vec())
                .collect()
        };
        let stored = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| kv_round(*x, kv)).collect() };
        // The GPU rounds through f16 (packHalf2x16, implementation-defined at ties): allow one
        // step of the stored type.
        for (name, got, want) in [
            ("k", pool(&kpool), stored(&k)),
            ("v", pool(&vpool), stored(&v)),
        ] {
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                let step = match kv {
                    KvFormat::F16 => 1e-3 + b.abs() * 1e-3,
                    KvFormat::Fp8 => 2f32.powi(-9) + b.abs() * 0.125,
                };
                assert!(
                    (a - b).abs() <= step,
                    "{name} {kv:?} dim {dim} [{i}]: {a} vs {b}"
                );
            }
        }
    }
}

/// Two sequences in one batch: sequence 0 runs a 3-token prefill chunk at positions 2497..2500
/// (more than two 1024-key tiles), sequence 1 one decode token at position 40. Blocks are handed
/// out in a scrambled order, as an allocator would after churn.
#[test]
fn paged_attention_and_kv_store_match_reference() {
    let Some(g) = gpu() else { return };
    // GQA groups of 4, 16 (more than one workgroup's worth) and 1; head dims 128, 64, 256.
    for (hq, hkv, dim) in [(8, 2, 128), (16, 1, 64), (4, 4, 256)] {
        for mode in [Mode::Paged, Mode::Split, Mode::Mixed] {
            for kv in [KvFormat::F16, KvFormat::Fp8] {
                attention_case(&g, hq, hkv, dim, mode, kv);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Every row through `paged_attention`, one workgroup per row.
    Paged,
    /// Paged with the keys split across workgroups.
    Split,
    /// Prefill runs through `flash_attention`, the other rows mapped through `paged_attention`.
    Mixed,
}

#[allow(clippy::too_many_lines)]
fn attention_case(g: &Gpu, hq: usize, hkv: usize, dim: usize, mode: Mode, kv: KvFormat) {
    let split = mode != Mode::Paged;
    let bs = 16usize;
    let lens = [2500usize, 41];
    let width = hkv * dim;
    let blocks_needed: Vec<usize> = lens.iter().map(|l| l.div_ceil(bs)).collect();
    let total_blocks: usize = blocks_needed.iter().sum::<usize>() + 3;
    let mut order: Vec<u32> = (0..total_blocks as u32).collect();
    order.reverse();
    order.swap(0, 7);
    let max_blocks = *blocks_needed.iter().max().unwrap();
    let mut tables = vec![0u32; 2 * max_blocks];
    let mut next = order.into_iter();
    for (s, &n) in blocks_needed.iter().enumerate() {
        for b in 0..n {
            tables[s * max_blocks + b] = next.next().unwrap();
        }
    }
    // Every key and value of both sequences, written through kv_store.
    let ks: Vec<Vec<f32>> = lens
        .iter()
        .enumerate()
        .map(|(s, &l)| values(l * width, 10 + s as u32))
        .collect();
    let vs: Vec<Vec<f32>> = lens
        .iter()
        .enumerate()
        .map(|(s, &l)| values(l * width, 20 + s as u32))
        .collect();
    let pool_bytes = (total_blocks * bs * width) as u64 * kv.bytes();
    let kpool = g.ctx.buffer(pool_bytes, MemoryKind::Device).unwrap();
    let vpool = g.ctx.buffer(pool_bytes, MemoryKind::Device).unwrap();
    if kv == KvFormat::Fp8 {
        // Encoded on the CPU, byte j of a slot's row being element j.
        for (pool, data) in [(&kpool, &ks), (&vpool, &vs)] {
            let mut bytes = vec![0u8; pool_bytes as usize];
            for s in 0..2 {
                for p in 0..lens[s] {
                    let slot = (tables[s * max_blocks + p / bs] as usize) * bs + p % bs;
                    for j in 0..width {
                        bytes[slot * width + j] = f32_to_f8e4m3(data[s][p * width + j]);
                    }
                }
            }
            let staging = g.ctx.buffer_from(&bytes).unwrap();
            let mut rec = g.ctx.record().unwrap();
            rec.copy(staging.all(), pool.all()).unwrap();
            rec.submit().unwrap();
        }
    }
    for s in 0..2 {
        if kv == KvFormat::Fp8 {
            break;
        }
        let slots: Vec<u32> = (0..lens[s])
            .map(|p| tables[s * max_blocks + p / bs] * bs as u32 + (p % bs) as u32)
            .collect();
        let bslots = g.ctx.buffer_from(&u32_bytes(&slots)).unwrap();
        let bk = g.ctx.buffer_from(&f32_bytes(&ks[s])).unwrap();
        let bv = g.ctx.buffer_from(&f32_bytes(&vs[s])).unwrap();
        let mut rec = g.ctx.record().unwrap();
        g.k.kv_store(
            &mut rec,
            bk.all(),
            bslots.all(),
            kpool.all(),
            lens[s] as u32,
            width as u32,
            KvFormat::F16,
        )
        .unwrap();
        g.k.kv_store(
            &mut rec,
            bv.all(),
            bslots.all(),
            vpool.all(),
            lens[s] as u32,
            width as u32,
            KvFormat::F16,
        )
        .unwrap();
        rec.submit().unwrap();
    }
    let rows_info: Vec<(usize, usize)> = if mode == Mode::Mixed {
        // A decode row, a 200-row run (3 full blocks and a partial one), a lone row, then a
        // 21-row run starting mid-sequence.
        let mut r = vec![(1, 40)];
        r.extend((2300..2500).map(|p| (0, p)));
        r.push((0, 1000));
        r.extend((20..41).map(|p| (1, p)));
        r
    } else {
        vec![(0, 2497), (0, 2498), (0, 2499), (1, 40)]
    };
    let info: Vec<u32> = rows_info
        .iter()
        .flat_map(|&(s, p)| [s as u32, p as u32])
        .collect();
    let q = values(rows_info.len() * hq * dim, 30);
    let bq = g.ctx.buffer_from(&f32_bytes(&q)).unwrap();
    let binfo = g.ctx.buffer_from(&u32_bytes(&info)).unwrap();
    let btables = g.ctx.buffer_from(&u32_bytes(&tables)).unwrap();
    let bo = g
        .ctx
        .buffer((q.len() * 4) as u64, MemoryKind::Device)
        .unwrap();
    let scale = 1.0 / (dim as f32).sqrt();
    let shape = AttentionShape {
        rows: rows_info.len() as u32,
        hq: hq as u32,
        hkv: hkv as u32,
        dim: dim as u32,
        block_size: bs as u32,
        max_blocks: max_blocks as u32,
        scale,
        max_keys: 2500,
        kv,
    };
    let scratch = g
        .ctx
        .buffer(
            bellows_kernels::attention_scratch_bytes(shape.hq, shape.dim),
            MemoryKind::Device,
        )
        .unwrap();
    let pairs: Vec<(u32, u32)> = rows_info
        .iter()
        .map(|&(s, p)| (s as u32, p as u32))
        .collect();
    let flash = if mode == Mode::Mixed {
        g.k.flash_block_rows(dim as u32, kv)
    } else {
        None
    };
    if mode == Mode::Mixed && flash.is_none() {
        eprintln!("no flash attention build for dim {dim}: mixed mode runs paged only");
    }
    let (blocks, mapped) = bellows_kernels::attention_plan(&pairs, flash);
    let bblocks = g.ctx.buffer_from(&u32_bytes(&blocks)).ok();
    let bmapped = g.ctx.buffer_from(&u32_bytes(&mapped)).ok();
    let mut rec = g.ctx.record().unwrap();
    let scratch = split.then(|| scratch.all());
    if mode == Mode::Mixed {
        if let Some(b) = &bblocks {
            g.k.flash_attention(
                &mut rec,
                bq.all(),
                kpool.all(),
                vpool.all(),
                bo.all(),
                btables.all(),
                b.all(),
                (blocks.len() / 4) as u32,
                shape,
            )
            .unwrap();
        }
        let map = bmapped.as_ref().map(|b| (b.all(), mapped.len() as u32));
        g.k.paged_attention(
            &mut rec,
            bq.all(),
            kpool.all(),
            vpool.all(),
            bo.all(),
            binfo.all(),
            btables.all(),
            map,
            scratch,
            shape,
        )
        .unwrap();
    } else {
        g.k.paged_attention(
            &mut rec,
            bq.all(),
            kpool.all(),
            vpool.all(),
            bo.all(),
            binfo.all(),
            btables.all(),
            None,
            scratch,
            shape,
        )
        .unwrap();
    }
    rec.submit().unwrap();
    let got = read(g, &bo, q.len());

    let stored = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| kv_round(*x, kv)).collect() };
    for (r, &(s, pos)) in rows_info.iter().enumerate() {
        let qrow = &q[r * hq * dim..][..hq * dim];
        let want = ops::attention(
            qrow,
            &stored(&ks[s]),
            &stored(&vs[s]),
            1,
            hq,
            hkv,
            dim,
            pos,
            scale,
        );
        let diff = ops::max_abs_diff(&got[r * hq * dim..][..hq * dim], &want);
        // The prefill kernel computes in f16 (q, k, v and p rounded).
        let tol = if mode == Mode::Mixed { 4e-3 } else { 5e-4 };
        assert!(
            diff < tol,
            "hq {hq} hkv {hkv} dim {dim} {mode:?} {kv:?} row {r} (seq {s} pos {pos}): {diff}"
        );
    }

    if mode != Mode::Paged || kv != KvFormat::F16 {
        return;
    }
    // gather_rows: rows 3 and 1 of the output.
    let idx = g.ctx.buffer_from(&u32_bytes(&[3, 1])).unwrap();
    let gathered = g
        .ctx
        .buffer((2 * hq * dim * 4) as u64, MemoryKind::Device)
        .unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.gather_rows(
        &mut rec,
        bo.all(),
        idx.all(),
        gathered.all(),
        2,
        (hq * dim) as u32,
    )
    .unwrap();
    rec.submit().unwrap();
    let rows = read(g, &gathered, 2 * hq * dim);
    assert_eq!(&rows[..hq * dim], &got[3 * hq * dim..][..hq * dim]);
    assert_eq!(&rows[hq * dim..], &got[hq * dim..][..hq * dim]);
}

#[test]
#[allow(clippy::too_many_lines)]
fn launchers_reject_bad_sizes() {
    let Some(g) = gpu() else { return };
    let small = g.ctx.buffer(16, MemoryKind::Device).unwrap();
    let big = g.ctx.buffer(1 << 16, MemoryKind::Device).unwrap();
    let odd = g.ctx.buffer(100, MemoryKind::Device).unwrap();
    let mut rec = g.ctx.record().unwrap();
    assert!(
        g.k.matmul(
            &mut rec,
            small.all(),
            small.all(),
            small.all(),
            4,
            4,
            4,
            false
        )
        .is_err()
    );
    let shape = AttentionShape {
        rows: 1,
        hq: 3,
        hkv: 2,
        dim: 2,
        block_size: 16,
        max_blocks: 1,
        scale: 1.0,
        max_keys: 1,
        kv: KvFormat::F16,
    };
    assert!(
        g.k.paged_attention(
            &mut rec,
            small.all(),
            small.all(),
            small.all(),
            small.all(),
            small.all(),
            small.all(),
            None,
            None,
            shape
        )
        .is_err()
    );
    assert!(
        g.k.kv_store(
            &mut rec,
            small.all(),
            small.all(),
            small.all(),
            4,
            3,
            KvFormat::F16
        )
        .is_err()
    );

    // Zero sizes are errors, not panics.
    let zero_heads = AttentionShape {
        hq: 0,
        hkv: 1,
        dim: 4,
        max_blocks: 1,
        ..shape
    };
    let e =
        g.k.paged_attention(
            &mut rec,
            big.all(),
            big.all(),
            big.all(),
            big.all(),
            big.all(),
            big.all(),
            None,
            None,
            zero_heads,
        )
        .unwrap_err();
    assert!(e.to_string().contains("bad shape"), "{e}");
    let moe = bellows_kernels::MoeShape {
        rows: 1,
        experts: 2,
        top_k: 1,
        cap: 1,
    };
    for format in [
        WeightFormat::Fp8 { bn: 0, bk: 8 },
        WeightFormat::Fp8 { bn: 1, bk: 0 },
        WeightFormat::Int4 { group: 0 },
    ] {
        let w = WeightRef {
            data: big.all(),
            scales: Some(big.all()),
            format,
            bias: None,
        };
        assert!(
            g.k.moe_matmul(
                &mut rec,
                big.all(),
                w,
                big.all(),
                [big.all(), big.all()],
                moe,
                8,
                8,
                1,
                false
            )
            .is_err(),
            "{format:?}"
        );
    }
    assert_eq!(
        bellows_kernels::attention_plan(&[(0, 0), (0, 1), (0, 2)], Some(0)).1,
        vec![0, 1, 2]
    );
    // kv_store writes f16 only; pools must be whole blocks.
    let e =
        g.k.kv_store(
            &mut rec,
            big.all(),
            big.all(),
            big.all(),
            1,
            4,
            KvFormat::Fp8,
        )
        .unwrap_err();
    assert!(e.to_string().contains("f16 caches only"), "{e}");
    let kv_shape = AttentionShape {
        hq: 2,
        hkv: 1,
        dim: 4,
        block_size: 16,
        max_blocks: 1,
        ..shape
    };
    let e =
        g.k.paged_attention(
            &mut rec,
            big.all(),
            odd.all(),
            odd.all(),
            big.all(),
            big.all(),
            big.all(),
            None,
            None,
            kv_shape,
        )
        .unwrap_err();
    assert!(e.to_string().contains("whole blocks"), "{e}");
    let e =
        g.k.embed(
            &mut rec,
            big.all(),
            odd.slice(0, 6).unwrap(),
            big.all(),
            1,
            4,
        )
        .unwrap_err();
    assert!(e.to_string().contains("rows of 4"), "{e}");

    // Tables, state and pools indexed by GPU data must be whole units (100 bytes is 25 values).
    let unit_err = |r: Result<(), bellows_vk::Error>, what: &str| {
        let e = r.unwrap_err().to_string();
        assert!(e.contains(what) && e.contains("whole units"), "{e}");
    };
    unit_err(
        g.k.rope(&mut rec, big.all(), big.all(), odd.all(), 1, 1, 4),
        "table",
    );
    unit_err(
        g.k.gather_rows(&mut rec, odd.all(), big.all(), big.all(), 1, 8),
        "x (rows of width)",
    );
    let tables_shape = AttentionShape {
        max_blocks: 2,
        ..kv_shape
    };
    unit_err(
        g.k.paged_attention(
            &mut rec,
            big.all(),
            big.all(),
            big.all(),
            big.all(),
            big.all(),
            odd.all(),
            None,
            None,
            tables_shape,
        ),
        "tables",
    );
    unit_err(
        g.k.conv1d(
            &mut rec,
            [
                big.all(),
                big.all(),
                odd.all(),
                big.all(),
                big.all(),
                big.all(),
            ],
            1,
            4,
            4,
        ),
        "state",
    );
    unit_err(
        g.k.conv_state(&mut rec, big.all(), odd.all(), big.all(), 1, 4, 4),
        "state",
    );
    let delta = bellows_kernels::DeltaShape {
        k_heads: 1,
        v_heads: 1,
        channels: 3 * 128,
        pstride: 130,
        z_off: 0,
        b_off: 128,
        a_off: 129,
        eps: 1e-6,
        tiled: false,
    };
    let delta_bufs = [
        big.all(),
        big.all(),
        big.all(),
        big.all(),
        big.all(),
        odd.all(),
        big.all(),
        big.all(),
    ];
    unit_err(g.k.gated_delta(&mut rec, delta_bufs, 1, delta), "state");
    // Small fixed-size buffers: MoE lists/counts and the combine weights.
    let moe8 = bellows_kernels::MoeShape {
        rows: 1,
        experts: 8,
        top_k: 2,
        cap: 1,
    };
    let w = WeightRef {
        data: big.all(),
        scales: None,
        format: WeightFormat::Bf16,
        bias: None,
    };
    let e =
        g.k.moe_matmul(
            &mut rec,
            big.all(),
            w,
            big.all(),
            [big.all(), small.all()],
            moe8,
            8,
            8,
            1,
            false,
        )
        .unwrap_err();
    assert!(e.to_string().contains("counts"), "{e}");
    let e =
        g.k.moe_matmul(
            &mut rec,
            big.all(),
            w,
            big.all(),
            [big.all(), big.all()],
            bellows_kernels::MoeShape { top_k: 9, ..moe8 },
            8,
            8,
            1,
            false,
        )
        .unwrap_err();
    assert!(e.to_string().contains("bad shape"), "{e}");
    let e =
        g.k.moe_combine(&mut rec, big.all(), big.all(), small.all(), 1, 8, 8)
            .unwrap_err();
    assert!(e.to_string().contains("weights"), "{e}");
}

/// A bias is added once per output, with and without accumulation, by every matmul build.
#[test]
fn matmul_bias_matches_reference() {
    let Some(g) = gpu() else { return };
    let mut kinds = vec![MatmulKind::Matvec, MatmulKind::Auto];
    if g.k.has_coop() {
        kinds.push(MatmulKind::Coop);
    }
    for (m, n, k) in [(1, 37, 256), (8, 64, 128), (20, 130, 256), (100, 257, 512)] {
        let (wb, wf) = bf16(&values(n * k, 11));
        let x = values(m * k, 12);
        let bias = values(n, 13);
        let start = values(m * n, 14);
        let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
        let bw = g.ctx.buffer_from(&wb).unwrap();
        let bb = g.ctx.buffer_from(&f32_bytes(&bias)).unwrap();
        let w = WeightRef {
            data: bw.all(),
            scales: None,
            format: WeightFormat::Bf16,
            bias: Some(bb.all()),
        };
        let plain = ops::matmul_t(&x, &wf, m, n, k);
        for accumulate in [false, true] {
            let want: Vec<f32> = (0..m * n)
                .map(|i| plain[i] + bias[i % n] + if accumulate { start[i] } else { 0.0 })
                .collect();
            for kind in &kinds {
                let by = g.ctx.buffer_from(&f32_bytes(&start)).unwrap();
                let mut rec = g.ctx.record().unwrap();
                g.k.matmul_with(
                    *kind,
                    &mut rec,
                    bx.all(),
                    w,
                    by.all(),
                    m as u32,
                    n as u32,
                    k as u32,
                    accumulate,
                )
                .unwrap();
                rec.submit().unwrap();
                let got = read(&g, &by, m * n);
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let diff = ops::max_abs_diff(&got, &want) / scale;
                assert!(
                    diff < 2e-3,
                    "{kind:?} {m}x{n}x{k} accumulate {accumulate}: relative {diff}"
                );
            }
        }
    }
}

#[test]
fn layernorm_gelu_embed_add_match_reference() {
    let Some(g) = gpu() else { return };
    let (rows, dim) = (5, 1000);
    let x = values(rows * dim, 40)
        .iter()
        .map(|v| v * 3.0 + 0.5)
        .collect::<Vec<_>>();
    let (w, b) = (values(dim, 41), values(dim, 42));
    let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
    let (bw, bb) = (
        g.ctx.buffer_from(&f32_bytes(&w)).unwrap(),
        g.ctx.buffer_from(&f32_bytes(&b)).unwrap(),
    );
    let mut rec = g.ctx.record().unwrap();
    g.k.layernorm(
        &mut rec,
        bx.all(),
        bw.all(),
        bb.all(),
        bx.all(),
        rows as u32,
        dim as u32,
        1e-5,
    )
    .unwrap();
    rec.submit().unwrap();
    let want = ops::layernorm(&x, &w, &b, dim, 1e-5);
    assert!(ops::max_abs_diff(&read(&g, &bx, rows * dim), &want) < 1e-5);

    let n = 70_001;
    let v: Vec<f32> = values(n, 43).iter().map(|v| v * 8.0).collect();
    let bv = g.ctx.buffer_from(&f32_bytes(&v)).unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.gelu(&mut rec, bv.all(), n as u32).unwrap();
    rec.submit().unwrap();
    let want: Vec<f32> = v.iter().map(|&x| ops::gelu(x)).collect();
    assert!(ops::max_abs_diff(&read(&g, &bv, n), &want) < 2e-6);
    let bv = g.ctx.buffer_from(&f32_bytes(&v)).unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.tanh(&mut rec, bv.all(), n as u32).unwrap();
    rec.submit().unwrap();
    let want: Vec<f32> = v.iter().map(|x| x.tanh()).collect();
    assert!(ops::max_abs_diff(&read(&g, &bv, n), &want) < 2e-6);

    let (vocab, dim, rows) = (20, 64, 3);
    let (tb, tf) = bf16(&values(vocab * dim, 44));
    let ids = [3u32, 19, 3];
    let start = values(rows * dim, 45);
    let (table, bids) = (
        g.ctx.buffer_from(&tb).unwrap(),
        g.ctx.buffer_from(&u32_bytes(&ids)).unwrap(),
    );
    let out = g.ctx.buffer_from(&f32_bytes(&start)).unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.embed_add(
        &mut rec,
        bids.all(),
        table.all(),
        out.all(),
        rows as u32,
        dim as u32,
    )
    .unwrap();
    rec.submit().unwrap();
    let want: Vec<f32> = (0..rows * dim)
        .map(|i| start[i] + tf[ids[i / dim] as usize * dim + i % dim])
        .collect();
    assert!(ops::max_abs_diff(&read(&g, &out, rows * dim), &want) < 1e-6);
}

/// Encoder attention: every row of a sequence sees all of its keys.
#[test]
#[allow(clippy::too_many_lines)]
fn bidirectional_flash_attention_matches_reference() {
    let Some(g) = gpu() else { return };
    for (hq, hkv, dim) in [(16, 16, 64), (8, 2, 128)] {
        let Some(block_rows) = g.k.flash_block_rows(dim as u32, KvFormat::F16) else {
            return;
        };
        let bs = 16usize;
        let lens = [300usize, 5, 77];
        let width = hkv * dim;
        let max_blocks = lens.iter().map(|l| l.div_ceil(bs)).max().unwrap();
        let mut tables = vec![0u32; lens.len() * max_blocks];
        let mut next = 0u32;
        for (s, &l) in lens.iter().enumerate() {
            for b in 0..l.div_ceil(bs) {
                // Interleaved block ids.
                tables[s * max_blocks + b] = next * 7 % 64;
                next += 1;
            }
        }
        let pool_bytes = (64 * bs * width * 2) as u64;
        let kpool = g.ctx.buffer(pool_bytes, MemoryKind::Device).unwrap();
        let vpool = g.ctx.buffer(pool_bytes, MemoryKind::Device).unwrap();
        let rows: usize = lens.iter().sum();
        let q = values(rows * hq * dim, 50);
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        let mut blocks = Vec::new();
        let mut first = 0usize;
        for (s, &l) in lens.iter().enumerate() {
            let (k, v) = (
                values(l * width, 51 + s as u32),
                values(l * width, 61 + s as u32),
            );
            let slots: Vec<u32> = (0..l)
                .map(|p| tables[s * max_blocks + p / bs] * bs as u32 + (p % bs) as u32)
                .collect();
            let (bslots, bk, bv) = (
                g.ctx.buffer_from(&u32_bytes(&slots)).unwrap(),
                g.ctx.buffer_from(&f32_bytes(&k)).unwrap(),
                g.ctx.buffer_from(&f32_bytes(&v)).unwrap(),
            );
            let mut rec = g.ctx.record().unwrap();
            g.k.kv_store(
                &mut rec,
                bk.all(),
                bslots.all(),
                kpool.all(),
                l as u32,
                width as u32,
                KvFormat::F16,
            )
            .unwrap();
            g.k.kv_store(
                &mut rec,
                bv.all(),
                bslots.all(),
                vpool.all(),
                l as u32,
                width as u32,
                KvFormat::F16,
            )
            .unwrap();
            rec.submit().unwrap();
            for start in (0..l).step_by(block_rows as usize) {
                blocks.extend([
                    (first + start) as u32,
                    (l - start).min(block_rows as usize) as u32,
                    s as u32,
                    l as u32,
                ]);
            }
            first += l;
            ks.push(k);
            vs.push(v);
        }
        let (bq, btables, bblocks) = (
            g.ctx.buffer_from(&f32_bytes(&q)).unwrap(),
            g.ctx.buffer_from(&u32_bytes(&tables)).unwrap(),
            g.ctx.buffer_from(&u32_bytes(&blocks)).unwrap(),
        );
        let bo = g
            .ctx
            .buffer((q.len() * 4) as u64, MemoryKind::Device)
            .unwrap();
        let scale = 1.0 / (dim as f32).sqrt();
        let shape = AttentionShape {
            rows: rows as u32,
            hq: hq as u32,
            hkv: hkv as u32,
            dim: dim as u32,
            block_size: bs as u32,
            max_blocks: max_blocks as u32,
            scale,
            max_keys: 300,
            kv: KvFormat::F16,
        };
        let mut rec = g.ctx.record().unwrap();
        g.k.flash_attention_bidirectional(
            &mut rec,
            bq.all(),
            kpool.all(),
            vpool.all(),
            bo.all(),
            btables.all(),
            bblocks.all(),
            (blocks.len() / 4) as u32,
            shape,
        )
        .unwrap();
        rec.submit().unwrap();
        let got = read(&g, &bo, q.len());
        let mut first = 0usize;
        for (s, &l) in lens.iter().enumerate() {
            let round = |x: &Vec<f32>| {
                x.iter()
                    .map(|&v| kv_round(v, KvFormat::F16))
                    .collect::<Vec<_>>()
            };
            let qs: Vec<f32> = q[first * hq * dim..(first + l) * hq * dim]
                .iter()
                .map(|&v| {
                    f16_to_f32(f32_to_f16(v * scale * std::f32::consts::LOG2_E))
                        / (scale * std::f32::consts::LOG2_E)
                })
                .collect();
            let want = ops::attention_bidirectional(
                &qs,
                &round(&ks[s]),
                &round(&vs[s]),
                l,
                hq,
                hkv,
                dim,
                l,
                scale,
            );
            let diff = ops::max_abs_diff(&got[first * hq * dim..(first + l) * hq * dim], &want);
            assert!(diff < 1e-2, "hq {hq} dim {dim} seq {s}: {diff}");
            first += l;
        }
    }
}

/// Two weights writing side by side into one output (`matmul_strided`, as bellows-model does for
/// a fused weight whose GGUF parts differ in type): each part's columns land at its offset, for
/// decode (matvec) and prefill (coop where available) row counts.
#[test]
fn matmul_strided_writes_column_ranges() {
    fn part(b: &Buffer) -> WeightRef<'_> {
        WeightRef {
            data: b.all(),
            scales: None,
            format: WeightFormat::Bf16,
            bias: None,
        }
    }
    let Some(g) = gpu() else { return };
    let k = 256;
    let (n1, n2) = (48, 80);
    let stride = n1 + n2;
    for m in [1usize, 5, 40] {
        let x = values(m * k, 60);
        let (w1b, w1) = bf16(&values(n1 * k, 61));
        let (w2b, w2) = bf16(&values(n2 * k, 62));
        let (bx, bw1, bw2) = (
            g.ctx.buffer_from(&f32_bytes(&x)).unwrap(),
            g.ctx.buffer_from(&w1b).unwrap(),
            g.ctx.buffer_from(&w2b).unwrap(),
        );
        let by = g
            .ctx
            .buffer_from(&f32_bytes(&vec![0.0; m * stride]))
            .unwrap();
        let mut rec = g.ctx.record().unwrap();
        g.k.matmul_strided(
            &mut rec,
            bx.all(),
            part(&bw1),
            by.all(),
            m as u32,
            n1 as u32,
            k as u32,
            stride as u32,
            false,
        )
        .unwrap();
        let y2 = by.all().suffix(n1 as u64 * 4).unwrap();
        g.k.matmul_strided(
            &mut rec,
            bx.all(),
            part(&bw2),
            y2,
            m as u32,
            n2 as u32,
            k as u32,
            stride as u32,
            false,
        )
        .unwrap();
        rec.submit().unwrap();
        let got = read(&g, &by, m * stride);
        let (r1, r2) = (
            ops::matmul_t(&x, &w1, m, n1, k),
            ops::matmul_t(&x, &w2, m, n2, k),
        );
        for r in 0..m {
            let want: Vec<f32> = r1[r * n1..][..n1]
                .iter()
                .chain(&r2[r * n2..][..n2])
                .copied()
                .collect();
            let diff = ops::max_abs_diff(&got[r * stride..][..stride], &want);
            assert!(
                diff < 2e-3 * want.iter().fold(1f32, |a, v| a.max(v.abs())),
                "m {m} row {r}: {diff}"
            );
        }
    }
}

#[test]
fn argmax_matches_reference() {
    let Some(g) = gpu() else { return };
    // Rows: random (n not a multiple of 256), a tie (the first index wins), a NaN before the
    // largest value, a peaked row (probability near 1), all NaN (index 0).
    let n = 248_321;
    let mut rows: Vec<Vec<f32>> = (0..2)
        .map(|s| values(n, 40 + s).iter().map(|v| v * 8.0).collect())
        .collect();
    let mut tie = values(n, 42);
    tie[1000] = 9.0;
    tie[200_000] = 9.0;
    rows.push(tie);
    let mut nan = values(n, 43);
    nan[5] = f32::NAN;
    nan[777] = 3.0;
    rows.push(nan);
    let mut peak = vec![0.0f32; n];
    peak[n - 1] = 40.0;
    rows.push(peak);
    rows.push(vec![f32::NAN; n]);
    let flat: Vec<f32> = rows.concat();
    let x = g.ctx.buffer_from(&f32_bytes(&flat)).unwrap();
    let out = g
        .ctx
        .buffer((rows.len() * 8) as u64, MemoryKind::Device)
        .unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.argmax(&mut rec, x.all(), out.all(), rows.len() as u32, n as u32)
        .unwrap();
    rec.submit().unwrap();
    let got = read(&g, &out, rows.len() * 2);
    for (r, row) in rows.iter().enumerate() {
        let (id, p) = (got[2 * r].to_bits() as usize, got[2 * r + 1]);
        assert_eq!(id, ops::argmax(row), "row {r}");
        if row.iter().all(|v| v.is_nan()) {
            continue;
        }
        let m = row[id];
        let sum: f64 = row
            .iter()
            .filter(|v| !v.is_nan())
            .map(|&v| f64::from(v - m).exp())
            .sum();
        let want = (1.0 / sum) as f32;
        assert!(
            (p - want).abs() <= 1e-4 * want.max(1e-3),
            "row {r}: probability {p}, want {want}"
        );
    }
}

/// Whether the mixture-of-experts GEMM can run: cooperative matrices, and not turned off
/// (`BELLOWS_MOE_GEMM=0` runs these tests on the matvec alone).
fn moe_gemm_on(g: &Gpu) -> bool {
    g.k.has_coop() && std::env::var("BELLOWS_MOE_GEMM").map_or(true, |v| v != "0")
}

/// Routes `rows` random tokens over `experts` (top `top_k`), runs `moe_matmul` with weight `w`
/// (dequantized: `wf`, `[experts * n, k]`) and checks every pair's output row against the CPU,
/// for both inputs (`xdiv` = `top_k`: the token rows; 1: the pairs' own rows). Returns whether
/// the GEMM ran.
#[allow(clippy::too_many_arguments)]
fn moe_case(
    g: &Gpu,
    w: WeightRef<'_>,
    wf: &[f32],
    experts: usize,
    n: usize,
    k: usize,
    rows: usize,
    top_k: usize,
) -> bool {
    use bellows_kernels::MoeShape;
    let pairs = rows * top_k;
    let shape = MoeShape {
        rows: rows as u32,
        experts: experts as u32,
        top_k: top_k as u32,
        cap: rows as u32,
    };
    let logits = g
        .ctx
        .buffer_from(&f32_bytes(&values(rows * experts, 11)))
        .unwrap();
    let weights = g
        .ctx
        .buffer((pairs * 4) as u64, MemoryKind::Device)
        .unwrap();
    let lists = g
        .ctx
        .buffer((experts * rows * 4) as u64, MemoryKind::Device)
        .unwrap();
    // The experts' counts, then the tile table (at most one tile per pair, plus one per expert).
    let counts = g
        .ctx
        .buffer(((2 * experts + pairs + 8) * 4) as u64, MemoryKind::Device)
        .unwrap();
    let mut rec = g.ctx.record().unwrap();
    g.k.moe_route(
        &mut rec,
        logits.all(),
        weights.all(),
        lists.all(),
        counts.all(),
        shape,
        true,
    )
    .unwrap();
    rec.submit().unwrap();
    let counts_v: Vec<u32> = g
        .ctx
        .download(&counts, 0, (experts * 4) as u64)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let lists_v: Vec<u32> = g
        .ctx
        .download(&lists, 0, (experts * rows * 4) as u64)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(counts_v.iter().sum::<u32>() as usize, pairs);
    for xdiv in [top_k, 1] {
        let x_rows = if xdiv == 1 { pairs } else { rows };
        let x = values(x_rows * k, 13);
        let bx = g.ctx.buffer_from(&f32_bytes(&x)).unwrap();
        // A sentinel in every output: each pair must be written.
        let by = g
            .ctx
            .buffer_from(&f32_bytes(&vec![1e30; pairs * n]))
            .unwrap();
        let mut rec = g.ctx.record().unwrap();
        g.k.moe_matmul(
            &mut rec,
            bx.all(),
            w,
            by.all(),
            [lists.all(), counts.all()],
            shape,
            n as u32,
            k as u32,
            xdiv as u32,
            false,
        )
        .unwrap();
        rec.submit().unwrap();
        let got = read(g, &by, pairs * n);
        let mut want = vec![0f32; pairs * n];
        for e in 0..experts {
            let we = &wf[e * n * k..(e + 1) * n * k];
            for &pair in &lists_v[e * rows..e * rows + counts_v[e] as usize] {
                let r = pair as usize / xdiv;
                let y = ops::matmul_t(&x[r * k..(r + 1) * k], we, 1, n, k);
                want[pair as usize * n..(pair as usize + 1) * n].copy_from_slice(&y);
            }
        }
        let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let diff = ops::max_abs_diff(&got, &want) / scale;
        assert!(
            diff < 2e-3,
            "{:?} rows {rows} xdiv {xdiv}: relative {diff}",
            w.format
        );
    }
    g.k.moe_uses_gemm(&w, pairs as u32, experts as u32, k as u32)
}

/// The mixture-of-experts matmul on decode-sized batches (matvec) and prefill-sized ones (the GEMM,
/// where the device has cooperative matrices), bf16, fp8 and int4 experts.
#[test]
fn moe_matmul_matches_reference() {
    let Some(g) = gpu() else { return };
    let (experts, n, k, top_k) = (8usize, 96usize, 256usize, 2usize);
    let wv = values(experts * n * k, 3);
    // bf16
    let (wb, wf_bf16) = bf16(&wv);
    let bw_bf16 = g.ctx.buffer_from(&wb).unwrap();
    // fp8, one scale per output row (bn 1, bk k).
    let s = 0.01f32;
    let q8: Vec<u8> = wv.iter().map(|v| f32_to_f8e4m3(v / s)).collect();
    let wf_fp8: Vec<f32> = q8.iter().map(|&b| f8e4m3_to_f32(b) * s).collect();
    let bw_fp8 = g.ctx.buffer_from(&q8).unwrap();
    let bs_fp8 = g
        .ctx
        .buffer_from(&f32_bytes(&vec![s; experts * n]))
        .unwrap();
    // int4, groups of 32 with scale 0.01 and zero 8.
    let q4: Vec<u32> = wv
        .iter()
        .map(|v| ((v * 8.0 + 8.0) as u32).min(15))
        .collect();
    let packed: Vec<u32> = q4
        .chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u32, |a, (i, v)| a | (v << (4 * i)))
        })
        .collect();
    let sz = f16_to_f32(f32_to_f16(0.01));
    let wf_int4: Vec<f32> = q4.iter().map(|&q| (q as f32 - 8.0) * sz).collect();
    let bw_int4 = g.ctx.buffer_from(&u32_bytes(&packed)).unwrap();
    let word = u32::from(f32_to_f16(0.01)) | (u32::from(f32_to_f16(8.0)) << 16);
    let bs_int4 = g
        .ctx
        .buffer_from(&u32_bytes(&vec![word; experts * n * k / 32]))
        .unwrap();
    let cases = [
        (
            WeightRef {
                data: bw_bf16.all(),
                scales: None,
                format: WeightFormat::Bf16,
                bias: None,
            },
            &wf_bf16,
        ),
        (
            WeightRef {
                data: bw_fp8.all(),
                scales: Some(bs_fp8.all()),
                format: WeightFormat::Fp8 {
                    bn: 1,
                    bk: k as u32,
                },
                bias: None,
            },
            &wf_fp8,
        ),
        (
            WeightRef {
                data: bw_int4.all(),
                scales: Some(bs_int4.all()),
                format: WeightFormat::Int4 { group: 32 },
                bias: None,
            },
            &wf_int4,
        ),
    ];
    for (w, wf) in cases {
        // Decode (one pair per expert or so), a few dozen pairs per expert, a few hundred.
        for rows in [3usize, 100, 600] {
            let gemm = moe_case(&g, w, wf, experts, n, k, rows, top_k);
            assert_eq!(
                gemm,
                moe_gemm_on(&g) && rows >= 100,
                "{:?} rows {rows}",
                w.format
            );
        }
    }
}

/// FP8 experts with 128 x 128 block scales (each block its own scale), through the matvec and
/// the GEMM.
#[test]
fn moe_matmul_fp8_block_scales_match_reference() {
    let Some(g) = gpu() else { return };
    let (experts, n, k, top_k) = (8usize, 256usize, 256usize, 2usize);
    let wv = values(experts * n * k, 5);
    let (bn, bk) = (128usize, 128usize);
    let kb = k / bk;
    let scales: Vec<f32> = (0..experts * n / bn * kb)
        .map(|i| 0.002 + 0.001 * (i % 7) as f32)
        .collect();
    let scale = |i: usize| scales[(i / k / bn) * kb + (i % k) / bk];
    let q8: Vec<u8> = wv
        .iter()
        .enumerate()
        .map(|(i, v)| f32_to_f8e4m3(v / scale(i)))
        .collect();
    let wf: Vec<f32> = q8
        .iter()
        .enumerate()
        .map(|(i, &b)| f8e4m3_to_f32(b) * scale(i))
        .collect();
    let bw = g.ctx.buffer_from(&q8).unwrap();
    let bs = g.ctx.buffer_from(&f32_bytes(&scales)).unwrap();
    let w = WeightRef {
        data: bw.all(),
        scales: Some(bs.all()),
        format: WeightFormat::Fp8 {
            bn: bn as u32,
            bk: bk as u32,
        },
        bias: None,
    };
    for rows in [3usize, 21, 100] {
        let gemm = moe_case(&g, w, &wf, experts, n, k, rows, top_k);
        assert_eq!(
            gemm,
            moe_gemm_on(&g) && rows * top_k >= 6 * experts,
            "rows {rows}"
        );
    }
}
