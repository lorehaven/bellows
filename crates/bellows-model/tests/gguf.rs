//! GGUF block decoding against gguf-py (`tests/data/gguf_blocks.json`: three blocks of each
//! type, from real model files or gguf-py's quantizer, with gguf-py's dequantized values; `IQ4_NL`
//! from `scripts/gguf_fixture_iq4nl.py`).

use bellows_model::gguf::GgmlType;
use quench_serde::Value;

fn ty(name: &str) -> GgmlType {
    match name {
        "Q4_0" => GgmlType::Q4_0,
        "Q4_1" => GgmlType::Q4_1,
        "Q5_0" => GgmlType::Q5_0,
        "Q5_1" => GgmlType::Q5_1,
        "Q8_0" => GgmlType::Q8_0,
        "Q4_K" => GgmlType::Q4_K,
        "Q5_K" => GgmlType::Q5_K,
        "Q6_K" => GgmlType::Q6_K,
        "IQ4_XS" => GgmlType::IQ4_XS,
        "IQ4_NL" => GgmlType::IQ4_NL,
        "IQ3_XXS" => GgmlType::IQ3_XXS,
        "IQ2_XXS" => GgmlType::IQ2_XXS,
        other => panic!("fixture type {other}"),
    }
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn blocks_decode_as_gguf_py() {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/gguf_blocks.json"
    ))
    .unwrap();
    let cases = quench_serde::json::parse(&text).unwrap();
    let cases = cases.as_object().unwrap();
    assert!(cases.len() >= 12);
    for (name, case) in cases {
        let raw = hex(case.get("raw").and_then(Value::as_str).unwrap());
        let want: Vec<f32> = case
            .get("values")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let got = ty(name).dequantize(&raw).unwrap();
        assert_eq!(got.len(), want.len(), "{name}");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-6 * w.abs().max(1.0),
                "{name}[{i}]: {g} vs {w}"
            );
        }
    }
}

#[test]
fn gpu_kernels_decode_every_type() {
    use bellows_core::ops;
    use bellows_kernels::{Kernels, MatmulKind, WeightFormat, WeightRef};
    use bellows_vk::{Context, MemoryKind};
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/gguf_blocks.json"
    ))
    .unwrap();
    let cases = quench_serde::json::parse(&text).unwrap();
    let ctx = Context::new(None).unwrap();
    let mut kernels = Kernels::new(&ctx).unwrap();
    let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    // The cooperative-matrix GEMM only where the device has it.
    let kinds: Vec<MatmulKind> = if kernels.has_coop() {
        vec![MatmulKind::Matvec, MatmulKind::Coop]
    } else {
        vec![MatmulKind::Matvec]
    };
    let mut checked = 0;
    for (name, case) in cases.as_object().unwrap() {
        let t = ty(name);
        let raw = hex(case.get("raw").and_then(Value::as_str).unwrap());
        let bb = t.block_bytes();
        let blocks: Vec<&[u8]> = raw.chunks_exact(bb).collect();
        // Rows of 3 blocks, each row a rotation of the fixture's blocks.
        let n = 37;
        let mut rows = Vec::new();
        for r in 0..n {
            for b in 0..3 {
                rows.extend_from_slice(blocks[(r + b) % 3]);
            }
        }
        let wf = t.dequantize(&rows).unwrap();
        let k = 3 * t.block_elems();
        kernels.prepare_gguf(&[t.id()], false).unwrap();
        let bw = ctx.buffer_from(&t.to_slots(&rows)).unwrap();
        let w = WeightRef {
            data: bw.all(),
            scales: None,
            format: WeightFormat::Gguf { ty: t.id() },
            bias: None,
        };
        // Every matvec build (1-6 and 8 rows), and the GEMM sizes.
        for m in [1usize, 2, 3, 4, 5, 6, 8, 40, 300, 2048] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0)
                .collect();
            let want = ops::matmul_t(&x, &wf, m, n, k);
            // The int8-activation matvec, against x rounded the way `quant_q8` rounds it.
            let want_q8 = ops::matmul_t(&q8_round(&x), &wf, m, n, k);
            let bx = ctx.buffer_from(&f32b(&x)).unwrap();
            for &kind in &kinds {
                let by = ctx.buffer((m * n * 4) as u64, MemoryKind::Device).unwrap();
                let mut rec = ctx.record().unwrap();
                kernels
                    .matmul_with(
                        kind,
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
                let got: Vec<f32> = ctx
                    .download(&by, 0, (m * n * 4) as u64)
                    .unwrap()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                // (Every size here fits its scratch.)
                let q8 = kind == MatmulKind::Matvec && kernels.gguf_int8_activations(t.id());
                let want = if q8 { &want_q8 } else { &want };
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
                let diff = ops::max_abs_diff(&got, want) / scale;
                // f16 staging in the GEMM; f32 in matvec.
                assert!(diff < 2e-3, "{name} {kind:?} m={m}: relative {diff}");
                checked += 1;
            }
        }
    }
    assert_eq!(
        checked,
        cases.as_object().unwrap().len() * 10 * kinds.len(),
        "every type, row count and kernel"
    );
}

/// x as `quant_q8.comp` leaves it: blocks of 32 with scale `max |x| / 127`, each value rounded
/// half to even.
fn q8_round(x: &[f32]) -> Vec<f32> {
    x.chunks(32)
        .flat_map(|b| {
            let amax = b.iter().fold(0f32, |a, v| a.max(v.abs()));
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let d = amax / 127.0;
            b.iter()
                .map(move |v| (v * inv).round_ties_even().clamp(-127.0, 127.0) * d)
        })
        .collect()
}
