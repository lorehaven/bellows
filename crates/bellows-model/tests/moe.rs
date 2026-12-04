//! Qwen3-MoE: the CPU reference against HF transformers logits (f32,
//! `tests/data/qwen3_moe_tiny_logits.json`) and the GPU path against the reference. Needs
//! yujiepan/qwen3-moe-tiny-random in the HF cache (2 layers: one dense MLP, one with 8 experts,
//! top 2); skipped otherwise.

use bellows_core::ops;
use bellows_model::reference::ReferenceModel;

/// A missing model or tokenizer skips the test, unless `BELLOWS_REQUIRE_MODELS` is set (CI with
/// the models): then it fails, so a run without them cannot pass silently.
fn missing<T>(what: &str) -> Option<T> {
    assert!(
        std::env::var_os("BELLOWS_REQUIRE_MODELS").is_none(),
        "{what} is not available and BELLOWS_REQUIRE_MODELS is set"
    );
    eprintln!("skipped: {what} is not available");
    None
}

fn model_dir() -> Option<std::path::PathBuf> {
    bellows_model::resolve("yujiepan/qwen3-moe-tiny-random")
        .ok()
        .or_else(|| missing("yujiepan/qwen3-moe-tiny-random"))
}

fn tokens() -> (Vec<u32>, quench_serde::Value) {
    let want = quench_serde::json::parse(include_str!("data/qwen3_moe_tiny_logits.json")).unwrap();
    let t = want["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    (t, want)
}

#[test]
fn reference_matches_transformers() {
    let Some(dir) = model_dir() else { return };
    let (tokens, want) = tokens();
    let nums = |k: &str| -> Vec<f64> {
        want[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let reference = ReferenceModel::load(&dir).unwrap();
    assert!(reference.config.moe.is_some() && reference.config.moe_layers == [false, true]);
    let out = reference.forward(&tokens).unwrap();
    let top_ids: Vec<usize> = nums("top_ids").iter().map(|&t| t as usize).collect();
    assert_eq!(ops::argmax(&out.logits), top_ids[0]);
    for (&id, &v) in top_ids.iter().zip(&nums("top_vals")) {
        assert!(
            (f64::from(out.logits[id]) - v).abs() < 1e-3,
            "logit {id}: {} vs {v}",
            out.logits[id]
        );
    }
    for (i, v) in nums("logits_first8").iter().enumerate() {
        assert!(
            (f64::from(out.logits[i]) - v).abs() < 1e-3,
            "logit {i}: {} vs {v}",
            out.logits[i]
        );
    }
}

fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    ops::max_abs_diff(a, b) / b.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

/// Two sequences prefilled together (many pairs per expert), then decoded one token per pass
/// (few pairs per expert): both kernels builds, logits against the CPU reference.
#[test]
fn gpu_moe_matches_reference() {
    use bellows_model::dense::{Batch, DenseModel, ModelOptions, Output, Row};
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let Some(dir) = model_dir() else { return };
    let (a, _) = tokens();
    let b: Vec<u32> = a.iter().rev().map(|t| t + 7).collect();
    let reference = ReferenceModel::load(&dir).unwrap();
    let want_a = reference.forward(&a).unwrap();
    let want_b = reference.forward(&b).unwrap();
    drop(reference);
    let ctx = bellows_vk::Context::new(None).unwrap();
    let options = ModelOptions {
        max_model_len: 64,
        max_batch_tokens: 32,
        max_seqs: 4,
        block_size: 4,
        kv_blocks: Some(40),
        ..ModelOptions::default()
    };
    let model = DenseModel::load(&ctx, &dir, options).unwrap();
    let vocab = model.vocab_size();
    let tables = vec![vec![7, 1, 2, 3], vec![8, 9, 10, 11]];
    let rows = |t: &[u32], from: usize, to: usize, seq: u32| -> Vec<Row> {
        (from..to)
            .map(|p| Row {
                token: t[p],
                position: p as u32,
                seq,
            })
            .collect()
    };
    // Whole prompts in one pass.
    let mut batch = Batch {
        rows: rows(&a, 0, a.len(), 0),
        tables: tables.clone(),
        ..Batch::default()
    };
    batch.rows.extend(rows(&b, 0, b.len(), 1));
    batch.outputs = vec![
        ((a.len() - 1) as u32, Output::Logits),
        ((a.len() + b.len() - 1) as u32, Output::Logits),
    ];
    let out = model.forward(&batch).unwrap();
    for (got, want, name) in [
        (&out.logits[..vocab], &want_a, "A"),
        (&out.logits[vocab..], &want_b, "B"),
    ] {
        assert_eq!(ops::argmax(got), ops::argmax(&want.logits), "{name}");
        let d = rel_diff(got, &want.logits);
        assert!(d < 4e-3, "{name} logits relative difference {d}");
    }
    // All but the last 3 tokens, then one token of each per pass.
    let (na, nb) = (a.len(), b.len());
    let mut batch = Batch {
        rows: rows(&a, 0, na - 3, 0),
        tables: tables.clone(),
        ..Batch::default()
    };
    batch.rows.extend(rows(&b, 0, nb - 3, 1));
    model.forward(&batch).unwrap();
    let mut last = None;
    for i in (1..=3).rev() {
        let mut batch = Batch {
            rows: rows(&a, na - i, na - i + 1, 0),
            tables: tables.clone(),
            ..Batch::default()
        };
        batch.rows.extend(rows(&b, nb - i, nb - i + 1, 1));
        batch.outputs = vec![(0, Output::Logits), (1, Output::Logits)];
        last = Some(model.forward(&batch).unwrap());
    }
    let out = last.unwrap();
    for (got, want, name) in [
        (&out.logits[..vocab], &want_a, "A decode"),
        (&out.logits[vocab..], &want_b, "B decode"),
    ] {
        assert_eq!(ops::argmax(got), ops::argmax(&want.logits), "{name}");
        let d = rel_diff(got, &want.logits);
        assert!(d < 4e-3, "{name} logits relative difference {d}");
    }
}
