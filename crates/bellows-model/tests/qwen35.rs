//! The Qwen3.5 hybrid (gated attention + gated `DeltaNet`): the CPU reference against logits
//! from HF transformers (f32, `tests/data/qwen35_0p8b_logits.json`). Needs Qwen/Qwen3.5-0.8B in
//! the HF cache; skipped otherwise.

use bellows_core::ops;
use bellows_model::dense::{Batch, DenseModel, ModelOptions, Output, Row};
use bellows_model::reference::ReferenceModel;
use bellows_vk::Context;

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
    bellows_model::resolve("Qwen/Qwen3.5-0.8B")
        .ok()
        .or_else(|| missing("Qwen/Qwen3.5-0.8B"))
}

#[test]
fn reference_matches_transformers() {
    let Some(dir) = model_dir() else { return };
    let want = quench_serde::json::parse(include_str!("data/qwen35_0p8b_logits.json")).unwrap();
    let nums = |k: &str| -> Vec<f64> {
        want[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let tokens: Vec<u32> = nums("tokens").iter().map(|&t| t as u32).collect();
    let reference = ReferenceModel::load(&dir).unwrap();
    let out = reference.forward(&tokens).unwrap();
    let top_ids: Vec<usize> = nums("top_ids").iter().map(|&t| t as usize).collect();
    let top_vals = nums("top_vals");
    assert_eq!(ops::argmax(&out.logits), top_ids[0]);
    for (&id, &v) in top_ids.iter().zip(&top_vals) {
        let got = f64::from(out.logits[id]);
        assert!((got - v).abs() < 2e-2, "logit {id}: {got} vs {v}");
    }
    for (i, v) in nums("logits_first8").iter().enumerate() {
        assert!(
            (f64::from(out.logits[i]) - v).abs() < 2e-2,
            "logit {i}: {} vs {v}",
            out.logits[i]
        );
    }
}

const A: &[u32] = &[785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315];
const B: &[u32] = &[
    9707, 1879, 0, 40, 2776, 2704, 498, 2299, 27477, 11, 432, 6, 4086, 975, 13, 1056, 16, 271, 220,
];

fn rows(tokens: &[u32], from: usize, to: usize, seq: u32) -> Vec<Row> {
    (from..to)
        .map(|p| Row {
            token: tokens[p],
            position: p as u32,
            seq,
        })
        .collect()
}

fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    ops::max_abs_diff(a, b) / b.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

/// GPU hybrid against the CPU reference: two sequences in one pass, then the same prompts in
/// chunks (conv and delta states carried between passes, slots swapped around).
#[test]
fn gpu_hybrid_matches_reference() {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let Some(dir) = model_dir() else { return };
    let reference = ReferenceModel::load(&dir).unwrap();
    let want_a = reference.forward(A).unwrap();
    let want_b = reference.forward(B).unwrap();
    drop(reference);
    let ctx = Context::new(None).unwrap();
    let options = ModelOptions {
        max_model_len: 64,
        max_batch_tokens: 32,
        max_seqs: 4,
        block_size: 4,
        kv_blocks: Some(40),
        ..ModelOptions::default()
    };
    let model = DenseModel::load(&ctx, &dir, options).unwrap();
    assert!(model.recurrent());
    let tables = vec![vec![17, 3, 30], vec![5, 39, 0, 21, 8]];

    let mut batch = Batch {
        rows: rows(A, 0, A.len(), 0),
        tables: tables.clone(),
        outputs: vec![],
        states: vec![2, 0],
        ..Batch::default()
    };
    batch.rows.extend(rows(B, 0, B.len(), 1));
    batch.outputs = vec![
        ((A.len() - 1) as u32, Output::Logits),
        ((A.len() + B.len() - 1) as u32, Output::Logits),
    ];
    let out = model.forward(&batch).unwrap();
    let vocab = model.vocab_size();
    let (la, lb) = out.logits.split_at(vocab);
    for (got, want, name) in [(la, &want_a, "A"), (lb, &want_b, "B")] {
        assert_eq!(ops::argmax(got), ops::argmax(&want.logits), "{name} argmax");
        let d = rel_diff(got, &want.logits);
        assert!(d < 4e-3, "{name} logits relative difference {d}");
    }

    // Chunks: A 0..3 with B 0..7; then B 7..12 alone; then A 3..end with B 12..end, one token
    // of each sequence per pass at the end (decode).
    let pass = |parts: &[(u32, usize, usize)], want_out: bool| {
        let mut batch = Batch {
            tables: tables.clone(),
            states: vec![3, 1],
            ..Batch::default()
        };
        for &(seq, from, to) in parts {
            let toks = if seq == 0 { A } else { B };
            batch.rows.extend(rows(toks, from, to, seq));
            if want_out {
                batch
                    .outputs
                    .push((batch.rows.len() as u32 - 1, Output::Logits));
            }
        }
        model.forward(&batch).unwrap()
    };
    pass(&[(0, 0, 3), (1, 0, 7)], false);
    pass(&[(1, 7, 12)], false);
    pass(&[(0, 3, A.len() - 1), (1, 12, B.len() - 1)], false);
    let out = pass(
        &[(0, A.len() - 1, A.len()), (1, B.len() - 1, B.len())],
        true,
    );
    let (la, lb) = out.logits.split_at(vocab);
    for (got, want, name) in [(la, &want_a, "A chunked"), (lb, &want_b, "B chunked")] {
        assert_eq!(ops::argmax(got), ops::argmax(&want.logits), "{name} argmax");
        let d = rel_diff(got, &want.logits);
        assert!(d < 4e-3, "{name} logits relative difference {d}");
    }

    // Missing or repeated state slots are refused.
    let bad = Batch {
        rows: rows(A, 0, 2, 0),
        tables: vec![vec![1]],
        outputs: vec![],
        states: vec![],
        ..Batch::default()
    };
    assert!(model.forward(&bad).is_err());
}

/// More sequences than the GPU can hold recurrent state for are refused at load, naming a
/// `--max-num-seqs` that fits; that value then loads.
#[test]
fn too_many_state_slots_are_refused() {
    let Some(dir) = model_dir() else { return };
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let ctx = Context::new(None).unwrap();
    let options = |seqs| ModelOptions {
        max_model_len: 256,
        max_batch_tokens: 256,
        max_seqs: seqs,
        gpu_memory_utilization: 0.3,
        vision: false,
        ..ModelOptions::default()
    };
    let e = DenseModel::load(&ctx, &dir, options(100_000))
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("the recurrent state of 100000 sequences takes"),
        "{e}"
    );
    let fits: u32 = e
        .split("--max-num-seqs ")
        .nth(1)
        .and_then(|t| t.split(' ').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("{e}"));
    assert!(fits > 0 && fits < 100_000);
    DenseModel::load(&ctx, &dir, options(fits)).unwrap();
}
