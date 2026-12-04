//! Qwen3 on the GPU against the CPU reference. Needs Qwen/Qwen3-Embedding-0.6B in the HF cache
//! (or `BELLOWS_TEST_MODEL=<dir>`) and a GPU; skipped otherwise or with `BELLOWS_SKIP_GPU=1`.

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
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return None;
    }
    let name =
        std::env::var("BELLOWS_TEST_MODEL").unwrap_or_else(|_| "Qwen/Qwen3-Embedding-0.6B".into());
    bellows_model::resolve(&name)
        .ok()
        .or_else(|| missing(&name))
}

const A: &[u32] = &[785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315];
const B: &[u32] = &[
    9707, 1879, 0, 40, 2776, 2704, 498, 2299, 27477, 11, 432, 6, 4086, 975, 13, 1056, 16, 271, 220,
];

fn rows(tokens: &[u32], from: usize, seq: u32) -> Vec<Row> {
    tokens
        .iter()
        .enumerate()
        .skip(from)
        .map(|(p, &t)| Row {
            token: t,
            position: p as u32,
            seq,
        })
        .collect()
}

/// Logits against the f32 reference, relative to the largest: f16 KV cache and f16 GEMM staging.
/// Qwen3 0.6B lands under 2e-3; Bielik 4.5B (60 layers, large k biases) near 2.6e-3.
const LOGITS_TOL: f32 = 4e-3;

fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    ops::max_abs_diff(a, b) / b.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

#[test]
fn batched_paged_forward_matches_reference() {
    let Some(dir) = model_dir() else { return };
    let ctx = Context::new(None).unwrap();
    let reference = ReferenceModel::load(&dir).unwrap();
    let want_a = reference.forward(A).unwrap();
    let want_b = reference.forward(B).unwrap();
    let vocab = reference.config.vocab;
    drop(reference);

    let options = ModelOptions {
        max_model_len: 64,
        max_batch_tokens: 32,
        max_seqs: 4,
        block_size: 4,
        kv_blocks: Some(40),
        ..ModelOptions::default()
    };
    let model = DenseModel::load(&ctx, &dir, options).unwrap();
    assert_eq!(model.num_blocks(), 40);
    // Scrambled, interleaved blocks: A gets 3 blocks, B 5.
    let tables = vec![vec![17, 3, 30], vec![5, 39, 0, 21, 8]];

    // Both prompts in one batch: A's hidden state and B's logits.
    let mut batch = Batch {
        rows: rows(A, 0, 0),
        tables: tables.clone(),
        outputs: vec![],
        states: vec![],
        ..Batch::default()
    };
    batch.rows.extend(rows(B, 0, 1));
    batch.outputs = vec![
        ((A.len() - 1) as u32, Output::Hidden),
        ((A.len() + B.len() - 1) as u32, Output::Logits),
    ];
    let out = model.forward(&batch).unwrap();
    let cos = ops::cosine(&out.hidden, &want_a.hidden);
    assert!(cos > 0.9999, "A hidden cosine {cos}");
    assert_eq!(out.logits.len(), vocab);
    assert_eq!(ops::argmax(&out.logits), ops::argmax(&want_b.logits));
    let d = rel_diff(&out.logits, &want_b.logits);
    assert!(d < LOGITS_TOL, "B logits relative difference {d}");

    // Again with prefill chunks and decodes in separate passes: A all but its last token while B
    // prefills its first half; then A's last token (decode) with B's second half.
    let split = B.len() / 2;
    let mut first = Batch {
        rows: rows(&A[..A.len() - 1], 0, 0),
        tables: tables.clone(),
        outputs: vec![],
        states: vec![],
        ..Batch::default()
    };
    first.rows.extend(rows(&B[..split], 0, 1));
    assert_eq!(model.forward(&first).unwrap().logits, [] as [f32; 0]);
    let mut second = Batch {
        rows: rows(A, A.len() - 1, 0),
        tables,
        outputs: vec![],
        states: vec![],
        ..Batch::default()
    };
    second.rows.extend(rows(B, split, 1));
    second.outputs = vec![
        (0, Output::Logits),
        (second.rows.len() as u32 - 1, Output::Logits),
    ];
    let out = model.forward(&second).unwrap();
    let (la, lb) = out.logits.split_at(vocab);
    assert_eq!(ops::argmax(la), ops::argmax(&want_a.logits));
    assert_eq!(ops::argmax(lb), ops::argmax(&want_b.logits));
    assert!(
        rel_diff(la, &want_a.logits) < LOGITS_TOL,
        "A {}",
        rel_diff(la, &want_a.logits)
    );
    assert!(
        rel_diff(lb, &want_b.logits) < LOGITS_TOL,
        "B {}",
        rel_diff(lb, &want_b.logits)
    );

    // Bad batches are refused, not run.
    let bad_block = Batch {
        rows: rows(&A[..1], 0, 0),
        tables: vec![vec![40]],
        outputs: vec![],
        states: vec![],
        ..Batch::default()
    };
    assert!(model.forward(&bad_block).is_err());
    let uncovered = Batch {
        rows: rows(&A[..5], 0, 0),
        tables: vec![vec![1]],
        outputs: vec![],
        states: vec![],
        ..Batch::default()
    };
    assert!(model.forward(&uncovered).is_err());
}

#[test]
fn kv_pool_follows_memory_budget() {
    let Some(dir) = model_dir() else { return };
    let ctx = Context::new(None).unwrap();
    // The smallest budget that holds the model's weights, then 10% more.
    let at = |u: f32| ModelOptions {
        max_model_len: 256,
        gpu_memory_utilization: u,
        ..ModelOptions::default()
    };
    let (u, a) = [0.1f32, 0.2, 0.3, 0.5]
        .into_iter()
        .find_map(|u| {
            DenseModel::load(&ctx, &dir, at(u))
                .ok()
                .map(|m| (u, m.num_blocks()))
        })
        .expect("the model fits in half the device");
    let b = DenseModel::load(&ctx, &dir, at(u + 0.1))
        .unwrap()
        .num_blocks();
    assert!(b > a && a >= 16, "{a} {b}");
    let tiny = ModelOptions {
        gpu_memory_utilization: 0.01,
        ..ModelOptions::default()
    };
    assert!(DenseModel::load(&ctx, &dir, tiny).is_err());
}
