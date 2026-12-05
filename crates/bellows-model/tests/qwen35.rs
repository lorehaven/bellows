//! The Qwen3.5 hybrid (gated attention + gated `DeltaNet`): the CPU reference against logits
//! from HF transformers (f32, `tests/data/qwen35_0p8b_logits.json`). Needs Qwen/Qwen3.5-0.8B in
//! the HF cache; skipped otherwise.

use bellows_core::ops;
use bellows_model::dense::{Batch, DenseModel, ModelOptions, NO_DRAFT, Output, Rewind, Row};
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

/// Speculative passes: draft rows give the logits plain decoding gives, and after a rejected
/// draft `rewind` puts the conv and delta state back to the last accepted row, so decoding goes
/// on as if the rejected rows never ran. Covers a partial rewind, full acceptance (no rewind)
/// and a rewind to the first row, next to a sequence without drafts.
#[test]
#[allow(clippy::too_many_lines)]
fn draft_rows_roll_back_to_the_accepted_state() {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let Some(dir) = model_dir() else { return };
    let ctx = Context::new(None).unwrap();
    let options = ModelOptions {
        max_model_len: 64,
        max_batch_tokens: 32,
        max_seqs: 2,
        block_size: 4,
        kv_blocks: Some(40),
        vision: false,
        draft_rows: 3,
        draft_seqs: 1,
        ..ModelOptions::default()
    };
    let model = DenseModel::load(&ctx, &dir, options).unwrap();
    let vocab = model.vocab_size();
    let plain_table: Vec<u32> = (0..16).collect();
    let spec_table: Vec<u32> = (16..32).collect();
    let run = |rows: Vec<Row>, table: &[u32], state: u32, drafts: Vec<u32>, outs: usize| {
        let n = rows.len() as u32;
        let batch = Batch {
            outputs: (n - outs as u32..n).map(|r| (r, Output::Logits)).collect(),
            rows,
            tables: vec![table.to_vec()],
            states: vec![state],
            drafts,
            ..Batch::default()
        };
        model.forward(&batch).unwrap().logits
    };
    let at = |tokens: &[(u32, usize)]| -> Vec<Row> {
        tokens
            .iter()
            .map(|&(token, p)| Row {
                token,
                position: p as u32,
                seq: 0,
            })
            .collect()
    };

    // Plain decoding of B from position 10: the logits after each token.
    run(rows(B, 0, 10, 0), &plain_table, 1, vec![], 0);
    let plain: Vec<Vec<f32>> = (10..18)
        .map(|p| run(rows(B, p, p + 1, 0), &plain_table, 1, vec![], 1))
        .collect();
    let want = |p: usize| &plain[p - 10];
    let close = |got: &[f32], p: usize, what: &str| {
        assert_eq!(
            ops::argmax(got),
            ops::argmax(want(p)),
            "{what}: argmax after {p}"
        );
        let d = rel_diff(got, want(p));
        assert!(d < 4e-3, "{what}: logits after {p} differ by {d}");
    };

    run(rows(B, 0, 10, 0), &spec_table, 0, vec![], 0);
    // B[10] with drafts B[11] (right), 7 and 9 (wrong): keep two rows, roll back to row 1.
    let out = run(
        at(&[(B[10], 10), (B[11], 11), (7, 12), (9, 13)]),
        &spec_table,
        0,
        vec![0],
        4,
    );
    close(&out[..vocab], 10, "row 0");
    close(&out[vocab..2 * vocab], 11, "row 1");
    model
        .rewind(&[Rewind {
            state: 0,
            draft: 0,
            row: 1,
        }])
        .unwrap();
    // B[12] with drafts B[13], B[14], all right: no rewind.
    let out = run(
        at(&[(B[12], 12), (B[13], 13), (B[14], 14)]),
        &spec_table,
        0,
        vec![0],
        3,
    );
    for (k, l) in out.chunks_exact(vocab).enumerate() {
        close(l, 12 + k, "all accepted");
    }
    // B[15] with a wrong draft: back to row 0.
    let out = run(at(&[(B[15], 15), (3, 16)]), &spec_table, 0, vec![0], 2);
    close(&out[..vocab], 15, "row 0 again");
    model
        .rewind(&[Rewind {
            state: 0,
            draft: 0,
            row: 0,
        }])
        .unwrap();
    let out = run(at(&[(B[16], 16)]), &spec_table, 0, vec![NO_DRAFT], 1);
    close(&out, 16, "after the rewind to row 0");
    let out = run(at(&[(B[17], 17)]), &spec_table, 0, vec![], 1);
    close(&out, 17, "decoding on");

    // More draft rows than the snapshots hold, or a rewind past them, are refused.
    let five = at(&[(B[18], 18), (1, 19), (2, 20), (3, 21), (4, 22)]);
    let batch = Batch {
        rows: five,
        tables: vec![spec_table.clone()],
        states: vec![0],
        drafts: vec![0],
        ..Batch::default()
    };
    assert!(model.forward(&batch).is_err());
    assert!(
        model
            .rewind(&[Rewind {
                state: 0,
                draft: 0,
                row: 3
            }])
            .is_err()
    );
}

/// The MTP head drafts what the model then generates: greedy decoding after B (19 tokens),
/// tokens, with the head fed every row (prefill included) and drafting 3 tokens after each.
/// A head with a wrong input (halves swapped, an unnormed hidden state, a position off by one)
/// drafts next to nothing right; the right one agrees with most first drafts.
#[test]
fn mtp_head_drafts_the_greedy_continuation() {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let Some(dir) = model_dir() else { return };
    let ctx = Context::new(None).unwrap();
    let options = ModelOptions {
        max_model_len: 128,
        max_batch_tokens: 32,
        max_seqs: 1,
        block_size: 16,
        kv_blocks: Some(8),
        vision: false,
        mtp: true,
        ..ModelOptions::default()
    };
    let model = DenseModel::load(&ctx, &dir, options).unwrap();
    assert!(model.has_mtp());
    let table: Vec<u32> = (0..8).collect();
    let prompt = B;
    let forward = |rows: Vec<Row>| {
        let n = rows.len() as u32;
        let batch = Batch {
            outputs: vec![(n - 1, Output::Logits)],
            rows,
            tables: vec![table.clone()],
            states: vec![0],
            keep_hidden: true,
            ..Batch::default()
        };
        ops::argmax(&model.forward(&batch).unwrap().logits) as u32
    };
    let draft = |next: Vec<u32>, position: usize| {
        let work = bellows_model::dense::MtpSeq {
            first_row: 0,
            next,
            position: position as u32,
            table: table.clone(),
            drafts: 3,
        };
        model.mtp_draft(&[work], 0.0).unwrap().remove(0)
    };
    let mut tokens = prompt.to_vec();
    let mut t = forward(rows(prompt, 0, prompt.len(), 0));
    tokens.push(t);
    let mut drafts = draft(tokens[1..].to_vec(), 0);
    let mut proposed: Vec<Vec<u32>> = vec![drafts.clone()];
    for _ in 0..40 {
        let p = tokens.len() - 1;
        t = forward(vec![Row {
            token: tokens[p],
            position: p as u32,
            seq: 0,
        }]);
        tokens.push(t);
        drafts = draft(vec![t], p);
        proposed.push(drafts.clone());
    }
    // proposed[i] drafts tokens prompt.len() + 1 + i ..
    let base = prompt.len() + 1;
    let mut right = [0usize; 3];
    let mut total = [0usize; 3];
    for (i, d) in proposed.iter().enumerate() {
        assert_eq!(d.len(), 3);
        for (k, &x) in d.iter().enumerate() {
            let Some(&want) = tokens.get(base + i + k) else {
                continue;
            };
            total[k] += 1;
            // A draft after a wrong one is conditioned on the wrong one: count the chain.
            if x == want && d[..k].iter().zip(&tokens[base + i..]).all(|(a, b)| a == b) {
                right[k] += 1;
            }
        }
    }
    eprintln!("MTP drafts right, by depth: {right:?} of {total:?}");
    assert!(
        right[0] * 2 > total[0],
        "first drafts right: {} of {}",
        right[0],
        total[0]
    );
}
