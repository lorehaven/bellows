//! The XLM-RoBERTa cross-encoder on the GPU against the CPU reference. Needs
//! BAAI/bge-reranker-v2-m3 in the HF cache (or `BELLOWS_TEST_ENCODER=<dir>`) and a GPU;
//! skipped otherwise or with `BELLOWS_SKIP_GPU=1`.

use bellows_model::dense::{Batch, ModelOptions, Output, Row};
use bellows_model::encoder::{EncoderModel, ReferenceEncoder};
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
        std::env::var("BELLOWS_TEST_ENCODER").unwrap_or_else(|_| "BAAI/bge-reranker-v2-m3".into());
    bellows_model::resolve(&name)
        .ok()
        .or_else(|| missing(&name))
}

// "what is the capital of Poland?" / "Warsaw is the capital and largest city of Poland."
const RELEVANT: &[u32] = &[
    0, 2367, 83, 70, 10323, 111, 76128, 32, 2, 2, 165_092, 83, 70, 10323, 136, 4842, 525, 6406, 111,
    76128, 5, 2,
];
// The same question with an unrelated document.
const UNRELATED: &[u32] = &[
    0, 2367, 83, 70, 10323, 111, 76128, 32, 2, 2, 581, 92319, 25, 7, 5885, 37967, 7, 5, 2,
];

/// A sequence longer than one flash block: the unrelated document repeated.
fn long() -> Vec<u32> {
    let mut v = UNRELATED[..10].to_vec();
    for _ in 0..12 {
        v.extend_from_slice(&UNRELATED[10..18]);
    }
    v.push(2);
    v
}

#[test]
fn reranker_matches_reference() {
    let Some(dir) = model_dir() else { return };
    let ctx = Context::new(None).unwrap();
    let seqs = [RELEVANT.to_vec(), long(), UNRELATED.to_vec()];
    let reference = ReferenceEncoder::load(&dir).unwrap();
    let want: Vec<Vec<f32>> = seqs.iter().map(|s| reference.forward(s).unwrap()).collect();
    drop(reference);
    assert!(
        want[0][0] > want[2][0] + 3.0,
        "the relevant document scores higher: {want:?}"
    );

    let options = ModelOptions {
        max_model_len: 512,
        max_batch_tokens: 512,
        max_seqs: 8,
        ..ModelOptions::default()
    };
    let model = EncoderModel::load(&ctx, &dir, options).unwrap();
    let bs = model.block_size();
    let mut batch = Batch::default();
    let mut next = 0;
    for (s, tokens) in seqs.iter().enumerate() {
        let n = (tokens.len() as u32).div_ceil(bs);
        batch.tables.push((next..next + n).rev().collect());
        next += n;
        batch
            .rows
            .extend(tokens.iter().enumerate().map(|(p, &t)| Row {
                token: t,
                position: p as u32,
                seq: s as u32,
            }));
        batch
            .outputs
            .push((batch.rows.len() as u32 - 1, Output::Hidden));
    }
    let out = model.forward(&batch).unwrap();
    assert_eq!(out.hidden.len(), 3);
    eprintln!("gpu {:?} reference {want:?}", out.hidden);
    for (got, want) in out.hidden.iter().zip(&want) {
        assert!(
            (got - want[0]).abs() < 0.05,
            "logit {got} vs reference {}",
            want[0]
        );
    }

    // A sequence split across passes is refused.
    let partial = Batch {
        rows: batch.rows[1..5].to_vec(),
        tables: vec![batch.tables[0].clone()],
        outputs: vec![],
        states: vec![],
        ..Batch::default()
    };
    assert!(model.forward(&partial).is_err());
}
