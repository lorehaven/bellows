//! Every model family against HF transformers: `tests/data/tiny/<name>.json` holds the logits
//! transformers computed (f32) for a tiny random model of a real model's architecture, made
//! by `scripts/tiny_model.py` (which also says where the model is: `~/.cache/bellows/tiny/<name>`
//! by default, or `$BELLOWS_TINY_DIR/<name>`). Each model must load (every tensor used, every
//! config key known), and its last-token logits must match on the CPU reference and on the GPU
//! (in passes of every size from the whole prompt down to one token: kernels are chosen by the
//! pass's row count). The script picks tokens whose expert choices are clear, so a router
//! near-tie cannot flip under the GPU's f16 rounding. A model not generated on this machine is skipped,
//! unless `BELLOWS_REQUIRE_MODELS` is set.
//!
//! Adding a family, or a new model of a known one: run the script on its config, then this test.

use bellows_core::ops;
use bellows_model::dense::{Batch, DenseModel, ModelOptions, Output, Row};
use bellows_model::reference::ReferenceModel;
use std::path::PathBuf;

struct Case {
    name: String,
    dir: PathBuf,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

/// The fixtures, with the models that exist here.
fn cases() -> Vec<Case> {
    let data = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tiny"));
    let root = std::env::var_os("BELLOWS_TINY_DIR").map_or_else(
        || PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/bellows/tiny"),
        PathBuf::from,
    );
    let mut files: Vec<PathBuf> = std::fs::read_dir(&data)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let v = quench_serde::json::parse(&std::fs::read_to_string(&f).unwrap()).unwrap();
        let name = v["name"].as_str().unwrap().to_string();
        let dir = root.join(&name);
        if !dir.join("config.json").is_file() {
            assert!(
                std::env::var_os("BELLOWS_REQUIRE_MODELS").is_none(),
                "{} is missing: uv run scripts/tiny_model.py {} {name}",
                dir.display(),
                v["source"].as_str().unwrap_or("<config>")
            );
            eprintln!("skipped: {} (not generated here)", dir.display());
            continue;
        }
        let nums = |k: &str| v[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap());
        out.push(Case {
            name,
            dir,
            tokens: nums("tokens").map(|t| t as u32).collect(),
            logits: nums("logits_last").map(|x| x as f32).collect(),
        });
    }
    out
}

fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    ops::max_abs_diff(a, b) / b.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

/// The CPU reference: f32 throughout, as transformers (measured 2026-12-06: 7e-7 to 3e-6).
#[test]
fn reference_matches_transformers() {
    let mut failed = Vec::new();
    for c in cases() {
        let reference = match ReferenceModel::load(&c.dir) {
            Ok(r) => r,
            Err(e) => {
                failed.push(format!("{}: {e}", c.name));
                continue;
            }
        };
        let got = reference.forward(&c.tokens).unwrap().logits;
        let d = rel_diff(&got, &c.logits);
        eprintln!("{}: relative difference {d:.2e}", c.name);
        if ops::argmax(&got) != ops::argmax(&c.logits) || d >= 2e-5 {
            failed.push(format!("{}: relative difference {d}", c.name));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The GPU, in passes of 24 rows (the whole prompt) down to 1 (prefill to decode kernels).
#[test]
fn gpu_matches_transformers() {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let ctx = bellows_vk::Context::new(None).unwrap();
    let mut failed = Vec::new();
    for c in cases() {
        let options = ModelOptions {
            max_model_len: 64,
            max_batch_tokens: 32,
            max_seqs: 1,
            block_size: 16,
            kv_blocks: Some(8),
            ..ModelOptions::default()
        };
        let model = match DenseModel::load(&ctx, &c.dir, options) {
            Ok(m) => m,
            Err(e) => {
                failed.push(format!("{}: {e}", c.name));
                continue;
            }
        };
        for chunk in [c.tokens.len(), 16, 12, 8, 6, 4, 3, 2, 1] {
            let mut logits = Vec::new();
            for start in (0..c.tokens.len()).step_by(chunk) {
                let end = (start + chunk).min(c.tokens.len());
                let batch = Batch {
                    rows: (start..end)
                        .map(|p| Row {
                            token: c.tokens[p],
                            position: p as u32,
                            seq: 0,
                        })
                        .collect(),
                    tables: vec![(0..4).collect()],
                    // Recurrent layers: slot 0 (a position-0 row starts it fresh).
                    states: if model.recurrent() { vec![0] } else { vec![] },
                    outputs: if end == c.tokens.len() {
                        vec![((end - start - 1) as u32, Output::Logits)]
                    } else {
                        vec![]
                    },
                    ..Batch::default()
                };
                logits = model.forward(&batch).unwrap().logits;
            }
            let d = rel_diff(&logits, &c.logits);
            eprintln!("{} chunks of {chunk}: relative difference {d:.2e}", c.name);
            if ops::argmax(&logits) != ops::argmax(&c.logits) || d >= 5e-3 {
                failed.push(format!(
                    "{} chunks of {chunk}: relative difference {d}",
                    c.name
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
