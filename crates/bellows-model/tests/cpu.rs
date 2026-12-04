//! The CPU models (`--device cpu`) against the f32 references: small generated checkpoints
//! (always; no download, no GPU), then the real models when they are in the HF cache
//! (Qwen3-Embedding-0.6B, BAAI/bge-reranker-v2-m3; skipped otherwise unless
//! `BELLOWS_REQUIRE_MODELS` is set).
//!
//! The CPU model keeps weights as the checkpoint's bf16 and the KV cache in bf16, so results
//! agree with the reference to bf16 rounding of K and V, not exactly.

use bellows_core::dtype::f32_to_bf16;
use bellows_core::ops;
use bellows_model::cpu::{CpuEncoder, CpuModel, CpuOptions};
use bellows_model::dense::{Batch, ModelOptions, Output, Row};
use bellows_model::encoder::ReferenceEncoder;
use bellows_model::reference::ReferenceModel;
use std::path::PathBuf;

/// splitmix64: deterministic test weights.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self, a: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }
}

/// A bf16 safetensors checkpoint being written.
struct Writer {
    rng: Rng,
    tensors: Vec<(String, Vec<usize>, Vec<u8>)>,
}

impl Writer {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng(seed),
            tensors: Vec::new(),
        }
    }

    /// Values `center ± a`.
    fn put(&mut self, name: &str, shape: &[usize], center: f32, a: f32) {
        let n: usize = shape.iter().product();
        let bytes = (0..n)
            .flat_map(|_| f32_to_bf16(center + self.rng.uniform(a)).to_le_bytes())
            .collect();
        self.tensors.push((name.to_string(), shape.to_vec(), bytes));
    }

    fn linear(&mut self, name: &str, n: usize, k: usize) {
        self.put(name, &[n, k], 0.0, 1.5 / (k as f32).sqrt());
    }

    fn write(self, name: &str, config: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        let mut header = quench_serde::Map::new();
        let mut data = Vec::new();
        for (name, shape, bytes) in &self.tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(name.clone(), quench_serde::json!({"dtype": "BF16", "shape": shape.clone(), "data_offsets": [start, data.len()]}));
        }
        let mut text = quench_serde::json::to_string(&quench_serde::Value::Object(header));
        while !text.len().is_multiple_of(8) {
            text.push(' ');
        }
        let mut file = (text.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(text.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        dir
    }
}

const H: usize = 128;
const INTER: usize = 320;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const D: usize = 32;
const VOCAB: usize = 300;

/// A small decoder: `qwen3` (q/k norms) or `qwen2` (q/k/v biases), tied or not, written to its
/// own directory `tag` (tests run in parallel).
fn decoder(tag: &str, model_type: &str, layers: usize, tied: bool) -> PathBuf {
    let mut w = Writer::new(model_type.len() as u64 * 977 + layers as u64);
    w.put("model.embed_tokens.weight", &[VOCAB, H], 0.0, 1.0);
    for l in 0..layers {
        let p = format!("model.layers.{l}.");
        w.put(&format!("{p}input_layernorm.weight"), &[H], 1.0, 0.2);
        w.put(
            &format!("{p}post_attention_layernorm.weight"),
            &[H],
            1.0,
            0.2,
        );
        w.linear(&format!("{p}self_attn.q_proj.weight"), HEADS * D, H);
        w.linear(&format!("{p}self_attn.k_proj.weight"), KV_HEADS * D, H);
        w.linear(&format!("{p}self_attn.v_proj.weight"), KV_HEADS * D, H);
        w.linear(&format!("{p}self_attn.o_proj.weight"), H, HEADS * D);
        if model_type == "qwen3" {
            w.put(&format!("{p}self_attn.q_norm.weight"), &[D], 1.0, 0.2);
            w.put(&format!("{p}self_attn.k_norm.weight"), &[D], 1.0, 0.2);
        } else {
            w.put(&format!("{p}self_attn.q_proj.bias"), &[HEADS * D], 0.0, 0.3);
            w.put(
                &format!("{p}self_attn.k_proj.bias"),
                &[KV_HEADS * D],
                0.0,
                0.3,
            );
            w.put(
                &format!("{p}self_attn.v_proj.bias"),
                &[KV_HEADS * D],
                0.0,
                0.3,
            );
        }
        w.linear(&format!("{p}mlp.gate_proj.weight"), INTER, H);
        w.linear(&format!("{p}mlp.up_proj.weight"), INTER, H);
        w.linear(&format!("{p}mlp.down_proj.weight"), H, INTER);
    }
    w.put("model.norm.weight", &[H], 1.0, 0.2);
    if !tied {
        w.linear("lm_head.weight", VOCAB, H);
    }
    let config = format!(
        r#"{{"architectures": ["Tiny"], "model_type": "{model_type}", "hidden_size": {H}, "intermediate_size": {INTER},
            "num_hidden_layers": {layers}, "num_attention_heads": {HEADS}, "num_key_value_heads": {KV_HEADS},
            "head_dim": {D}, "vocab_size": {VOCAB}, "rope_theta": 10000, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096, "tie_word_embeddings": {tied}, "eos_token_id": 0}}"#
    );
    w.write(&format!("cpu-{tag}"), &config)
}

fn options(max_model_len: u32) -> ModelOptions {
    ModelOptions {
        max_model_len,
        max_batch_tokens: 512,
        max_seqs: 8,
        block_size: 16,
        ..ModelOptions::default()
    }
}

fn cpu(threads: usize) -> CpuOptions {
    CpuOptions {
        threads,
        kv_bytes: 64 << 20,
    }
}

fn rows(tokens: &[u32], from: usize, seq: u32) -> Vec<Row> {
    tokens
        .iter()
        .enumerate()
        .skip(from)
        .map(|(i, &t)| Row {
            token: t,
            position: i as u32,
            seq,
        })
        .collect()
}

fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    ops::max_abs_diff(a, b) / scale
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed) >> 7) % VOCAB as u32)
        .collect()
}

/// Two sequences through the paged cache: A prefilled in two chunks interleaved with B's whole
/// prompt, then one decode step of each in one batch. Every logits row must match the
/// reference run over the whole sequence so far.
fn check_decoder(dir: &std::path::Path, threads: usize) {
    let reference = ReferenceModel::load(dir).unwrap();
    let model = CpuModel::load(dir, options(256), cpu(threads)).unwrap();
    let a = tokens(41, 1);
    let b = tokens(23, 2);
    // Blocks: A 0..3, B 3..5.
    let tables = vec![vec![0, 1, 2], vec![3, 4]];
    let want = |t: &[u32]| reference.forward(t).unwrap().logits;

    let mut first = rows(&a[..30], 0, 0);
    first.extend(rows(&b[..22], 0, 1));
    let out = model
        .forward(&Batch {
            rows: first,
            tables: tables.clone(),
            outputs: vec![(29, Output::Logits), (51, Output::Logits)],
            ..Batch::default()
        })
        .unwrap();
    assert!(
        rel_diff(&out.logits[..VOCAB], &want(&a[..30])) < 2e-2,
        "A after its first chunk"
    );
    assert!(
        rel_diff(&out.logits[VOCAB..], &want(&b[..22])) < 2e-2,
        "B prompt"
    );

    let mut second = rows(&a[..40], 30, 0);
    second.extend(rows(&b, 22, 1));
    let out = model
        .forward(&Batch {
            rows: second,
            tables,
            outputs: vec![
                (9, Output::Logits),
                (10, Output::Logits),
                (0, Output::Hidden),
            ],
            ..Batch::default()
        })
        .unwrap();
    assert!(
        rel_diff(&out.logits[..VOCAB], &want(&a[..40])) < 2e-2,
        "A after its second chunk"
    );
    assert!(
        rel_diff(&out.logits[VOCAB..], &want(&b)) < 2e-2,
        "B decode step"
    );
    assert_eq!(out.hidden.len(), H, "one hidden row");
}

#[test]
fn qwen3_decoder_matches_the_reference_through_the_paged_cache() {
    check_decoder(&decoder("paged", "qwen3", 2, false), 3);
}

#[test]
fn qwen2_decoder_with_biases_and_tied_embeddings_matches_the_reference() {
    check_decoder(&decoder("biases", "qwen2", 3, true), 1);
}

#[test]
fn a_kv_cache_too_small_for_one_sequence_is_refused_with_its_size() {
    let dir = decoder("small-cache", "qwen3", 2, false);
    let err = CpuModel::load(
        &dir,
        options(4096),
        CpuOptions {
            threads: 2,
            kv_bytes: 1 << 20,
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("fewer than one sequence") && err.contains("GiB per 1000 tokens"),
        "{err}"
    );
}

#[test]
fn a_batch_outside_the_pool_or_with_images_is_refused() {
    let model = CpuModel::load(
        &decoder("refusals", "qwen3", 2, false),
        options(256),
        cpu(2),
    )
    .unwrap();
    let row = vec![Row {
        token: 1,
        position: 0,
        seq: 0,
    }];
    let far = Batch {
        rows: row.clone(),
        tables: vec![vec![model.num_blocks()]],
        outputs: vec![],
        ..Batch::default()
    };
    assert!(
        model
            .forward(&far)
            .unwrap_err()
            .to_string()
            .contains("outside the pool")
    );
    let images = Batch {
        rows: row,
        tables: vec![vec![0]],
        embeds: vec![(0, vec![0.0; H])],
        ..Batch::default()
    };
    assert!(
        model
            .forward(&images)
            .unwrap_err()
            .to_string()
            .contains("images")
    );
}

const EH: usize = 96;
const EHEADS: usize = 4;
const EINTER: usize = 192;
const EVOCAB: usize = 200;

fn encoder() -> PathBuf {
    let mut w = Writer::new(42);
    w.put(
        "roberta.embeddings.word_embeddings.weight",
        &[EVOCAB, EH],
        0.0,
        1.0,
    );
    w.put(
        "roberta.embeddings.position_embeddings.weight",
        &[66, EH],
        0.0,
        0.5,
    );
    w.put(
        "roberta.embeddings.token_type_embeddings.weight",
        &[1, EH],
        0.0,
        0.5,
    );
    w.put("roberta.embeddings.LayerNorm.weight", &[EH], 1.0, 0.2);
    w.put("roberta.embeddings.LayerNorm.bias", &[EH], 0.0, 0.2);
    for l in 0..2 {
        let p = format!("roberta.encoder.layer.{l}.");
        for (name, n, k) in [
            ("attention.self.query", EH, EH),
            ("attention.self.key", EH, EH),
            ("attention.self.value", EH, EH),
            ("attention.output.dense", EH, EH),
            ("intermediate.dense", EINTER, EH),
            ("output.dense", EH, EINTER),
        ] {
            w.linear(&format!("{p}{name}.weight"), n, k);
            w.put(&format!("{p}{name}.bias"), &[n], 0.0, 0.2);
        }
        for norm in ["attention.output.LayerNorm", "output.LayerNorm"] {
            w.put(&format!("{p}{norm}.weight"), &[EH], 1.0, 0.2);
            w.put(&format!("{p}{norm}.bias"), &[EH], 0.0, 0.2);
        }
    }
    w.linear("classifier.dense.weight", EH, EH);
    w.put("classifier.dense.bias", &[EH], 0.0, 0.2);
    w.linear("classifier.out_proj.weight", 1, EH);
    w.put("classifier.out_proj.bias", &[1], 0.0, 0.2);
    let config = format!(
        r#"{{"architectures": ["XLMRobertaForSequenceClassification"], "model_type": "xlm-roberta", "hidden_size": {EH},
            "intermediate_size": {EINTER}, "num_hidden_layers": 2, "num_attention_heads": {EHEADS}, "vocab_size": {EVOCAB},
            "max_position_embeddings": 66, "pad_token_id": 1, "layer_norm_eps": 1e-5, "id2label": {{"0": "LABEL_0"}}}}"#
    );
    w.write("cpu-encoder", &config)
}

/// A batch of whole sequences for an encoder, one output per sequence.
fn encoder_batch(seqs: &[&[u32]]) -> Batch {
    let mut batch = Batch::default();
    for (s, t) in seqs.iter().enumerate() {
        batch.rows.extend(rows(t, 0, s as u32));
        batch
            .outputs
            .push((batch.rows.len() as u32 - 1, Output::Hidden));
        batch.tables.push(
            (0..t.len().div_ceil(16) as u32)
                .map(|b| b + 4 * s as u32)
                .collect(),
        );
    }
    batch
}

#[test]
fn encoder_matches_the_reference_for_a_batch_of_sequences() {
    let dir = encoder();
    let reference = ReferenceEncoder::load(&dir).unwrap();
    let model = CpuEncoder::load(&dir, options(64), cpu(3)).unwrap();
    let a: Vec<u32> = (0..37).map(|i| (i * 7 + 3) % EVOCAB as u32).collect();
    let b: Vec<u32> = (0..12).map(|i| (i * 11 + 5) % EVOCAB as u32).collect();
    let out = model.forward(&encoder_batch(&[&a, &b])).unwrap();
    assert_eq!(out.hidden.len(), 2);
    for (got, t) in out.hidden.iter().zip([&a, &b]) {
        let want = reference.forward(t).unwrap()[0];
        assert!(
            (got - want).abs() < 2e-2 * want.abs().max(1.0),
            "{got} vs {want}"
        );
    }
}

fn missing<T>(what: &str) -> Option<T> {
    assert!(
        std::env::var_os("BELLOWS_REQUIRE_MODELS").is_none(),
        "{what} is not available and BELLOWS_REQUIRE_MODELS is set"
    );
    eprintln!("skipped: {what} is not available");
    None
}

#[test]
fn qwen3_embedding_on_the_cpu_matches_the_reference() {
    let Some(dir) = bellows_model::resolve("Qwen/Qwen3-Embedding-0.6B")
        .ok()
        .or_else(|| missing("Qwen/Qwen3-Embedding-0.6B"))
    else {
        return;
    };
    let reference = ReferenceModel::load(&dir).unwrap();
    let model = CpuModel::load(
        &dir,
        options(512),
        CpuOptions {
            threads: 8,
            kv_bytes: 256 << 20,
        },
    )
    .unwrap();
    // "The capital of France is Paris.<|endoftext|>"
    let t: &[u32] = &[785, 6722, 315, 9625, 374, 12095, 13, 151_643];
    let mut batch = Batch {
        rows: rows(t, 0, 0),
        tables: vec![vec![0]],
        ..Batch::default()
    };
    batch.outputs.push((t.len() as u32 - 1, Output::Hidden));
    let got = model.forward(&batch).unwrap().hidden;
    let want = reference.forward(t).unwrap().hidden;
    let cos = ops::cosine(&got, &want);
    assert!(cos > 0.999, "cosine {cos}");
}

#[test]
fn reranker_on_the_cpu_matches_the_reference() {
    let Some(dir) = bellows_model::resolve("BAAI/bge-reranker-v2-m3")
        .ok()
        .or_else(|| missing("BAAI/bge-reranker-v2-m3"))
    else {
        return;
    };
    let reference = ReferenceEncoder::load(&dir).unwrap();
    let model = CpuEncoder::load(
        &dir,
        options(512),
        CpuOptions {
            threads: 8,
            kv_bytes: 0,
        },
    )
    .unwrap();
    // "what is the capital of Poland?" with a relevant and an unrelated document.
    let relevant: &[u32] = &[
        0, 2367, 83, 70, 10323, 111, 76128, 32, 2, 2, 165_092, 83, 70, 10323, 136, 4842, 525, 6406,
        111, 76128, 5, 2,
    ];
    let unrelated: &[u32] = &[
        0, 2367, 83, 70, 10323, 111, 76128, 32, 2, 2, 581, 92319, 25, 7, 5885, 37967, 7, 5, 2,
    ];
    let out = model
        .forward(&encoder_batch(&[relevant, unrelated]))
        .unwrap();
    for (got, t) in out.hidden.iter().zip([relevant, unrelated]) {
        let want = reference.forward(t).unwrap()[0];
        assert!((got - want).abs() < 0.05, "{got} vs {want}");
    }
    assert!(
        out.hidden[0] > out.hidden[1] + 2.0,
        "relevant {} vs unrelated {}",
        out.hidden[0],
        out.hidden[1]
    );
}
