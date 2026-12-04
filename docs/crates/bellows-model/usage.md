---
title: Usage
parent: bellows-model
nav_order: 1
---

Worked examples, from inspecting a model to image prompts. Each one compiles against the crate's API; the ones marked *from the tests* are shortened from `tests/*.rs`, the others were compiled and run on lorien on 2026-12-04 (with the model directory, context and prompt filled in), and say what was checked. Most callers should use [bellows-engine](../bellows-engine/index.md), which owns block tables, state slots and sampling; this crate is what it drives.

Common imports:

```rust
use bellows_model::dense::{Batch, DenseModel, KvFormat, ModelOptions, Output, Row};
use bellows_vk::Context;
```

## 1. Find a model and read its configuration

Goal: know what a model is before taking the GPU.

```rust
use bellows_model::config::{LayerKind, ModelConfig};

let dir = bellows_model::resolve("Qwen/Qwen3.5-0.8B")?;   // or a directory, or a .gguf file
let c = ModelConfig::from_dir(&dir)?;
c.check_dense()?;                                          // Unsupported("model type ...") otherwise
let linear = c.layer_kinds.iter().filter(|k| **k == LayerKind::Linear).count();
println!("{} ({}): {} layers, {} linear-attention, vocab {}", c.architecture, c.model_type, c.layers, linear, c.vocab);
if bellows_model::encoder::is_encoder(&dir) {
    // load with EncoderModel instead
}
# Ok::<(), bellows_model::Error>(())
```

Effect: prints e.g. `Qwen3_5ForConditionalGeneration (qwen3_5): 24 layers, 18 linear-attention, vocab 248320`. Nothing is loaded; a GGUF path gives the configuration synthesized from its metadata. Pitfalls: `resolve` never downloads; a Hub id must already be in the HF cache. `from_dir` does not reject unsupported types, `check_dense` does. *Checked 2026-12-04:* run on Qwen3.5-0.8B, it printed exactly that line.

## 2. Load a model and generate greedily

Goal: one sequence, prompt then token by token, managing the block table by hand.

```rust
use bellows_core::ops::argmax;

let ctx = Context::new(None)?;
let dir = bellows_model::resolve("Qwen/Qwen3.5-0.8B")?;
let options = ModelOptions { max_model_len: 256, max_seqs: 1, vision: false, ..ModelOptions::default() };
let model = DenseModel::load(&ctx, &dir, options)?;
let bs = model.block_size();

let mut tokens: Vec<u32> = vec![785, 6722, 315, 9625, 374];
let mut table: Vec<u32> = Vec::new();    // this sequence's blocks, in position order
let mut cached = 0;                      // tokens whose K/V are already in the cache
for _ in 0..32 {
    while (table.len() as u32) * bs < tokens.len() as u32 {
        table.push(table.len() as u32);  // any free block id < model.num_blocks()
    }
    let rows: Vec<Row> = (cached..tokens.len()).map(|p| Row { token: tokens[p], position: p as u32, seq: 0 }).collect();
    let last = rows.len() as u32 - 1;
    let batch = Batch { rows, tables: vec![table.clone()], outputs: vec![(last, Output::Logits)], states: vec![0], ..Batch::default() };
    let out = model.forward(&batch)?;
    cached = tokens.len();
    let next = argmax(&out.logits) as u32;
    if model.config.eos_tokens.contains(&next) { break; }
    tokens.push(next);
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

Effect: the first pass prefills the prompt, every later pass runs one row. Pitfalls: a prompt longer than `max_batch_tokens` must be split into several passes (chunks of consecutive positions); every position must be covered by the table before the pass (`position {p} not covered by its block table`); `states: vec![0]` is required for hybrid models and ignored by the others; the `max_model_len` check is on positions, so stop before it. *Checked 2026-12-04:* run on Qwen3.5-0.8B (prefill, then greedy decode passes).

## 3. Mix prefill and decode in one batch

Goal: run several sequences at once, as the engine does: one sequence decoding while another prefills a chunk (*from the tests*, `tests/qwen3.rs`).

```rust
let rows = |t: &[u32], from: usize, to: usize, seq: u32| -> Vec<Row> {
    (from..to).map(|p| Row { token: t[p], position: p as u32, seq }).collect()
};
let tables = vec![vec![17, 3, 30], vec![5, 39, 0, 21, 8]];   // blocks of 4, any order, no sharing
// Pass 1: A without its last token, B's first half; no outputs.
let mut first = Batch { rows: rows(A, 0, A.len() - 1, 0), tables: tables.clone(), ..Batch::default() };
first.rows.extend(rows(B, 0, B.len() / 2, 1));
assert!(model.forward(&first)?.logits.is_empty());
// Pass 2: A's last token (decode) and B's second half (prefill), logits for both.
let mut second = Batch { rows: rows(A, A.len() - 1, A.len(), 0), tables, ..Batch::default() };
second.rows.extend(rows(B, B.len() / 2, B.len(), 1));
second.outputs = vec![(0, Output::Logits), (second.rows.len() as u32 - 1, Output::Logits)];
let out = model.forward(&second)?;
let (la, lb) = out.logits.split_at(model.vocab_size());
# Ok::<(), bellows_model::Error>(())
```

Effect: identical logits (within f16 rounding) to running each prompt whole. Pitfalls: `outputs` index rows of *this* batch; `BatchOutput::logits` lists `Logits` outputs in the order given; at most `max_seqs` logits outputs and `max_seqs` tables per pass.

## 4. Embeddings

Goal: the final hidden state of a sequence (embedding models pool it).

```rust
let n = prompt.len() as u32;
let batch = Batch {
    rows: prompt.iter().enumerate().map(|(p, &t)| Row { token: t, position: p as u32, seq: 0 }).collect(),
    tables: vec![(0..n.div_ceil(model.block_size())).collect()],
    outputs: vec![(n - 1, Output::Hidden)],                 // last-token pooling (Qwen3-Embedding)
    ..Batch::default()
};
let mut v = model.forward(&batch)?.hidden;                  // model.hidden_size() values
let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
v.iter_mut().for_each(|x| *x /= norm);
# Ok::<(), bellows_model::Error>(())
```

Effect: `hidden` holds the state after the final RMS norm, one `hidden_size` run per `Hidden` output. Pooling and normalisation are the caller's choice; the model only returns states. Pitfall: `lm_head.weight` is still loaded for untied models even if you never ask for logits. *Checked 2026-12-04:* run on Qwen3-Embedding-0.6B: 1,024 values, norm 1.0 after the division.

## 5. A hybrid model (Qwen3.5): state slots

Goal: run gated `DeltaNet` models, whose layers carry per-sequence state between passes (*from the tests*, `tests/qwen35.rs`).

```rust
assert!(model.recurrent());
let tables = vec![vec![17, 3, 30], vec![5, 39, 0, 21, 8]];
// Two sequences, state slots 3 and 1 (any distinct slots < max_seqs), in chunks.
let pass = |parts: &[(u32, usize, usize)]| {
    let mut batch = Batch { tables: tables.clone(), states: vec![3, 1], ..Batch::default() };
    for &(seq, from, to) in parts {
        let toks = if seq == 0 { A } else { B };
        batch.rows.extend((from..to).map(|p| Row { token: toks[p], position: p as u32, seq }));
    }
    model.forward(&batch)
};
pass(&[(0, 0, 3), (1, 0, 7)])?;   // both start at position 0: their slots are reset
pass(&[(1, 7, 12)])?;             // B continues from slot 1; A's slot is untouched
# Ok::<(), bellows_model::Error>(())
```

Effect: a sequence whose first row in a pass is position 0 starts from a zero state; otherwise it continues from its slot. Pitfalls: one state slot per table, distinct; a sequence's rows must be one consecutive run of consecutive positions; a slot must stay with its sequence for the sequence's life, and there is no way to roll a state back, so a prefix cache cannot be used with these models. Loading refuses when `max_seqs` slots do not fit, naming a `--max-num-seqs` that does ([Memory](memory.md#recurrent-state)).

## 6. Rerank with a cross-encoder

Goal: score (query, document) pairs with `bge-reranker-v2-m3` (*from the tests*, `tests/encoder.rs`).

```rust
use bellows_model::encoder::EncoderModel;

let options = ModelOptions { max_model_len: 512, max_batch_tokens: 512, max_seqs: 8, ..ModelOptions::default() };
let model = EncoderModel::load(&ctx, &dir, options)?;
let bs = model.block_size();
let mut batch = Batch::default();
let mut next = 0;
for (s, tokens) in pairs.iter().enumerate() {            // "<s> query </s></s> document </s>" ids
    let n = (tokens.len() as u32).div_ceil(bs);
    batch.tables.push((next..next + n).collect());
    next += n;
    batch.rows.extend(tokens.iter().enumerate().map(|(p, &t)| Row { token: t, position: p as u32, seq: s as u32 }));
    batch.outputs.push((batch.rows.len() as u32 - 1, Output::Hidden));
}
let logits = model.forward(&batch)?.hidden;               // model.labels() values per pair
let scores: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
# Ok::<(), bellows_model::Error>(())
```

Effect: one logit per pair (the model has one label); the server's `/rerank` applies the sigmoid shown. Pitfalls: every sequence whole in one pass, sequences in table order, outputs `Hidden` on each sequence's last row; the logits come back in `hidden`, not `logits`; the KV cache must be f16.

## 7. A prompt with an image

Goal: Qwen3.5 with a picture (*from the tests*, `tests/vision.rs`).

```rust
use bellows_model::vision::preprocess;

let model = DenseModel::load(&ctx, &dir, ModelOptions { max_model_len: 256, max_batch_tokens: 128, max_seqs: 2, ..ModelOptions::default() })?;
let vc = model.vision_config().ok_or("no vision tower")?.clone();
let img = quench_image::decode(&std::fs::read("picture.png")?)?;            // straight RGBA
let input = preprocess(&img.rgba, img.width, img.height, &vc)?;           // grid [1, 16, 20] for 320x256
// `ids` already holds input.tokens(vc.merge) copies of vc.image_token between vision_start and vision_end.
let mm = model.prepare_images(&ids, std::slice::from_ref(&input))?;
let hidden = model.hidden_size();
let pass = |from: usize, to: usize| {
    let mut embeds = Vec::new();
    for (f, e) in &mm.embeds {                                             // the part of each image in this pass
        let (lo, hi) = ((*f).max(from), (f + e.len() / hidden).min(to));
        if lo < hi { embeds.push(((lo - from) as u32, e[(lo - f) * hidden..(hi - f) * hidden].to_vec())); }
    }
    let batch = Batch {
        rows: (from..to).map(|p| Row { token: ids[p], position: p as u32, seq: 0 }).collect(),
        tables: vec![(0..16).collect()],
        outputs: vec![((to - from - 1) as u32, Output::Logits)],
        states: vec![0],
        rope3: (from..to).map(|p| mm.position(p)).collect(),
        embeds,
    };
    model.forward(&batch)
};
pass(0, ids.len() / 2)?;
let out = pass(ids.len() / 2, ids.len())?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Effect: the placeholders' embeddings are replaced by the tower's output and every row rotates by its (t, h, w) position; generated tokens continue at `mm.position(p)` (index + `delta`). Pitfalls: the prompt must contain exactly `input.tokens(merge)` placeholders per image (the chat template writes one; expand it); `embeds` row indexes are relative to the batch; keep sending `rope3` for every later pass of that sequence; JPEG pixels from `quench-image` differ slightly from libjpeg's (project notes).

## 8. A GGUF file

Goal: inspect a llama.cpp file and get its tokenizer and chat template; loading it is the same `DenseModel::load` call.

```rust
use bellows_model::{gguf::Gguf, gguf_model};
use std::path::Path;

let path = Path::new("/models/Qwen3.5-9B-IQ4_XS.gguf");
let g = Gguf::open(path)?;                                 // refuses unsupported tensor types here
println!("{} with {} tensors in {} file(s)", g.arch(), g.tensors.len(), g.files.len());
let config = gguf_model::config_json(&g)?;                 // the config.json it stands for
let tokenizer = gguf_model::tokenizer(&g)?;
let template = gguf_model::chat_template(&g);              // Some((source, bos_text, eos_text))
let model = DenseModel::load(&ctx, path, ModelOptions::default())?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Effect: weights stay in their GGUF blocks on the device; norms and the embedding are decoded to bf16. Pitfalls: every tensor in the file must have a supported type (`IQ3_S`, `Q2_K`, `Q3_K`, ... are refused when the file is opened); split files are found from any shard's name; no vision tower from GGUF. *Checked 2026-12-04:* the path is an example; run on Llama-3.2-1B-Instruct Q4_K_M (`llama with 147 tensors in 1 file(s)`, `LlamaForCausalLM`, a chat template, the model loaded).

## 9. Check a GPU model against the CPU reference

Goal: catch numerical bugs (*from the tests*, `tests/qwen3.rs`).

```rust
use bellows_core::ops;
use bellows_model::reference::ReferenceModel;

let reference = ReferenceModel::load(&dir)?;              // f32, host memory
let want = reference.forward(A)?;                          // last token's logits and hidden
drop(reference);
let options = ModelOptions { max_model_len: 64, max_batch_tokens: 32, max_seqs: 4, block_size: 4, kv_blocks: Some(40), ..ModelOptions::default() };
let model = DenseModel::load(&ctx, &dir, options)?;
// ... run A as in example 3 ...
assert_eq!(ops::argmax(&got), ops::argmax(&want.logits));
let rel = ops::max_abs_diff(&got, &want.logits) / want.logits.iter().fold(0.0f32, |m, v| m.max(v.abs()));
assert!(rel < 4e-3);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Pitfalls: the reference holds the model in f32 (4 bytes per weight), so use it on small models; expect differences of a few 1e-3 relative (f16 KV cache, f16 GEMM staging); use `--release`.

## 10. Read a quantized weight

Goal: see how a checkpoint stores a layer.

```rust
use bellows_model::safetensors::{Checkpoint, LinearFormat};

let ckpt = Checkpoint::open(&dir)?;
let w = ckpt.linear("model.layers.0.mlp.down_proj.weight")?;
match w.format {
    LinearFormat::Bf16 => println!("bf16 {:?}", w.shape),
    LinearFormat::Fp8 { bn, bk } => println!("float8, scale blocks {bn} x {bk}"),
    LinearFormat::Int4 { group } => println!("int4, groups of {group}"),
    LinearFormat::Gguf(ty) => println!("GGUF {ty:?}, {} slot bytes per block", ty.slot_bytes()),
}
let dense: Vec<f32> = w.to_f32()?;                         // dequantized [n, k]
# Ok::<(), bellows_model::Error>(())
```

Effect: the same weight the GPU receives, and its f32 value. Pitfalls: int4 layers have no `.weight` tensor (`_packed` or `qweight`), yet `linear` finds them under the `.weight` name; `Checkpoint::names()` lists the stored names, not these. *Checked 2026-12-04:* run on Qwen3-1.7B (bf16, `[2048, 6144]`), Qwen3.5-9B-FP8-dynamic (scale blocks 1 x 12288) and Qwen3-30B-A3B w4a16 (`layers.0.mlp.experts.0.down_proj.weight`: int4, groups of 128), each dequantized with `to_f32`.
