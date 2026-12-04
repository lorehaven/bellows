---
title: "API: encoder"
parent: bellows-model
nav_order: 5
---

`bellows_model::encoder` (`src/encoder.rs`): RoBERTa-family encoders with a sequence-classification head (XLM-RoBERTa cross-encoders such as `BAAI/bge-reranker-v2-m3`), on the GPU and on the CPU.

Per sequence: word + position (+ token type 0) embeddings -> layer norm -> per layer `q,k,v (bias) -> attention over the whole sequence -> o (bias, += residual) -> layer norm -> dense (bias) -> gelu -> dense (bias, += residual) -> layer norm` (post-norm), then the head on the first token (`<s>`): `dense -> tanh -> out_proj`, one logit per label.

The GPU model runs the engine's [`Batch`](api-dense.md#batch)es: every sequence must arrive whole, in one pass. K and V go through the same paged cache and kernels as the decoder (an identity rotary table, then bidirectional flash attention); the pool only holds one batch, since a sequence lives for a single pass.

## `EncoderConfig`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub architecture: String,     // architectures[0]
    pub model_type: String,       // model_type
    pub hidden: usize,            // hidden_size (required)
    pub intermediate: usize,      // intermediate_size (required)
    pub layers: usize,            // num_hidden_layers (required)
    pub heads: usize,             // num_attention_heads (required)
    pub vocab: usize,             // vocab_size (required)
    pub max_positions: usize,     // max_position_embeddings (required): rows of the position table
    pub position_offset: usize,   // pad_token_id + 1 (pad_token_id default 1): position ids start here
    pub eps: f32,                 // layer_norm_eps, default 1e-5
    pub labels: usize,            // entries of id2label, else num_labels, else 2
}
```

What the encoder reads from `config.json`.

### `EncoderConfig::from_dir`

```rust
pub fn from_dir(dir: &std::path::Path) -> Result<Self>
```

Reads `dir/config.json` (`Error::Io("{path}: {e}")` on failure) and calls `from_json`. GGUF files are not accepted.

### `EncoderConfig::from_json`

```rust
pub fn from_json(text: &str) -> Result<Self>
```

Errors:

* `Format("config.json: {e}")`: not JSON.
* `Unsupported("encoder {architecture} ({model_type}): only RoBERTa/XLM-RoBERTa sequence classifiers (rerankers) for now")`: `model_type` not `xlm-roberta` or `roberta`, or `architectures[0]` not ending in `ForSequenceClassification`.
* `Unsupported("hidden_act {act}")`: `hidden_act` present and not `"gelu"`.
* `Unsupported("relative position embeddings")`: `position_embedding_type` present and not `"absolute"`.
* `Format("config.json has no {k}")`: a required key is missing.

### `EncoderConfig::head_dim`

```rust
pub fn head_dim(&self) -> usize   // hidden / heads
```

### `EncoderConfig::max_len`

```rust
pub fn max_len(&self) -> usize    // max_positions - position_offset
```

Longest sequence the position table allows (8192 for `bge-reranker-v2-m3`: 8194 positions, `pad_token_id` 1). Underflows (panics in debug builds) if `position_offset > max_positions`.

## `is_encoder`

```rust
pub fn is_encoder(dir: &std::path::Path) -> bool
```

Whether `dir/config.json` exists, parses, and has `model_type` `xlm-roberta`, `roberta` or `bert`. The `bellows` binary uses it to choose between `EncoderModel` and `DenseModel`. A `bert` model passes this check but is refused by `EncoderConfig::from_json`.

## `EncoderModel`

```rust
pub struct EncoderModel {
    pub config: EncoderConfig,
    pub options: ModelOptions,   // as adjusted by load
    // private: context, kernels, weights, KV pool, workspace
}
impl fmt::Debug for EncoderModel;   // architecture, layers, ..
```

The cross-encoder on one device. `forward` serializes on an internal `Mutex`. `Send` (bellows-engine implements its `Model: Send` trait for it).

### `EncoderModel::load`

```rust
pub fn load(ctx: &Context, dir: &std::path::Path, mut options: ModelOptions) -> Result<Self>
```

Loads the model. Option handling:

* `options.kv` must be `KvFormat::F16`, else `Unsupported("an fp8 KV cache for encoders")`.
* `max_model_len` is capped at `config.max_len()`; `max_batch_tokens` is raised to at least `max_model_len`.
* The KV pool holds one full batch: `kv_blocks.unwrap_or(ceil(max_batch_tokens / block_size) + max_seqs)` blocks per layer, each `block_size * hidden * 2` bytes, for K and for V.
* `vision` is ignored. Zero `block_size`, `max_batch_tokens`, `max_seqs` or `max_model_len` is refused first (`bad options {options:?}`), as in `DenseModel::load`.
* Before any layer is allocated, the pool must fit one buffer (`{n} KV blocks exceed the device's largest buffer`) and the pools plus the checkpoint's file size must fit the device room (`the encoder needs about X GiB (weights and N KV blocks), more than the Y GiB left`).

Then: `Kernels::new`; the device must have a bidirectional flash-attention build for the head dim (`Unsupported("encoder attention needs cooperative matrices (head dim {d})")`); `Checkpoint::open`; the weights-fit check ([Memory](memory.md)); the weights. Tensor names are those of `XLMRobertaForSequenceClassification` with the body under `roberta.` (or no prefix): `embeddings.{word,position,token_type}_embeddings.weight`, `embeddings.LayerNorm.{weight,bias}`, `encoder.layer.{l}.attention.self.{query,key,value}.weight`, `encoder.layer.{l}.attention.output.dense.weight`, `encoder.layer.{l}.attention.output.LayerNorm`, `encoder.layer.{l}.intermediate.dense.weight`, `encoder.layer.{l}.output.dense.weight`, `encoder.layer.{l}.output.LayerNorm`, `classifier.dense.weight`, `classifier.out_proj.weight`. Every linear layer needs its `.bias` (`Format("{name}: no bias")`). The token-type embedding (row 0) is added into the position table at load. After loading it calls the device-room check once more and fails if nothing is left (see [Memory](memory.md)).

### `EncoderModel::forward`

```rust
pub fn forward(&self, batch: &Batch) -> Result<BatchOutput>
```

Runs one batch of whole sequences; returns `labels` logits per output, in `BatchOutput::hidden` (not `logits`). Rules (`Error::Format`):

| Rule | Message |
|---|---|
| `1 <= rows.len() <= max_batch_tokens` | `{n} rows (1..={max} allowed)` |
| `tables.len() <= max_seqs` | `{n} sequences (max {max})` |
| tokens `< vocab` | `token {t} is outside the vocabulary` |
| every row's `seq` has a table | `row without a table` |
| positions covered and block ids `< num_blocks()` | `position {p} not covered by its block table` |
| a row at position 0 starts the next sequence in table order | `encoder sequences must come in table order` |
| other rows continue their sequence at the next position | `an encoder needs whole sequences in one pass (positions 0..len in order)` |
| every table has a sequence; no sequence longer than `max_model_len` | `sequence count or length does not match the batch` |
| outputs are `Hidden`, on the last row of a sequence | `encoder outputs are Hidden, on the last row of a sequence` |

The classifier reads the first row (`<s>`) of the sequence whose last row the output names. A batch with no outputs runs and returns an empty `BatchOutput`. A block table longer than `ceil(max_model_len / block_size)` is refused (`a block table of {n} blocks (max {m})`).

```rust
use bellows_model::dense::{Batch, ModelOptions, Output, Row};
use bellows_model::encoder::EncoderModel;

let options = ModelOptions { max_model_len: 512, max_batch_tokens: 512, max_seqs: 8, ..ModelOptions::default() };
let model = EncoderModel::load(&ctx, &dir, options)?;
let bs = model.block_size();
let mut batch = Batch::default();
let mut next = 0;
for (s, tokens) in pairs.iter().enumerate() {          // tokenized "query </s></s> document" pairs
    let n = (tokens.len() as u32).div_ceil(bs);
    batch.tables.push((next..next + n).collect());
    next += n;
    batch.rows.extend(tokens.iter().enumerate().map(|(p, &t)| Row { token: t, position: p as u32, seq: s as u32 }));
    batch.outputs.push((batch.rows.len() as u32 - 1, Output::Hidden));
}
let scores = model.forward(&batch)?.hidden;          // one logit per pair (labels = 1)
# Ok::<(), bellows_model::Error>(())
```

(From `tests/encoder.rs`.)

### `EncoderModel::device_lost`

```rust
pub fn device_lost(&self) -> bool
```

Whether the GPU hung or was lost; every later `forward` fails too.

### `EncoderModel::num_blocks`

```rust
pub fn num_blocks(&self) -> u32
```

### `EncoderModel::block_size`

```rust
pub fn block_size(&self) -> u32
```

### `EncoderModel::labels`

```rust
pub fn labels(&self) -> usize   // config.labels: logits per output
```

### `EncoderModel::device_bytes`

```rust
pub fn device_bytes(&self) -> u64   // Context::allocated_bytes
```

## `ReferenceEncoder`

```rust
pub struct ReferenceEncoder {
    pub config: EncoderConfig,
    // private: f32 weights
}
impl fmt::Debug for ReferenceEncoder;
```

The encoder on the CPU in f32, straight from the checkpoint (to check the GPU).

### `ReferenceEncoder::load`

```rust
pub fn load(dir: &std::path::Path) -> Result<Self>
```

Reads the config and every tensor as f32 ([`Checkpoint::f32`](api-safetensors.md#checkpointf32)). Same tensor names as `EncoderModel::load`; no memory check.

### `ReferenceEncoder::forward`

```rust
pub fn forward(&self, tokens: &[u32]) -> Result<Vec<f32>>
```

The classifier logits of one sequence (`labels` values). `Format("{n} tokens (1..={max_len} allowed)")` for an empty or too long input. Tokens are not checked against the vocabulary (an out-of-range id panics on the slice).
