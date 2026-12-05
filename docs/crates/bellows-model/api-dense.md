---
title: "API: dense"
parent: bellows-model
nav_order: 4
---

`bellows_model::dense` (`src/dense.rs`): the decoder on the GPU, running batches over a paged KV cache. It covers every decoder in [Architectures](architectures.md): Llama-family attention layers (with or without q/k norms and biases), Qwen3.5 gated attention and gated `DeltaNet` layers, dense `SwiGLU` and mixture-of-experts MLPs, and the Qwen3.5 vision tower when the checkpoint has one.

Per attention layer: `rmsnorm -> q|k|v (one fused projection) -> [q/k norm] -> rope -> store k, v in their blocks -> attention -> [* sigmoid(gate)] -> o (+= residual)`. Per `DeltaNet` layer: `rmsnorm -> qkv|z|b|a (fused) -> causal conv + SiLU (continuing from the slot's conv state) -> conv state update -> gated delta rule with the gated norm -> out (+= residual)`. Then `rmsnorm -> gate|up (fused) -> silu*mul -> down (+= residual)`, or for a sparse layer `router -> softmax top-k (per-expert pair lists built on the GPU) -> every expert's gate|up for its pairs -> silu*mul -> down -> weighted sum (+= residual)`. At the end the rows that want output are gathered, normed, and either projected to logits or returned as hidden states.

Which blocks belong to which sequence is the caller's business (the engine's block manager): the model only reads the block tables it is given.

## `KvFormat` (re-export)

```rust
pub use bellows_kernels::KvFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFormat {
    #[default]
    F16,   // two f16 per u32 word
    Fp8,   // four float8 e4m3 per word, scale 1, saturating at +-448 (vLLM's --kv-cache-dtype fp8)
}
impl KvFormat { pub fn bytes(self) -> u64 }   // bytes per cached value: 2 or 1
```

Defined in [bellows-kernels](../bellows-kernels/index.md); re-exported so callers can fill [`ModelOptions::kv`](#modeloptions) without depending on the kernels crate. Encoders and the vision tower use `F16` only.

## `ModelOptions`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct ModelOptions {
    pub max_model_len: u32,
    pub max_batch_tokens: u32,
    pub max_seqs: u32,
    pub block_size: u32,
    pub gpu_memory_utilization: f32,
    pub kv_blocks: Option<u32>,
    pub kv: KvFormat,
    pub vision: bool,
    pub reserve_bytes: u64,
    pub fp8_activations: bool,
    pub draft_rows: u32,
    pub draft_seqs: u32,
    pub mtp: bool,
}
impl Default for ModelOptions;
```

Sizing of a loaded model. Every field, its default and its valid range are in [Configuration](configuration.md#modeloptions). Defaults: `max_model_len` 4096, `max_batch_tokens` 2048, `max_seqs` 64, `block_size` 16, `gpu_memory_utilization` 0.9, `kv_blocks` `None`, `kv` `KvFormat::F16`, `vision` `true`, `reserve_bytes` `1 << 30` (1 GiB), `fp8_activations` `true`, `draft_rows` and `draft_seqs` 0 (no speculative decoding), `mtp` `false`.

## `Row`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    pub token: u32,
    pub position: u32,
    pub seq: u32,      // index into Batch::tables
}
```

One token of a batch.

## `Output`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    Logits,   // logits over the vocabulary
    Hidden,   // hidden state after the final norm (embedding models pool this)
}
```

What a row should return. For [`EncoderModel`](api-encoder.md#encodermodel) only `Hidden` is accepted, and it returns the classifier logits.

## `Batch`

```rust
#[derive(Debug, Clone, Default)]
pub struct Batch {
    pub rows: Vec<Row>,
    pub tables: Vec<Vec<u32>>,
    pub outputs: Vec<(u32, Output)>,
    pub states: Vec<u32>,
    pub rope3: Vec<[u32; 3]>,
    pub embeds: Vec<(u32, Vec<f32>)>,
    pub drafts: Vec<u32>,
    pub keep_hidden: bool,
}

pub const NO_DRAFT: u32 = u32::MAX;
```

A forward pass: a flat list of rows; a batch freely mixes prefill chunks with single decode tokens of different sequences.

| Field | Meaning |
|---|---|
| `rows` | The tokens, in any order of sequences; for recurrent models each sequence's rows must be one consecutive run of consecutive positions. |
| `tables` | Block ids of each sequence, in position order; must cover every row's position (`position / block_size < table.len()`). Sequence `s` is `tables[s]`. |
| `outputs` | Rows that return something (index into `rows`), with what. |
| `states` | Recurrent state slot of each sequence (`< max_seqs`, distinct), for models with linear attention layers; others ignore it. |
| `rope3` | Multimodal rotary positions (t, h, w), one per row, or empty for `position` everywhere. |
| `embeds` | Input embeddings replacing the token embeddings of rows `first..`: `(first row, rows * hidden values)` (image features). |
| `drafts` | Speculative decoding: per sequence, the draft area (`< draft_seqs`, distinct) of a sequence whose last rows are draft tokens, or `NO_DRAFT`; empty when no sequence has drafts. A recurrent model keeps its state after each of that sequence's rows but the last in the area, for [`rewind`](#densemodelrewind); others ignore it. |
| `keep_hidden` | Keep every row's final-normed hidden state on the device for the [`mtp_draft`](#densemodelmtp_draft) that follows (until the next pass). Needs a loaded MTP head: `Format("keep_hidden without an MTP head")` otherwise. |

`DenseModel::forward` checks a batch before running it; see [`forward`](#densemodelforward) for the rules.

## `BatchOutput`

```rust
#[derive(Debug, Clone, Default)]
pub struct BatchOutput {
    pub logits: Vec<f32>,   // vocab values per Logits output
    pub hidden: Vec<f32>,   // hidden values per Hidden output
}
```

Results in the order of `Batch::outputs`, each list holding only its kind: the `i`-th `Logits` output is `logits[i * vocab..(i + 1) * vocab]`, the `j`-th `Hidden` output `hidden[j * hidden..]`. Both are empty when the batch asks for nothing.

## `DenseModel`

```rust
pub struct DenseModel {
    pub config: ModelConfig,
    pub options: ModelOptions,
    // private: Vulkan context, kernels, weights, KV cache, recurrent states, vision tower, workspace
}
impl fmt::Debug for DenseModel;   // architecture, layers, num_blocks, ..
```

A decoder loaded onto one device. `forward` takes `&self` and serializes on an internal `Mutex` around the workspace, so one model runs one pass at a time. `DenseModel` is `Send` (bellows-engine's `Model: Send` trait is implemented for it). All device memory (weights, workspace, KV cache, recurrent state) is allocated in `load`; `forward` allocates none.

### `DenseModel::load`

```rust
pub fn load(ctx: &Context, dir: &std::path::Path, options: ModelOptions) -> Result<Self>
```

Loads the weights, allocates the workspace, then gives the KV cache what is left of the memory budget. `dir` is a model directory or a `.gguf` file (as [`resolve`](api.md#resolve) returns). Steps, in order:

1. [`ModelConfig::from_dir`](api-config.md#modelconfigfrom_dir), then [`check_dense`](api-config.md#modelconfigcheck_dense).
2. Options check: `block_size`, `max_batch_tokens`, `max_seqs` and `max_model_len` must be non-zero, else `Format("bad options {options:?}")`; with a `sliding_window`, `max_model_len` must not exceed it (`Unsupported("sliding-window attention: ...")`, see [Architectures](architectures.md)).
3. [`Checkpoint::open`](api-safetensors.md#checkpointopen), then the weights-fit check: the checkpoint's file size against the device room (see [Memory](memory.md#before-loading-check_weights_fit)).
4. Shape checks of linear attention (`k_dim` = `v_dim` = 128, `conv_kernel` = 4, `v_heads` a multiple of `k_heads`) and of `rotary_dim` (even, at most `head_dim`).
5. Every layer's weights read and uploaded in their stored format; fused projections stacked (q|k|v, gate|up, qkv|z|b|a, all experts' gate|up and down). Norms and embeddings are uploaded as bf16; `DeltaNet` conv, `A_log`, `dt_bias` and norm weights as f32.
6. The token embedding, `lm_head` (unless `tie_embeddings`), the final norm, and the rotary table for `max_model_len` positions.
7. `Kernels::new` and `prepare_gguf` for the GGUF types present.
8. The vision tower, when `options.vision`, `dir` is not a GGUF file, `config.json` has a `vision_config` and the checkpoint has `model.visual.patch_embed.proj.weight`.
8a. [`Checkpoint::unread`](api-safetensors.md#checkpointunread): a tensor none of the steps above read is refused, `Unsupported("{model_type} ({architecture}): tensors bellows does not use: ...")`. Skipped: `model.visual.*` when the vision tower was not loaded, `mtp.*` when the MTP head was not, `*.weight_shape` (compressed-tensors' shape records) and `lm_head.weight` of a tied model.
9. The workspace, the recurrent-state check and buffers, then the KV pool (see [Memory](memory.md)).

Errors: everything from the config, checkpoint and format readers ([Errors](errors.md)); `Format` and `Unsupported` texts for shapes; the three memory refusals in [Memory](memory.md); `Gpu` for allocation failures. A model that fits leaves `num_blocks() >= ceil(max_model_len / block_size)`.

### `DenseModel::forward`

```rust
pub fn forward(&self, batch: &Batch) -> Result<BatchOutput>
```

Runs one batch. The batch is checked first; every violation is `Error::Format` and nothing runs:

| Rule | Message |
|---|---|
| `1 <= rows.len() <= max_batch_tokens` | `{n} rows (1..={max_batch_tokens} allowed)` |
| `tables.len() <= max_seqs` | `{n} sequences (max {max_seqs})` |
| `Logits` outputs `<= max_seqs + draft_rows * min(draft_seqs, max_seqs)` (capped at `max_batch_tokens`) | `{n} logits outputs (max {m})` |
| each table at most `ceil(max_model_len / block_size)` long | `block table longer than max_model_len` |
| every block id `< num_blocks()` | `block {b} outside the pool of {num_blocks}` |
| every row's `seq` has a table | `row of sequence {seq} without a table` |
| every token `< vocab` | `token {t} is outside the vocabulary` |
| `position < max_model_len` and covered by its table | `position {p} not covered by its block table` |
| every output row index `< rows.len()` | `output row {i} out of range` |
| the same bound, from the logits buffer | `{n} logits outputs; at most {m} per pass` |
| `rope3` empty or one per row | `{n} multimodal positions for {rows} rows` |
| each `embeds` entry non-empty, a whole number of rows, inside the batch | `embeddings for rows {first}.. do not fit the batch` |
| recurrent models: one state slot per table | `{n} state slots for {m} sequences` |
| recurrent models: slots `< max_seqs` and distinct | `state slot {s} out of range or repeated` |
| recurrent models: rows of a sequence at consecutive positions | `rows of a sequence must be consecutive positions` |
| recurrent models: one run of rows per sequence | `sequence {s} split across the batch` |
| recurrent models: `drafts` empty or one per table | `{n} draft areas for {m} sequences` |
| recurrent models: draft areas `< draft_seqs` and distinct | `draft area {d} out of range or repeated` |
| recurrent models: a sequence with a draft area has at most `draft_rows + 1` rows | `{n} rows with a draft area; at most {m} (--speculative tokens + 1)` |

Then it writes each row's K and V into slot `table[position / block_size] * block_size + position % block_size`, attends over the sequence's blocks (positions `0..=position`), and for recurrent models continues each sequence from its state slot (a sequence whose first row is position 0 starts from a zero state). The pass is recorded into command buffers and submitted, resubmitting every `4096 / rows` layers (see [Memory](memory.md#submission-splitting)); the call blocks until the GPU is done and the outputs are read back. A poisoned workspace lock gives `Format("workspace lock poisoned")`; GPU failures are `Error::Gpu`.

Non-recurrent models accept rows in any order and any number of runs per sequence; nothing checks that the K/V of earlier positions were written by an earlier pass: that is the caller's contract.

Example: two sequences, one prefilling and one decoding, in one pass (from `tests/qwen3.rs`):

```rust
use bellows_model::dense::{Batch, Output, Row};

let rows = |t: &[u32], from: usize, seq: u32| -> Vec<Row> {
    t.iter().enumerate().skip(from).map(|(p, &tok)| Row { token: tok, position: p as u32, seq }).collect()
};
// A: everything but the last token was run before; B: its second half.
let mut batch = Batch { rows: rows(A, A.len() - 1, 0), tables: vec![vec![17, 3, 30], vec![5, 39, 0, 21, 8]], ..Batch::default() };
batch.rows.extend(rows(B, B.len() / 2, 1));
batch.outputs = vec![(0, Output::Logits), (batch.rows.len() as u32 - 1, Output::Logits)];
let out = model.forward(&batch)?;
let (logits_a, logits_b) = out.logits.split_at(model.vocab_size());
# Ok::<(), bellows_model::Error>(())
```

### `DenseModel::prepare_images`

```rust
pub fn prepare_images(&self, prompt: &[u32], images: &[VisionInput]) -> Result<ImagePrompt>
```

Runs the vision tower over a prompt's images (in order) and places the results: each image takes the next run of `image_token` tokens in `prompt`, which must have exactly the image's embedding count ([`VisionInput::tokens`](api-vision.md#visioninputtokens)). For models with `mrope_section` it also computes the prompt's (t, h, w) positions with [`mrope_positions`](api-vision.md#mrope_positions); otherwise `positions` is empty and `delta` 0. Errors: `Unsupported("this model takes no images")` without a loaded tower; `Format("more images than placeholders in the prompt")`, `Format("an image needs {n} placeholder tokens in the prompt")`, `Format("more placeholders than images in the prompt")`; tower errors from [`VisionTower::encode`](api-vision.md#visiontowerencode).

The caller then feeds the prompt in one or more batches with `Batch::embeds` holding the parts of `ImagePrompt::embeds` that fall in each batch (row indexes relative to the batch) and `Batch::rope3` from [`ImagePrompt::position`](api-vision.md#imageprompt). See [Usage: image prompts](usage.md#7-a-prompt-with-an-image).

### `DenseModel::rewind`

```rust
pub fn rewind(&self, rewinds: &[Rewind]) -> Result<()>

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rewind { pub state: u32, pub draft: u32, pub row: u32 }
```

Rolls sequences' recurrent state back after rejected drafts: state slot `state` gets the conv and delta state as it was after row `row` of its last pass (0 = the run's first row), which ran with draft area `draft`. One submission of buffer copies (per linear layer two copies per rewind: about 147 MiB for the 27B), blocking. Rows after `row` are forgotten; their K/V stay in the cache and are overwritten when those positions are computed again, as attention never reads past a row's own position. Nothing to do (`Ok`) for models without recurrent state or an empty list. Error: `Format("bad rewind {r:?}")` when `state >= max_seqs`, `draft >= min(draft_seqs, max_seqs)` or `row >= draft_rows`. A rewind must come before the next `forward` that uses the same draft area, which overwrites the snapshots. Test: `tests/qwen35.rs` `draft_rows_roll_back_to_the_accepted_state`.

### `DenseModel::has_mtp`

```rust
pub fn has_mtp(&self) -> bool
```

Whether the multi-token-prediction head is loaded: [`ModelOptions::mtp`](configuration.md#modeloptions) and a checkpoint that has one.

### `DenseModel::mtp_draft`

```rust
pub fn mtp_draft(&self, seqs: &[MtpSeq], min_prob: f32) -> Result<Vec<Vec<u32>>>

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpSeq {
    pub first_row: u32,
    pub next: Vec<u32>,
    pub position: u32,
    pub table: Vec<u32>,
    pub drafts: u32,
}
```

Drafts with the MTP head after a [`forward`](#densemodelforward) with `keep_hidden`. Per sequence: rows `first_row ..` of that pass, at positions `position ..`, each paired with the token that followed it (`next[i]`: the next prompt token, an accepted draft, and last the token just sampled). One head pass over all of them writes the head's K/V at those positions (the head attends over every earlier position, so it must be fed every row the model computes, prefill included) and, from each sequence's last row, picks the first draft; each further draft is a one-row head pass fed the head's own output hidden state and the draft before it, as vLLM's MTP proposer does. `drafts` is the most wanted (0: only feed the rows); a sequence stops at a pick whose softmax probability is below `min_prob`, which is dropped. Picks are greedy, on the GPU (`argmax` kernel: 8 bytes read back per pick, not the logits). Returns the drafts per sequence, in order.

The head is `fc(cat(enorm(embed(next)), hnorm(hidden)))`, one gated-attention decoder layer (its own KV cache, indexed by the same block tables), `norm`, and the model's LM head. Rows use plain positions: multimodal (t, h, w) positions are not applied, which only costs draft quality on prompts with images. `table` must cover the rows that feed drafts back (`position + next.len() + drafts - 2`).

Errors: `Unsupported("the model has no MTP head")`; `Format` when a sequence's `next` is empty or its rows leave `max_model_len` or its table; the [`forward`](#densemodelforward) checks on the head's batches. Tests: `tests/qwen35.rs` `mtp_head_drafts_the_greedy_continuation` (Qwen/Qwen3.5-0.8B; the head's first draft matches greedy decoding 39 times of 40, and 0 times with its two inputs swapped).

### `DenseModel::recurrent`

```rust
pub fn recurrent(&self) -> bool
```

Whether layers keep per-sequence recurrent state (`config.linear.is_some()`): [`Batch::states`](#batch) is then needed.

### `DenseModel::device_lost`

```rust
pub fn device_lost(&self) -> bool
```

Whether the GPU hung or was lost (`Context::is_lost`); every later `forward` fails too.

### `DenseModel::num_blocks`

```rust
pub fn num_blocks(&self) -> u32
```

KV blocks in the pool (valid block ids are `0..num_blocks()`).

### `DenseModel::block_size`

```rust
pub fn block_size(&self) -> u32   // options.block_size
```

### `DenseModel::hidden_size`

```rust
pub fn hidden_size(&self) -> usize   // config.hidden: length of a Hidden output
```

### `DenseModel::vocab_size`

```rust
pub fn vocab_size(&self) -> usize    // config.vocab: length of a Logits output
```

### `DenseModel::device_bytes`

```rust
pub fn device_bytes(&self) -> u64
```

Bytes of device-local memory held by the model's context (`Context::allocated_bytes`: device buffers only, host-visible staging, upload and readback buffers not included). Counts everything allocated through the same `Context`, not only this model.

### `DenseModel::vision_config`

```rust
pub fn vision_config(&self) -> Option<&VisionConfig>
```

The vision tower's settings when the tower is loaded, else `None`.
