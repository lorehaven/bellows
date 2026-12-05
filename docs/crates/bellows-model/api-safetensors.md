---
title: "API: safetensors"
parent: bellows-model
nav_order: 9
---

`bellows_model::safetensors` (`src/safetensors.rs`): the tensors of a checkpoint by name, from `.safetensors` files (single or sharded with `model.safetensors.index.json`) or, through [`gguf_model`](api-gguf-model.md), from a GGUF file under HF tensor names. Files are read with `File::seek` + `read_exact` per tensor, never memory-mapped (mapping would need `unsafe`, and weights are copied to the GPU once anyway). The module doc comment only mentions safetensors; the GGUF path was added later.

Byte layouts and the quantization formats are in [Formats](formats.md).

## `TensorInfo`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,         // bellows_core::DType
    pub shape: Vec<usize>,
    // private: file index, absolute byte range, GGUF type and Transform
}
```

A tensor's entry. For GGUF tensors `dtype` is `DType::BF16` when the stored type is `BF16` and `DType::F32` for every other type (including the quantized ones), and `shape` is the HF row-major shape (the expert dimension removed for `Transform::Expert`).

### `TensorInfo::len_bytes`

```rust
pub fn len_bytes(&self) -> usize
```

Bytes of the tensor in its file (for GGUF: the stored, possibly quantized bytes).

### `TensorInfo::elements`

```rust
pub fn elements(&self) -> usize   // product of shape
```

## `LinearFormat`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearFormat {
    Bf16,
    Fp8 { bn: usize, bk: usize },
    Int4 { group: usize },
    Gguf(GgmlType),
}
```

How [`Linear`](#linear) weights are stored:

* `Bf16`: two bytes per weight, row-major `[n, k]`.
* `Fp8 { bn, bk }`: float8 e4m3, one byte per weight, with an f32 scale per `bn x bk` block.
* `Int4 { group }`: unsigned 4-bit, eight per little-endian u32 along k (k = 8j + i at bits 4i), with a scale and a zero point per row and group of `group` along k: `w = (q - zero) * scale`.
* `Gguf(ty)`: GGUF blocks, each row `k / block_elems` blocks in 4-byte slots ([`GgmlType::slot_bytes`](api-gguf.md#ggmltypeslot_bytes)).

## `Linear`

```rust
#[derive(Debug, Clone)]
pub struct Linear {
    pub bytes: Vec<u8>,
    pub shape: Vec<usize>,          // [n, k]: output rows, input columns
    pub scales: Option<Vec<f32>>,
    pub format: LinearFormat,
}
```

A linear layer's weight read from a checkpoint (see [`Checkpoint::linear`](#checkpointlinear)), as the GPU kernels take it. `scales` is row-major `[ceil(n / bn), ceil(k / bk)]` for float8 and `[n, k / group, 2]` (scale, zero) for int4; `None` for bf16 and GGUF.

### `Linear::stack`

```rust
pub fn stack(parts: Vec<Linear>) -> Result<Linear>
```

Stacks weights with the same input size along the output dimension (q/k/v, gate/up). Rules:

* `Format("stack of no weights")` for an empty list; `Format("stacked weights differ in input size")` when a part is not 2-D or its `k` differs.
* GGUF: all parts must have the same type (`Unsupported("stacked GGUF weights of different types (see stack_runs)")`); bytes are concatenated.
* All `Bf16`: bytes concatenated.
* Quantized: mixing with `Bf16` is `Unsupported("stacking quantized with bf16 weights")`. Per-tensor float8 scales are first spread per channel (`Fp8 { bn: 1, bk }`). All parts must then have the same format and every part but the last a whole number of `bn`-row blocks, else `Unsupported("stacked quantized weights with different blocks")`. Scales are concatenated.

### `Linear::stack_runs`

```rust
pub fn stack_runs(parts: Vec<Linear>) -> Result<Vec<Linear>>
```

[`stack`](#linearstack) where GGUF parts may differ in type (a GGUF file picks the type per tensor): consecutive parts of one type are stacked, giving one weight per run. Without GGUF parts the result is always one weight (a single part is returned as is). The GPU loader uploads each run as one part of a multi-part weight (see [Memory: mixed-format weights](memory.md#mixed-format-fused-weights)).

### `Linear::to_f32`

```rust
pub fn to_f32(&self) -> Result<Vec<f32>>
```

The weight as f32 `[n, k]`, dequantized. `Format("linear of shape {shape:?}")` when not 2-D; GGUF decode errors. Used by the CPU reference.

### `Linear::rows`

```rust
pub fn rows(&self, start: usize, len: usize) -> Result<Linear>
```

Output rows `start..start + len`, with their scales. `Format("rows {start}..{end} of {n}")` when out of range or empty; float8 blocks must not be cut (`Unsupported("rows {start}..{end} cut float8 blocks of {bn}")`, a per-tensor scale is spread per channel first). Used to reorder Qwen3.5's gated `q_proj` rows.

## `Checkpoint`

```rust
#[derive(Debug)]
pub struct Checkpoint {
    // private: files, tensor table
}
```

The tensors of a checkpoint, by name. Every read opens the file again; `Checkpoint` holds no open file handles.

### `Checkpoint::open`

```rust
pub fn open(dir: &Path) -> Result<Self>
```

Opens `dir/model.safetensors`, or every shard named in the `weight_map` of `dir/model.safetensors.index.json` (sorted, duplicates removed); or, when `dir` is a `.gguf` file, that file and its shards under HF tensor names ([`tensor_map`](api-gguf-model.md#tensor_map)). Only headers are read.

Experts stored fused (transformers 5's layout, e.g. Qwen3.5-35B-A3B on the Hub: `<p>.experts.gate_up_proj [E, 2I, H]` with the gate rows first, and `<p>.experts.down_proj [E, H, I]`, bf16, f16 or f32) are listed as the per-expert tensors the loaders read: `<p>.experts.<e>.gate_proj.weight [I, H]`, `up_proj.weight`, `down_proj.weight`, byte ranges of the fused tensors (nothing is copied). Fused experts in another dtype or shape keep their names, so a load refuses them as unread. Errors: `Io("{index path}: {e}")`, `Format("{index}: {e}")`, `Format("index without weight_map")`; header errors per file ([Formats: safetensors](formats.md#safetensors)); GGUF errors ([`Gguf::open`](api-gguf.md#ggufopen)).

### `Checkpoint::unread`

```rust
pub fn unread(&self, skip: impl Fn(&str) -> bool) -> Vec<String>
```

The tensors not read since `open` (every read goes through [`bytes`](#checkpointbytes)), except those `skip` returns `true` for, sorted, one entry per pattern: numbered parts (layers, experts) written `N`, as `model.layers.N.mlp.shared_expert.up_proj.weight`. `DenseModel::load` calls it last and refuses a non-empty result (see [`DenseModel::load`](api-dense.md#densemodelload)).

### `Checkpoint::file_bytes`

```rust
pub fn file_bytes(&self) -> u64
```

Total size of the checkpoint's files. The doc comment calls it "an upper bound on its weights' device memory"; it is used as such by the weights-fit check, but GGUF slot padding and GGUF embeddings expanded to bf16 can make the device copy larger (see [Memory](memory.md#before-loading-check_weights_fit)).

### `Checkpoint::gguf_types`

```rust
pub fn gguf_types(&self) -> Vec<u32>
```

The block-quantized GGUF types (ggml ids, sorted, distinct) among the tensors; empty for safetensors. `DenseModel::load` passes it to `Kernels::prepare_gguf`.

### `Checkpoint::info`

```rust
pub fn info(&self, name: &str) -> Option<&TensorInfo>
```

### `Checkpoint::has`

```rust
pub fn has(&self, name: &str) -> bool
```

### `Checkpoint::names`

```rust
pub fn names(&self) -> impl Iterator<Item = &str>
```

Every tensor name, in hash-map order (unspecified).

### `Checkpoint::bias_of`

```rust
pub fn bias_of(&self, weight: &str) -> Result<Option<Vec<f32>>>
```

The bias next to a linear weight (`<prefix>.bias` for `<prefix>.weight`), as f32; `Ok(None)` when there is none.

### `Checkpoint::bytes`

```rust
pub fn bytes(&self, name: &str) -> Result<Vec<u8>>
```

Raw little-endian bytes of a tensor as stored (for an expert of a stacked GGUF tensor: that expert's slice). `Format("checkpoint has no tensor {name}")`, `Io("{path}: {e}")`.

### `Checkpoint::bf16`

```rust
pub fn bf16(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>)>
```

A tensor as bf16 bytes, with its shape: `BF16` as stored, `F32` and `F16` converted (round to nearest even), GGUF tensors of any type decoded with their transform and converted. Other dtypes: `Unsupported("{name}: {dtype:?} weights (quantization arrives in M3)")` (the message predates the quantization support; quantized linear weights go through `linear`).

### `Checkpoint::f32`

```rust
pub fn f32(&self, name: &str) -> Result<Vec<f32>>
```

A tensor as f32 values (for the CPU reference and for small tensors the GPU keeps in f32). GGUF tensors are decoded with their transform; non-float8 dtypes are converted (`Unsupported("{name}: {dtype:?} to f32")` when `bellows_core` cannot); float8 weights, and names that only exist as int4 (`_packed`, `qweight`), go through [`linear`](#checkpointlinear) and are dequantized with their scales.

### `Checkpoint::linear`

```rust
pub fn linear(&self, name: &str) -> Result<Linear>
```

A linear layer's weight `[n, k]` as the GPU kernels take it. Chosen in this order:

1. `name` absent and ending in `.weight`: compressed-tensors `pack-quantized` when `{name}_packed` exists; AWQ when `{prefix}.qweight` exists. Both give `Int4`.
2. A GGUF tensor of a quantized type: `Gguf(ty)`, the rows reordered by its `Rows` transform, the blocks copied into slots. `k` must be a whole number of blocks (`Format("{name}: {k} columns are not whole {ty:?} blocks")`); the tensor must be 2-D.
3. Any other dtype than `F8_E4M3` (and GGUF float tensors): `Bf16` through [`bf16`](#checkpointbf16).
4. `F8_E4M3`: `Fp8`, with f32 scales from `{name}_scale` (compressed-tensors) or `{name}_scale_inv` (block-quantized FP8 checkpoints); the block size follows from the scale count and shape.

The int4 and float8 rules and their errors are in [Formats: quantized weights](formats.md#quantized-linear-weights).
