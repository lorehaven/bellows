---
title: "API: gguf"
parent: bellows-model
nav_order: 6
---

`bellows_model::gguf` (`src/gguf.rs`): GGUF files (llama.cpp's format): the header, metadata and tensor table, single file or split into `-NNNNN-of-NNNNN.gguf` shards, and the block formats bellows decodes. A quantized tensor is rows of blocks along k (`ne[0]`); every block holds `block_elems` weights in `block_bytes`. For the GPU the blocks are copied into 4-byte aligned slots ([`slot_bytes`](#ggmltypeslot_bytes)) so the kernels read whole words; nothing else changes. Byte layouts are in [Formats: GGUF](formats.md#gguf).

This module reads files; mapping a file onto HF tensor names and a `config.json` is [`gguf_model`](api-gguf-model.md).

## `GgmlType`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32, F16, BF16,
    Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
    Q4_K, Q5_K, Q6_K,
    IQ4_NL, IQ4_XS, IQ3_XXS, IQ2_XXS,
}
```

The tensor types bellows reads. Other types are refused with their ggml name.

| Variant | id | `block_elems` | `block_bytes` | `slot_bytes` | `quantized` |
|---|---|---|---|---|---|
| `F32` | 0 | 1 | 4 | 4 | no |
| `F16` | 1 | 1 | 2 | 4 | no |
| `Q4_0` | 2 | 32 | 18 | 20 | yes |
| `Q4_1` | 3 | 32 | 20 | 20 | yes |
| `Q5_0` | 6 | 32 | 22 | 24 | yes |
| `Q5_1` | 7 | 32 | 24 | 24 | yes |
| `Q8_0` | 8 | 32 | 34 | 36 | yes |
| `Q4_K` | 12 | 256 | 144 | 144 | yes |
| `Q5_K` | 13 | 256 | 176 | 176 | yes |
| `Q6_K` | 14 | 256 | 210 | 212 | yes |
| `IQ2_XXS` | 16 | 256 | 66 | 68 | yes |
| `IQ3_XXS` | 18 | 256 | 98 | 100 | yes |
| `IQ4_NL` | 20 | 32 | 18 | 20 | yes |
| `IQ4_XS` | 23 | 256 | 136 | 136 | yes |
| `BF16` | 30 | 1 | 2 | 4 | no |

(`slot_bytes` of the float types is never used: float tensors are converted to bf16 or f32 on the host.)

### `GgmlType::from_id`

```rust
pub fn from_id(id: u32) -> Result<Self>
```

The type of a ggml id. Any other id is `Error::Unsupported("GGUF tensor type {name} (id {id})")`, with ggml's name for ids 0..=39 (`Q2_K`, `Q3_K`, `Q8_K`, `IQ2_XS`, `IQ1_S`, `IQ3_S`, `IQ2_S`, `I8`, `I16`, `I32`, `I64`, `F64`, `IQ1_M`, `Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`, `TQ1_0`, `TQ2_0`, `IQ4_NL_4_4`, `IQ4_NL_4_8`, `IQ4_NL_8_8`, `MXFP4`, the retired `Q4_2`, `Q4_3`, `Q8_1`) and `unknown` beyond.

### `GgmlType::id`

```rust
pub const fn id(self) -> u32
```

The ggml type id (the table above). The kernels take this id (`WeightFormat::Gguf { ty }`).

### `GgmlType::block_elems`

```rust
pub const fn block_elems(self) -> usize
```

Weights per block: 1 for the float types, 32 for `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, 256 for the K and the other i-quants.

### `GgmlType::block_bytes`

```rust
pub const fn block_bytes(self) -> usize
```

Bytes per block in the file.

### `GgmlType::slot_bytes`

```rust
pub const fn slot_bytes(self) -> usize   // block_bytes rounded up to a multiple of 4
```

Bytes per block on the GPU: the block padded to a whole number of 4-byte words.

### `GgmlType::quantized`

```rust
pub const fn quantized(self) -> bool
```

Whether the type is block-quantized (decoded by the kernels) rather than plain floats (`F32`, `F16`, `BF16`).

### `GgmlType::bytes_of`

```rust
pub fn bytes_of(self, elems: usize) -> Result<usize>
```

Bytes of `elems` weights in the file: `elems / block_elems * block_bytes`. `Error::Format("{elems} weights are not whole {type:?} blocks")` when `elems` is not a multiple of `block_elems`.

### `GgmlType::to_slots`

```rust
pub fn to_slots(self, raw: &[u8]) -> Vec<u8>
```

Copies file blocks into 4-byte slots, zero-padded. Returns `raw` unchanged (copied) when `block_bytes == slot_bytes`. Trailing bytes that are not a whole block are dropped. Does not fail.

```rust
use bellows_model::gguf::GgmlType;
let slots = GgmlType::Q8_0.to_slots(&[0u8; 68]);   // two 34-byte blocks
assert_eq!(slots.len(), 72);                       // two 36-byte slots
```

### `GgmlType::dequantize`

```rust
pub fn dequantize(self, raw: &[u8]) -> Result<Vec<f32>>
```

Decodes file bytes (whole blocks) to f32, `block_elems` values per block, in ggml's element order. `Error::Format("{n} bytes are not whole {type:?} blocks")` otherwise. Pure CPU code; agrees with gguf-py's dequantization for every quantized type except `IQ4_NL`, which has no fixture (see [Testing](testing.md)).

## `MetaValue`

```rust
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
}
```

A metadata value. All GGUF integer types (u8, i8, u16, i16, u32, i32, u64, i64) become `Int` (a u64 above `i64::MAX` wraps to a negative value); f32 and f64 become `Float`; strings are decoded lossily from UTF-8.

| Method | Signature | Returns |
|---|---|---|
| `as_u64` | `pub fn as_u64(&self) -> Option<u64>` | an `Int` that is not negative |
| `as_f64` | `pub fn as_f64(&self) -> Option<f64>` | a `Float`, or an `Int` converted |
| `as_str` | `pub fn as_str(&self) -> Option<&str>` | a `Str` |
| `as_array` | `pub fn as_array(&self) -> Option<&[MetaValue]>` | an `Array` |
| `as_bool` | `pub fn as_bool(&self) -> Option<bool>` | a `Bool`, or an `Int` (non-zero is `true`) |

## `GgufTensor`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    pub dims: Vec<usize>,   // ggml dims: ne[0] = row length, fastest first
    pub ty: GgmlType,
    pub file: usize,        // index into Gguf::files
    pub start: u64,         // absolute byte offset in its file
    pub bytes: usize,       // bytes in the file
}
```

One tensor of the file.

### `GgufTensor::shape`

```rust
pub fn shape(&self) -> Vec<usize>
```

Row-major shape, outermost first (the reverse of `dims`), as safetensors gives it: a weight with `dims` `[k, n]` has shape `[n, k]`.

### `GgufTensor::elements`

```rust
pub fn elements(&self) -> usize   // product of dims
```

## `Gguf`

```rust
#[derive(Debug)]
pub struct Gguf {
    pub files: Vec<PathBuf>,                    // the shards, in order
    pub meta: HashMap<String, MetaValue>,       // metadata of the first file
    pub tensors: HashMap<String, GgufTensor>,   // tensors of every shard
}
```

A GGUF model: metadata of the first file, tensors of every shard.

### `Gguf::open`

```rust
pub fn open(path: &Path) -> Result<Self>
```

Opens a `.gguf` file and, for a split model, its other shards: a file named `<base>-<i>-of-<TTTTT>.gguf` where `TTTTT` is exactly five digits stands for `<base>-00001-of-TTTTT.gguf` ... `<base>-TTTTT-of-TTTTT.gguf`, all of which must exist. Each file's header, metadata and tensor table are read (not the tensor data). Checks and errors:

* `Io("{path}: {e}")` when a file cannot be opened or ends early.
* `Format("{path}: not a GGUF file")`: magic is not `GGUF`.
* `Unsupported("{path}: GGUF version {v}")`: version other than 2 or 3.
* `Format("{path}: {n} tensors, {m} keys")`: more than `1 << 20` tensors or keys.
* `Format("{path}: string of {n} bytes")`: a string longer than `1 << 26` bytes.
* `Format("{path}: array of {n} values")`: an array longer than `1 << 24` values.
* `Format("{path}: metadata type {t}")`: an unknown value type. `Format("{path}: metadata arrays nested more than 4 deep")`: arrays nested deeper than 4 levels.
* `Format("{name}: {n} dims")`: more than 4 dimensions.
* `Unsupported("{name}: not supported yet: GGUF tensor type {type} (id {id})")`: a tensor type bellows does not read (the inner `Error` is formatted into the message, so the text carries "not supported yet" twice when displayed).
* `Format("{name}: {elems} weights are not whole {type:?} blocks")`.
* `Format("{name}: data past the end of {path}")`: the tensor's bytes end past the file, or its element count or end offset overflows (computed with checked arithmetic, so a crafted header cannot wrap past the check). `Format("{elems} {type:?} weights overflow")` when the byte count overflows.

Tensor data starts at the end of the tensor table rounded up to `general.alignment` (default 32). Later shards' tensors overwrite earlier ones of the same name; only the first shard's metadata is kept.

### `Gguf::raw`

```rust
pub fn raw(&self, name: &str) -> Result<Vec<u8>>
```

Raw file bytes of a tensor (`bytes` bytes from `start`). `Format("GGUF has no tensor {name}")`, `Io` on read errors.

### `Gguf::arch`

```rust
pub fn arch(&self) -> &str
```

`general.architecture`, or `""`.

### `Gguf::arch_key`

```rust
pub fn arch_key(&self, key: &str) -> Option<&MetaValue>
```

The metadata value `<arch>.<key>` (e.g. `arch_key("block_count")` reads `qwen35.block_count`).

### `Gguf::file_bytes`

```rust
pub fn file_bytes(&self) -> u64
```

Total size of the shard files (files whose metadata cannot be read count 0).
