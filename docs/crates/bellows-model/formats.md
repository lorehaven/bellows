---
title: Formats
parent: bellows-model
nav_order: 15
---

The on-disk formats `bellows-model` reads, exactly as the code reads them, and what each becomes on the device. All multi-byte values are little-endian.

## Safetensors

### Files

[`Checkpoint::open(dir)`](api-safetensors.md#checkpointopen):

* `dir/model.safetensors` when it is a file; otherwise
* `dir/model.safetensors.index.json`: a JSON object whose `weight_map` object maps tensor names to shard file names. The distinct file names (sorted) are opened, each relative to `dir`. Which tensor the index assigns to which shard is not used: every shard's header is read and its tensors registered (a later shard overrides an earlier one of the same name).

### Header

```text
offset 0     u64 LE  N        header length; must be <= 100 MiB (100 << 20) and 8 + N <= file size
offset 8     N bytes          JSON object
offset 8+N   ...              tensor data; data_offsets are relative to this point
```

Each key of the JSON object other than `__metadata__` is a tensor:

```json
{"model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [2048, 1024], "data_offsets": [0, 4194304]}}
```

Checks per entry (else `Format("{path}: bad entry {name}")`): `dtype` is a string, `shape` an array of non-negative integers, `data_offsets` two integers `[s, e]` with `e >= s`, `8 + N + e <= file size`, and `e - s == product(shape) * dtype size`, all computed with checked arithmetic (an offset or shape that overflows is a bad entry, not a wrapped value that passes). Accepted dtypes (`bellows_core::DType::from_safetensors`):

| dtype | bytes | Use |
|---|---|---|
| `F32` | 4 | converted to bf16 for weights and embeddings, kept f32 for norms of `DeltaNet`, conv, `A_log`, `dt_bias`, scales |
| `F16` | 2 | converted to bf16 or f32 |
| `BF16` | 2 | uploaded as is |
| `F8_E4M3` | 1 | float8 linear weights (with a scale tensor) |
| `I32` | 4 | int4 packed weights and zero points |
| `I64`, `U8`, `I8` | 8, 1, 1 | registered, but no read path converts them (`Unsupported`) |

Any other dtype (`F8_E5M2`, `F64`, `BOOL`, `I16`, `U16`, `U32`, `U64`, ...) is refused when the header is read: `Unsupported("{name}: dtype {dtype}")`, so one such tensor anywhere in the checkpoint stops loading.

## Quantized linear weights

Linear layers (every `*_proj`, `lm_head`, the MoE router and experts, the vision tower's linears) are read through [`Checkpoint::linear`](api-safetensors.md#checkpointlinear) into a [`Linear`](api-safetensors.md#linear) `{ bytes, shape: [n, k], scales, format }`, which the GPU kernels decode in the matmul (W8A16 / W4A16: activations stay f32/f16). The format is recognised from the tensors present; `quantization_config` in `config.json` is not read.

### bf16 (and f16, f32)

`Linear { format: Bf16, scales: None }`, `bytes` = `n * k` bf16 values (f16 and f32 converted with round-to-nearest-even).

### float8 e4m3

A tensor `<name>` of dtype `F8_E4M3`, 2-D `[n, k]`, with a scale tensor named `<name>_scale` (compressed-tensors `float-quantized`, e.g. `q_proj.weight_scale`) or `<name>_scale_inv` (block-quantized `quant_method: fp8` checkpoints). Scales may be any float dtype and are converted to f32. Dequantized value: `fp8 * scale`. The block shape `(bn, bk)` follows from the scale tensor:

| Scale count / shape | Kind | `(bn, bk)` |
|---|---|---|
| 1 value | per tensor | `(n, k)` |
| `n` values, every dim after the first 1 (`[n]`, `[n, 1]`) | per channel | `(1, k)` |
| 2-D grid `[gn, gk]` | blocks | `quantization_config.weight_block_size` from `config.json` when present (the grid must match it), else 128 x 128 when the grid matches that |

Then `bk` must be a multiple of 8 and `ceil(n / bn) * ceil(k / bk)` must equal the scale count, else `Unsupported("{name}: float8 blocks {bn} x {bk} for {n} x {k}")`. `scales` is row-major `[ceil(n / bn), ceil(k / bk)]`. A per-tensor scale is spread to per-channel (`bn = 1`) whenever weights are stacked or sliced. A missing scale tensor is `Format("{name}: float8 weight without a scale tensor")`.

The grid alone does not determine the block size when a dimension is not a multiple of the block (300 rows in 128-row blocks give a grid of 3, as 100-row blocks would), so it is never derived from the grid: a grid that neither the configured size nor 128 x 128 explains is refused.

### int4, compressed-tensors `pack-quantized`

Used when `<name>` (ending `.weight`) is absent and `<name>_packed` exists:

| Tensor | dtype | Shape | Content |
|---|---|---|---|
| `<name>_packed` | I32 | `[n, k / 8]` | 4-bit values along k: element `k = 8j + i` at bits `4i` of word `j`, offset by 8 |
| `<name>_scale` | float | `[n, groups]` | `groups > 0`, `k % groups == 0`; `group = k / groups`, a multiple of 8 |
| `<name>_zero_point` | I32 | `[ceil(n / 8), groups]` | optional (asymmetric schemes): packed along n, nibble `r % 8` of word `(r / 8) * groups + g` |
| `<name>_g_idx` | | | present: refused (`Unsupported("{name}: activation-ordered groups (g_idx)")`) |

Symmetric weights get the zero point 8. Dequantized value: `(q - zero) * scale`, where `q` is the stored nibble (the offset 8 of the packing and of the zero points cancel). `Linear { format: Int4 { group }, bytes: packed words, scales: [n, groups, 2] (scale, zero) }`.

### int4, AWQ (GEMM version)

Used when `<prefix>.weight` is absent and `<prefix>.qweight` exists:

| Tensor | dtype | Shape | Content |
|---|---|---|---|
| `<prefix>.qweight` | I32 | `[k, n / 8]` | packed along n in the order 0, 2, 4, 6, 1, 3, 5, 7 (nibble `i` holds column `8c + ORDER[i]`) |
| `<prefix>.qzeros` | I32 | `[groups, n / 8]` | same packing |
| `<prefix>.scales` | float | `[groups, n]` | |

`groups > 0`, `k % groups == 0`, `group = k / groups` a multiple of 8 and `k` a multiple of 8, else `Format("{prefix}: AWQ shapes ...")` or `Unsupported("{prefix}: int4 group {group}")`. The weights are repacked at load along k into the compressed-tensors layout above (`Int4 { group }`, per-row scale and zero pairs), so the kernels see one int4 layout. GPTQ checkpoints are not handled: a layer with `<prefix>.qweight` and `<prefix>.g_idx` is refused with `Unsupported("{prefix}: GPTQ weights are not supported (AWQ and compressed-tensors int4 are)")` (GPTQ packs along the other axis).

### On the device

| `LinearFormat` | Data buffer | Scale buffer |
|---|---|---|
| `Bf16` | bf16 `[n, k]` | none |
| `Fp8 { bn, bk }` | e4m3 bytes `[n, k]` | f32 `[ceil(n / bn), ceil(k / bk)]` |
| `Int4 { group }` | u32 words `[n, k / 8]` | one u32 per row and group: `packHalf2x16(scale, zero)` (scale in the low half), f16 rounding |
| `Gguf(ty)` | rows of `k / block_elems` blocks, each in a `slot_bytes` slot | none |

Biases are f32. Fused projections stack these along n (see [Memory: mixed-format weights](memory.md#mixed-format-fused-weights)).

## GGUF

### File layout

[`Gguf::open`](api-gguf.md#ggufopen) reads, per file:

```text
"GGUF"                      4 bytes magic
u32 version                 2 or 3
u64 n_tensors               <= 1 << 20
u64 n_kv                    <= 1 << 20
n_kv times:
    string key              u64 length (<= 1 << 26) + bytes (UTF-8, decoded lossily)
    u32 value_type
    value
n_tensors times:
    string name
    u32 n_dims              <= 4
    u64 dims[n_dims]        ne[0] (row length, fastest) first
    u32 ggml_type
    u64 offset              relative to the data section
padding to general.alignment (u32/u64 metadata value, default 32)
data section
```

Metadata value types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 10 u64, 11 i64 (all `MetaValue::Int`); 6 f32, 12 f64 (`Float`); 7 bool; 8 string; 9 array (`u32 element type`, `u64 count <= 1 << 24`, then the values; nesting deeper than 4 levels is an error). A tensor's byte size is `elements / block_elems * block_bytes` and must end inside its file. Tensor data is read per tensor with `seek` + `read_exact` when needed, never all at once.

### Split files

A path named `<base>-<index>-of-<TTTTT>.gguf` with `TTTTT` exactly five digits opens all `TTTTT` shards `<base>-00001-of-TTTTT.gguf` ... in order (whichever shard was named). The metadata comes from shard 1; tensors from all shards. Any other name is a single file.

### Tensor types

| Type | id | Elements / block | Block bytes | Slot bytes (GPU) | Block layout (offsets in bytes) |
|---|---|---|---|---|---|
| `F32` | 0 | 1 | 4 | - | f32 |
| `F16` | 1 | 1 | 2 | - | f16 |
| `BF16` | 30 | 1 | 2 | - | bf16 |
| `Q4_0` | 2 | 32 | 18 | 20 | `d` f16 @0; `qs[16]` @2: element `j` = low nibble of `qs[j]`, `j + 16` = high nibble; `(q - 8) * d` |
| `Q4_1` | 3 | 32 | 20 | 20 | `d` @0, `m` @2, `qs[16]` @4; `q * d + m` |
| `Q5_0` | 6 | 32 | 22 | 24 | `d` @0, `qh` u32 @2 (bit `j` / `j + 16` is the fifth bit of element `j` / `j + 16`), `qs[16]` @6; `(q - 16) * d` |
| `Q5_1` | 7 | 32 | 24 | 24 | `d` @0, `m` @2, `qh` u32 @4, `qs[16]` @8; `q * d + m` |
| `Q8_0` | 8 | 32 | 34 | 36 | `d` @0, `i8 qs[32]` @2; `q * d` |
| `Q4_K` | 12 | 256 | 144 | 144 | `d` @0, `dmin` @2, 12 bytes of 6-bit scales and mins @4, `qs[128]` @16; 8 sub-blocks of 32: `d * sc * q - dmin * m` |
| `Q5_K` | 13 | 256 | 176 | 176 | `d` @0, `dmin` @2, scales @4, `qh[32]` @16, `qs[128]` @48 |
| `Q6_K` | 14 | 256 | 210 | 212 | `ql[128]` @0, `qh[64]` @128, `i8 scales[16]` @192, `d` f16 @208; 16 sub-blocks of 16: `d * scale * (q - 32)` |
| `IQ4_NL` | 20 | 32 | 18 | 20 | `d` @0, `qs[16]` @2; `d * IQ4NL_VALUES[nibble]` |
| `IQ4_XS` | 23 | 256 | 136 | 136 | `d` @0, `scales_h` u16 @2, `scales_l[4]` @4, `qs[128]` @8; 8 sub-blocks of 32 with 6-bit scale `ls`: `d * (ls - 32) * IQ4NL_VALUES[nibble]` |
| `IQ3_XXS` | 18 | 256 | 98 | 100 | `d` @0, `qs[64]` grid indices @2, 32 bytes of scales and signs @66: per sub-block of 32 a u32 whose top 4 bits give `d * (0.5 + s) * 0.5` and whose 4 x 7 bits pick sign patterns (`ksigns`); `IQ3XXS_GRID` gives 4 magnitudes per index |
| `IQ2_XXS` | 16 | 256 | 66 | 68 | `d` @0, then 8 x (u32 grid indices, u32 signs+scale): scale `d * (0.5 + s) * 0.25`, `IQ2XXS_GRID` gives 8 magnitudes per index |

The lookup tables (`IQ4NL_VALUES`, `IQ3XXS_GRID`, `IQ2XXS_GRID`) are `bellows_kernels::gguf_tables`, shared with the GPU kernels. `ksign(i)` = the 7 bits of `i` plus an eighth bit making the number of minus signs even (ggml's `ksigns_iq2xs`).

Every other type is refused when the file is opened, naming it: `Q2_K`, `Q3_K`, `Q8_K`, `IQ2_XS`, `IQ2_S`, `IQ3_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `MXFP4`, the interleaved `Q4_0_4_4` / `Q4_0_4_8` / `Q4_0_8_8` / `IQ4_NL_*`, the integer types `I8` ... `I64`, `F64`. A file is usable only when **every** tensor in it (including tensors bellows would not use) has a supported type.

On the GPU a quantized tensor stays in its blocks: each block is copied into a slot of `slot_bytes` (the block padded with zeros to a multiple of 4 bytes) so the kernels read whole 32-bit words; `Kernels::prepare_gguf` builds the matvec, GEMM and MoE kernels for the types present. Float tensors (`F32`, `F16`, `BF16`) and every non-linear tensor (embeddings, norms, conv, `A_log`, `dt_bias`) are decoded on the host and uploaded as bf16 or f32. In particular the token embedding is dequantized to bf16 on the device, whatever its GGUF type.

### Architectures and the synthesized `config.json`

| `general.architecture` | `model_type` | `architectures[0]` |
|---|---|---|
| `qwen35` | `qwen3_5_text` | `Qwen3_5ForCausalLM` |
| `qwen3` | `qwen3` | `Qwen3ForCausalLM` |
| `qwen35moe` | `qwen3_5_moe_text` | `Qwen3_5MoeForCausalLM` |
| `qwen3moe` | `qwen3_moe` | `Qwen3MoeForCausalLM` |
| `qwen2` | `qwen2` | `Qwen2ForCausalLM` |
| `llama` | `llama` | `LlamaForCausalLM` |

Any other architecture is `Unsupported("GGUF architecture {arch}; known: ...")` (for example `qwen3next`, `gemma3`, `mistral3`). The metadata keys behind each `config.json` key are tabled under [`config_json`](api-gguf-model.md#config_json). Notable points:

* `num_hidden_layers` is `block_count - nextn_predict_layers`: the trailing multi-token-prediction (MTP) block is not a decoder layer. Its tensors map to HF's `mtp.*` names (`blk.<n>.nextn.eh_proj` to `mtp.fc`, `enorm`, `hnorm` and `shared_head_norm` to `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden` and `mtp.norm`, with the `1 + w` convention undone as for the other norms; the block's attention and MLP tensors to `mtp.layers.0.*`), and are read only with [`ModelOptions::mtp`](configuration.md#modeloptions).
* `tie_word_embeddings` is true exactly when the file has no `output.weight`.
* `vocab_size` is the number of `tokenizer.ggml.tokens`.
* Qwen3.5 layer kinds follow `full_attention_interval` (default 4): layer `l` is full attention when `(l + 1) % interval == 0`.
* Qwen3.5 gated attention is detected from the `attn_q` tensor's row count; the linear-attention value head dim is `ssm.inner_size / ssm.time_step_rank`.
* `bellows_v_heads_tiled` is set when `ssm.group_count != ssm.time_step_rank`: llama.cpp stores the value heads in tiled order when they outnumber the key heads, and the kernels read them in that order (`DeltaShape::tiled`) instead of converting them back.
* `qwen3moe` always gets `norm_topk_prob: true`.
* A `rope_freqs.weight` tensor (Llama 3.x files: llama3 rope scaling stored as one factor per rotary pair, base frequency over scaled) becomes an equivalent `rope_scaling` of type `llama3`: `factor` is the largest factor, and the blend band is fitted from the pairs between the bands (HF's rule is a clamped line in 1 / wavelength, so parameters with `high_freq_factor - low_freq_factor = 1` give the same table). The factors are rebuilt from the result and must match within 1e-4; otherwise `Unsupported("GGUF rope_freqs that are not llama3 rope scaling")`. A `rope_freqs` that is not F32 is refused the same way.
* Refused: `rope.scaling.type` other than `none`, `linear`, `yarn`.

### Tensor names

HF name (as the loaders ask for it) on the left, GGUF name on the right; `{l}` runs over the decoder layers only. A mapping is registered only when the GGUF tensor exists.

| HF name | GGUF name | Transform |
|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | |
| `model.norm.weight` | `output_norm.weight` | `MinusOne` for `qwen35` |
| `lm_head.weight` | `output.weight` | |
| `model.layers.{l}.input_layernorm.weight` | `blk.{l}.attn_norm.weight` | `MinusOne` for `qwen35` |
| `model.layers.{l}.post_attention_layernorm.weight` | `blk.{l}.post_attention_norm.weight` (Qwen3.5), else `blk.{l}.ffn_norm.weight` | `MinusOne` for `qwen35` |
| `model.layers.{l}.self_attn.{q,k,v,o}_proj.weight` / `.bias` | `blk.{l}.attn_{q,k,v,output}.weight` / `.bias` | `Rows` for `llama` q and k |
| `model.layers.{l}.self_attn.{q,k}_norm.weight` | `blk.{l}.attn_{q,k}_norm.weight` | `MinusOne` for `qwen35` |
| `model.layers.{l}.mlp.{gate,up,down}_proj.weight` | `blk.{l}.ffn_{gate,up,down}.weight` | |
| `model.layers.{l}.linear_attn.in_proj_qkv.weight` | `blk.{l}.attn_qkv.weight` | |
| `model.layers.{l}.linear_attn.in_proj_z.weight` | `blk.{l}.attn_gate.weight` | |
| `model.layers.{l}.linear_attn.in_proj_b.weight` | `blk.{l}.ssm_beta.weight` | |
| `model.layers.{l}.linear_attn.in_proj_a.weight` | `blk.{l}.ssm_alpha.weight` | |
| `model.layers.{l}.linear_attn.out_proj.weight` | `blk.{l}.ssm_out.weight` | |
| `model.layers.{l}.linear_attn.conv1d.weight` | `blk.{l}.ssm_conv1d.weight` | |
| `model.layers.{l}.linear_attn.dt_bias` | `blk.{l}.ssm_dt.bias` | |
| `model.layers.{l}.linear_attn.A_log` | `blk.{l}.ssm_a` | `NegExpToLog` |
| `model.layers.{l}.linear_attn.norm.weight` | `blk.{l}.ssm_norm.weight` | |
| `model.layers.{l}.mlp.gate.weight` | `blk.{l}.ffn_gate_inp.weight` | |
| `model.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight` | `blk.{l}.ffn_{gate,up,down}_exps.weight` | `Expert(e)`, `e < expert_count` |
| `model.layers.{l}.mlp.shared_expert.{gate,up,down}_proj.weight` | `blk.{l}.ffn_{gate,up,down}_shexp.weight` | |
| `model.layers.{l}.mlp.shared_expert_gate.weight` | `blk.{l}.ffn_gate_inp_shexp.weight` | `AsRow`: the 1-D `[hidden]` tensor read as `[1, hidden]` |

### Conversions undone at load

llama.cpp's converter changes some tensors; [`Transform`](api-gguf-model.md#transform) undoes them so the loaders see HF's values:

| Conversion in the file | Undone as | Where |
|---|---|---|
| Qwen3.5 RMS norm weights stored as `1 + w` | `w = v - 1` (`MinusOne`), then the loader's usual `1 + w` | `qwen35` input, post-attention, final and q/k norms (not `ssm_norm`) |
| `ssm_a` stored as `-exp(A_log)` | `A_log = ln(-a)` (`NegExpToLog`) | `qwen35` |
| Llama q and k rows permuted per head from HF's rotate-half order to interleaved pairs | HF row `h*d + j*d/2 + i` is GGUF row `h*d + 2i + j` (`Rows`), applied to the stored rows (quantized blocks move whole) and to the biases | `llama` `attn_q` (`head_count` heads), `attn_k` (`head_count_kv` heads) |
| MoE experts stacked as one `[experts, n, k]` tensor | expert `e` is bytes `e * size / experts ..` of the tensor (`Expert`) | `qwen3moe` |
| Value heads in tiled order (more value than key heads) | not converted: flagged `tiled` and read in that order by the kernels | `qwen35` |

### Tokenizer and chat template

[`gguf_model::tokenizer`](api-gguf-model.md#tokenizer) builds a byte-level BPE tokenizer from `tokenizer.ggml.*` (only `tokenizer.ggml.model = gpt2` with a pre-tokenizer bellows-tokenizer knows, e.g. `qwen2`, `qwen35`, `llama-bpe`); SentencePiece GGUF vocabularies (`llama` model) are refused by bellows-tokenizer. [`chat_template`](api-gguf-model.md#chat_template) returns `tokenizer.chat_template` with the BOS and EOS token texts. `eos_token_id` of the synthesized config holds `tokenizer.ggml.eos_token_id` and `tokenizer.ggml.eot_token_id`.

### Not read from GGUF

Vision towers (no `mmproj` support; `DenseModel::load` does not look for a vision config next to a GGUF file), `rope_freqs` that are not llama3 scaling, architectures outside the five above, the MTP blocks, LoRA adapters. Quantization metadata (`general.file_type`) is not consulted: only the per-tensor types matter.
