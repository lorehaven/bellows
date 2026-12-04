---
title: "API: gguf_model"
parent: bellows-model
nav_order: 7
---

`bellows_model::gguf_model` (`src/gguf_model.rs`): a GGUF model seen as an HF checkpoint: the `config.json` its metadata stands for, HF tensor names mapped onto GGUF ones (with the conversions llama.cpp's converter applied undone), the tokenizer and the chat template. The loaders then treat it like any other checkpoint: [`Checkpoint::open`](api-safetensors.md#checkpointopen) and [`ModelConfig::from_dir`](api-config.md#modelconfigfrom_dir) call into this module when given a `.gguf` path.

Architectures (`general.architecture`): `qwen35` (Qwen3.5 hybrid), `qwen3`, `qwen3moe`, `qwen2`, `llama`. The full mapping is in [Formats: GGUF](formats.md#architectures-and-the-synthesized-configjson).

## `Transform`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transform {
    None,
    NegExpToLog,        // ssm_a holds -exp(A_log): A_log = ln(-a)
    MinusOne,           // norm weights stored as 1 + w (Qwen3.5): w = v - 1
    Rows(Vec<usize>),   // rows reordered: HF row r is GGUF row perm[r] (llama q/k rotary permutation)
    Expert(usize),      // one expert e of a stacked [experts, n, k] tensor
}
```

How a GGUF tensor becomes the HF one. `NegExpToLog` and `MinusOne` act on values and are applied when a tensor is read as floats (`Checkpoint::f32` / `bf16`); `Rows` reorders whole rows of the stored bytes (also for quantized weights, which are then uploaded in their blocks); `Expert` selects a byte range when the checkpoint is opened.

## `Mapped`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mapped {
    pub gguf: String,          // the GGUF tensor name
    pub transform: Transform,
}
```

Where an HF tensor name lives in the GGUF file.

## `is_gguf`

```rust
pub fn is_gguf(path: &Path) -> bool
```

Whether `path` has the extension `gguf` (case-sensitive) and is an existing file.

## `config_json`

```rust
pub fn config_json(g: &Gguf) -> Result<Value>   // quench_serde::Value
```

The `config.json` the metadata stands for. Keys written, with their metadata sources (`<arch>.` prefix implied unless written in full):

| `config.json` key | From | Default |
|---|---|---|
| `architectures`, `model_type` | `general.architecture`: `qwen35` -> `Qwen3_5ForCausalLM`, `qwen3_5_text`; `qwen3` -> `Qwen3ForCausalLM`, `qwen3`; `qwen3moe` -> `Qwen3MoeForCausalLM`, `qwen3_moe`; `qwen2` -> `Qwen2ForCausalLM`, `qwen2`; `llama` -> `LlamaForCausalLM`, `llama` | required |
| `hidden_size` | `embedding_length` | required |
| `intermediate_size` | `feed_forward_length` | 0 |
| `num_hidden_layers` | `block_count - nextn_predict_layers` (must be at least 1, else `Format("{nextn} prediction layers out of {blocks} blocks")`) | `nextn_predict_layers` 0 |
| `num_attention_heads` | `attention.head_count` | required |
| `num_key_value_heads` | `attention.head_count_kv` | heads |
| `head_dim` | `attention.key_length` | hidden / heads |
| `vocab_size` | length of `tokenizer.ggml.tokens`, else `token_embd.weight` `ne[1]` | required |
| `rms_norm_eps` | `attention.layer_norm_rms_epsilon` | 1e-6 |
| `rope_theta` | `rope.freq_base` | 10000 |
| `max_position_embeddings` | `context_length` | 4096 |
| `tie_word_embeddings` | `true` when the file has no `output.weight` | |
| `eos_token_id` | `tokenizer.ggml.eos_token_id` and `tokenizer.ggml.eot_token_id` (consecutive duplicates removed) | `[]` |
| `rope_scaling` | `rope.scaling.type` `linear` or `yarn`: `{rope_type, factor: rope.scaling.factor (default 1.0), original_max_position_embeddings: rope.scaling.original_context_length (if present)}`; absent or `none`: no key | |

`qwen35` adds: `layer_types` (every `full_attention_interval`-th layer, default 4, is `full_attention`, the others `linear_attention`), `linear_num_key_heads` = `ssm.group_count`, `linear_num_value_heads` = `ssm.time_step_rank`, `linear_key_head_dim` = `ssm.state_size`, `linear_value_head_dim` = `ssm.inner_size / ssm.time_step_rank`, `linear_conv_kernel_dim` = `ssm.conv_kernel` (default 4), `rope_parameters` = `{rope_theta, partial_rotary_factor: rope.dimension_count / head_dim}` plus `mrope_section` (first three of `rope.dimension_sections`) and `mrope_interleaved: true` when that array has at least 3 entries, `attn_output_gate` (`true` when some `*.attn_q.weight` has `ne[1] == 2 * heads * head_dim`), and `bellows_v_heads_tiled` (`ssm.group_count != ssm.time_step_rank`).

`qwen3moe` adds: `num_experts` = `expert_count`, `num_experts_per_tok` = `expert_used_count`, `moe_intermediate_size` = `expert_feed_forward_length`, `norm_topk_prob: true`.

A `rope_freqs.weight` tensor (Llama 3.x files: llama3 rope scaling stored as one factor per rotary pair, base frequency over scaled) becomes an equivalent `rope_scaling` of type `llama3`: `factor` is the largest factor, and the blend band is fitted from the pairs between the bands (HF's rule is a clamped line in 1 / wavelength, so parameters with `high_freq_factor - low_freq_factor = 1` give the same table). The factors are rebuilt from the result and must match within 1e-4; otherwise `Unsupported("GGUF rope_freqs that are not llama3 rope scaling")`. A `rope_freqs` that is not F32 is refused the same way.

Errors: `Unsupported("GGUF architecture {arch}")`; `Unsupported("GGUF rope_freqs that are not llama3 rope scaling")`; `Format("rope_freqs: N factors for M rotary pairs")`; `Unsupported("GGUF rope scaling {type}")` for another scaling type; `Format("GGUF has no {arch}.{key}")` for a missing required key; `Format("GGUF has no vocabulary size")`.

## `tensor_map`

```rust
pub fn tensor_map(g: &Gguf) -> Result<HashMap<String, Mapped>>
```

HF names of every tensor the loaders may ask for, for the GGUF tensors present in the file (absent GGUF tensors are skipped silently; the loader then reports the missing HF name). Only decoder layers `0..block_count - nextn_predict_layers` are mapped, so multi-token-prediction blocks are never read. The table of names and transforms is in [Formats: tensor names](formats.md#tensor-names). Errors: those of the architecture lookup and `Format("GGUF has no {arch}.attention.head_count")`, `Format("GGUF has no {arch}.block_count")`.

## `tokenizer`

```rust
pub fn tokenizer(g: &Gguf) -> Result<bellows_tokenizer::Tokenizer>
```

The file's tokenizer, built by [bellows-tokenizer](../bellows-tokenizer/index.md)'s `Tokenizer::from_gguf` from `tokenizer.ggml.model`, `tokenizer.ggml.pre`, `tokenizer.ggml.tokens`, `tokenizer.ggml.token_type` (non-integer entries count as 1, normal), `tokenizer.ggml.merges`, `tokenizer.ggml.bos_token_id` and `tokenizer.ggml.add_bos_token` (default `false`). Only byte-level BPE vocabularies (`model` `gpt2`) with a pre-tokenizer name bellows-tokenizer knows are accepted; failures are `Format("GGUF tokenizer: {message}")`.

## `chat_template`

```rust
pub fn chat_template(g: &Gguf) -> Option<(String, String, String)>
```

`(template source, BOS text, EOS text)` when the file has `tokenizer.chat_template`, else `None`. The BOS and EOS texts are the entries of `tokenizer.ggml.tokens` at `tokenizer.ggml.bos_token_id` / `tokenizer.ggml.eos_token_id`, or `""` when missing. The `bellows` binary passes them to `bellows-chat`'s `ChatTemplate::new`.

```rust
use bellows_model::{gguf::Gguf, gguf_model};

let g = Gguf::open(std::path::Path::new("/models/Qwen3.5-9B-IQ4_XS.gguf"))?;
let tokenizer = gguf_model::tokenizer(&g)?;
if let Some((source, bos, eos)) = gguf_model::chat_template(&g) {
    // bellows_chat::ChatTemplate::new(&source, &bos, &eos)
}
# Ok::<(), bellows_model::Error>(())
```
