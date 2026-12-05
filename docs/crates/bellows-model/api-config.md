---
title: "API: config"
parent: bellows-model
nav_order: 3
---

`bellows_model::config` (`src/config.rs`): what the decoder architectures read from `config.json`. The full key list, defaults and refusals per architecture are in [Architectures](architectures.md); this page is the type reference.

## `ModelConfig`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub architecture: String,
    pub model_type: String,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub rope_theta: f64,
    pub rope_scaling: RopeScaling,          // bellows_core::ops::RopeScaling
    pub tie_embeddings: bool,
    pub max_positions: usize,
    pub sliding_window: Option<usize>,
    pub qk_norm: bool,
    pub eos_tokens: Vec<u32>,
    pub norm_plus_one: bool,
    pub rotary_dim: usize,
    pub attn_output_gate: bool,
    pub layer_kinds: Vec<LayerKind>,
    pub linear: Option<LinearAttention>,
    pub moe: Option<Moe>,
    pub moe_layers: Vec<bool>,
    pub mrope_section: Option<[usize; 3]>,
    pub unsupported: Vec<String>,
}
```

| Field | Source (`config.json`, or its `text_config` object when present) | Default |
|---|---|---|
| `architecture` | top-level `architectures[0]` | `""` |
| `model_type` | top-level `model_type` | `""` |
| `hidden` | `hidden_size` | required |
| `intermediate` | `intermediate_size` | required, unless every layer is sparse (then 0; Qwen3.5-MoE configs leave it out) |
| `layers` | `num_hidden_layers` | required |
| `heads` | `num_attention_heads` | required |
| `kv_heads` | `num_key_value_heads` | `heads` |
| `head_dim` | `head_dim` | `hidden / heads` |
| `vocab` | `vocab_size` | required |
| `rms_eps` | `rms_norm_eps` | `1e-6` |
| `rope_theta` | `rope_theta`, else `rope_parameters.rope_theta` | `10000.0` |
| `rope_scaling` | `rope_scaling` (when not `null`), else the `rope_parameters` object | `RopeScaling::None` |
| `tie_embeddings` | `tie_word_embeddings` (text config, then top level) | `false` |
| `max_positions` | `max_position_embeddings` | `4096` |
| `sliding_window` | `sliding_window`, unless `use_sliding_window` is `false` (Qwen configs) | `None` |
| `qk_norm` | the family's [`Family::qk_norm`](#family) | `false` for an unknown family |
| `eos_tokens` | `eos_token_id`, a number or an array | empty |
| `norm_plus_one` | the family's [`Family::norm_plus_one`](#family) | `false` for an unknown family |
| `rotary_dim` | `head_dim * partial_rotary_factor` (key in the text config or `rope_parameters`), truncated | `head_dim` |
| `attn_output_gate` | `attn_output_gate` | `false` |
| `layer_kinds` | `layer_types`; without it, `full_attention_interval` (every n-th layer `Attention`, the others `Linear`) | all `Attention` |
| `linear` | `linear_*` keys, read only when some layer is `Linear` | `None` |
| `moe` | `num_experts` (or transformers 5's `num_local_experts`) > 0 with `num_experts_per_tok`, `moe_intermediate_size`, `norm_topk_prob` (default: the family's [`norm_topk_default`](#family)), `shared_expert_intermediate_size` (default 0: no shared expert) | `None` |
| `moe_layers` | `mlp_only_layers`, `decoder_sparse_step` | all `false` |
| `unsupported` | every key not known, or known with a value not implemented (see [Config keys](#config-keys)) | empty |
| `mrope_section` | `rope_parameters.mrope_section` (3 integers; anything else is `Format("mrope_section ...: three integers expected")`) | `None` |

Field meanings, from the doc comments: `qk_norm` is a per-head RMS norm on q and k before RoPE; `norm_plus_one` means RMS norms scale by `1 + w` (the GPU loader applies the 1 as a weight offset in the kernel, the CPU reference adds it to the weights); `rotary_dim` is the number of leading dims of each head that rotate; `attn_output_gate` means `q_proj` also yields a per-head gate and the attention output is multiplied by `sigmoid(gate)`; `moe_layers[l]` says whether layer `l` uses the sparse MLP; `mrope_section` is the interleaved multimodal rotary sections (t, h, w) over the rotary frequency pairs (text-only positions make it plain RoPE).

### `ModelConfig::from_dir`

```rust
pub fn from_dir(dir: &Path) -> Result<Self>
```

When `dir` is a `.gguf` file ([`is_gguf`](api-gguf-model.md#is_gguf)): opens it with [`Gguf::open`](api-gguf.md#ggufopen), synthesizes the configuration with [`gguf_model::config_json`](api-gguf-model.md#config_json), serializes it and parses it with `from_json`. Otherwise reads `dir/config.json` and calls `from_json`. Errors: `Error::Io("{path}: {e}")` when the file cannot be read; everything `from_json` and the GGUF reader return.

### `ModelConfig::from_json`

```rust
pub fn from_json(text: &str) -> Result<Self>
```

Parses a `config.json` text. Multimodal checkpoints keep the language model's fields in a `text_config` object; when present (and an object) every field except `architectures` and `model_type` is read from it (`tie_word_embeddings` falls back to the top level). Errors:

* `Format("config.json: {e}")`: not JSON.
* `Format("config.json has no {k}")`: a required key is missing (including the `linear_*` keys when there are linear layers and `num_experts_per_tok` / `moe_intermediate_size` when `num_experts` > 0).
* `Unsupported("layer type {other:?}")`: a `layer_types` entry other than `"full_attention"`, `"attention"`, `"linear_attention"` (the value is printed as an `Option<&str>`, e.g. `Some("sliding_attention")`).
* `Format("{n} layer_types for {layers} layers")`.
* `Unsupported("multimodal rotary sections that are not interleaved")`: `mrope_section` without `mrope_interleaved: true`.
* `Format("mrope_section {list:?}: three integers expected")`.
* `rope_scaling` errors: `Format("rope_scaling {kind} without factor")` for `linear` / `llama3` without `factor`; `Unsupported("rope_scaling {other}")` for a type other than `default`, `linear`, `yarn`, `llama3`.

It does not check that the model type is supported: that is [`check_dense`](#modelconfigcheck_dense).

```rust
use bellows_model::config::{LayerKind, ModelConfig};

let c = ModelConfig::from_json(r#"{
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
    "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
    "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
    "vocab_size": 151669, "rope_theta": 1000000, "eos_token_id": 151643
}"#)?;
assert!(c.qk_norm && !c.norm_plus_one);
assert_eq!(c.rotary_dim, 128);
assert_eq!(c.layer_kinds, vec![LayerKind::Attention; 28]);
assert_eq!(c.eos_tokens, [151643]);
c.check_dense()?;
# Ok::<(), bellows_model::Error>(())
```

*Checked 2026-12-04:* compiled and run (every assertion holds); it is not one of the crate's tests.

### `ModelConfig::check_dense`

```rust
pub fn check_dense(&self) -> Result<()>
```

`Ok` when `model_type` belongs to a family in [`FAMILIES`](#families) and `unsupported` is empty. Otherwise `Error::Unsupported("model type {model_type} ({architecture}); known families: llama, mistral, ...")`, or `Error::Unsupported("{model_type} ({architecture}): {messages joined by '; '}")`. Called by `DenseModel::load` and `ReferenceModel::load`; the tensors are checked at load (see [`Checkpoint::unread`](api-safetensors.md#checkpointunread)).

### Config keys

`from_json` sorts every key of the config object it reads (and, for a multimodal config, of the top-level object around `text_config`) into three lists in `config.rs`:

* `READ_KEYS`: the keys of the table above, plus `quantization_config` and `vision_config` (read by the checkpoint loader and the vision tower) and `bellows_v_heads_tiled` (written by the GGUF reader).
* `IGNORED_KEYS`: keys that do not change what the decoder computes, each with its reason in the source: bookkeeping and training (`transformers_version`, `torch_dtype`, `dtype`, `use_cache`, `initializer_range`, `attention_dropout`, `output_router_logits`, `router_aux_loss_coef`, `router_jitter_noise`, `bos_token_id`, `pad_token_id`, `_name_or_path`, `unsloth_fixed`), `pretraining_tp` (sliced matmuls with the same sum), `max_window_layers`, `mamba_ssm_dtype` (bellows keeps the state in f32), `attention_bias` and `mlp_bias` (biases come with the checkpoint), the image placeholders (`image_token_id`, `video_token_id`, `vision_start_token_id`, `vision_end_token_id`).
* Value checks: `hidden_act` must be `silu` (or absent), `mtp_num_hidden_layers` at most 1, `mtp_use_dedicated_embeddings` not `true`.

Any other key becomes `config key [text_config.]{key} (not implemented)` in `unsupported`; a failed value check `config [text_config.]{key} = {value}`.

## `Family`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Family {
    pub model_types: &'static [&'static str], // the first is the one a GGUF file stands for
    pub architecture: &'static str,           // written into a GGUF file's config
    pub gguf_arch: Option<&'static str>,      // llama.cpp's general.architecture
    pub qk_norm: bool,
    pub norm_plus_one: bool,
    pub gguf_rope_permuted: bool,             // llama.cpp permuted the q/k rows (Llama)
    pub norm_topk_default: bool,              // router renormalisation without norm_topk_prob
}
```

What a model family does that its `config.json` does not say. Everything else comes from the config's keys and the checkpoint's tensors.

### `FAMILIES`

| `model_types` | `gguf_arch` | `qk_norm` | `norm_plus_one` | `gguf_rope_permuted` | `norm_topk_default` |
|---|---|---|---|---|---|
| `llama` | `llama` | | | yes | |
| `mistral` | | | | yes | |
| `qwen2` | `qwen2` | | | | |
| `qwen3` | `qwen3` | yes | | | |
| `qwen3_moe` | `qwen3moe` | yes | | | |
| `qwen3_5_text`, `qwen3_5` | `qwen35` | yes | yes | | |
| `qwen3_5_moe_text`, `qwen3_5_moe` | `qwen35moe` | yes | yes | | yes |

`family(model_type)` and `gguf_family(arch)` look a family up.

## `Moe`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Moe {
    pub experts: usize,       // num_experts
    pub top_k: usize,         // num_experts_per_tok
    pub intermediate: usize,  // moe_intermediate_size: each expert's intermediate size
    pub norm_topk: bool,
    pub shared_intermediate: usize, // shared_expert_intermediate_size, 0 for none      // norm_topk_prob: renormalise the top-k weights to sum to 1
}
```

A sparse MLP: `top_k` of `experts` `SwiGLU` experts per token, mixed by the router's softmax weights.

## `LayerKind`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Attention,   // softmax attention over the KV cache
    Linear,      // gated DeltaNet linear attention with a per-sequence recurrent state (Qwen3.5)
}
```

A decoder layer's token mixer.

## `LinearAttention`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearAttention {
    pub k_heads: usize,      // linear_num_key_heads
    pub v_heads: usize,      // linear_num_value_heads
    pub k_dim: usize,        // linear_key_head_dim
    pub v_dim: usize,        // linear_value_head_dim
    pub conv_kernel: usize,  // linear_conv_kernel_dim, default 4: causal depthwise convolution width
    pub tiled: bool,         // bellows_v_heads_tiled (set by the GGUF reader), default false
}
```

Sizes of a gated `DeltaNet` layer. `tiled` marks value heads in llama.cpp's tiled order (GGUF files with more value than key heads): value head `h` then belongs to key head `h % k_heads`, not `h / (v_heads / k_heads)`. `bellows_v_heads_tiled` is not an HF key; only [`gguf_model::config_json`](api-gguf-model.md#config_json) writes it.

### `LinearAttention::conv_dim`

```rust
pub fn conv_dim(&self) -> usize   // 2 * k_heads * k_dim + v_heads * v_dim
```

Channels of the convolution: q, k and v.

### `LinearAttention::value_dim`

```rust
pub fn value_dim(&self) -> usize  // v_heads * v_dim
```
