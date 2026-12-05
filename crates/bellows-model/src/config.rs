//! `config.json`.

use std::path::Path;

use bellows_core::ops::RopeScaling;
use quench_serde::Value;

use crate::{Error, Result};

/// What the decoder architectures read from `config.json`.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)] // the checkpoint's on/off switches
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
    pub rope_scaling: RopeScaling,
    pub tie_embeddings: bool,
    pub max_positions: usize,
    /// Sliding-window attention span (`sliding_window`, unless `use_sliding_window` is false).
    /// Bellows attends over the full context, which equals it while the context fits the window,
    /// so models with a window refuse a longer `max_model_len`.
    pub sliding_window: Option<usize>,
    /// Per-head RMS norm on q and k before `RoPE` (Qwen3).
    pub qk_norm: bool,
    pub eos_tokens: Vec<u32>,
    /// RMS norms scale by `1 + w` (Qwen3.5); the loader folds the 1 into the weights.
    pub norm_plus_one: bool,
    /// Leading dims of each head that rotate (`head_dim * partial_rotary_factor`).
    pub rotary_dim: usize,
    /// `q_proj` also yields a per-head gate: attention output `* sigmoid(gate)` (Qwen3.5).
    pub attn_output_gate: bool,
    /// What each layer mixes tokens with.
    pub layer_kinds: Vec<LayerKind>,
    /// Gated `DeltaNet` sizes, for models with linear-attention layers.
    pub linear: Option<LinearAttention>,
    /// Mixture-of-experts MLP sizes (Qwen3-MoE), and which layers use it (`moe_layers[l]`).
    pub moe: Option<Moe>,
    pub moe_layers: Vec<bool>,
    /// Interleaved multimodal rotary sections (t, h, w) over the rotary frequency pairs
    /// (Qwen3.5); text-only positions make it plain `RoPE`.
    pub mrope_section: Option<[usize; 3]>,
    /// What [`check_dense`](Self::check_dense) refuses: config keys bellows does not know, or
    /// known keys with values it does not implement (one message each).
    pub unsupported: Vec<String>,
}

/// What a model family does that its `config.json` does not say. Everything else (layer kinds,
/// experts, rotary details, biases, ...) comes from the config's keys and the checkpoint's
/// tensors, so a new model of a known family, or a family that only recombines known parts,
/// needs a row here and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // the family's unstated switches
pub struct Family {
    /// HF `model_type`s; the first is the one a GGUF file of this family stands for.
    pub model_types: &'static [&'static str],
    /// HF architecture class written into a GGUF file's config.
    pub architecture: &'static str,
    /// llama.cpp's `general.architecture`, if bellows reads its GGUF files.
    pub gguf_arch: Option<&'static str>,
    /// Per-head RMS norm on q and k before `RoPE`.
    pub qk_norm: bool,
    /// RMS norms scale by `1 + w`.
    pub norm_plus_one: bool,
    /// llama.cpp's converter permutes q/k rows to interleaved rotary pairs (Llama).
    pub gguf_rope_permuted: bool,
    /// Whether the top-k router weights are renormalised when the config has no
    /// `norm_topk_prob` (Qwen3-MoE's default is no; Qwen3.5-MoE always renormalises).
    pub norm_topk_default: bool,
}

/// The families the decoder runs.
pub const FAMILIES: &[Family] = &[
    Family {
        model_types: &["llama"],
        architecture: "LlamaForCausalLM",
        gguf_arch: Some("llama"),
        qk_norm: false,
        norm_plus_one: false,
        gguf_rope_permuted: true,
        norm_topk_default: false,
    },
    Family {
        model_types: &["mistral"],
        architecture: "MistralForCausalLM",
        gguf_arch: None,
        qk_norm: false,
        norm_plus_one: false,
        gguf_rope_permuted: true,
        norm_topk_default: false,
    },
    Family {
        model_types: &["qwen2"],
        architecture: "Qwen2ForCausalLM",
        gguf_arch: Some("qwen2"),
        qk_norm: false,
        norm_plus_one: false,
        gguf_rope_permuted: false,
        norm_topk_default: false,
    },
    Family {
        model_types: &["qwen3"],
        architecture: "Qwen3ForCausalLM",
        gguf_arch: Some("qwen3"),
        qk_norm: true,
        norm_plus_one: false,
        gguf_rope_permuted: false,
        norm_topk_default: false,
    },
    Family {
        model_types: &["qwen3_moe"],
        architecture: "Qwen3MoeForCausalLM",
        gguf_arch: Some("qwen3moe"),
        qk_norm: true,
        norm_plus_one: false,
        gguf_rope_permuted: false,
        norm_topk_default: false,
    },
    Family {
        model_types: &["qwen3_5_text", "qwen3_5"],
        architecture: "Qwen3_5ForCausalLM",
        gguf_arch: Some("qwen35"),
        qk_norm: true,
        norm_plus_one: true,
        gguf_rope_permuted: false,
        norm_topk_default: false,
    },
    Family {
        model_types: &["qwen3_5_moe_text", "qwen3_5_moe"],
        architecture: "Qwen3_5MoeForCausalLM",
        gguf_arch: Some("qwen35moe"),
        qk_norm: true,
        norm_plus_one: true,
        gguf_rope_permuted: false,
        norm_topk_default: true,
    },
];

/// The family of an HF `model_type`.
pub fn family(model_type: &str) -> Option<&'static Family> {
    FAMILIES
        .iter()
        .find(|f| f.model_types.contains(&model_type))
}

/// The family of a llama.cpp `general.architecture`.
pub fn gguf_family(arch: &str) -> Option<&'static Family> {
    FAMILIES.iter().find(|f| f.gguf_arch == Some(arch))
}

/// Config keys the decoder reads.
const READ_KEYS: &[&str] = &[
    "architectures",
    "model_type",
    "text_config",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "rms_norm_eps",
    "rope_theta",
    "rope_scaling",
    "rope_parameters",
    "partial_rotary_factor",
    "tie_word_embeddings",
    "max_position_embeddings",
    "sliding_window",
    "use_sliding_window",
    "eos_token_id",
    "layer_types",
    "full_attention_interval",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
    "attn_output_gate",
    "num_experts",
    "num_local_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "norm_topk_prob",
    "shared_expert_intermediate_size",
    "mlp_only_layers",
    "decoder_sparse_step",
    // Read by the checkpoint loader and the vision tower.
    "quantization_config",
    "vision_config",
    // Set by the GGUF reader (gguf_model::config_json), not an HF key.
    "bellows_v_heads_tiled",
];

/// Config keys that do not change what the decoder computes.
const IGNORED_KEYS: &[&str] = &[
    // Bookkeeping and training.
    "_name_or_path",
    "transformers_version",
    "torch_dtype",
    "dtype",
    "use_cache",
    "initializer_range",
    "attention_dropout",
    "output_router_logits",
    "router_aux_loss_coef",
    "router_jitter_noise",
    "bos_token_id",
    "pad_token_id",
    // Re-uploaders' markers (unsloth's fixed-tokenizer flag).
    "unsloth_fixed",
    // HF splits the matmuls into this many slices; the sum is the same.
    "pretraining_tp",
    // Layers below it skip the sliding window; bellows refuses contexts past the window.
    "max_window_layers",
    // The recurrent state's storage type: bellows keeps it in f32.
    "mamba_ssm_dtype",
    // Biases come with the checkpoint: any `.bias` next to a weight is used.
    "attention_bias",
    "mlp_bias",
    // Image prompts (the vision tower's placeholders).
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
    // Checked below.
    "hidden_act",
    "mtp_num_hidden_layers",
    "mtp_use_dedicated_embeddings",
];

/// The `unsupported` messages for the keys of one config object (`at`: `""` or
/// `"text_config."`).
fn check_keys(v: &Value, at: &str, out: &mut Vec<String>) {
    let Some(obj) = v.as_object() else { return };
    for (k, val) in obj {
        if !READ_KEYS.contains(&k.as_str()) && !IGNORED_KEYS.contains(&k.as_str()) {
            out.push(format!("config key {at}{k} (not implemented)"));
            continue;
        }
        let bad = match k.as_str() {
            "hidden_act" => !matches!(val.as_str(), Some("silu") | None),
            "mtp_num_hidden_layers" => val.as_u64().is_some_and(|n| n > 1),
            "mtp_use_dedicated_embeddings" => val.as_bool() == Some(true),
            _ => false,
        };
        if bad {
            out.push(format!("config {at}{k} = {val}"));
        }
    }
}

/// A sparse MLP: `top_k` of `experts` `SwiGLU` experts per token, mixed by the router's softmax
/// weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Moe {
    pub experts: usize,
    pub top_k: usize,
    /// Each expert's intermediate size.
    pub intermediate: usize,
    /// Renormalise the top-k weights to sum to 1.
    pub norm_topk: bool,
    /// The shared expert's intermediate size, 0 for none. A shared expert (Qwen3.5-MoE) is a
    /// `SwiGLU` MLP every token goes through, scaled by `sigmoid(shared_expert_gate · x)` and
    /// added to the routed experts' output.
    pub shared_intermediate: usize,
}

/// A decoder layer's token mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention over the KV cache.
    Attention,
    /// Gated `DeltaNet` linear attention with a per-sequence recurrent state (Qwen3.5).
    Linear,
}

/// Sizes of a gated `DeltaNet` layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearAttention {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    /// Causal depthwise convolution width.
    pub conv_kernel: usize,
    /// Value heads in llama.cpp's tiled order (GGUF files with more value than key heads):
    /// value head h belongs to key head `h % k_heads`, not `h / (v_heads / k_heads)`.
    pub tiled: bool,
}

impl LinearAttention {
    /// Channels of the convolution: q, k and v.
    pub fn conv_dim(&self) -> usize {
        2 * self.k_heads * self.k_dim + self.v_heads * self.v_dim
    }

    pub fn value_dim(&self) -> usize {
        self.v_heads * self.v_dim
    }
}

/// Reads `rope_scaling` (`rope_type` or the older `type`), with HF's defaults.
fn rope_scaling(s: &Value, max_positions: usize) -> Result<RopeScaling> {
    let kind = s
        .get("rope_type")
        .or_else(|| s.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("default");
    let f = |k: &str| s.get(k).and_then(Value::as_f64);
    let factor =
        || f("factor").ok_or_else(|| Error::Format(format!("rope_scaling {kind} without factor")));
    let original_max = f("original_max_position_embeddings").unwrap_or(max_positions as f64);
    Ok(match kind {
        "default" => RopeScaling::None,
        "linear" => RopeScaling::Linear { factor: factor()? },
        "yarn" => {
            // DeepSeek-style configs give no factor: the context ratio stands in.
            let factor = f("factor").unwrap_or(max_positions as f64 / original_max);
            RopeScaling::Yarn {
                factor,
                original_max,
                beta_fast: f("beta_fast").unwrap_or(32.0),
                beta_slow: f("beta_slow").unwrap_or(1.0),
                attention_factor: f("attention_factor").unwrap_or_else(|| {
                    RopeScaling::yarn_attention_factor(factor, f("mscale"), f("mscale_all_dim"))
                }),
                truncate: s.get("truncate").and_then(Value::as_bool).unwrap_or(true),
            }
        }
        "llama3" => RopeScaling::Llama3 {
            factor: factor()?,
            low_freq_factor: f("low_freq_factor").unwrap_or(1.0),
            high_freq_factor: f("high_freq_factor").unwrap_or(4.0),
            original_max: f("original_max_position_embeddings").unwrap_or(8192.0),
        },
        other => return Err(Error::Unsupported(format!("rope_scaling {other}"))),
    })
}

impl ModelConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        if crate::gguf_model::is_gguf(dir) {
            let g = crate::gguf::Gguf::open(dir)?;
            return Self::from_json(&quench_serde::json::to_string(
                &crate::gguf_model::config_json(&g)?,
            ));
        }
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    #[allow(clippy::too_many_lines)]
    pub fn from_json(text: &str) -> Result<Self> {
        let top = quench_serde::json::parse(text)
            .map_err(|e| Error::Format(format!("config.json: {e}")))?;
        // Multimodal checkpoints keep the language model's fields in `text_config`.
        let v = top
            .get("text_config")
            .filter(|t| t.is_object())
            .unwrap_or(&top);
        let num = |k: &str| v.get(k).and_then(Value::as_u64).map(|n| n as usize);
        let req = |k: &str| num(k).ok_or_else(|| Error::Format(format!("config.json has no {k}")));
        let architecture = top
            .pointer("/architectures/0")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let model_type = top
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let hidden = req("hidden_size")?;
        let heads = req("num_attention_heads")?;
        let max_positions = num("max_position_embeddings").unwrap_or(4096);
        // Newer configs: `rope_parameters` (theta, type and partial factor together).
        let rope_params = v.get("rope_parameters").filter(|s| s.is_object());
        let rope_scaling = match v
            .get("rope_scaling")
            .filter(|s| !matches!(s, Value::Null))
            .or(rope_params)
        {
            None => RopeScaling::None,
            Some(s) => rope_scaling(s, max_positions)?,
        };
        let rope_f = |k: &str| {
            v.get(k)
                .and_then(Value::as_f64)
                .or_else(|| rope_params.and_then(|r| r.get(k)).and_then(Value::as_f64))
        };
        let flag = |k: &str| v.get(k).and_then(Value::as_bool).unwrap_or(false);
        let head_dim = num("head_dim").unwrap_or(hidden / heads);
        let rotary_dim =
            (head_dim as f64 * rope_f("partial_rotary_factor").unwrap_or(1.0)) as usize;
        let layers = req("num_hidden_layers")?;
        let layer_kinds = match v.get("layer_types").and_then(Value::as_array) {
            // Qwen3-Next style: every interval-th layer is full attention, the rest linear.
            None if v.get("full_attention_interval").is_some() => {
                let every = num("full_attention_interval").unwrap_or(4).max(1);
                (0..layers)
                    .map(|l| {
                        if (l + 1) % every == 0 {
                            LayerKind::Attention
                        } else {
                            LayerKind::Linear
                        }
                    })
                    .collect()
            }
            Some(list) => list
                .iter()
                .map(|t| match t.as_str() {
                    Some("full_attention" | "attention") => Ok(LayerKind::Attention),
                    Some("linear_attention") => Ok(LayerKind::Linear),
                    other => Err(Error::Unsupported(format!("layer type {other:?}"))),
                })
                .collect::<Result<Vec<_>>>()?,
            None => vec![LayerKind::Attention; layers],
        };
        if layer_kinds.len() != layers {
            return Err(Error::Format(format!(
                "{} layer_types for {layers} layers",
                layer_kinds.len()
            )));
        }
        let linear = if layer_kinds.contains(&LayerKind::Linear) {
            let lin =
                |k: &str| num(k).ok_or_else(|| Error::Format(format!("config.json has no {k}")));
            Some(LinearAttention {
                k_heads: lin("linear_num_key_heads")?,
                v_heads: lin("linear_num_value_heads")?,
                k_dim: lin("linear_key_head_dim")?,
                v_dim: lin("linear_value_head_dim")?,
                conv_kernel: num("linear_conv_kernel_dim").unwrap_or(4),
                // Not an HF key: set by the GGUF reader (gguf_model::config_json).
                tiled: flag("bellows_v_heads_tiled"),
            })
        } else {
            None
        };
        let fam = family(&model_type);
        let mut unsupported = Vec::new();
        let multimodal = top.get("text_config").is_some_and(Value::is_object);
        if multimodal {
            // A multimodal checkpoint: its own keys around `text_config`.
            check_keys(&top, "", &mut unsupported);
        }
        check_keys(
            v,
            if multimodal { "text_config." } else { "" },
            &mut unsupported,
        );
        let mrope_section = match rope_params
            .and_then(|r| r.get("mrope_section"))
            .and_then(Value::as_array)
        {
            Some(a) if a.len() == 3 && a.iter().all(|v| v.as_u64().is_some()) => {
                if !rope_params
                    .and_then(|r| r.get("mrope_interleaved"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    return Err(Error::Unsupported(
                        "multimodal rotary sections that are not interleaved".into(),
                    ));
                }
                let s: Vec<usize> = a
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|n| n as usize)
                    .collect();
                Some([s[0], s[1], s[2]])
            }
            Some(a) => {
                return Err(Error::Format(format!(
                    "mrope_section {a:?}: three integers expected"
                )));
            }
            None => None,
        };
        // transformers 5 writes `num_local_experts` (and no `num_experts`).
        let experts = num("num_experts")
            .or_else(|| num("num_local_experts"))
            .unwrap_or(0);
        let moe = if experts > 0 {
            Some(Moe {
                experts,
                top_k: req("num_experts_per_tok")?,
                intermediate: req("moe_intermediate_size")?,
                norm_topk: v
                    .get("norm_topk_prob")
                    .and_then(Value::as_bool)
                    .unwrap_or(fam.is_some_and(|f| f.norm_topk_default)),
                shared_intermediate: num("shared_expert_intermediate_size").unwrap_or(0),
            })
        } else {
            None
        };
        // HF: sparse unless listed in mlp_only_layers, every decoder_sparse_step-th layer.
        let mlp_only: Vec<usize> = v
            .get("mlp_only_layers")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_u64)
                    .map(|n| n as usize)
                    .collect()
            })
            .unwrap_or_default();
        let step = num("decoder_sparse_step").unwrap_or(1).max(1);
        let moe_layers: Vec<bool> = (0..layers)
            .map(|l| moe.is_some() && !mlp_only.contains(&l) && (l + 1) % step == 0)
            .collect();
        // Optional when every layer is sparse (Qwen3.5-MoE configs leave it out).
        let intermediate = match num("intermediate_size") {
            Some(n) => n,
            None if moe_layers.iter().all(|&s| s) => 0,
            None => return Err(Error::Format("config.json has no intermediate_size".into())),
        };
        let eos_tokens = match v.get("eos_token_id") {
            Some(Value::Array(ids)) => ids
                .iter()
                .filter_map(Value::as_u64)
                .map(|i| i as u32)
                .collect(),
            Some(id) => id.as_u64().map(|i| vec![i as u32]).unwrap_or_default(),
            None => vec![],
        };
        // Qwen configs carry a window with `use_sliding_window: false`; Mistral's applies as given.
        let sliding_window = match v.get("use_sliding_window").and_then(Value::as_bool) {
            Some(false) => None,
            _ => v
                .get("sliding_window")
                .and_then(Value::as_u64)
                .map(|w| w as usize),
        };
        Ok(Self {
            sliding_window,
            qk_norm: fam.is_some_and(|f| f.qk_norm),
            norm_plus_one: fam.is_some_and(|f| f.norm_plus_one),
            unsupported,
            rotary_dim,
            attn_output_gate: flag("attn_output_gate"),
            layer_kinds,
            linear,
            moe,
            moe_layers,
            mrope_section,
            architecture,
            model_type,
            hidden,
            intermediate,
            layers,
            heads,
            kv_heads: num("num_key_value_heads").unwrap_or(heads),
            head_dim,
            vocab: req("vocab_size")?,
            rms_eps: v
                .get("rms_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-6) as f32,
            rope_theta: rope_f("rope_theta").unwrap_or(10_000.0),
            rope_scaling,
            tie_embeddings: v
                .get("tie_word_embeddings")
                .or_else(|| top.get("tie_word_embeddings"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            max_positions,
            eos_tokens,
        })
    }

    /// Checks the dense decoder runs this model: its family is in [`FAMILIES`] and every
    /// config key is one it implements (with a value it implements). The checkpoint's tensors
    /// are checked at load: one the loader did not read is refused too.
    pub fn check_dense(&self) -> Result<()> {
        if family(&self.model_type).is_none() {
            let known: Vec<&str> = FAMILIES.iter().map(|f| f.model_types[0]).collect();
            return Err(Error::Unsupported(format!(
                "model type {} ({}); known families: {}",
                self.model_type,
                self.architecture,
                known.join(", ")
            )));
        }
        if !self.unsupported.is_empty() {
            return Err(Error::Unsupported(format!(
                "{} ({}): {}",
                self.model_type,
                self.architecture,
                self.unsupported.join("; ")
            )));
        }
        Ok(())
    }
}
