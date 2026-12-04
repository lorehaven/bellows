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
        let qwen35 = matches!(model_type.as_str(), "qwen3_5" | "qwen3_5_text");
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
        let experts = num("num_experts").unwrap_or(0);
        let moe = if experts > 0 {
            Some(Moe {
                experts,
                top_k: req("num_experts_per_tok")?,
                intermediate: req("moe_intermediate_size")?,
                norm_topk: flag("norm_topk_prob"),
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
        let moe_layers = (0..layers)
            .map(|l| moe.is_some() && !mlp_only.contains(&l) && (l + 1) % step == 0)
            .collect();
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
            qk_norm: matches!(model_type.as_str(), "qwen3" | "qwen3_moe") || qwen35,
            norm_plus_one: qwen35,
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
            intermediate: req("intermediate_size")?,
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

    /// Checks this is an architecture the dense decoder runs.
    pub fn check_dense(&self) -> Result<()> {
        match self.model_type.as_str() {
            // Linear biases come with the checkpoint (Llama `attention_bias`/`mlp_bias`, Qwen2's
            // q/k/v): any `.bias` next to a weight is used.
            "qwen3" | "qwen2" | "llama" | "mistral" | "qwen3_5" | "qwen3_5_text" | "qwen3_moe" => {
                Ok(())
            }
            other => Err(Error::Unsupported(format!(
                "model type {other} ({})",
                self.architecture
            ))),
        }
    }
}
