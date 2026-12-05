//! A GGUF model seen as an HF checkpoint: the `config.json` its metadata stands for, HF tensor
//! names mapped onto GGUF ones (with the conversions llama.cpp's converter applied undone), the
//! tokenizer and the chat template. The loaders then treat it like any other checkpoint.
//!
//! Architectures: those of [`FAMILIES`](crate::config::FAMILIES) with a `gguf_arch` (`llama`,
//! `qwen2`, `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`). What a file has is read from its
//! metadata and tensors (linear-attention layers from the `ssm.*` keys, experts from
//! `expert_count`), not from the architecture name; a metadata key or a tensor bellows does
//! not know is refused rather than skipped.

use std::collections::HashMap;
use std::path::Path;

use quench_serde::{Value, json};

use crate::config::{FAMILIES, Family, gguf_family};
use crate::gguf::{GgmlType, Gguf, MetaValue};
use crate::{Error, Result};
use bellows_core::ops;

/// How a GGUF tensor becomes the HF one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transform {
    None,
    /// `ssm_a` holds `-exp(A_log)`: `A_log = ln(-a)`.
    NegExpToLog,
    /// Norm weights stored as `1 + w` (llama.cpp folds Qwen3.5's offset in): `w = v - 1`.
    MinusOne,
    /// Rows reordered: HF row `r` is GGUF row `perm[r]` (llama.cpp's q/k rotary permutation).
    Rows(Vec<usize>),
    /// One expert `e` of a stacked `[experts, n, k]` tensor.
    Expert(usize),
    /// A 1-D `[k]` tensor read as the one-row matrix `[1, k]` (the shared expert's gate).
    AsRow,
}

/// Where an HF tensor name lives in the GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mapped {
    pub gguf: String,
    pub transform: Transform,
}

/// Whether `path` names a GGUF file.
pub fn is_gguf(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "gguf") && path.is_file()
}

fn meta_u(g: &Gguf, key: &str) -> Option<u64> {
    g.arch_key(key).and_then(MetaValue::as_u64)
}

fn meta_f(g: &Gguf, key: &str) -> Option<f64> {
    g.arch_key(key).and_then(MetaValue::as_f64)
}

fn req(g: &Gguf, key: &str) -> Result<u64> {
    meta_u(g, key).ok_or_else(|| Error::Format(format!("GGUF has no {}.{key}", g.arch())))
}

/// Decoder layers: `block_count` minus the trailing multi-token-prediction blocks
/// (`nextn_predict_layers`), which only speculative decoding uses.
fn decoder_layers(g: &Gguf) -> Result<u64> {
    let (blocks, nextn) = (
        req(g, "block_count")?,
        meta_u(g, "nextn_predict_layers").unwrap_or(0),
    );
    blocks
        .checked_sub(nextn)
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::Format(format!("{nextn} prediction layers out of {blocks} blocks")))
}

/// The family of the file's architecture.
fn family(g: &Gguf) -> Result<&'static Family> {
    gguf_family(g.arch()).ok_or_else(|| {
        let known: Vec<&str> = FAMILIES.iter().filter_map(|f| f.gguf_arch).collect();
        Error::Unsupported(format!(
            "GGUF architecture {}; known: {}",
            g.arch(),
            known.join(", ")
        ))
    })
}

/// `<arch>.*` metadata keys bellows reads (the part after `<arch>.`).
const ARCH_KEYS: &[&str] = &[
    "context_length",
    "embedding_length",
    "block_count",
    "feed_forward_length",
    "vocab_size",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "rope.freq_base",
    "rope.dimension_count",
    "rope.dimension_sections",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scaling.original_context_length",
    // Whether the model was fine-tuned with the scaling: no effect on inference.
    "rope.scaling.finetuned",
    "nextn_predict_layers",
    "full_attention_interval",
    "ssm.conv_kernel",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_weights_norm",
    "expert_shared_feed_forward_length",
];

/// The metadata keys the file has that bellows does not know, and known keys with values it
/// does not implement.
fn unsupported_keys(g: &Gguf) -> Vec<String> {
    let arch = format!("{}.", g.arch());
    let mut out: Vec<String> = g
        .meta
        .keys()
        .filter_map(|k| k.strip_prefix(&arch))
        .filter(|k| !ARCH_KEYS.contains(k))
        .map(|k| format!("metadata {arch}{k} (not implemented)"))
        .collect();
    if let (Some(kl), Some(vl)) = (
        meta_u(g, "attention.key_length"),
        meta_u(g, "attention.value_length"),
    ) && kl != vl
    {
        out.push(format!("value heads of {vl} with key heads of {kl}"));
    }
    out.sort();
    out
}

/// The `config.json` the metadata stands for.
#[allow(clippy::too_many_lines)]
pub fn config_json(g: &Gguf) -> Result<Value> {
    let fam = family(g)?;
    let unsupported = unsupported_keys(g);
    if !unsupported.is_empty() {
        return Err(Error::Unsupported(format!(
            "GGUF {}: {}",
            g.arch(),
            unsupported.join("; ")
        )));
    }
    let (model_type, architecture) = (fam.model_types[0], fam.architecture);
    let hidden = req(g, "embedding_length")?;
    let heads = req(g, "attention.head_count")?;
    let layers = decoder_layers(g)?;
    let head_dim = meta_u(g, "attention.key_length").unwrap_or(hidden / heads);
    let vocab = g
        .meta
        .get("tokenizer.ggml.tokens")
        .and_then(MetaValue::as_array)
        .map(<[MetaValue]>::len)
        .or_else(|| {
            g.tensors
                .get("token_embd.weight")
                .and_then(|t| t.dims.get(1).copied())
        })
        .ok_or_else(|| Error::Format("GGUF has no vocabulary size".into()))?;
    let mut c = json!({
        "architectures": [architecture],
        "model_type": model_type,
        "hidden_size": hidden,
        "intermediate_size": meta_u(g, "feed_forward_length").unwrap_or(0),
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": meta_u(g, "attention.head_count_kv").unwrap_or(heads),
        "head_dim": head_dim,
        "vocab_size": vocab,
        "rms_norm_eps": meta_f(g, "attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
        "rope_theta": meta_f(g, "rope.freq_base").unwrap_or(10_000.0),
        "max_position_embeddings": meta_u(g, "context_length").unwrap_or(4096),
        "tie_word_embeddings": !g.tensors.contains_key("output.weight"),
        "eos_token_id": eos_tokens(g),
    });
    let obj = c
        .as_object_mut()
        .ok_or_else(|| Error::Format("config".into()))?;
    match g.arch_key("rope.scaling.type").and_then(MetaValue::as_str) {
        None | Some("none") => {}
        Some(kind @ ("linear" | "yarn")) => {
            let mut s = json!({"rope_type": kind, "factor": meta_f(g, "rope.scaling.factor").unwrap_or(1.0)});
            if let Some(orig) = meta_u(g, "rope.scaling.original_context_length") {
                s.as_object_mut().map(|m| {
                    m.insert(
                        "original_max_position_embeddings".to_string(),
                        Value::from(orig),
                    )
                });
            }
            obj.insert("rope_scaling".to_string(), s);
        }
        Some(other) => return Err(Error::Unsupported(format!("GGUF rope scaling {other}"))),
    }
    if g.tensors.contains_key("rope_freqs.weight") {
        let rot = meta_u(g, "rope.dimension_count").unwrap_or(head_dim) as usize;
        let theta = meta_f(g, "rope.freq_base").unwrap_or(10_000.0);
        obj.insert(
            "rope_scaling".to_string(),
            llama3_from_factors(&rope_factors(g)?, rot, theta)?,
        );
    }
    // Gated DeltaNet layers between the attention ones (Qwen3.5).
    if g.arch_key("ssm.state_size").is_some() {
        let interval = meta_u(g, "full_attention_interval").unwrap_or(4).max(1);
        let kinds: Vec<Value> = (0..layers)
            .map(|l| {
                Value::from(if (l + 1) % interval == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                })
            })
            .collect();
        let v_heads = req(g, "ssm.time_step_rank")?;
        let rot = meta_u(g, "rope.dimension_count").unwrap_or(head_dim);
        let sections: Vec<u64> = g
            .arch_key("rope.dimension_sections")
            .and_then(MetaValue::as_array)
            .map(|a| a.iter().filter_map(MetaValue::as_u64).collect())
            .unwrap_or_default();
        let mut rope = json!({
            "rope_theta": meta_f(g, "rope.freq_base").unwrap_or(10_000.0),
            "partial_rotary_factor": rot as f64 / head_dim as f64,
        });
        if sections.len() >= 3 {
            let r = rope
                .as_object_mut()
                .ok_or_else(|| Error::Format("rope".into()))?;
            r.insert(
                "mrope_section".to_string(),
                json!([sections[0], sections[1], sections[2]]),
            );
            r.insert("mrope_interleaved".to_string(), Value::Bool(true));
        }
        // q_proj also yields the output gate when it has twice the rows of the heads.
        let gated = g.tensors.iter().any(|(n, t)| {
            n.ends_with(".attn_q.weight")
                && t.dims.get(1) == Some(&(2 * (heads * head_dim) as usize))
        });
        for (k, v) in [
            ("layer_types", Value::Array(kinds)),
            (
                "linear_num_key_heads",
                Value::from(req(g, "ssm.group_count")?),
            ),
            ("linear_num_value_heads", Value::from(v_heads)),
            (
                "linear_key_head_dim",
                Value::from(req(g, "ssm.state_size")?),
            ),
            (
                "linear_value_head_dim",
                Value::from(req(g, "ssm.inner_size")? / v_heads.max(1)),
            ),
            (
                "linear_conv_kernel_dim",
                Value::from(meta_u(g, "ssm.conv_kernel").unwrap_or(4)),
            ),
            ("rope_parameters", rope),
            ("attn_output_gate", Value::Bool(gated)),
            // llama.cpp reorders the value heads to tiled order when they outnumber the keys.
            (
                "bellows_v_heads_tiled",
                Value::Bool(req(g, "ssm.group_count")? != v_heads),
            ),
        ] {
            obj.insert(k.to_string(), v);
        }
    }
    // Experts: llama.cpp renormalises the top-k weights of both Qwen MoE families unless the
    // file says otherwise.
    if g.arch_key("expert_count").is_some() {
        let norm = g
            .arch_key("expert_weights_norm")
            .and_then(MetaValue::as_bool)
            .unwrap_or(true);
        for (k, v) in [
            ("num_experts", Value::from(req(g, "expert_count")?)),
            (
                "num_experts_per_tok",
                Value::from(req(g, "expert_used_count")?),
            ),
            (
                "moe_intermediate_size",
                Value::from(req(g, "expert_feed_forward_length")?),
            ),
            ("norm_topk_prob", Value::Bool(norm)),
        ] {
            obj.insert(k.to_string(), v);
        }
        if let Some(si) = meta_u(g, "expert_shared_feed_forward_length") {
            obj.insert(
                "shared_expert_intermediate_size".to_string(),
                Value::from(si),
            );
        }
    }
    Ok(c)
}

/// The `rope_freqs` tensor (F32): per rotary pair, the base frequency over the scaled one.
fn rope_factors(g: &Gguf) -> Result<Vec<f64>> {
    let t = &g.tensors["rope_freqs.weight"];
    if t.ty != GgmlType::F32 {
        return Err(Error::Unsupported(format!("rope_freqs of type {:?}", t.ty)));
    }
    Ok(g.raw("rope_freqs.weight")?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f64::from(f32::from_le_bytes(*b)))
        .collect())
}

/// Llama 3.x GGUF files store the llama3 rope scaling as per-pair factors (`rope_freqs`), not
/// its parameters. HF's llama3 rule is a clamped line in 1 / wavelength: the scaled frequency is
/// `f * ((1 - s) / factor + s)` with `s = clamp(original_max / wavelen - low, 0, high - low) /
/// (high - low)`. So `factor` is the largest ratio, and the line comes from the pairs in the
/// blend; parameters with `high - low = 1` give the same table. The factors are rebuilt from
/// the result and must match.
fn llama3_from_factors(factors: &[f64], rot: usize, theta: f64) -> Result<Value> {
    let base = ops::RopeScaling::None.inv_freq(rot, theta).0;
    if factors.len() != base.len() || factors.iter().any(|&r| !(r >= 1.0 && r.is_finite())) {
        return Err(Error::Format(format!(
            "rope_freqs: {} factors for {} rotary pairs",
            factors.len(),
            base.len()
        )));
    }
    let factor = factors.iter().copied().fold(1.0, f64::max);
    let inv_wavelen = |f: f64| f / (2.0 * std::f64::consts::PI);
    let rebuilt = |low: f64, high: f64, original_max: f64| {
        let scaling = ops::RopeScaling::Llama3 {
            factor,
            low_freq_factor: low,
            high_freq_factor: high,
            original_max,
        };
        let scaled = scaling.inv_freq(rot, theta).0;
        base.iter()
            .zip(scaled)
            .zip(factors)
            .all(|((b, s), r)| (b / s - r).abs() <= 1e-4 * r)
    };
    // `s` per pair, from its factor.
    let blend: Vec<(f64, f64)> = if factor > 1.0 {
        base.iter()
            .zip(factors)
            .map(|(&f, &r)| {
                (
                    inv_wavelen(f),
                    (1.0 / r - 1.0 / factor) / (1.0 - 1.0 / factor),
                )
            })
            .filter(|&(_, s)| s > 1e-6 && s < 1.0 - 1e-6)
            .collect()
    } else {
        Vec::new()
    };
    let params = if blend.len() >= 2 {
        // s = A u + B through the first and last blended pairs.
        let ((u0, s0), (u1, s1)) = (blend[0], blend[blend.len() - 1]);
        let a = (s1 - s0) / (u1 - u0);
        let b = s0 - a * u0;
        (-b, 1.0 - b, a)
    } else {
        // No blend: put both band edges between the last unscaled and the first scaled pair.
        let unscaled = base
            .iter()
            .zip(factors)
            .filter(|&(_, &r)| (r - 1.0).abs() < 1e-6)
            .map(|(&f, _)| inv_wavelen(f));
        let scaled = base
            .iter()
            .zip(factors)
            .filter(|&(_, &r)| (r - factor).abs() < 1e-6 * factor)
            .map(|(&f, _)| inv_wavelen(f));
        let (hi_u, lo_u) = (
            unscaled.fold(f64::INFINITY, f64::min),
            scaled.fold(0.0, f64::max),
        );
        let edge = if hi_u.is_finite() && lo_u > 0.0 {
            (hi_u * lo_u).sqrt()
        } else {
            hi_u.min(1.0).max(lo_u)
        };
        // original_max = 1: s = u - low; low = edge * 0.999, high = edge * 1.001.
        (edge * 0.999, edge * 1.001, 1.0)
    };
    let (low, high, original_max) = params;
    if !(low.is_finite() && high > low && original_max > 0.0 && rebuilt(low, high, original_max)) {
        return Err(Error::Unsupported(
            "GGUF rope_freqs that are not llama3 rope scaling".into(),
        ));
    }
    Ok(json!({
        "rope_type": "llama3",
        "factor": factor,
        "low_freq_factor": low,
        "high_freq_factor": high,
        "original_max_position_embeddings": original_max,
    }))
}

/// End-of-generation ids: EOS, and EOT when the file names one (chat models).
fn eos_tokens(g: &Gguf) -> Vec<u64> {
    let mut ids: Vec<u64> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"]
        .iter()
        .filter_map(|k| g.meta.get(*k).and_then(MetaValue::as_u64))
        .collect();
    ids.dedup();
    ids
}

/// HF names of every tensor the loaders may ask for.
#[allow(clippy::too_many_lines)]
pub fn tensor_map(g: &Gguf) -> Result<HashMap<String, Mapped>> {
    let fam = family(g)?;
    let heads = req(g, "attention.head_count")? as usize;
    let kv_heads = meta_u(g, "attention.head_count_kv").map_or(heads, |v| v as usize);
    let mut out = HashMap::new();
    let mut put = |hf: String, gguf: &str, transform: Transform| {
        if g.tensors.contains_key(gguf) {
            out.insert(
                hf,
                Mapped {
                    gguf: gguf.to_string(),
                    transform,
                },
            );
        }
    };
    let plus_one = fam.norm_plus_one;
    let norm = || {
        if plus_one {
            Transform::MinusOne
        } else {
            Transform::None
        }
    };
    put(
        "model.embed_tokens.weight".into(),
        "token_embd.weight",
        Transform::None,
    );
    put("model.norm.weight".into(), "output_norm.weight", norm());
    put("lm_head.weight".into(), "output.weight", Transform::None);
    let layers = decoder_layers(g)? as usize;
    // The decoder layers, then the multi-token-prediction block (HF's `mtp.layers.0`): a full
    // decoder layer stored as the next block, with its own norms and projection under `nextn.`.
    let nextn = meta_u(g, "nextn_predict_layers").unwrap_or(0) as usize;
    if nextn > 0 {
        let gg = |s: &str| format!("blk.{layers}.nextn.{s}");
        put(
            "mtp.fc.weight".into(),
            &gg("eh_proj.weight"),
            Transform::None,
        );
        put(
            "mtp.pre_fc_norm_embedding.weight".into(),
            &gg("enorm.weight"),
            norm(),
        );
        put(
            "mtp.pre_fc_norm_hidden.weight".into(),
            &gg("hnorm.weight"),
            norm(),
        );
        put(
            "mtp.norm.weight".into(),
            &gg("shared_head_norm.weight"),
            norm(),
        );
    }
    let blocks = (0..layers)
        .map(|l| (format!("model.layers.{l}."), l))
        .chain((nextn > 0).then(|| ("mtp.layers.0.".to_string(), layers)));
    for (hf_prefix, l) in blocks {
        let hf = |s: &str| format!("{hf_prefix}{s}");
        let gg = |s: &str| format!("blk.{l}.{s}");
        put(
            hf("input_layernorm.weight"),
            &gg("attn_norm.weight"),
            norm(),
        );
        // Qwen3.5 names the second norm post_attention_norm; others ffn_norm.
        put(
            hf("post_attention_layernorm.weight"),
            &gg("post_attention_norm.weight"),
            norm(),
        );
        put(
            hf("post_attention_layernorm.weight"),
            &gg("ffn_norm.weight"),
            norm(),
        );
        for (h, s) in [
            ("q_proj", "attn_q"),
            ("k_proj", "attn_k"),
            ("v_proj", "attn_v"),
            ("o_proj", "attn_output"),
        ] {
            let rows = match h {
                "q_proj" if fam.gguf_rope_permuted => Some(heads),
                "k_proj" if fam.gguf_rope_permuted => Some(kv_heads),
                _ => None,
            };
            let w = gg(&format!("{s}.weight"));
            let t = match (rows, g.tensors.get(&w)) {
                (Some(nh), Some(t)) => {
                    Transform::Rows(unpermute_rows(t.dims.get(1).copied().unwrap_or(0), nh))
                }
                _ => Transform::None,
            };
            put(hf(&format!("self_attn.{h}.weight")), &w, t.clone());
            put(
                hf(&format!("self_attn.{h}.bias")),
                &gg(&format!("{s}.bias")),
                t,
            );
        }
        put(
            hf("self_attn.q_norm.weight"),
            &gg("attn_q_norm.weight"),
            norm(),
        );
        put(
            hf("self_attn.k_norm.weight"),
            &gg("attn_k_norm.weight"),
            norm(),
        );
        for (h, s) in [
            ("gate_proj", "ffn_gate"),
            ("up_proj", "ffn_up"),
            ("down_proj", "ffn_down"),
        ] {
            put(
                hf(&format!("mlp.{h}.weight")),
                &gg(&format!("{s}.weight")),
                Transform::None,
            );
        }
        // Gated DeltaNet (Qwen3.5).
        for (h, s, t) in [
            ("in_proj_qkv.weight", "attn_qkv.weight", Transform::None),
            ("in_proj_z.weight", "attn_gate.weight", Transform::None),
            ("in_proj_b.weight", "ssm_beta.weight", Transform::None),
            ("in_proj_a.weight", "ssm_alpha.weight", Transform::None),
            ("out_proj.weight", "ssm_out.weight", Transform::None),
            ("conv1d.weight", "ssm_conv1d.weight", Transform::None),
            ("dt_bias", "ssm_dt.bias", Transform::None),
            ("A_log", "ssm_a", Transform::NegExpToLog),
            ("norm.weight", "ssm_norm.weight", Transform::None),
        ] {
            put(hf(&format!("linear_attn.{h}")), &gg(s), t);
        }
        // Mixture of experts: router, and each expert of the stacked tensors.
        put(
            hf("mlp.gate.weight"),
            &gg("ffn_gate_inp.weight"),
            Transform::None,
        );
        let experts = meta_u(g, "expert_count").unwrap_or(0) as usize;
        for e in 0..experts {
            for (h, s) in [
                ("gate_proj", "ffn_gate_exps"),
                ("up_proj", "ffn_up_exps"),
                ("down_proj", "ffn_down_exps"),
            ] {
                put(
                    hf(&format!("mlp.experts.{e}.{h}.weight")),
                    &gg(&format!("{s}.weight")),
                    Transform::Expert(e),
                );
            }
        }
        // The shared expert (Qwen3.5-MoE) and its gate.
        for (h, s) in [
            ("gate_proj", "ffn_gate_shexp"),
            ("up_proj", "ffn_up_shexp"),
            ("down_proj", "ffn_down_shexp"),
        ] {
            put(
                hf(&format!("mlp.shared_expert.{h}.weight")),
                &gg(&format!("{s}.weight")),
                Transform::None,
            );
        }
        put(
            hf("mlp.shared_expert_gate.weight"),
            &gg("ffn_gate_inp_shexp.weight"),
            Transform::AsRow,
        );
    }
    // Every tensor must have a place: one left over is a part of the model bellows does not
    // run (shared experts, fused projections, ...), and skipping it would compute nonsense.
    let used: std::collections::HashSet<&str> = out.values().map(|m| m.gguf.as_str()).collect();
    let mut left: Vec<String> = g
        .tensors
        .keys()
        .filter(|n| !used.contains(n.as_str()) && *n != "rope_freqs.weight")
        .map(|n| block_pattern(n))
        .collect();
    left.sort();
    left.dedup();
    if !left.is_empty() {
        return Err(Error::Unsupported(format!(
            "GGUF {} tensors bellows does not use: {}",
            g.arch(),
            left.join(", ")
        )));
    }
    Ok(out)
}

/// `blk.<n>.` written as `blk.N.`, so a tensor of every layer is named once.
fn block_pattern(name: &str) -> String {
    match name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some((n, rest)) if n.chars().all(|c| c.is_ascii_digit()) => format!("blk.N.{rest}"),
        _ => name.to_string(),
    }
}

/// llama.cpp permutes Llama q/k rows per head from HF's rotate-half order to interleaved pairs
/// (`permute` in its converter): HF row `h*d + j*d/2 + i` is GGUF row `h*d + 2i + j`.
fn unpermute_rows(rows: usize, heads: usize) -> Vec<usize> {
    if heads == 0 || !rows.is_multiple_of(2 * heads) {
        return (0..rows).collect();
    }
    let d = rows / heads;
    let half = d / 2;
    (0..rows)
        .map(|r| {
            let (h, within) = (r / d, r % d);
            let (j, i) = (within / half, within % half);
            h * d + 2 * i + j
        })
        .collect()
}

/// The file's tokenizer (byte-level BPE vocabularies).
pub fn tokenizer(g: &Gguf) -> Result<bellows_tokenizer::Tokenizer> {
    let s = |k: &str| {
        g.meta
            .get(k)
            .and_then(MetaValue::as_str)
            .unwrap_or_default()
    };
    let strings = |k: &str| -> Vec<String> {
        g.meta
            .get(k)
            .and_then(MetaValue::as_array)
            .unwrap_or_default()
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect()
    };
    let tokens = strings("tokenizer.ggml.tokens");
    let merges = strings("tokenizer.ggml.merges");
    let types: Vec<i64> = g
        .meta
        .get("tokenizer.ggml.token_type")
        .and_then(MetaValue::as_array)
        .unwrap_or_default()
        .iter()
        .map(|v| match v {
            MetaValue::Int(i) => *i,
            _ => 1,
        })
        .collect();
    let bos = g
        .meta
        .get("tokenizer.ggml.bos_token_id")
        .and_then(MetaValue::as_u64)
        .map(|b| b as u32);
    let add_bos = g
        .meta
        .get("tokenizer.ggml.add_bos_token")
        .and_then(MetaValue::as_bool);
    let vocab = bellows_tokenizer::GgufVocab {
        model: s("tokenizer.ggml.model"),
        pre: s("tokenizer.ggml.pre"),
        tokens: &tokens,
        types: &types,
        merges: &merges,
        bos,
        add_bos,
    };
    bellows_tokenizer::Tokenizer::from_gguf(&vocab)
        .map_err(|e| Error::Format(format!("GGUF tokenizer: {}", e.0)))
}

/// The chat template with the BOS and EOS token texts, when the file has one.
pub fn chat_template(g: &Gguf) -> Option<(String, String, String)> {
    let source = g
        .meta
        .get("tokenizer.chat_template")
        .and_then(MetaValue::as_str)?;
    let tokens = g
        .meta
        .get("tokenizer.ggml.tokens")
        .and_then(MetaValue::as_array)
        .unwrap_or_default();
    let text = |k: &str| {
        g.meta
            .get(k)
            .and_then(MetaValue::as_u64)
            .and_then(|id| tokens.get(id as usize))
            .and_then(MetaValue::as_str)
            .unwrap_or_default()
            .to_string()
    };
    Some((
        source.to_string(),
        text("tokenizer.ggml.bos_token_id"),
        text("tokenizer.ggml.eos_token_id"),
    ))
}

#[cfg(test)]
mod tests {
    use super::{llama3_from_factors, unpermute_rows};
    use bellows_core::ops::RopeScaling;

    #[test]
    fn llama_rows_unpermute() {
        // One head of 4 rows: GGUF interleaves (r0, r2, r1, r3) of HF's rotate-half order.
        assert_eq!(unpermute_rows(4, 1), [0, 2, 1, 3]);
        assert_eq!(unpermute_rows(8, 2), [0, 2, 1, 3, 4, 6, 5, 7]);
    }

    /// Factors as llama.cpp's converter writes them (`base / scaled` per pair) for the Llama
    /// 3.1 (factor 8) and 3.2 (factor 32) settings give back an equal table; other factors are
    /// refused.
    #[test]
    fn rope_freqs_become_llama3_scaling() {
        for (factor, rot, theta) in [(8.0, 128, 500_000.0), (32.0, 64, 500_000.0)] {
            let llama3 = RopeScaling::Llama3 {
                factor,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max: 8192.0,
            };
            let base = RopeScaling::None.inv_freq(rot, theta).0;
            let want = llama3.inv_freq(rot, theta).0;
            let factors: Vec<f64> = base
                .iter()
                .zip(&want)
                .map(|(b, s)| f64::from((b / s) as f32))
                .collect();
            let v = llama3_from_factors(&factors, rot, theta).unwrap();
            let f = |k: &str| v[k].as_f64().unwrap();
            let got = RopeScaling::Llama3 {
                factor: f("factor"),
                low_freq_factor: f("low_freq_factor"),
                high_freq_factor: f("high_freq_factor"),
                original_max: f("original_max_position_embeddings"),
            }
            .inv_freq(rot, theta)
            .0;
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-6 * w, "factor {factor}: {g} vs {w}");
            }
        }
        // Not monotonic in the wavelength: not llama3.
        let mut odd = vec![1.0; 32];
        odd[3] = 5.0;
        odd[31] = 8.0;
        assert!(llama3_from_factors(&odd, 64, 500_000.0).is_err());
        assert!(
            llama3_from_factors(&[1.0; 5], 64, 500_000.0).is_err(),
            "wrong count"
        );
    }
}
