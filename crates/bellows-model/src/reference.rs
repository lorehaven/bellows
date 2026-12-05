//! The dense decoder on the CPU, in f32, straight from the checkpoint. Slow; it exists to check
//! the GPU path (same weights, same op order, so results agree to float rounding).
//!
//! Covers the Llama/Qwen family, biases, and the Qwen3.5 hybrid: gated attention with partial
//! rotary embeddings and gated `DeltaNet` linear attention, run token by token as HF's recurrent
//! form does.

use bellows_core::ops;

use crate::config::{LayerKind, LinearAttention, ModelConfig};
use crate::dense::prefix;
use crate::safetensors::Checkpoint;
use crate::{Error, Result};

/// A linear layer: weight `[n, k]` and an optional bias `[n]`.
struct Lin {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
}

impl Lin {
    fn apply(&self, x: &[f32], rows: usize, n: usize, k: usize) -> Vec<f32> {
        let mut y = ops::matmul_t(x, &self.w, rows, n, k);
        if let Some(b) = &self.b {
            for row in y.chunks_mut(n) {
                ops::add_in_place(row, b);
            }
        }
        y
    }
}

struct Attention {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
}

/// Gated `DeltaNet` weights.
struct DeltaNet {
    qkv: Lin,
    z: Lin,
    b: Lin,
    a: Lin,
    /// `[channels, kernel]`.
    conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out: Lin,
}

enum Mixer {
    Attention(Attention),
    Linear(DeltaNet),
}

/// A `SwiGLU` MLP.
struct Mlp {
    gate: Lin,
    up: Lin,
    down: Lin,
}

impl Mlp {
    fn apply(&self, x: &[f32], rows: usize, h: usize, inter: usize) -> Vec<f32> {
        let g = self.gate.apply(x, rows, inter, h);
        let u = self.up.apply(x, rows, inter, h);
        let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| ops::silu(*g) * u).collect();
        self.down.apply(&act, rows, h, inter)
    }
}

enum Ffn {
    Dense(Mlp),
    /// Router `[experts, hidden]`, the experts, and the shared expert with its gate `[hidden]`.
    Moe {
        router: Vec<f32>,
        experts: Vec<Mlp>,
        shared: Option<(Mlp, Vec<f32>)>,
    },
}

struct Layer {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    ffn: Ffn,
}

pub struct ReferenceModel {
    pub config: ModelConfig,
    embed: Vec<f32>,
    lm_head: Option<Vec<f32>>,
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
}

impl std::fmt::Debug for ReferenceModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReferenceModel")
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

/// Last-token results of a reference forward pass.
#[derive(Debug, Clone)]
pub struct ReferenceOutput {
    /// Hidden state after the final norm.
    pub hidden: Vec<f32>,
    pub logits: Vec<f32>,
}

impl ReferenceModel {
    pub fn load(dir: &std::path::Path) -> Result<Self> {
        let config = ModelConfig::from_dir(dir)?;
        config.check_dense()?;
        let ckpt = Checkpoint::open(dir)?;
        let p = prefix(&ckpt);
        // RMS norm weights, with the `1 +` of Qwen3.5 applied.
        let norm = |name: &str| -> Result<Vec<f32>> {
            let mut w = ckpt.f32(name)?;
            if config.norm_plus_one {
                for v in &mut w {
                    *v += 1.0;
                }
            }
            Ok(w)
        };
        let mut layers = Vec::new();
        for l in 0..config.layers {
            let t = |s: &str| ckpt.f32(&format!("{p}layers.{l}.{s}"));
            let lin = |s: &str| -> Result<Lin> {
                let name = format!("{p}layers.{l}.{s}");
                Ok(Lin {
                    w: ckpt.f32(&name)?,
                    b: ckpt.bias_of(&name)?,
                })
            };
            let n = |s: &str| norm(&format!("{p}layers.{l}.{s}"));
            let mixer = match config.layer_kinds[l] {
                LayerKind::Attention => Mixer::Attention(Attention {
                    q: lin("self_attn.q_proj.weight")?,
                    k: lin("self_attn.k_proj.weight")?,
                    v: lin("self_attn.v_proj.weight")?,
                    o: lin("self_attn.o_proj.weight")?,
                    q_norm: if config.qk_norm {
                        Some(n("self_attn.q_norm.weight")?)
                    } else {
                        None
                    },
                    k_norm: if config.qk_norm {
                        Some(n("self_attn.k_norm.weight")?)
                    } else {
                        None
                    },
                }),
                LayerKind::Linear => Mixer::Linear(DeltaNet {
                    qkv: lin("linear_attn.in_proj_qkv.weight")?,
                    z: lin("linear_attn.in_proj_z.weight")?,
                    b: lin("linear_attn.in_proj_b.weight")?,
                    a: lin("linear_attn.in_proj_a.weight")?,
                    conv: t("linear_attn.conv1d.weight")?,
                    a_log: t("linear_attn.A_log")?,
                    dt_bias: t("linear_attn.dt_bias")?,
                    norm: t("linear_attn.norm.weight")?,
                    out: lin("linear_attn.out_proj.weight")?,
                }),
            };
            let mlp = |pre: &str| -> Result<Mlp> {
                Ok(Mlp {
                    gate: lin(&format!("{pre}gate_proj.weight"))?,
                    up: lin(&format!("{pre}up_proj.weight"))?,
                    down: lin(&format!("{pre}down_proj.weight"))?,
                })
            };
            let ffn = match config.moe {
                Some(m) if config.moe_layers[l] => Ffn::Moe {
                    router: t("mlp.gate.weight")?,
                    experts: (0..m.experts)
                        .map(|e| mlp(&format!("mlp.experts.{e}.")))
                        .collect::<Result<_>>()?,
                    shared: if m.shared_intermediate > 0 {
                        Some((
                            mlp("mlp.shared_expert.")?,
                            t("mlp.shared_expert_gate.weight")?,
                        ))
                    } else {
                        None
                    },
                },
                _ => Ffn::Dense(mlp("mlp.")?),
            };
            layers.push(Layer {
                input_norm: n("input_layernorm.weight")?,
                post_norm: n("post_attention_layernorm.weight")?,
                mixer,
                ffn,
            });
        }
        Ok(Self {
            embed: ckpt.f32(&format!("{p}embed_tokens.weight"))?,
            lm_head: if config.tie_embeddings {
                None
            } else {
                Some(ckpt.f32("lm_head.weight")?)
            },
            final_norm: norm(&format!("{p}norm.weight"))?,
            layers,
            config,
        })
    }

    /// Runs `tokens` from position 0 (no cache) and returns the last token's results.
    pub fn forward(&self, tokens: &[u32]) -> Result<ReferenceOutput> {
        self.forward_with(tokens, &[], None)
    }

    /// [`forward`](Self::forward) with input embeddings replacing those of some tokens (first
    /// token, `n * hidden` values) and multimodal (t, h, w) rotary positions.
    pub fn forward_with(
        &self,
        tokens: &[u32],
        embeds: &[(usize, Vec<f32>)],
        positions: Option<&[[u32; 3]]>,
    ) -> Result<ReferenceOutput> {
        let c = &self.config;
        let (h, inter) = (c.hidden, c.intermediate);
        let rows = tokens.len();
        if rows == 0 {
            return Err(Error::Format("no tokens".into()));
        }
        let mut x: Vec<f32> = tokens
            .iter()
            .flat_map(|&t| self.embed[t as usize * h..][..h].to_vec())
            .collect();
        for (first, e) in embeds {
            x[first * h..][..e.len()].copy_from_slice(e);
        }
        let table = match positions {
            Some(p) => {
                let section = c.mrope_section.unwrap_or([c.rotary_dim / 2, 0, 0]);
                crate::vision::mrope_table(p, c.rotary_dim, c.rope_theta, section)
            }
            None => ops::rope_table_scaled(rows, c.rotary_dim, c.rope_theta, c.rope_scaling),
        };
        for layer in &self.layers {
            let xn = ops::rmsnorm(&x, &layer.input_norm, h, c.rms_eps);
            let mixed = match &layer.mixer {
                Mixer::Attention(a) => self.attention(a, &xn, rows, &table),
                Mixer::Linear(d) => self.delta_net(d, &xn, rows),
            };
            ops::add_in_place(&mut x, &mixed);
            let xn = ops::rmsnorm(&x, &layer.post_norm, h, c.rms_eps);
            let y = match &layer.ffn {
                Ffn::Dense(m) => m.apply(&xn, rows, h, inter),
                Ffn::Moe {
                    router,
                    experts,
                    shared,
                } => {
                    let mut y = self.moe(router, experts, &xn, rows);
                    if let Some((mlp, gate)) = shared {
                        let si = c.moe.expect("moe sizes").shared_intermediate;
                        let s = mlp.apply(&xn, rows, h, si);
                        let g = ops::matmul_t(&xn, gate, rows, 1, h);
                        for r in 0..rows {
                            let sg = 1.0 / (1.0 + (-g[r]).exp());
                            for (o, v) in y[r * h..][..h].iter_mut().zip(&s[r * h..][..h]) {
                                *o += sg * v;
                            }
                        }
                    }
                    y
                }
            };
            ops::add_in_place(&mut x, &y);
        }
        let hidden = ops::rmsnorm(&x[(rows - 1) * h..], &self.final_norm, h, c.rms_eps);
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let logits = ops::matmul_t(&hidden, head, 1, c.vocab, h);
        Ok(ReferenceOutput { hidden, logits })
    }

    /// Softmax over the router logits, the top k (ties to the lower index, as `torch.topk`),
    /// optionally renormalised; the experts' outputs mixed by those weights.
    fn moe(&self, router: &[f32], experts: &[Mlp], xn: &[f32], rows: usize) -> Vec<f32> {
        let c = &self.config;
        let m = c.moe.expect("moe sizes");
        let h = c.hidden;
        let logits = ops::matmul_t(xn, router, rows, m.experts, h);
        let mut out = vec![0.0f32; rows * h];
        for r in 0..rows {
            let l = &logits[r * m.experts..][..m.experts];
            let max = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let e: Vec<f32> = l.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = e.iter().sum();
            let mut order: Vec<usize> = (0..m.experts).collect();
            order.sort_by(|&a, &b| e[b].total_cmp(&e[a]).then(a.cmp(&b)));
            let top = &order[..m.top_k];
            let mut w: Vec<f32> = top.iter().map(|&i| e[i] / sum).collect();
            if m.norm_topk {
                let s: f32 = w.iter().sum();
                for v in &mut w {
                    *v /= s;
                }
            }
            let x = &xn[r * h..][..h];
            for (&i, wi) in top.iter().zip(&w) {
                let y = experts[i].apply(x, 1, h, m.intermediate);
                for (o, v) in out[r * h..][..h].iter_mut().zip(&y) {
                    *o += wi * v;
                }
            }
        }
        out
    }

    fn attention(&self, a: &Attention, xn: &[f32], rows: usize, table: &[f32]) -> Vec<f32> {
        let c = &self.config;
        let (h, hq, hkv, d) = (c.hidden, c.heads, c.kv_heads, c.head_dim);
        let qw = if c.attn_output_gate {
            2 * hq * d
        } else {
            hq * d
        };
        let projected = a.q.apply(xn, rows, qw, h);
        // Gated: per head, the query then its gate.
        let (mut q, gate) = if c.attn_output_gate {
            let mut q = Vec::with_capacity(rows * hq * d);
            let mut g = Vec::with_capacity(rows * hq * d);
            for head in projected.chunks(2 * d) {
                q.extend_from_slice(&head[..d]);
                g.extend_from_slice(&head[d..]);
            }
            (q, Some(g))
        } else {
            (projected, None)
        };
        let mut k = a.k.apply(xn, rows, hkv * d, h);
        let v = a.v.apply(xn, rows, hkv * d, h);
        if let (Some(qn), Some(kn)) = (&a.q_norm, &a.k_norm) {
            q = ops::rmsnorm(&q, qn, d, c.rms_eps);
            k = ops::rmsnorm(&k, kn, d, c.rms_eps);
        }
        rope_partial(&mut q, hq, d, c.rotary_dim, table);
        rope_partial(&mut k, hkv, d, c.rotary_dim, table);
        let mut out = ops::attention(&q, &k, &v, rows, hq, hkv, d, 0, 1.0 / (d as f32).sqrt());
        if let Some(g) = gate {
            for (o, g) in out.iter_mut().zip(&g) {
                *o *= 1.0 / (1.0 + (-g).exp());
            }
        }
        a.o.apply(&out, rows, h, hq * d)
    }

    fn delta_net(&self, d: &DeltaNet, xn: &[f32], rows: usize) -> Vec<f32> {
        let c = &self.config;
        let h = c.hidden;
        let LinearAttention {
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            conv_kernel,
            tiled,
            ..
        } = c.linear.expect("linear layer sizes");
        let channels = 2 * k_heads * k_dim + v_heads * v_dim;
        let mixed = d.qkv.apply(xn, rows, channels, h);
        let z = d.z.apply(xn, rows, v_heads * v_dim, h);
        let b = d.b.apply(xn, rows, v_heads, h);
        let a = d.a.apply(xn, rows, v_heads, h);
        // Causal depthwise convolution, zero before the first token, then SiLU.
        let mut conv = vec![0.0f32; rows * channels];
        for t in 0..rows {
            for ch in 0..channels {
                let mut s = 0.0;
                for j in 0..conv_kernel {
                    let src = t as isize - (conv_kernel - 1 - j) as isize;
                    if src >= 0 {
                        s += d.conv[ch * conv_kernel + j] * mixed[src as usize * channels + ch];
                    }
                }
                conv[t * channels + ch] = ops::silu(s);
            }
        }
        let ratio = v_heads / k_heads;
        let mut state = vec![0.0f32; v_heads * k_dim * v_dim];
        let mut out = vec![0.0f32; rows * v_heads * v_dim];
        for t in 0..rows {
            let row = &conv[t * channels..][..channels];
            for vh in 0..v_heads {
                // GGUF (llama.cpp) tiles the value heads over the key heads; HF groups them.
                let kh = if tiled { vh % k_heads } else { vh / ratio };
                let l2 = |x: &[f32]| {
                    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                    x.iter().map(|v| v * inv).collect::<Vec<f32>>()
                };
                let scale = 1.0 / (k_dim as f32).sqrt();
                let q: Vec<f32> = l2(&row[kh * k_dim..][..k_dim])
                    .iter()
                    .map(|v| v * scale)
                    .collect();
                let k = l2(&row[k_heads * k_dim + kh * k_dim..][..k_dim]);
                let v = &row[2 * k_heads * k_dim + vh * v_dim..][..v_dim];
                let beta = 1.0 / (1.0 + (-b[t * v_heads + vh]).exp());
                let sp = softplus(a[t * v_heads + vh] + d.dt_bias[vh]);
                let decay = (-d.a_log[vh].exp() * sp).exp();
                let s = &mut state[vh * k_dim * v_dim..][..k_dim * v_dim];
                for x in s.iter_mut() {
                    *x *= decay;
                }
                let o = &mut out[(t * v_heads + vh) * v_dim..][..v_dim];
                for j in 0..v_dim {
                    let kv: f32 = (0..k_dim).map(|i| s[i * v_dim + j] * k[i]).sum();
                    let delta = (v[j] - kv) * beta;
                    for i in 0..k_dim {
                        s[i * v_dim + j] += k[i] * delta;
                    }
                    o[j] = (0..k_dim).map(|i| s[i * v_dim + j] * q[i]).sum();
                }
                // Gated RMS norm over the head.
                let ms = o.iter().map(|x| x * x).sum::<f32>() / v_dim as f32;
                let inv = 1.0 / (ms + c.rms_eps).sqrt();
                let zr = &z[(t * v_heads + vh) * v_dim..][..v_dim];
                for j in 0..v_dim {
                    o[j] = o[j] * inv * d.norm[j] * ops::silu(zr[j]);
                }
            }
        }
        d.out.apply(&out, rows, h, v_heads * v_dim)
    }
}

fn softplus(x: f32) -> f32 {
    // torch's softplus (threshold 20).
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Rotate-half `RoPE` on the first `rot` dims of each head of `x [rows, heads, dim]`; row `r` is
/// at position `r`; `table` has `rot / 2` (cos, sin) pairs per position.
fn rope_partial(x: &mut [f32], heads: usize, dim: usize, rot: usize, table: &[f32]) {
    let half = rot / 2;
    for (r, row) in x.chunks_mut(heads * dim).enumerate() {
        for head in row.chunks_mut(dim) {
            for i in 0..half {
                let c = table[(r * half + i) * 2];
                let s = table[(r * half + i) * 2 + 1];
                let (x0, x1) = (head[i], head[i + half]);
                head[i] = x0 * c - x1 * s;
                head[i + half] = x1 * c + x0 * s;
            }
        }
    }
}
