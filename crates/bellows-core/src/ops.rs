//! CPU reference ops on row-major f32 slices.

use std::thread;

fn threads() -> usize {
    thread::available_parallelism().map_or(4, std::num::NonZero::get)
}

/// `y[m, n] = sum_k x[m, k] * w[n, k]` (w in the HF Linear layout `[out, in]`), threaded over n.
pub fn matmul_t(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), n * k);
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let mut out_t = vec![0.0f32; n * m]; // [n, m], so each thread owns a contiguous chunk
    let chunk = n.div_ceil(threads()).max(1);
    thread::scope(|s| {
        for (ci, part) in out_t.chunks_mut(chunk * m).enumerate() {
            s.spawn(move || {
                for (local, col) in part.chunks_mut(m).enumerate() {
                    let row_w = &w[(ci * chunk + local) * k..][..k];
                    for (mi, slot) in col.iter_mut().enumerate() {
                        let row_x = &x[mi * k..][..k];
                        *slot = row_x.iter().zip(row_w).map(|(a, b)| a * b).sum();
                    }
                }
            });
        }
    });
    let mut out = vec![0.0f32; m * n];
    for ni in 0..n {
        for mi in 0..m {
            out[mi * n + ni] = out_t[ni * m + mi];
        }
    }
    out
}

/// RMS norm of each `dim`-sized row, scaled by `w` as given. Models that store the weight as
/// `w - 1` (`out * (1 + w)`: Qwen3.5, Gemma) add the 1 before calling, as bellows-model does
/// for `norm_plus_one`.
pub fn rmsnorm(x: &[f32], w: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    assert_eq!(w.len(), dim);
    assert!(
        dim > 0 && x.len().is_multiple_of(dim),
        "rmsnorm: {} values are not rows of {dim}",
        x.len()
    );
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(dim) {
        let mean = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        out.extend(row.iter().zip(w).map(|(v, g)| v * scale * g));
    }
    out
}

/// `rope_scaling` of `config.json`, as HF transformers computes it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RopeScaling {
    #[default]
    None,
    /// Positions divided by `factor`.
    Linear { factor: f64 },
    /// `YaRN`: frequencies between `beta_fast` and `beta_slow` rotations over the original context
    /// blend from extrapolated to interpolated; cos/sin are scaled by `attention_factor`.
    Yarn {
        factor: f64,
        original_max: f64,
        beta_fast: f64,
        beta_slow: f64,
        attention_factor: f64,
        truncate: bool,
    },
    /// Llama 3.1: long wavelengths divided by `factor`, a smooth blend between the two bands.
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max: f64,
    },
}

impl RopeScaling {
    /// `YaRN`'s default attention factor for `factor` (HF `get_mscale`), optionally the
    /// `DeepSeek` ratio of two mscales.
    pub fn yarn_attention_factor(
        factor: f64,
        mscale: Option<f64>,
        mscale_all_dim: Option<f64>,
    ) -> f64 {
        let get = |m: f64| {
            if factor <= 1.0 {
                1.0
            } else {
                0.1 * m * factor.ln() + 1.0
            }
        };
        match (mscale, mscale_all_dim) {
            (Some(m), Some(a)) if m != 0.0 && a != 0.0 => get(m) / get(a),
            _ => get(1.0),
        }
    }

    /// Inverse frequencies for a head of `dim`, and the factor on cos/sin.
    pub fn inv_freq(self, dim: usize, theta: f64) -> (Vec<f64>, f64) {
        let half = dim / 2;
        // HF computes inv_freq in f32; match that.
        let base: Vec<f64> = (0..half)
            .map(|i| f64::from((1.0 / theta.powf((2 * i) as f64 / dim as f64)) as f32))
            .collect();
        match self {
            Self::None => (base, 1.0),
            Self::Linear { factor } => (base.iter().map(|f| f / factor).collect(), 1.0),
            Self::Yarn {
                factor,
                original_max,
                beta_fast,
                beta_slow,
                attention_factor,
                truncate,
            } => {
                let corr = |rot: f64| {
                    (dim as f64 * (original_max / (rot * 2.0 * std::f64::consts::PI)).ln())
                        / (2.0 * theta.ln())
                };
                let (mut low, mut high) = (corr(beta_fast), corr(beta_slow));
                if truncate {
                    low = low.floor();
                    high = high.ceil();
                }
                let (low, mut high) = (low.max(0.0), high.min(dim as f64 - 1.0));
                if (high - low).abs() < f64::EPSILON {
                    high += 0.001;
                }
                let freqs = (0..half)
                    .map(|i| {
                        let pos_freq = theta.powf((2 * i) as f64 / dim as f64);
                        let (extra, inter) = (1.0 / pos_freq, 1.0 / (factor * pos_freq));
                        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                        let extra_factor = 1.0 - ramp;
                        f64::from((inter * (1.0 - extra_factor) + extra * extra_factor) as f32)
                    })
                    .collect();
                (freqs, attention_factor)
            }
            Self::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max,
            } => {
                let low_wavelen = original_max / low_freq_factor;
                let high_wavelen = original_max / high_freq_factor;
                let freqs = base
                    .iter()
                    .map(|&f| {
                        let wavelen = 2.0 * std::f64::consts::PI / f;
                        if wavelen < high_wavelen {
                            f
                        } else if wavelen > low_wavelen {
                            f / factor
                        } else {
                            let smooth = (original_max / wavelen - low_freq_factor)
                                / (high_freq_factor - low_freq_factor);
                            (1.0 - smooth) * f / factor + smooth * f
                        }
                    })
                    .collect();
                (freqs, 1.0)
            }
        }
    }
}

/// cos/sin table for rotary embeddings: `[positions][dim/2][cos, sin]`, computed in f64.
pub fn rope_table(positions: usize, dim: usize, theta: f64) -> Vec<f32> {
    rope_table_scaled(positions, dim, theta, RopeScaling::None)
}

/// [`rope_table`] with `rope_scaling`.
pub fn rope_table_scaled(
    positions: usize,
    dim: usize,
    theta: f64,
    scaling: RopeScaling,
) -> Vec<f32> {
    let (inv_freq, attention) = scaling.inv_freq(dim, theta);
    let mut table = Vec::with_capacity(positions * dim);
    for pos in 0..positions {
        for f in &inv_freq {
            let angle = pos as f64 * f;
            table.push((angle.cos() * attention) as f32);
            table.push((angle.sin() * attention) as f32);
        }
    }
    table
}

/// Rotate-half rotary embedding in place on `x [rows, heads, dim]`.
pub fn rope(x: &mut [f32], positions: &[u32], heads: usize, dim: usize, table: &[f32]) {
    assert_eq!(
        x.len(),
        positions.len() * heads * dim,
        "rope: x is not [rows, heads, dim]"
    );
    let half = dim / 2;
    for (row, &pos) in positions.iter().enumerate() {
        for h in 0..heads {
            let base = (row * heads + h) * dim;
            for i in 0..half {
                let c = table[(pos as usize * half + i) * 2];
                let s = table[(pos as usize * half + i) * 2 + 1];
                let (x0, x1) = (x[base + i], x[base + i + half]);
                x[base + i] = x0 * c - x1 * s;
                x[base + i + half] = x1 * c + x0 * s;
            }
        }
    }
}

/// Causal grouped-query attention. `q [rows, hq, dim]`, `k`/`v [positions, hkv, dim]`; query row
/// `r` is at position `pos0 + r` and sees keys `0..=pos0 + r`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    hq: usize,
    hkv: usize,
    dim: usize,
    pos0: usize,
    scale: f32,
) -> Vec<f32> {
    attention_with(q, k, v, rows, hq, hkv, dim, scale, |r| pos0 + r + 1)
}

/// Attention without a mask (encoders): every query row sees all `keys` keys.
#[allow(clippy::too_many_arguments)]
pub fn attention_bidirectional(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    hq: usize,
    hkv: usize,
    dim: usize,
    keys: usize,
    scale: f32,
) -> Vec<f32> {
    attention_with(q, k, v, rows, hq, hkv, dim, scale, |_| keys)
}

#[allow(clippy::too_many_arguments)]
fn attention_with(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    hq: usize,
    hkv: usize,
    dim: usize,
    scale: f32,
    keys_of: impl Fn(usize) -> usize,
) -> Vec<f32> {
    assert!(
        hkv > 0 && hq.is_multiple_of(hkv),
        "attention: {hq} query heads are not groups of {hkv} KV heads"
    );
    assert_eq!(
        q.len(),
        rows * hq * dim,
        "attention: q is not [rows, hq, dim]"
    );
    assert_eq!(k.len(), v.len(), "attention: k and v differ in length");
    assert!(
        k.len().is_multiple_of(hkv * dim.max(1)),
        "attention: k is not [positions, hkv, dim]"
    );
    let group = hq / hkv;
    let mut out = vec![0.0f32; rows * hq * dim];
    for r in 0..rows {
        let keys = keys_of(r);
        for h in 0..hq {
            let kvh = h / group;
            let qrow = &q[(r * hq + h) * dim..][..dim];
            let scores: Vec<f32> = (0..keys)
                .map(|j| {
                    let krow = &k[(j * hkv + kvh) * dim..][..dim];
                    qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let probs = softmax(&scores);
            let orow = &mut out[(r * hq + h) * dim..][..dim];
            for (j, p) in probs.iter().enumerate() {
                let vrow = &v[(j * hkv + kvh) * dim..][..dim];
                for (o, val) in orow.iter_mut().zip(vrow) {
                    *o += p * val;
                }
            }
        }
    }
    out
}

pub fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `silu(gu[:, :inter]) * gu[:, inter:]` for each row of the fused gate|up output.
pub fn silu_mul(gu: &[f32], inter: usize) -> Vec<f32> {
    gu.chunks(2 * inter)
        .flat_map(|row| (0..inter).map(move |i| silu(row[i]) * row[inter + i]))
        .collect()
}

pub fn add_in_place(acc: &mut [f32], x: &[f32]) {
    for (a, b) in acc.iter_mut().zip(x) {
        *a += b;
    }
}

/// Index of the largest value (first one on ties). NaN values are passed over; when every
/// value is NaN, or `x` is empty, the result is 0.
pub fn argmax(x: &[f32]) -> usize {
    let mut best: Option<usize> = None;
    for (i, v) in x.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|b| *v > x[b]) {
            best = Some(i);
        }
    }
    best.unwrap_or(0)
}

/// Scales `x` to unit L2 length (zero stays zero).
pub fn l2_normalize(x: &mut [f32]) {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in x {
            *v /= norm;
        }
    }
}

/// Cosine similarity of two vectors of the same length.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "cosine: vectors of different lengths");
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|v| v * v).sum::<f32>().sqrt();
    let nb = b.iter().map(|v| v * v).sum::<f32>().sqrt();
    dot / (na * nb)
}

/// Largest absolute difference, for comparing kernel outputs with the reference. A NaN on
/// either side (unless both are NaN at the same place) counts as an infinite difference, so a
/// kernel that writes NaN never passes a tolerance check.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| match (x.is_nan(), y.is_nan()) {
            (true, true) => 0.0,
            (true, false) | (false, true) => f32::INFINITY,
            _ if x.to_bits() == y.to_bits() => 0.0, // equal infinities
            _ => (x - y).abs(),
        })
        .fold(0.0, f32::max)
}

/// Layer norm of rows of `dim`: `(x - mean) / sqrt(var + eps) * w + b`.
pub fn layernorm(x: &[f32], w: &[f32], b: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    assert!(
        w.len() == dim && b.len() == dim,
        "layernorm: weight and bias must have {dim} values"
    );
    assert!(
        dim > 0 && x.len().is_multiple_of(dim),
        "layernorm: {} values are not rows of {dim}",
        x.len()
    );
    x.chunks(dim)
        .flat_map(|row| {
            let mean = row.iter().sum::<f32>() / dim as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let scale = 1.0 / (var + eps).sqrt();
            row.iter()
                .zip(w)
                .zip(b)
                .map(move |((v, w), b)| (v - mean) * scale * w + b)
        })
        .collect()
}

/// Exact GELU, `x * Φ(x)` (torch's default `gelu`).
pub fn gelu(x: f32) -> f32 {
    let v = f64::from(x);
    (0.5 * v * (1.0 + erf(v * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// The tanh approximation of GELU (torch's `gelu(approximate="tanh")`).
pub fn gelu_tanh(x: f32) -> f32 {
    let v = f64::from(x);
    (0.5 * v * (1.0 + (0.797_884_560_802_865_4 * (v + 0.044_715 * v * v * v)).tanh())) as f32
}

/// The error function (Numerical Recipes' Chebyshev `erfc`, relative error below 1.2e-7).
pub fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * poly.exp();
    if x >= 0.0 { 1.0 - erfc } else { erfc - 1.0 }
}
