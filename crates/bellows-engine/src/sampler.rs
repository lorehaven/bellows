//! Token sampling with the OpenAI/vLLM parameters, in O(vocab) per token (no full sort).

/// Sampling parameters, with vLLM's names and defaults. Unlike vLLM, `presence_penalty` and
/// `frequency_penalty` count prompt tokens as well as generated ones (see the field docs).
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// 0 means greedy.
    pub temperature: f32,
    /// Keep the smallest set of most likely tokens whose probability reaches `top_p` (1 = off).
    pub top_p: f32,
    /// Keep the `top_k` most likely tokens (0 = off).
    pub top_k: usize,
    /// Drop tokens below `min_p` times the top probability (0 = off).
    pub min_p: f32,
    /// Divide positive (multiply negative) logits of already-seen tokens (1 = off).
    pub repetition_penalty: f32,
    /// Subtract once from the logit of every token already generated or in the prompt (0 = off).
    pub presence_penalty: f32,
    /// Subtract per occurrence (0 = off).
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Self::default()
        }
    }

    pub(crate) fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() > f32::EPSILON
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
    }
}

/// Candidates looked at first for `top_p`; the full vocabulary is sorted only if they do not
/// reach the requested mass.
const TOP_P_CANDIDATES: usize = 1024;

/// A seeded sampler for one sequence.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplingParams,
    state: u64,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0x9e37_79b9, |d| d.as_nanos() as u64)
        });
        Self {
            params,
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// splitmix64 -> uniform in [0, 1).
    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Picks the next token from `logits`, given the tokens seen so far (for penalties).
    #[allow(clippy::too_many_lines)]
    pub fn sample(&mut self, logits: &[f32], seen: &[u32]) -> u32 {
        let p = &self.params;
        let penalised;
        let logits = if p.has_penalties() {
            let mut l = logits.to_vec();
            let mut counts = std::collections::HashMap::<u32, u32>::new();
            for &t in seen {
                *counts.entry(t).or_default() += 1;
            }
            for (&t, &n) in &counts {
                let Some(v) = l.get_mut(t as usize) else {
                    continue;
                };
                if (p.repetition_penalty - 1.0).abs() > f32::EPSILON {
                    *v = if *v > 0.0 {
                        *v / p.repetition_penalty
                    } else {
                        *v * p.repetition_penalty
                    };
                }
                *v -= p.presence_penalty + p.frequency_penalty * n as f32;
            }
            penalised = l;
            &penalised[..]
        } else {
            logits
        };
        if p.temperature <= 0.0 || p.top_k == 1 {
            return bellows_core::ops::argmax(logits) as u32;
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv_t = 1.0 / f64::from(p.temperature);
        // Unnormalised probabilities, max = 1.
        let weight = |l: f32| (f64::from(l - max) * inv_t).exp();
        let min_w = if p.min_p > 0.0 {
            f64::from(p.min_p)
        } else {
            0.0
        };
        let mut cand: Vec<(u32, f64)>;
        if p.top_k > 0 && p.top_k < logits.len() {
            let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
            idx.select_nth_unstable_by(p.top_k - 1, |&a, &b| {
                logits[b as usize].total_cmp(&logits[a as usize])
            });
            idx.truncate(p.top_k);
            cand = idx
                .into_iter()
                .map(|i| (i, weight(logits[i as usize])))
                .collect();
        } else if p.top_p < 1.0 || min_w > 0.0 {
            cand = logits
                .iter()
                .enumerate()
                .map(|(i, &l)| (i as u32, weight(l)))
                .filter(|c| c.1 >= min_w)
                .collect();
        } else {
            // Plain temperature sampling: inverse CDF over the whole vocabulary.
            let total: f64 = logits.iter().map(|&l| weight(l)).sum();
            let mut r = self.next_f64() * total;
            // Zero weights (masked tokens) are skipped, so a draw of exactly 0.0 cannot pick one.
            for (i, &l) in logits.iter().enumerate() {
                let w = weight(l);
                if w <= 0.0 {
                    continue;
                }
                r -= w;
                if r <= 0.0 {
                    return i as u32;
                }
            }
            return bellows_core::ops::argmax(logits) as u32;
        }
        cand.retain(|c| c.1 >= min_w);
        if p.top_p < 1.0 {
            let total: f64 = cand.iter().map(|c| c.1).sum();
            let target = f64::from(p.top_p) * total;
            let by_weight = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1);
            if cand.len() > TOP_P_CANDIDATES {
                let mut head = cand.clone();
                head.select_nth_unstable_by(TOP_P_CANDIDATES - 1, by_weight);
                head.truncate(TOP_P_CANDIDATES);
                if head.iter().map(|c| c.1).sum::<f64>() >= target {
                    cand = head;
                }
            }
            cand.sort_unstable_by(by_weight);
            let mut acc = 0.0;
            let keep = cand
                .iter()
                .position(|c| {
                    acc += c.1;
                    acc >= target
                })
                .map_or(cand.len(), |i| i + 1);
            cand.truncate(keep);
        }
        if cand.is_empty() {
            return bellows_core::ops::argmax(logits) as u32;
        }
        let total: f64 = cand.iter().map(|c| c.1).sum();
        let mut r = self.next_f64() * total;
        for c in cand.iter().filter(|c| c.1 > 0.0) {
            r -= c.1;
            if r <= 0.0 {
                return c.0;
            }
        }
        cand.iter()
            .rev()
            .find(|c| c.1 > 0.0)
            .map_or_else(|| bellows_core::ops::argmax(logits) as u32, |c| c.0)
    }
}

/// Log-probabilities of one generated token under the model's raw distribution (before
/// temperature and penalties, as vLLM's default `raw_logprobs`).
#[derive(Debug, Clone, PartialEq)]
pub struct Logprob {
    pub token: u32,
    pub logprob: f32,
    /// The most likely tokens, most likely first.
    pub top: Vec<(u32, f32)>,
}

/// [`Logprob`] of `token` with the `top` most likely alternatives.
pub fn logprobs(logits: &[f32], token: u32, top: usize) -> Logprob {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| f64::from(l - max).exp()).sum();
    let lse = f64::from(max) + sum.ln();
    let lp = |t: u32| (f64::from(logits[t as usize]) - lse) as f32;
    let k = top.min(logits.len());
    // Most likely first; ties go to the lower id (deterministic).
    let order = |a: &u32, b: &u32| {
        logits[*b as usize]
            .total_cmp(&logits[*a as usize])
            .then(a.cmp(b))
    };
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    if k > 0 && k < idx.len() {
        idx.select_nth_unstable_by(k - 1, order);
    }
    idx.truncate(k);
    idx.sort_by(order);
    Logprob {
        token,
        logprob: lp(token),
        top: idx.into_iter().map(|t| (t, lp(t))).collect(),
    }
}
