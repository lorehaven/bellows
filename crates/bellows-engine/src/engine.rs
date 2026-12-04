//! Continuous batching over a paged KV cache.

use std::collections::{HashSet, VecDeque};

use bellows_model::dense::{Batch, Output, Row};
use bellows_model::vision::{ImagePrompt, VisionInput};

use crate::Model;
use crate::blocks::{BlockAllocator, block_hash};
use crate::sampler::{Logprob, Sampler, SamplingParams, logprobs};

/// What a request wants.
#[derive(Debug, Clone, PartialEq)]
pub enum RequestKind {
    Generate {
        params: SamplingParams,
        max_tokens: usize,
        /// Never stop before this many tokens.
        min_tokens: usize,
        /// Extra token ids that end the request (besides the model's EOS).
        stop_tokens: Vec<u32>,
        ignore_eos: bool,
        /// Send an [`Event::Logprob`] (with this many alternatives) before every token.
        logprobs: Option<usize>,
    },
    /// The final-norm hidden state of the last prompt token.
    Embed,
}

/// Something that happened to a request. The sink returns `false` to abort it (client gone, or
/// a stop string matched).
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// Comes right before the `Token` it describes, when the request asked for logprobs.
    Logprob(Logprob),
    Token(u32),
    Embedding(Vec<f32>),
    Finished(FinishReason),
    /// The request failed; nothing follows.
    Error(ErrorKind, String),
}

/// Whose fault an [`Event::Error`] is, so a server can pick the status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// The request cannot be served as asked (empty or too long prompt, bad image, ...).
    Request,
    /// The forward pass failed; the engine keeps running.
    Internal,
    /// The engine has stopped (the GPU is hung or lost); no request will be served.
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// EOS or a stop token (the token was sent as the last `Token`).
    Stop,
    /// `max_tokens` or the context length.
    Length,
    /// The embedding was sent.
    Done,
}

pub type Sink = Box<dyn FnMut(Event) -> bool + Send>;

/// Restricts which tokens may come next (structured output). The engine asks before it
/// commits to a sampled token and reports every token it commits to.
pub trait Constraint: Send + std::fmt::Debug {
    /// Whether `token` may come next.
    fn allows(&self, token: u32) -> bool;
    /// `token` was chosen.
    fn advance(&mut self, token: u32);
    /// The output is complete: only these (end-of-sequence) tokens may come next.
    fn only(&self) -> Option<&[u32]> {
        None
    }
}

pub struct Request {
    pub prompt: Vec<u32>,
    pub kind: RequestKind,
    /// Structured output, for generation.
    pub constraint: Option<Box<dyn Constraint>>,
    pub sink: Sink,
    /// Preprocessed images, in prompt order; each fills the next run of the model's image
    /// placeholder tokens.
    pub images: Vec<VisionInput>,
}

impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("prompt", &self.prompt.len())
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

struct Seq {
    id: u64,
    /// Prompt then generated tokens; all of them are (re)computed after a preemption.
    tokens: Vec<u32>,
    /// Tokens whose K/V are in the cache.
    computed: usize,
    blocks: Vec<u32>,
    /// Recurrent state slot while running.
    state: u32,
    /// Image embeddings and multimodal positions (prompts with images).
    mm: Option<ImagePrompt>,
    /// Prefix hashes of the leading full blocks, as registered in the prefix cache.
    hashes: Vec<u128>,
    generated: usize,
    kind: RequestKind,
    sampler: Option<Sampler>,
    constraint: Option<Box<dyn Constraint>>,
    sink: Sink,
}

/// Counters, as exported on `/metrics`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineStats {
    pub running: usize,
    pub waiting: usize,
    pub blocks_used: u32,
    pub blocks_total: u32,
    pub prompt_tokens: u64,
    pub generation_tokens: u64,
    pub preemptions: u64,
    pub finished: u64,
    pub steps: u64,
    /// Prompt tokens looked up in the prefix cache, and those found.
    pub prefix_queries: u64,
    pub prefix_hits: u64,
}

pub struct Engine<M: Model> {
    model: M,
    blocks: BlockAllocator,
    waiting: VecDeque<Seq>,
    running: Vec<Seq>,
    /// Free recurrent state slots (recurrent models).
    states: Vec<u32>,
    eos: HashSet<u32>,
    next_id: u64,
    stats: EngineStats,
    /// Why the engine stopped for good (the device was lost); requests are refused after it.
    fatal: Option<String>,
}

impl<M: Model> std::fmt::Debug for Engine<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl<M: Model> Engine<M> {
    /// `eos` ends generation unless a request sets `ignore_eos`. Prefix caching is on.
    pub fn new(model: M, eos: impl IntoIterator<Item = u32>) -> Self {
        Self::with_prefix_caching(model, eos, true)
    }

    pub fn with_prefix_caching(
        model: M,
        eos: impl IntoIterator<Item = u32>,
        caching: bool,
    ) -> Self {
        let blocks = BlockAllocator::new(
            model.num_blocks(),
            caching && model.causal() && !model.recurrent(),
        );
        let states = (0..model.max_seqs()).rev().collect();
        Self {
            states,
            model,
            blocks,
            waiting: VecDeque::new(),
            running: Vec::new(),
            eos: eos.into_iter().collect(),
            next_id: 0,
            stats: EngineStats::default(),
            fatal: None,
        }
    }

    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    pub fn stats(&self) -> EngineStats {
        EngineStats {
            running: self.running.len(),
            waiting: self.waiting.len(),
            blocks_used: self.blocks.used(),
            blocks_total: self.blocks.total(),
            ..self.stats.clone()
        }
    }

    /// Queues a request. Errors (empty or too long prompt) go to the sink and the request is
    /// dropped.
    pub fn add(&mut self, mut request: Request) {
        if let Some(why) = &self.fatal {
            (request.sink)(Event::Error(ErrorKind::Unavailable, why.clone()));
            return;
        }
        let max_len = self.model.max_model_len() as usize;
        let limit = match request.kind {
            RequestKind::Generate { .. } => max_len.saturating_sub(1),
            // Not causal: the whole prompt goes in one pass.
            RequestKind::Embed if !self.model.causal() => {
                max_len.min(self.model.max_batch_tokens() as usize)
            }
            RequestKind::Embed => max_len,
        };
        // The longest the sequence can grow; its blocks must exist, or it would wait forever for
        // a block once nothing is left to preempt.
        let longest = match &request.kind {
            RequestKind::Generate { max_tokens, .. } => {
                (request.prompt.len().saturating_add(*max_tokens)).min(max_len)
            }
            RequestKind::Embed => request.prompt.len(),
        };
        let blocks_needed = longest.div_ceil(self.model.block_size().max(1) as usize);
        let err = if request.prompt.is_empty() {
            Some("the prompt is empty".to_string())
        } else if request.prompt.len() > limit {
            Some(format!(
                "the prompt has {} tokens; this model allows {limit}",
                request.prompt.len()
            ))
        } else if blocks_needed > self.blocks.total() as usize {
            Some(format!(
                "the request can grow to {longest} tokens ({blocks_needed} KV blocks); the cache has {} blocks",
                self.blocks.total()
            ))
        } else {
            let vocab = self.model.vocab_size();
            request
                .prompt
                .iter()
                .find(|&&t| t as usize >= vocab)
                .map(|t| format!("token {t} is outside the vocabulary"))
        };
        if let Some(e) = err {
            (request.sink)(Event::Error(ErrorKind::Request, e));
            return;
        }
        let mm = if request.images.is_empty() {
            None
        } else {
            match self.model.prepare_images(&request.prompt, &request.images) {
                Ok(mm) => Some(mm),
                Err(e) => {
                    (request.sink)(Event::Error(ErrorKind::Request, e));
                    return;
                }
            }
        };
        let sampler = match &request.kind {
            RequestKind::Generate { params, .. } => Some(Sampler::new(params.clone())),
            RequestKind::Embed => None,
        };
        self.next_id += 1;
        self.waiting.push_back(Seq {
            id: self.next_id,
            tokens: request.prompt,
            computed: 0,
            blocks: Vec::new(),
            state: 0,
            mm,
            hashes: Vec::new(),
            generated: 0,
            kind: request.kind,
            sampler,
            constraint: request.constraint,
            sink: request.sink,
        });
    }

    fn blocks_for(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.model.block_size() as usize)
    }

    /// Frees the newest running sequence (other than `keep`), requeues it at the front of the
    /// waiting queue (it is recomputed when readmitted) and returns its former index.
    fn preempt_newest(&mut self, keep: usize) -> Option<usize> {
        let victim = (0..self.running.len()).rev().find(|&i| i != keep)?;
        let mut seq = self.running.remove(victim);
        self.blocks.give_back(seq.blocks.drain(..).rev());
        self.states.push(seq.state);
        seq.hashes.clear();
        seq.computed = 0;
        self.stats.preemptions += 1;
        self.waiting.push_front(seq);
        Some(victim)
    }

    /// Picks the work for one forward pass: `(running index, tokens to compute)`.
    fn schedule(&mut self) -> Vec<(usize, usize)> {
        let mut budget = self.model.max_batch_tokens() as usize;
        let mut plan: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let seq = &self.running[i];
            let n = (seq.tokens.len() - seq.computed).min(budget);
            let need = self
                .blocks_for(seq.computed + n)
                .saturating_sub(seq.blocks.len());
            if need as u32 > self.blocks.free() {
                // Out of blocks: free the newest other sequence, or wait if this is the only one.
                let Some(victim) = self.preempt_newest(i) else {
                    break;
                };
                if let Some(pos) = plan.iter().position(|p| p.0 == victim) {
                    budget += plan.remove(pos).1;
                }
                for p in &mut plan {
                    if p.0 > victim {
                        p.0 -= 1;
                    }
                }
                if victim < i {
                    i -= 1;
                }
                continue;
            }
            let new = self.blocks.take(need).unwrap_or_default();
            self.running[i].blocks.extend(new);
            plan.push((i, n));
            budget -= n;
            i += 1;
        }
        while budget > 0 && self.running.len() < self.model.max_seqs() as usize {
            let Some(mut seq) = self.waiting.pop_front() else {
                break;
            };
            let hits = self.cached_prefix(&mut seq);
            if !self.model.causal() && seq.tokens.len() > budget {
                // Whole prompts only; it waits for a pass with room.
                self.waiting.push_front(seq);
                break;
            }
            let n = (seq.tokens.len() - seq.computed).min(budget);
            let need = self.blocks_for(seq.computed + n) - seq.blocks.len();
            if need as u32 > self.blocks.free() {
                self.blocks.give_back(seq.blocks.drain(..).rev());
                seq.hashes.clear();
                seq.computed = 0;
                self.waiting.push_front(seq);
                break;
            }
            self.stats.prefix_queries += seq.tokens.len() as u64;
            self.stats.prefix_hits += hits as u64;
            let new = self.blocks.take(need).unwrap_or_default();
            seq.blocks.extend(new);
            // Fewer than max_seqs are running, so a slot is free.
            seq.state = self
                .states
                .pop()
                .unwrap_or_else(|| unreachable!("state slots run out"));
            self.running.push(seq);
            plan.push((self.running.len() - 1, n));
            budget -= n;
        }
        plan
    }

    /// Takes the cached blocks matching the start of a sequence being admitted (all but its
    /// last token, which must be computed for its output) and returns the tokens they cover.
    fn cached_prefix(&mut self, seq: &mut Seq) -> usize {
        if !self.blocks.caching() || seq.computed > 0 || seq.mm.is_some() {
            return 0;
        }
        let bs = self.model.block_size() as usize;
        for chunk in seq.tokens[..seq.tokens.len() - 1].chunks_exact(bs) {
            let hash = block_hash(seq.hashes.last().copied(), chunk);
            let Some(b) = self.blocks.lookup(hash) else {
                break;
            };
            seq.blocks.push(b);
            seq.hashes.push(hash);
        }
        seq.computed = seq.blocks.len() * bs;
        seq.computed
    }

    /// Registers the blocks of `seq` that are now full and computed.
    fn register_full_blocks(blocks: &mut BlockAllocator, seq: &mut Seq, bs: usize) {
        // Image tokens are all the same placeholder: their blocks are not shareable by tokens.
        if !blocks.caching() || seq.mm.is_some() {
            return;
        }
        while seq.hashes.len() < seq.computed / bs {
            let b = seq.hashes.len();
            let hash = block_hash(
                seq.hashes.last().copied(),
                &seq.tokens[b * bs..(b + 1) * bs],
            );
            blocks.register(seq.blocks[b], hash);
            seq.hashes.push(hash);
        }
    }

    /// The forward pass of a plan, and for each planned sequence the index of its output.
    fn build_batch(&self, plan: &[(usize, usize)]) -> (Batch, Vec<Option<usize>>) {
        let mut batch = Batch::default();
        let mut output_of: Vec<Option<usize>> = Vec::with_capacity(plan.len());
        let multimodal = plan.iter().any(|&(i, _)| self.running[i].mm.is_some());
        let hidden = self.model.hidden_size();
        for (slot, &(i, n)) in plan.iter().enumerate() {
            let seq = &self.running[i];
            let first_row = batch.rows.len();
            let (from, to) = (seq.computed, seq.computed + n);
            for p in from..to {
                batch.rows.push(Row {
                    token: seq.tokens[p],
                    position: p as u32,
                    seq: slot as u32,
                });
                if multimodal {
                    batch
                        .rope3
                        .push(seq.mm.as_ref().map_or([p as u32; 3], |mm| mm.position(p)));
                }
            }
            if let Some(mm) = &seq.mm {
                for (f, e) in &mm.embeds {
                    let (lo, hi) = ((*f).max(from), (f + e.len() / hidden).min(to));
                    if lo < hi {
                        batch.embeds.push((
                            (first_row + lo - from) as u32,
                            e[(lo - f) * hidden..(hi - f) * hidden].to_vec(),
                        ));
                    }
                }
            }
            batch.tables.push(seq.blocks.clone());
            batch.states.push(seq.state);
            if seq.computed + n == seq.tokens.len() {
                let kind = if seq.sampler.is_some() {
                    Output::Logits
                } else {
                    Output::Hidden
                };
                output_of.push(Some(batch.outputs.len()));
                batch.outputs.push((batch.rows.len() as u32 - 1, kind));
            } else {
                output_of.push(None);
            }
        }
        (batch, output_of)
    }

    /// One forward pass. Returns the number of tokens computed (0 when idle).
    #[allow(clippy::too_many_lines)]
    pub fn step(&mut self) -> usize {
        let plan = self.schedule();
        if plan.is_empty() {
            if let Some(seq) = self.waiting.front()
                && self.running.is_empty()
                && self.blocks_for(seq.tokens.len().min(self.model.max_batch_tokens() as usize))
                    as u32
                    > self.blocks.total()
            {
                // Can never fit; should have been refused by `add`.
                let mut seq = self.waiting.pop_front().unwrap_or_else(|| unreachable!());
                (seq.sink)(Event::Error(
                    ErrorKind::Request,
                    "the request does not fit in the KV cache".into(),
                ));
            }
            return 0;
        }
        let (batch, output_of) = self.build_batch(&plan);
        let computed: usize = plan.iter().map(|p| p.1).sum();
        let out = match self.model.forward(&batch) {
            Ok(out) => out,
            Err(e) => {
                let kind = if self.model.device_lost() {
                    ErrorKind::Unavailable
                } else {
                    ErrorKind::Internal
                };
                for &(i, _) in &plan {
                    (self.running[i].sink)(Event::Error(kind, format!("forward pass failed: {e}")));
                }
                self.finish_where(|idx| plan.iter().any(|p| p.0 == idx));
                if self.model.device_lost() {
                    self.stop(format!("the GPU is unusable: {e}"));
                }
                return computed;
            }
        };
        self.stats.steps += 1;
        let vocab = self.model.vocab_size();
        let hidden = self.model.hidden_size();

        // Sample every sequence that produced logits, in parallel.
        let mut to_sample: Vec<(usize, usize)> = Vec::new(); // (running index, logits row)
        let (mut logit_row, mut hidden_row) = (0, 0);
        let mut embeddings: Vec<(usize, Vec<f32>)> = Vec::new();
        for (slot, &(i, n)) in plan.iter().enumerate() {
            let seq = &mut self.running[i];
            if seq.tokens.len() - seq.computed == n && seq.generated == 0 {
                self.stats.prompt_tokens += seq.tokens.len() as u64;
            }
            seq.computed += n;
            Self::register_full_blocks(&mut self.blocks, seq, self.model.block_size() as usize);
            if output_of[slot].is_none() {
                continue;
            }
            if seq.sampler.is_some() {
                to_sample.push((i, logit_row));
                logit_row += 1;
            } else {
                embeddings.push((i, out.hidden[hidden_row * hidden..][..hidden].to_vec()));
                hidden_row += 1;
            }
        }
        let sampled = sample_all(&mut self.running, &to_sample, &out.logits, vocab, &self.eos);
        // A sampling thread that panicked (a sampler or constraint bug) returns nothing for its
        // sequences: fail them rather than schedule them again without a new token.
        let lost: Vec<usize> = to_sample
            .iter()
            .map(|&(i, _)| i)
            .filter(|&i| self.running[i].sampler.is_some() && !sampled.iter().any(|s| s.0 == i))
            .collect();

        let mut done: Vec<usize> = Vec::new();
        for &i in &lost {
            let _ = (self.running[i].sink)(Event::Error(
                ErrorKind::Internal,
                "sampling failed (the sampler panicked)".into(),
            ));
            done.push(i);
        }
        for (i, vector) in embeddings {
            let seq = &mut self.running[i];
            let _ = (seq.sink)(Event::Embedding(vector));
            let _ = (seq.sink)(Event::Finished(FinishReason::Done));
            done.push(i);
        }
        let max_len = self.model.max_model_len() as usize;
        for (i, token, logprob) in sampled {
            let seq = &mut self.running[i];
            if let Some(lp) = logprob {
                let _ = (seq.sink)(Event::Logprob(lp));
            }
            seq.tokens.push(token);
            seq.generated += 1;
            self.stats.generation_tokens += 1;
            let RequestKind::Generate {
                max_tokens,
                min_tokens,
                stop_tokens,
                ignore_eos,
                ..
            } = &seq.kind
            else {
                continue;
            };
            let stop = seq.generated >= *min_tokens
                && ((!ignore_eos && self.eos.contains(&token)) || stop_tokens.contains(&token));
            let finish = if stop {
                Some(FinishReason::Stop)
            } else if seq.generated >= *max_tokens || seq.tokens.len() >= max_len {
                Some(FinishReason::Length)
            } else {
                None
            };
            let keep = (seq.sink)(Event::Token(token));
            if let Some(reason) = finish {
                let _ = (seq.sink)(Event::Finished(reason));
                done.push(i);
            } else if !keep {
                done.push(i);
            }
        }
        self.finish_where(|idx| done.contains(&idx));
        computed
    }

    /// Removes running sequences whose index matches, returning their blocks.
    fn finish_where(&mut self, pred: impl Fn(usize) -> bool) {
        let mut kept = Vec::with_capacity(self.running.len());
        for (idx, mut seq) in self.running.drain(..).enumerate() {
            if pred(idx) {
                self.blocks.give_back(seq.blocks.drain(..).rev());
                self.states.push(seq.state);
                self.stats.finished += 1;
            } else {
                kept.push(seq);
            }
        }
        self.running = kept;
    }

    /// Fails every running and waiting request and refuses new ones.
    fn stop(&mut self, why: String) {
        for seq in self.running.iter_mut().chain(self.waiting.iter_mut()) {
            (seq.sink)(Event::Error(ErrorKind::Unavailable, why.clone()));
        }
        self.finish_where(|_| true);
        self.waiting.clear();
        self.fatal = Some(why);
    }

    /// Why the engine stopped for good, if it did (a hung or lost GPU).
    pub fn fatal(&self) -> Option<&str> {
        self.fatal.as_deref()
    }

    /// Ids of running and waiting requests (for tests and debugging).
    pub fn ids(&self) -> (Vec<u64>, Vec<u64>) {
        (
            self.running.iter().map(|s| s.id).collect(),
            self.waiting.iter().map(|s| s.id).collect(),
        )
    }
}

/// Samples `(running index, logits row)` pairs on a few threads: `(running index, token,
/// logprobs if asked for)`.
fn sample_all(
    running: &mut [Seq],
    work: &[(usize, usize)],
    logits: &[f32],
    vocab: usize,
    eos: &HashSet<u32>,
) -> Vec<(usize, u32, Option<Logprob>)> {
    struct Job<'a> {
        i: usize,
        row: usize,
        sampler: &'a mut Sampler,
        seen: &'a [u32],
        logprobs: Option<usize>,
        constraint: Option<&'a mut Box<dyn Constraint>>,
        /// End tokens held back until `min_tokens` are out (vLLM's min-tokens processor).
        ban: Vec<u32>,
    }
    if work.is_empty() {
        return Vec::new();
    }
    // Collect disjoint &mut to the samplers involved.
    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(work.len());
    let wanted: std::collections::HashMap<usize, usize> = work.iter().copied().collect();
    for (i, seq) in running.iter_mut().enumerate() {
        let (logprobs, ban) = match &seq.kind {
            RequestKind::Generate {
                logprobs,
                min_tokens,
                stop_tokens,
                ignore_eos,
                ..
            } => {
                let ban: Vec<u32> = if seq.generated < *min_tokens {
                    let eos = eos.iter().filter(|_| !ignore_eos);
                    eos.chain(stop_tokens.iter())
                        .copied()
                        .filter(|&t| (t as usize) < vocab)
                        .collect()
                } else {
                    Vec::new()
                };
                (*logprobs, ban)
            }
            RequestKind::Embed => (None, Vec::new()),
        };
        if let Some(&row) = wanted.get(&i)
            && let Some(sampler) = seq.sampler.as_mut()
        {
            jobs.push(Job {
                i,
                row,
                sampler,
                seen: &seq.tokens,
                logprobs,
                constraint: seq.constraint.as_mut(),
                ban,
            });
        }
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZero::get)
        .min(jobs.len());
    let chunk = jobs.len().div_ceil(threads.max(1));
    let mut out = Vec::with_capacity(jobs.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .chunks_mut(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter_mut()
                        .map(|j| {
                            let l = &logits[j.row * vocab..][..vocab];
                            // Logprobs stay those of the model; only sampling sees the ban.
                            let banned;
                            let sl = if j.ban.is_empty() {
                                l
                            } else {
                                banned = {
                                    let mut v = l.to_vec();
                                    for &t in &j.ban {
                                        v[t as usize] = f32::NEG_INFINITY;
                                    }
                                    v
                                };
                                &banned[..]
                            };
                            let token = match j.constraint.as_deref_mut() {
                                Some(c) => {
                                    // The grammar decides where structured output ends: holding
                                    // back its end token could leave nothing it allows.
                                    let token = sample_constrained(j.sampler, l, j.seen, &**c);
                                    c.advance(token);
                                    token
                                }
                                None => j.sampler.sample(sl, j.seen),
                            };
                            (j.i, token, j.logprobs.map(|k| logprobs(l, token, k)))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            match h.join() {
                Ok(part) => out.extend(part),
                Err(_) => {
                    eprintln!("bellows-engine: a sampling thread panicked; its sequences fail");
                }
            }
        }
    });
    out
}

/// Rejections before [`sample_constrained`] masks the whole vocabulary at once.
const MAX_REJECTIONS: usize = 16;

/// Samples a token the constraint allows: sample, and on a refused token mask it out and
/// sample again (exact for greedy, and almost always one check). After [`MAX_REJECTIONS`] the
/// whole vocabulary is checked once and only allowed tokens stay.
fn sample_constrained(
    sampler: &mut Sampler,
    logits: &[f32],
    seen: &[u32],
    c: &dyn Constraint,
) -> u32 {
    if let Some(only) = c.only() {
        let mut masked = vec![f32::NEG_INFINITY; logits.len()];
        for &t in only {
            if let Some(m) = masked.get_mut(t as usize) {
                *m = logits[t as usize];
            }
        }
        return sampler.sample(&masked, seen);
    }
    let first = sampler.sample(logits, seen);
    if c.allows(first) {
        return first;
    }
    let mut masked = logits.to_vec();
    masked[first as usize] = f32::NEG_INFINITY;
    for _ in 0..MAX_REJECTIONS {
        let t = sampler.sample(&masked, seen);
        if c.allows(t) {
            return t;
        }
        masked[t as usize] = f32::NEG_INFINITY;
    }
    let mut any = false;
    for (t, m) in masked.iter_mut().enumerate() {
        if *m != f32::NEG_INFINITY {
            if c.allows(t as u32) {
                any = true;
            } else {
                *m = f32::NEG_INFINITY;
            }
        }
    }
    if !any {
        // Nothing fits (should not happen with an end token in the vocabulary): unconstrained.
        return sampler.sample(logits, seen);
    }
    sampler.sample(&masked, seen)
}
