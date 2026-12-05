---
title: API reference
parent: bellows-engine
grand_parent: Crates
nav_order: 2
---

The crate has four public modules, `blocks`, `engine`, `handle` and `sampler` (in that order in `src/lib.rs`), plus the `Model` trait at the root. The root re-exports:

```rust
pub use engine::{Constraint, Engine, EngineStats, ErrorKind, Event, FinishReason, Request, RequestKind, Sink};
pub use handle::{EngineHandle, FatalHook, HandleOptions};
pub use sampler::{Logprob, Sampler, SamplingParams, logprobs};
```

`blocks::{BlockAllocator, block_hash}` are reached through their module only. There are no macros, no feature gates, no `unsafe` and no `#[must_use]` attributes. Types from [bellows-model](../bellows-model/index.md) that appear in signatures: `dense::{Batch, BatchOutput, DenseModel}`, `encoder::EncoderModel`, `vision::{ImagePrompt, VisionInput}`.

## Crate root

### `Model`

```rust
pub trait Model: Send {
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String>;
    fn num_blocks(&self) -> u32;
    fn block_size(&self) -> u32;
    fn max_model_len(&self) -> u32;
    fn max_batch_tokens(&self) -> u32;
    fn max_seqs(&self) -> u32;
    fn vocab_size(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn causal(&self) -> bool { true }
    fn recurrent(&self) -> bool { false }
    fn prepare_images(&self, _prompt: &[u32], _images: &[VisionInput]) -> Result<ImagePrompt, String> {
        Err("this model takes no images".into())
    }
    fn device_lost(&self) -> bool { false }
    fn draft_limits(&self) -> (u32, u32) { (0, 0) }
    fn rewind(&self, _rewinds: &[Rewind]) -> Result<(), String> { Ok(()) }
    fn has_mtp(&self) -> bool { false }
    fn mtp_draft(&self, _seqs: &[MtpSeq], _min_prob: f32) -> Result<Vec<Vec<u32>>, String> {
        Err("the model has no MTP head".into())
    }
}
```

What the engine needs from a model. `Send` because [`EngineHandle`](#enginehandle) moves the engine (and its model) to its own thread; `Sync` is not required.

| Method | Contract |
|---|---|
| `forward` | Runs one batch (see `bellows_model::dense::Batch`: rows of `(token, position, seq)`, one block table per sequence, the rows that produce output and what kind, state slots, multimodal positions and embeddings). Returns, in the order of `batch.outputs`, `vocab_size()` logits per `Output::Logits` row in `BatchOutput::logits` and `hidden_size()` values per `Output::Hidden` row in `BatchOutput::hidden`. An `Err` fails every request in the batch. |
| `num_blocks` | KV blocks in the pool (`BlockAllocator::new(num_blocks, ..)`). |
| `block_size` | tokens per KV block. |
| `max_model_len` | longest sequence (prompt + output). |
| `max_batch_tokens` | most rows in one forward pass (the scheduler's token budget). |
| `max_seqs` | most sequences in one forward pass, and the number of recurrent state slots. |
| `vocab_size` | logits per output row; prompt ids must be below it. |
| `hidden_size` | values per hidden-state output row. |
| `causal` | `false` for an encoder: every prompt is computed whole in one pass and prefix caching is off. Default `true`. |
| `recurrent` | `true` when the model keeps per-sequence recurrent state (gated DeltaNet layers): each running sequence holds one of `max_seqs` state slots and prefix caching is off. Default `false`. |
| `prepare_images` | runs the vision encoder over a prompt's images and places them; called once in `Engine::add` when the request has images. Default: error `this model takes no images`. |
| `device_lost` | whether the device is gone (hung or lost); asked after a failed `forward`. When true the engine fails every request and stops for good. Default `false`. |
| `draft_limits` | speculative decoding: draft rows one sequence may add to a pass, and sequences per pass that may have them (`Batch::drafts` areas). Default `(0, 0)`: no drafts. |
| `rewind` | rolls recurrent state back after rejected drafts (`bellows_model::dense::Rewind`: state slot, draft area, row to keep); called after sampling, before the next `forward`. An `Err` fails those sequences. Default: nothing to do. |
| `has_mtp` | whether the model drafts for itself with a multi-token-prediction head. The engine then sets `Batch::keep_hidden` on every pass and calls `mtp_draft` after it. Default `false`. |
| `mtp_draft` | feeds the head the rows of the last pass and returns its drafts per sequence (`bellows_model::dense::MtpSeq`; see `DenseModel::mtp_draft`); called after sampling and `rewind`. An `Err` fails those sequences. Default: error. |

Implementations in this crate:

```rust
impl Model for DenseModel { /* .. */ }     // bellows_model::dense::DenseModel
impl Model for EncoderModel { /* .. */ }   // bellows_model::encoder::EncoderModel
```

| | `DenseModel` | `EncoderModel` |
|---|---|---|
| `forward` | `DenseModel::forward`, error mapped with `to_string()` | `EncoderModel::forward`, same |
| `num_blocks`, `block_size` | the model's | the model's |
| `max_model_len`, `max_batch_tokens`, `max_seqs` | `options.max_model_len`, `options.max_batch_tokens`, `options.max_seqs` | same |
| `vocab_size` | `DenseModel::vocab_size` | `config.vocab` |
| `hidden_size` | `DenseModel::hidden_size` | `labels()`: the classifier logits are the "hidden" output |
| `causal` | default (`true`) | `false` |
| `recurrent` | `DenseModel::recurrent` | default (`false`) |
| `prepare_images` | `DenseModel::prepare_images`, error mapped with `to_string()` | default (error) |
| `device_lost` | `DenseModel::device_lost` | `EncoderModel::device_lost` |
| `draft_limits` | `(options.draft_rows, min(options.draft_seqs, options.max_seqs))` | default |
| `rewind` | `DenseModel::rewind`, error mapped with `to_string()` | default |

## Module `engine`

Continuous batching over a paged KV cache (`src/engine.rs`).

### `RequestKind`

```rust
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
        /// Send an `Event::Logprob` (with this many alternatives) before every token.
        logprobs: Option<usize>,
    },
    /// The final-norm hidden state of the last prompt token.
    Embed,
}
```

* `Generate`: sample up to `max_tokens` tokens. A token ends the request with `FinishReason::Stop` when at least `min_tokens` tokens have been generated (this one included) and it is an EOS id (unless `ignore_eos`) or in `stop_tokens`. Until `min_tokens` tokens are out, the EOS ids (unless `ignore_eos`) and `stop_tokens` are held back from sampling (their logits set to −∞, as vLLM's min-tokens processor); logprobs are still those of the model. A request with a `Constraint` is not held back: its grammar decides where it ends. `logprobs: Some(k)` sends `k` alternatives (`Some(0)`: the chosen token's logprob only).
* `Embed`: no sampling; the model's `Output::Hidden` row for the last prompt token is sent as `Event::Embedding`, then `Finished(Done)`. For an encoder (`causal() == false`) that is the classifier output.

### `Event`

```rust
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
```

What happens to a request, sent to its [`Sink`](#sink). Per generated token: `Logprob` (if asked), then `Token`; the last token is followed by `Finished`. An `Embed` request gets `Embedding` then `Finished(Done)`. `Error` is final (no `Finished` follows). A request aborted by its sink (returning `false`) gets no further event, not even `Finished`. Error texts are listed in [Errors](errors.md).

### `ErrorKind`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    Request,
    Internal,
    Unavailable,
}
```

Whose fault an `Event::Error` is, so a server can pick the status: `Request`, the request cannot be served as asked (empty or too long prompt, a token outside the vocabulary, a bad image, more than the KV pool holds); `Internal`, a forward pass failed and the engine keeps running; `Unavailable`, the engine has stopped (the GPU hung or was lost) and serves nothing more. bellows-server maps them to 400, 500 and 503.

### `FinishReason`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// EOS or a stop token (the token was sent as the last `Token`).
    Stop,
    /// `max_tokens` or the context length.
    Length,
    /// The embedding was sent.
    Done,
}
```

`Length` is reported when `max_tokens` tokens were generated or the sequence reached `max_model_len` tokens. `Stop` wins when both apply to the same token.

### `Sink`

```rust
pub type Sink = Box<dyn FnMut(Event) -> bool + Send>;
```

The request's callback. It runs **on the engine thread** inside `Engine::add`/`Engine::step`, so it must be quick and must not block (bellows-server sends into an unbounded tokio channel). Returning `false` aborts the request (client gone, or a stop string matched): the engine frees it after the current step. The return value of the sink for `Logprob`, `Embedding`, `Finished` and `Error` events is ignored by the engine.

### `Constraint`

```rust
pub trait Constraint: Send + std::fmt::Debug {
    /// Whether `token` may come next.
    fn allows(&self, token: u32) -> bool;
    /// `token` was chosen.
    fn advance(&mut self, token: u32);
    /// The output is complete: only these (end-of-sequence) tokens may come next.
    fn only(&self) -> Option<&[u32]> { None }
    /// The next token is decided already (written for the model, as a closed reasoning block):
    /// it is taken without sampling.
    fn forced(&self) -> Option<u32> { None }
}
```

Restricts which tokens may come next (structured output, reasoning budgets). Per sampled token the engine calls `forced()` once (a token there is taken as it is), else `only()`, then `allows` for each candidate it considers (see [Internals: constrained sampling](internals.md#constrained-sampling)), then `advance` with the chosen token. Calls happen on sampling worker threads (one sequence's constraint is used by one thread at a time), hence `Send`. bellows-server implements it with a bellows-guide `Matcher` (see [bellows-guide internals](../bellows-guide/internals.md#how-the-matcher-masks-logits)).

### `Request`

```rust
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

impl std::fmt::Debug for Request;   // Request { prompt: <length>, kind: .., .. }
```

One request. `constraint` is ignored for `Embed`. `images` must be empty for a model whose `prepare_images` is the default. Not `Clone`; `Send` (all fields are).

### `EngineStats`

```rust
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
    /// Speculative decoding: draft tokens proposed, and those accepted.
    pub draft_tokens: u64,
    pub accepted_tokens: u64,
}
```

Counters, as exported on bellows-server's `/metrics`.

| Field | Meaning |
|---|---|
| `running`, `waiting` | sequences in each queue now |
| `blocks_used`, `blocks_total` | KV blocks held by sequences / in the pool; idle cached blocks count as free |
| `prompt_tokens` | prompt tokens of requests whose prompt finished computing (counted once, not again after a preemption) |
| `generation_tokens` | tokens sampled |
| `preemptions` | sequences preempted (freed and requeued for recompute) |
| `finished` | sequences removed from the running queue: finished, aborted, or failed in a forward pass |
| `steps` | forward passes that succeeded |
| `prefix_queries` | tokens of every sequence admitted to the running queue, counted at each admission (again after a preemption, generated tokens included), whether or not prefix caching is on |
| `prefix_hits` | of those, tokens whose K/V came from the prefix cache (always 0 with caching off) |
| `draft_tokens` | draft tokens put into passes whose rows were sampled |
| `accepted_tokens` | of those, drafts that matched the sampled token (each saves a pass) |

### `Engine`

```rust
pub struct Engine<M: Model> { /* model, blocks, waiting, running, states, eos, next_id, stats, fatal */ }

impl<M: Model> std::fmt::Debug for Engine<M>;   // Engine { stats: .., .. }
```

The scheduler, KV block manager and samplers for one model. Single-threaded by design: drive it with `step` from one thread, or hand it to [`EngineHandle`](#enginehandle). `Send` when `M` is.

#### `Engine::new`

```rust
pub fn new(model: M, eos: impl IntoIterator<Item = u32>) -> Self
```

`eos`: the ids that end generation unless a request sets `ignore_eos`. Prefix caching is on (same as `with_prefix_caching(model, eos, true)`).

#### `Engine::with_prefix_caching`

```rust
pub fn with_prefix_caching(model: M, eos: impl IntoIterator<Item = u32>, caching: bool) -> Self
```

As `new`; the prefix cache is on only when `caching && model.causal() && !model.recurrent()`. Reads `model.num_blocks()` and `model.max_seqs()` once here.

#### `Engine::speculate`

```rust
pub fn speculate(&mut self, drafter: Box<dyn Drafter>, tokens: usize) -> usize
```

Turns on speculative decoding: every decoding sequence may get up to `tokens` drafts per pass from `drafter`, capped by `model.draft_limits()`, for at most that many sequences per pass. Returns the drafts per pass in effect; 0 when the model takes none (speculation stays off). See [Internals: speculative decoding](internals.md#speculative-decoding).

#### `Engine::speculate_mtp`

```rust
pub fn speculate_mtp(
    &mut self,
    tokens: usize,
    min_prob: f32,
    lookup: Option<(Box<dyn Drafter>, usize)>,
) -> usize
```

Turns on speculative decoding with the model's own MTP head (`model.has_mtp()`): after each pass the head drafts up to `tokens` for the next, for at most `draft_limits().1` decoding sequences, stopping at a pick less likely than `min_prob`. With `lookup` (a drafter and its most drafts, both capped by `draft_limits().0`), a sequence whose lookup drafts something takes those drafts instead, and the head only takes its rows. Returns the head's drafts per pass in effect; 0 when the model has no head or takes no drafts (speculation stays off). Replaces any earlier [`speculate`](#enginespeculate). See [Internals: drafting with the MTP head](internals.md#drafting-with-the-mtp-head).

#### `Engine::model`

```rust
pub fn model(&self) -> &M
```

#### `Engine::has_work`

```rust
pub fn has_work(&self) -> bool
```

True while any request is waiting or running.

#### `Engine::stats`

```rust
pub fn stats(&self) -> EngineStats
```

The counters, with `running`, `waiting`, `blocks_used`, `blocks_total` filled in from the current state.

#### `Engine::add`

```rust
pub fn add(&mut self, request: Request)
```

Validates and queues a request at the back of the waiting queue. On a problem it sends one `Event::Error` to the request's sink and drops the request:

* the engine has stopped (`fatal()` is set): the stop reason;
* `the prompt is empty`;
* the prompt is longer than the limit: `the prompt has N tokens; this model allows L`, where `L` is `max_model_len - 1` for `Generate`, `min(max_model_len, max_batch_tokens)` for `Embed` on a non-causal model, and `max_model_len` for `Embed` otherwise;
* `token T is outside the vocabulary` (an id `>= vocab_size()`);
* the sequence could outgrow the whole pool: `the request can grow to N tokens (B KV blocks); the cache has T blocks`, with `N = min(prompt + max_tokens, max_model_len)` for `Generate` and the prompt length for `Embed`;
* `prepare_images` failed: its error text.

Creates the request's [`Sampler`](#sampler) here (a request without a seed is seeded from the clock now).

#### `Engine::step`

```rust
pub fn step(&mut self) -> usize
```

One scheduling round and one forward pass; returns the number of tokens computed (`0` when nothing could be scheduled). Order: schedule (may preempt), build the batch, `forward`, register newly full blocks in the prefix cache, sample all sequences that produced logits (in parallel), send events, remove finished/aborted sequences. On a forward error every sequence in the batch gets `Error("forward pass failed: {e}")` and is removed; if `device_lost()` then reports true the engine stops (see [`fatal`](#enginefatal)). When nothing can be scheduled, nothing runs, and the first waiting request could never fit in the whole KV pool, that request gets `Error("the request does not fit in the KV cache")`. Details: [Internals](internals.md#one-step).

#### `Engine::fatal`

```rust
pub fn fatal(&self) -> Option<&str>
```

Why the engine stopped for good (`the GPU is unusable: {forward error}`), if it did. After that every running and waiting request has received `Error(reason)`, the queues are empty, and `add` refuses new requests with the same reason.

#### `Engine::ids`

```rust
pub fn ids(&self) -> (Vec<u64>, Vec<u64>)
```

Ids of running and waiting sequences, in queue order (for tests and debugging). Ids start at 1 and increase per accepted request.

## Module `draft`

### `Drafter`

```rust
pub trait Drafter: Send + std::fmt::Debug {
    fn draft(&self, tokens: &[u32], max: usize) -> Vec<u32>;
}
```

Proposes up to `max` tokens to follow `tokens` (the sequence so far: prompt and output); fewer or none without a good guess. Called once per pass for each decoding sequence that may draft.

### `Ngram`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ngram { pub min: usize, pub max: usize }
impl Drafter for Ngram;
```

Prompt lookup, vLLM's `ngram` method: for suffix lengths `max` down to `min` (at least 1), the latest earlier occurrence of the sequence's last tokens that is followed by something; the draft is what followed it, up to `max` tokens. O(length * suffix) per call. Output that repeats its input (code edits, quotations, structured data) drafts well; new text rarely.

## Module `handle`

The engine on its own thread (`src/handle.rs`).

### `FatalHook`

```rust
pub type FatalHook = Box<dyn FnOnce(&str) + Send>;
```

Called once, on the engine thread, with the stop reason when the engine stops for good. The `bellows serve` command uses it to print `bellows: exiting: {why}` and exit with status 70.

### `HandleOptions`

```rust
#[derive(Default)]
#[allow(missing_debug_implementations)]
pub struct HandleOptions {
    /// Most requests submitted and unfinished at once; 0 for no limit.
    pub max_pending: usize,
    /// Called on the engine thread when the GPU is lost or hangs, before it stops.
    pub on_fatal: Option<FatalHook>,
}
```

Defaults: `max_pending = 0` (no limit), `on_fatal = None`. Not `Debug` (the hook is a closure). See [Configuration](configuration.md).

### `EngineHandle`

```rust
pub struct EngineHandle { /* tx, stats, pending, max_pending, thread */ }

impl std::fmt::Debug for EngineHandle;   // EngineHandle { stats: .., .. }
```

Submits requests to an engine running on a dedicated thread named `bellows-engine`. `Send + Sync`: methods take `&self`, so one handle can be shared (bellows-server keeps it in an `Arc<Server>`). Dropping the handle closes the channel; the thread finishes the queued work and exits (it is not joined).

#### `EngineHandle::spawn`

```rust
pub fn spawn<M: Model + 'static>(engine: Engine<M>) -> Self
```

`spawn_with(engine, HandleOptions::default())`.

#### `EngineHandle::spawn_with`

```rust
pub fn spawn_with<M: Model + 'static>(engine: Engine<M>, options: HandleOptions) -> Self
```

Starts the engine thread. Its loop: when the engine has no work, block on the channel (exit when it is closed); take every queued request without blocking; `step()`; publish `stats()`; if `fatal()` is set, print `bellows: engine stopped: {why}` to stderr, call `on_fatal` and exit; if the step computed nothing but work remains, sleep 1 ms. If the OS refuses to create the thread, the handle is returned anyway and behaves as stopped (`stopped()` true, `submit` fails).

#### `EngineHandle::submit`

```rust
pub fn submit(&self, request: Request) -> Result<(), String>
```

Counts the request as pending and sends it to the engine thread. The sink is wrapped so that the pending count drops once: on the first `Finished` or `Error` event, the first time the sink returns `false`, or when the request is dropped without finishing (the send failed, or the engine stopped with it queued). Errors: `the engine has stopped` when the thread is gone. Does **not** check `max_pending`; call `has_room` first.

#### `EngineHandle::has_room`

```rust
pub fn has_room(&self, n: usize) -> bool
```

Whether `n` more requests fit under the cap: `max_pending == 0 || pending + n <= max_pending`. bellows-server answers 503 when not.

#### `EngineHandle::pending`

```rust
pub fn pending(&self) -> usize
```

Requests submitted and not yet finished, failed or aborted.

#### `EngineHandle::stopped`

```rust
pub fn stopped(&self) -> bool
```

Whether the engine thread has exited (after a fatal stop, or because it was never created).

#### `EngineHandle::stats`

```rust
pub fn stats(&self) -> EngineStats
```

The stats published after the last step (the initial stats before the first one). `EngineStats::default()` if the lock is poisoned.

#### `EngineHandle::shutdown`

```rust
pub fn shutdown(self)
```

Closes the channel, then waits for the thread: queued and running requests are finished first.

## Module `sampler`

Token sampling with the OpenAI/vLLM parameters, O(vocab) per token (`src/sampler.rs`).

### `SamplingParams`

```rust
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

impl Default for SamplingParams;
```

| Field | `Default` | Off value |
|---|---|---|
| `temperature` | `1.0` | `0.0` or less = greedy |
| `top_p` | `1.0` | `1.0` (values `>= 1` disable it) |
| `top_k` | `0` | `0`; `1` = greedy |
| `min_p` | `0.0` | `0.0` or less |
| `repetition_penalty` | `1.0` | `1.0` |
| `presence_penalty` | `0.0` | `0.0` |
| `frequency_penalty` | `0.0` | `0.0` |
| `seed` | `None` | `None` = seeded from the clock |

No validation happens here (bellows-server validates request values). Penalties apply to every token in the sequence so far, **prompt included** (see [Internals: sampling](internals.md#sampling)).

#### `SamplingParams::greedy`

```rust
pub fn greedy() -> Self
```

`Default` with `temperature: 0.0`.

### `Sampler`

```rust
#[derive(Debug, Clone)]
pub struct Sampler { /* params: SamplingParams, state: u64 */ }
```

A seeded sampler for one sequence (splitmix64 random numbers). `Send + Sync`.

#### `Sampler::new`

```rust
pub fn new(params: SamplingParams) -> Self
```

Seeds the generator with `params.seed`, or with the current Unix time in nanoseconds when `None` (`0x9e37_79b9` if the clock is before 1970). The state is `seed ^ 0x9e37_79b9_7f4a_7c15`.

#### `Sampler::params`

```rust
pub fn params(&self) -> &SamplingParams
```

#### `Sampler::sample`

```rust
pub fn sample(&mut self, logits: &[f32], seen: &[u32]) -> u32
```

Picks the next token from one row of logits. `seen`: the tokens of the sequence so far (prompt and output), for the penalties; ids beyond `logits.len()` are ignored. Order: penalties, then greedy check, then temperature, top-k, min-p, top-p, draw; see [Internals: sampling](internals.md#sampling). Never panics for a non-empty `logits`. An empty `logits` slice returns 0.

### `Logprob`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct Logprob {
    pub token: u32,
    pub logprob: f32,
    /// The most likely tokens, most likely first.
    pub top: Vec<(u32, f32)>,
}
```

Log-probabilities of one generated token under the model's raw distribution (before temperature, penalties and constraints, as vLLM's default `raw_logprobs`).

### `logprobs`

```rust
pub fn logprobs(logits: &[f32], token: u32, top: usize) -> Logprob
```

`log_softmax(logits)[token]` (computed in f64 with a max shift) and the `min(top, logits.len())` most likely tokens with their log-probabilities, most likely first, ties to the lower id. Panics if `token as usize >= logits.len()`.

## Module `blocks`

KV blocks: a reference-counted pool with an automatic prefix cache (`src/blocks.rs`).

### `block_hash`

```rust
pub fn block_hash(parent: Option<u128>, tokens: &[u32]) -> u128
```

The hash of a full block: its tokens and the hash of everything before it (`parent`, `None` for the first block). 128 bits from two `std::hash::DefaultHasher` (SipHash) runs seeded with `0x5eed_0001` and `0x5eed_0002`. `DefaultHasher::new()` uses fixed keys, so the value is the same across runs of one build; it is not guaranteed stable across Rust versions (it is never persisted).

### `BlockAllocator`

```rust
#[derive(Debug, Clone)]
pub struct BlockAllocator { /* total, free, refs, hash_of, cached, idle, idle_tick, tick, caching */ }
```

Block ids `0..total`. Each block has a reference count. A full, computed block can be **registered** under its prefix hash; when its last user gives it back it is not wiped but kept in an LRU "idle" list, still findable by hash, and is only reused when no plain free block is left.

#### `BlockAllocator::new`

```rust
pub fn new(total: u32, caching: bool) -> Self
```

A pool of `total` free blocks (handed out lowest id first). `caching` turns the prefix cache on; when off, `register` does nothing.

#### `BlockAllocator::total`

```rust
pub fn total(&self) -> u32
```

#### `BlockAllocator::free`

```rust
pub fn free(&self) -> u32
```

Blocks that `take` can hand out: plain free blocks plus idle cached blocks.

#### `BlockAllocator::used`

```rust
pub fn used(&self) -> u32
```

`total - free`: blocks referenced by at least one sequence.

#### `BlockAllocator::caching`

```rust
pub fn caching(&self) -> bool
```

#### `BlockAllocator::take`

```rust
pub fn take(&mut self, n: usize) -> Option<Vec<u32>>
```

`n` blocks for new content, each with reference count 1, or `None` (taking nothing) when fewer than `n` are free. Plain free blocks go first, then the least recently idle cached blocks, which leave the cache.

#### `BlockAllocator::lookup`

```rust
pub fn lookup(&mut self, hash: u128) -> Option<u32>
```

The cached block registered under `hash`, with its reference count raised by one (an idle block leaves the idle list). `None` when no block holds that hash.

#### `BlockAllocator::register`

```rust
pub fn register(&mut self, block: u32, hash: u128)
```

Records that `block` (full and computed) holds the prefix with `hash`. Ignored when caching is off, when the block is already registered, or when another block already holds `hash`.

#### `BlockAllocator::give_back`

```rust
pub fn give_back(&mut self, blocks: impl IntoIterator<Item = u32>)
```

Drops one reference per block. A block that reaches zero goes to the idle LRU list if registered, else to the free list. Give a sequence's blocks back last-first so its tail is evicted before its more shareable head (the engine does). Giving back a block with count 0 is a `debug_assert!` failure in debug builds and saturates in release builds. Panics on an id `>= total`.
