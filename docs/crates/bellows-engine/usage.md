---
title: Usage
parent: bellows-engine
grand_parent: Crates
nav_order: 1
---

The examples use a tiny fake model so they run without a GPU, the same way `tests/engine.rs` does. With a real model, replace it by a `bellows_model::dense::DenseModel` (generation) or `bellows_model::encoder::EncoderModel` (cross-encoder); both implement [`Model`](api.md#model). Examples 1, 2, 5, 6 and 7 were compiled and run in a scratch program against this crate version; 3 and 4 are fragments (they need a `request` value and a consumer).

## 1. A model for tests

Goal: a `Model` that needs no device. This one always predicts `(sum of the sequence's tokens) % VOCAB`, reading earlier tokens back through the block table, so wrong blocks or positions change the output.

```rust
use std::collections::HashMap;
use std::sync::Mutex;
use bellows_engine::Model;
use bellows_model::dense::{Batch, BatchOutput, Output};

const VOCAB: usize = 97;
const EOS: u32 = 96;

struct Fake { cache: Mutex<HashMap<u32, u32>> }

impl Model for Fake {
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String> {
        let bs = self.block_size();
        let mut cache = self.cache.lock().unwrap();
        let slot = |seq: u32, p: u32| batch.tables[seq as usize][(p / bs) as usize] * bs + p % bs;
        let mut sums = Vec::new();
        for r in &batch.rows {
            cache.insert(slot(r.seq, r.position), r.token);
            sums.push((0..=r.position).map(|p| u64::from(cache[&slot(r.seq, p)])).sum::<u64>());
        }
        let mut out = BatchOutput::default();
        for &(row, kind) in &batch.outputs {
            let sum = sums[row as usize];
            match kind {
                Output::Logits => {
                    let mut l = vec![0.0f32; VOCAB];
                    l[(sum % VOCAB as u64) as usize] = 1.0;
                    out.logits.extend(l);
                }
                Output::Hidden => out.hidden.extend([sum as f32, 0.0]),
            }
        }
        Ok(out)
    }
    fn num_blocks(&self) -> u32 { 32 }
    fn block_size(&self) -> u32 { 4 }
    fn max_model_len(&self) -> u32 { 64 }
    fn max_batch_tokens(&self) -> u32 { 16 }
    fn max_seqs(&self) -> u32 { 8 }
    fn vocab_size(&self) -> usize { VOCAB }
    fn hidden_size(&self) -> usize { 2 }
}
```

Pitfall: `forward` must return exactly `vocab_size()` logits per `Logits` output and `hidden_size()` values per `Hidden` output, in the order of `batch.outputs`; the engine slices the buffers by those sizes.

## 2. Generate with a stepping loop

Goal: run requests on the current thread and collect their events.

```rust
use std::sync::{Arc, Mutex};
use bellows_engine::{Engine, Event, FinishReason, Request, RequestKind, SamplingParams};

let mut engine = Engine::new(Fake { cache: Mutex::default() }, [EOS]);
let log: Arc<Mutex<Vec<Event>>> = Arc::default();
let sink = log.clone();
engine.add(Request {
    prompt: vec![1, 2, 3, 4, 5],
    kind: RequestKind::Generate {
        params: SamplingParams::greedy(),
        max_tokens: 6,
        min_tokens: 0,
        stop_tokens: vec![],
        ignore_eos: false,
        logprobs: None,
    },
    constraint: None,
    images: Vec::new(),
    sink: Box::new(move |e| { sink.lock().unwrap().push(e); true }),
});
while engine.has_work() {
    engine.step();
}
let log = log.lock().unwrap();
let tokens: Vec<u32> = log.iter().filter_map(|e| match e { Event::Token(t) => Some(*t), _ => None }).collect();
assert_eq!(tokens, [15, 30, 60, 23, 46, 92]);          // 1+2+3+4+5 = 15, then running sums mod 97
assert_eq!(log.last(), Some(&Event::Finished(FinishReason::Length)));
assert_eq!(engine.stats().blocks_used, 0);            // every block is back
```

Effect: `step` runs one forward pass; a 5-token prompt and 6 generated tokens take 6 steps (prefill + first token in step 1). Events arrive in the sink on the thread that calls `step`.

Pitfall: `step` returns 0 when nothing could be scheduled (for example all memory is held and nothing can be preempted); a loop on `has_work()` alone would spin. The engine thread of `EngineHandle` sleeps 1 ms in that case.

## 3. Run the engine on its own thread

Goal: submit from any thread (HTTP handlers) and cap the number of requests in flight.

```rust
use bellows_engine::{Engine, EngineHandle, HandleOptions};

let handle = EngineHandle::spawn_with(
    Engine::new(Fake { cache: Mutex::default() }, [EOS]),
    HandleOptions {
        max_pending: 64,
        on_fatal: Some(Box::new(|why| eprintln!("GPU gone: {why}"))),
    },
);
if handle.has_room(1) {
    handle.submit(request)?;                // Err("the engine has stopped") after a fatal stop
} else {
    // answer 503: too many requests pending
}
println!("{} pending, {:?}", handle.pending(), handle.stats());
handle.shutdown();                          // finishes queued work, joins the thread
# Ok::<(), String>(())
```

Effect: the request runs on the `bellows-engine` thread; its sink is called there. `pending()` drops when the request finishes, fails or is aborted.

Pitfalls: the sink runs on the engine thread and must not block: send into an unbounded channel (`tokio::sync::mpsc::unbounded_channel` in bellows-server) or a lock that is never held long. `submit` does not check `max_pending`; call `has_room` first (for `n` choices, `has_room(n)` once).

## 4. Abort a request, stop on a string

Goal: stop generating when the client goes away or a stop string matched.

```rust
use std::sync::atomic::{AtomicBool, Ordering};

let aborted = Arc::new(AtomicBool::new(false));
let flag = aborted.clone();
let (tx, rx) = std::sync::mpsc::channel();
let sink: bellows_engine::Sink = Box::new(move |e| !flag.load(Ordering::Relaxed) && tx.send(e).is_ok());
// later, from the consumer side:
aborted.store(true, Ordering::Relaxed);
```

Effect: the next `Token` event returns `false` and the engine frees the sequence after that step; no `Finished` event follows. If the receiver is dropped, `send` fails and the request is aborted the same way.

Pitfall: the abort takes effect at the next token, so one more token may be computed after the flag is set.

## 5. Sampling parameters, seeds and logprobs

```rust
use bellows_engine::{Sampler, SamplingParams, logprobs};

let params = SamplingParams { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05, seed: Some(42), ..Default::default() };
let logits: Vec<f32> = (0..50).map(|i| (i % 7) as f32).collect();
let a: Vec<u32> = { let mut s = Sampler::new(params.clone()); (0..20).map(|_| s.sample(&logits, &[])).collect() };
let b: Vec<u32> = { let mut s = Sampler::new(params); (0..20).map(|_| s.sample(&logits, &[])).collect() };
assert_eq!(a, b);                                         // same seed, same draws

let lp = logprobs(&[10.0, 0.0, 0.0, 0.0], 0, 2);
assert_eq!(lp.top[0].0, 0);                               // most likely first
assert!(lp.logprob > -0.001);

let rep = SamplingParams { repetition_penalty: 2.0, ..SamplingParams::greedy() };
assert_eq!(Sampler::new(rep).sample(&[0.0, 3.0, 2.0], &[1]), 2);   // token 1 was seen: 3.0 / 2 < 2.0
```

Effect: in a request, put the parameters in `RequestKind::Generate { params, logprobs: Some(k), .. }`; each `Token` is then preceded by an `Event::Logprob` with `k` alternatives, computed from the raw logits.

Pitfall: penalties count the prompt as well as the output (`seen` is the whole sequence). With `top_k: 1` or `temperature <= 0` the result is the arg-max whatever the other parameters say.

## 6. Embeddings and cross-encoder scores

```rust
let (tx, rx) = std::sync::mpsc::channel();
engine.add(Request {
    prompt: vec![3, 1, 4, 1, 5, 9, 2, 6, 5],
    kind: RequestKind::Embed,
    constraint: None,
    images: Vec::new(),
    sink: Box::new(move |e| tx.send(e).is_ok()),
});
while engine.has_work() { engine.step(); }
assert_eq!(rx.recv().unwrap(), Event::Embedding(vec![36.0, 0.0]));   // the Hidden output of the last prompt token
assert_eq!(rx.recv().unwrap(), Event::Finished(FinishReason::Done));
```

Effect: the model's `Output::Hidden` row of the last prompt token comes back unnormalised; bellows-server L2-normalises embeddings and turns a one-label classifier output into a sigmoid score.

Pitfall: for a non-causal model the whole prompt must fit in one pass: prompts longer than `min(max_model_len, max_batch_tokens)` are refused by `add`.

## 7. Structured output with a `Constraint`

Goal: only allow some tokens. A toy constraint that allows even ids until 3 tokens are out, then only EOS:

```rust
use bellows_engine::Constraint;

#[derive(Debug)]
struct EvenThenEnd { count: usize, eos: [u32; 1] }

impl Constraint for EvenThenEnd {
    fn allows(&self, token: u32) -> bool { token % 2 == 0 }
    fn advance(&mut self, _token: u32) { self.count += 1; }
    fn only(&self) -> Option<&[u32]> { (self.count >= 3).then_some(&self.eos[..]) }
}
// Request { constraint: Some(Box::new(EvenThenEnd { count: 0, eos: [EOS] })), .. }
```

Effect: the engine samples, asks `allows`, and resamples with the refused token masked (16 times at most, then one pass over the vocabulary). Once `only()` returns ids, all other tokens are masked. bellows-server's real constraint wraps a [bellows-guide](../bellows-guide/index.md) matcher.

Pitfall: if no token is allowed at all, the engine samples **unconstrained** rather than stall. `only()` must name tokens that end the request (EOS or a `stop_tokens` id), otherwise the sequence keeps producing them until `max_tokens`. Checked: with the fake model, a seed and temperature 1 this produced `[88, 42, 24, 96]` and `Finished(Stop)`.
