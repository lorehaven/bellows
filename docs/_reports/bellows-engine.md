# Gap report: bellows-engine 0.1.0

> **Fixed 2026-12-04** (the pages of the book describe the fixed behaviour; the text below is the original finding):
> * `min_tokens` now holds back EOS (unless `ignore_eos`) and `stop_tokens` from sampling, as vLLM, instead of emitting them; not applied to constrained requests.
> * Pending counter leak: the count is released when a request is dropped unfinished (a failed send, or queued when the engine stopped); test extended.
> * `Event::Error(ErrorKind, String)`: errors say whose fault they are (`Request`, `Internal`, `Unavailable`).
> * Livelock: `Engine::add` refuses a request whose longest length (`min(prompt + max_tokens, max_model_len)`) needs more blocks than the pool (`requests_longer_than_the_pool_are_refused`).
> * Requests in the channel at a fatal stop are drained into `add` and get the `Unavailable` stop error.
> * Panicking sampling job: the panic is caught and that chunk's sequences fail with `Internal` (`a_panicking_sampler_fails_its_sequence`).
> * `max_len - 1` uses `saturating_sub`.
> * Sampler: zero weights are skipped in the draw, so a draw of 0.0 cannot pick a masked token.
> * `block_hash`: documented as `DefaultHasher` (SipHash today, not guaranteed across Rust releases; in-memory only).
> * Section 1: the `EngineHandle::pending` doc names `max_pending`/`has_room`; the `SamplingParams` doc says the two penalties also count prompt tokens (unlike vLLM).
> * Coverage: `logprobs_come_before_their_tokens`, `presence_penalty_counts_prompt_and_output`, `image_embeddings_follow_prefill_chunks`, `images_for_a_text_model_are_a_request_error`, `a_forward_error_fails_its_batch_and_the_engine_goes_on` (22 engine tests).
> * Still open: nothing.

Written with the new pages under `docs/crates/bellows-engine/`. Sources checked: `crates/bellows-engine/src/{lib,engine,handle,sampler,blocks}.rs`, `tests/{engine,sampler}.rs`, `Cargo.toml`, the callers in `crates/bellows/src/main.rs` and `crates/bellows-server/src/handlers.rs`, and `docs/plan.md`. `cargo test --release -p bellows-engine`: 15 + 4 passed (2026-12-04). "Checked" items were run in a scratch program outside the repository with a fake model.

## 1. Stale or wrong statements

There were no previous crate docs. Doc comments and `plan.md` against the code:

* `src/handle.rs:29` (`EngineHandle::pending` field doc): "bounded by `max_waiting`". The option is `max_pending` (`HandleOptions::max_pending`), and the bound is not enforced by the handle at all: `submit` never refuses; only callers of `has_room` honour it.
* `src/sampler.rs:3` (`SamplingParams` doc): "Sampling parameters, with vLLM's meanings and defaults." The penalties differ from vLLM: `presence_penalty` and `frequency_penalty` are applied to prompt tokens as well as generated ones (`seen` is the whole sequence, `src/engine.rs:549`); vLLM applies those two to output tokens only. The field doc at `src/sampler.rs:16` says so ("already generated or in the prompt"), contradicting the struct doc.
* `src/engine.rs:18` (`min_tokens`: "Never stop before this many tokens.") is accurate for stopping, but EOS/stop tokens are not suppressed before `min_tokens`: they are emitted and generation continues (checked: EOS as the first token with `min_tokens: 3` gave `Token(96), Token(95), Token(93), Token(89), Finished(Length)`). vLLM masks them instead. Clients get an EOS token's text (usually empty after `skip_special_tokens`) in the middle of the output.
* `src/lib.rs:4-7` (crate doc): "preempts the newest sequence (recompute) when blocks run out" - accurate; "then waiting ones under a token budget" - accurate. No mismatch.
* `docs/plan.md:42-43`: lists "guided decoding" and "request lifecycle" under bellows-engine; guided decoding lives in bellows-guide + bellows-server, the engine only provides the `Constraint` hook and the rejection sampler.

## 2. Undocumented in the code (now documented)

* `Model` trait methods `forward`, `num_blocks`, `block_size`, `max_model_len`, `max_batch_tokens`, `max_seqs`, `vocab_size`, `hidden_size` have no doc comments; nor do `Engine::new`'s caching default, `Engine::model/has_work/stats/step` details, `Sink`, `Request` fields `prompt`/`kind`/`sink`, `EngineStats` fields other than the prefix ones, `BlockAllocator`, `BlockAllocator::total/used/caching`, `EngineHandle::spawn`, `Sampler::new/params/sample`, `SamplingParams::greedy`.
* Every error text sent as `Event::Error` (now listed in `errors.md`).
* The scheduler's head-of-line behaviour (a waiting request that does not fit blocks all later ones), the 1 ms idle sleep, the scoped sampling threads.
* `prefix_queries` counts every admission, including re-admissions after preemption and with caching off (`src/engine.rs:305`).
* The sampler order: penalties, greedy check, temperature, top-k, min-p, top-p (renormalised over the remaining candidates), draw.

## 3. Open questions and suspected bugs

* **Livelock when a sequence outgrows the pool** (`src/engine.rs:262-281`, `386-399`). `add` checks the prompt against `max_model_len` only. If `num_blocks * block_size < max_model_len`, a single sequence can grow until it needs a block that does not exist; with no other sequence to preempt, `schedule` breaks with an empty plan, and the "does not fit" check in `step` only fires when nothing is running. The sequence stays running forever (`step` returns 0; the handle thread sleeps 1 ms in a loop; the request never finishes). Whether `DenseModel` always sizes the pool for at least `max_model_len` tokens was not checked here (bellows-model).
* **Pending counter leak** (`src/handle.rs:87-101`): `submit` increments `pending` before `tx.send`; if the send fails (engine stopped) it is never decremented. Requests sitting in the channel when the thread exits after a fatal stop are dropped without any event, so their pending counts also never drop. After a fatal stop the process normally exits (status 70 in `bellows serve`), so this only matters for embedders without an exiting hook.
* **Requests in the channel at a fatal stop get no event** (`src/handle.rs:70-75`): the thread breaks out of the loop without draining `rx`; those sinks are dropped silently. bellows-server then sees its channel close and answers 500 `the engine stopped`.
* **Panicking sampling job** (`src/engine.rs:577-579`): `h.join().unwrap_or_default()` swallows a panic in a sampling thread; the sequences of that chunk get no token, keep `computed == tokens.len()`, and are scheduled next step with `n = 0`, which makes `build_batch` emit an output row index `rows.len() - 1` that belongs to another sequence or underflows (`src/engine.rs:375-378`). Only reachable through a panicking `Constraint` or sampler.
* `src/engine.rs:190`: `max_len - 1` underflows when a model reports `max_model_len() == 0`.
* `src/engine.rs:462-463`: `min_tokens` counts the current token (`generated >= min_tokens` after incrementing): with `min_tokens: 1`, an EOS as the first token stops. Probably intended (vLLM's `min_tokens` semantics are "at least this many tokens before EOS can be generated"); unverified against vLLM.
* `src/sampler.rs:125-130, 163-170`: a uniform draw of exactly 0.0 returns the first candidate even if its weight is 0 (a `-inf`-masked token). Probability 2^-53 per draw; in the `only()` path that could emit a non-EOS token after a closed grammar.
* `src/blocks.rs:15-24`: `block_hash` uses `std::hash::DefaultHasher`, whose algorithm is unspecified across Rust releases; fine for an in-memory cache, but the doc's "a collision is not a practical concern" relies on SipHash.
* No test covers logprobs, presence/frequency penalties, a forward error without a lost device, images, or `min_tokens` with an early EOS.
