---
title: Internals
parent: bellows-engine
grand_parent: Crates
nav_order: 5
---

How the engine schedules, caches and samples. Everything here is read from `src/engine.rs`, `src/blocks.rs`, `src/sampler.rs` and `src/handle.rs`; the scheduler behaviour is pinned by the fake-model tests in `tests/engine.rs`.

## Sequences and queues

Each accepted request becomes a sequence with: its tokens (prompt, then generated tokens appended), `computed` (how many tokens have K/V in the cache), its block table, a recurrent state slot, optional image data, the prefix hashes of its leading full blocks, a generated-token count, its kind, its sampler, its constraint and its sink.

Two queues:

* **waiting**: a `VecDeque`, FIFO. `add` pushes to the back; preempted sequences and sequences that could not be admitted go back to the **front**.
* **running**: a `Vec` in admission order (oldest first). At most `max_seqs()` sequences.

There is no priority, no fairness policy beyond FIFO and no request timeout.

## Scheduling (one pass)

`schedule()` builds a plan of `(running index, tokens to compute)` under a token budget of `max_batch_tokens()`:

1. **Running sequences first**, oldest first. Each gets `n = min(uncomputed tokens, budget)`: 1 for a sequence that is decoding, up to the rest of the prompt for one still in prefill. It needs enough blocks to hold `computed + n` tokens.
   * If the free pool is too small, the **newest** other running sequence is preempted (see below) and the same sequence is tried again. If it was already in the plan, its tokens go back to the budget.
   * If there is no other sequence to preempt, the loop stops; this sequence waits for a later step.
2. **Then waiting sequences**, front first, while budget is left and fewer than `max_seqs()` are running:
   * Prefix-cache lookup (below) may mark the first tokens as already computed.
   * A non-causal model (encoder) only takes a prompt whole: if it does not fit in the remaining budget, the sequence goes back to the front and admission stops.
   * `n = min(remaining tokens, budget)`; if the needed blocks are not free, the cache hits are released, the sequence goes back to the front, and admission stops (head-of-line: later, smaller requests are not admitted around it).
   * Otherwise it takes its blocks and a recurrent state slot and joins the running queue.

So prefills and decodes are mixed in one forward pass, and a long prompt is **chunked**: it takes whatever budget is left in each step until it is complete. Only the chunk that reaches the end of the sequence produces an output row. For an encoder every chunk is a whole prompt.

### Preemption

Preemption is by **recompute** only (no swapping to host memory): the victim's blocks are given back last-first, its state slot is freed, its prefix hashes are cleared, `computed` is set to 0, and it is pushed to the front of the waiting queue. Its tokens (prompt plus everything generated so far) are recomputed as one long prompt when it is readmitted, possibly from the prefix cache; its sampler, constraint and counters are kept, so the output continues exactly where it stopped. `EngineStats::preemptions` counts victims. The victim is always the most recently admitted running sequence other than the one being scheduled.

## One step

`step()`:

1. `schedule()`. With an empty plan: if nothing is running and the first waiting request could never fit (it needs more blocks than the whole pool holds for `min(its length, max_batch_tokens)` tokens), it gets `Error("the request does not fit in the KV cache")` and is dropped. Return 0.
2. **Build the batch**: one row per token to compute (`token`, `position`, sequence slot), each sequence's block table and state slot, three-axis rotary positions when any sequence in the batch has images, image embeddings overlapping the computed range, and one output row (`Logits` for generation, `Hidden` for embedding) for each sequence whose chunk reaches its last token.
3. **Forward pass.** On `Err(e)` every planned sequence gets `Error("forward pass failed: {e}")` and is removed; sequences that were not in the batch continue. Then `device_lost()` is asked; if true the engine stops (see [Fatal stop](#fatal-stop-on-a-lost-device)). Return the planned token count.
4. Count the step; for each planned sequence advance `computed`, add the prompt length to `prompt_tokens` when the prompt just completed (first time only), and register its newly full blocks in the prefix cache.
5. **Sample** every sequence that produced logits, in parallel: the jobs are split into `min(available_parallelism, jobs)` chunks (4 threads when the parallelism is unknown) on scoped threads. Each job samples (constrained if the request has a constraint) and computes logprobs if asked.
6. **Events**: embeddings first (`Embedding`, `Finished(Done)`), then per sampled sequence: `Logprob` (if asked), append the token, check stop/length, `Token`, and `Finished` if it ended. A sink returning `false` for `Token` aborts the sequence.
7. Remove finished and aborted sequences: blocks given back last-first, state slot freed, `finished` counted.

Blocks for a newly sampled token are allocated in the next step, when that token is computed.

### Stop conditions (generation)

After a token is appended (`generated` already incremented):

* `Stop` if `generated >= min_tokens` and the token is an EOS id (and `ignore_eos` is false) or in `stop_tokens`;
* else `Length` if `generated >= max_tokens` or the sequence length reached `max_model_len()`;
* else continue.

Before `min_tokens`, sampling never picks an end token: `sample_all` gives each job a `ban` list (the EOS ids unless `ignore_eos`, and `stop_tokens`) while `generated < min_tokens`, and samples from a copy of the logits row with those set to −∞, as vLLM does. Logprobs are computed from the unmasked row. Constrained requests sample from the unmasked row: holding back the end token of a finished grammar could leave nothing it allows. Test: `stop_tokens_min_tokens_and_ignore_eos`.

## KV block manager and prefix caching

`BlockAllocator` owns block ids `0..num_blocks()`, each with a reference count.

* **Free list**: blocks with no content worth keeping, handed out lowest id first.
* **Registered blocks**: a full block whose K/V are computed is registered under `block_hash(parent_hash, its tokens)`: the hash chains through every earlier block, so it identifies the whole prefix. 128 bits (two runs of `std::hash::DefaultHasher`, SipHash in current Rust; its algorithm is not guaranteed across releases, which is fine for an in-memory cache); collisions are not handled.
* **Idle LRU**: a registered block whose last reference is dropped stays findable by hash in an LRU list. `take` uses plain free blocks first and evicts idle blocks oldest first only when none are left. `free()` counts both, so idle cached blocks never block admission.

On **admission** (prefix caching on, the sequence has no images, nothing computed yet) the engine walks the full blocks of `tokens[..len - 1]` (all but the last token, which must be computed to produce output) and takes cached blocks while the chained hash is found (`lookup` raises their count). `computed` starts at the number of tokens they cover. Because a shared block is always full and the next token always goes into a new block, no sequence ever writes into a shared block.

After **every step**, newly full and computed blocks of each planned sequence are registered, generated tokens included, so a follow-up request that repeats a conversation hits the cache for the earlier answer too. A block already registered, or a hash another block already holds, is left alone.

Prefix caching is off when `Engine::with_prefix_caching(.., false)`, when the model is not causal (an encoder's K/V depend on later tokens), when the model is recurrent (the recurrent state of a cached prefix is not kept), and per sequence when it has images (image placeholder tokens are all the same id, so tokens do not identify the content).

`prefix_queries` / `prefix_hits` count tokens at each admission (see [API: EngineStats](api.md#enginestats)).

## Speculative decoding

With a drafter ([`Engine::speculate`](api.md#enginespeculate)) a decoding sequence (prompt computed, one token pending, `generated > 0`, a sampler) gets draft tokens appended to its pass:

1. **Schedule.** For at most `draft_seqs` sequences per pass, `draft_for` asks the drafter for up to `min(tokens, budget left, max_tokens - generated - 1, max_model_len - len)` tokens, so neither the sampled tokens nor the last draft's position can pass the request's limits. The blocks for the draft positions are taken with the pending token's. When they are not free the drafts are dropped instead of preempting anything.
2. **Batch.** The draft rows follow the pending token at the next positions; every one of these rows gives `Logits`. Each drafting sequence gets a draft area (`Batch::drafts`, in plan order), where a recurrent model keeps its state after each row.
3. **Verify.** `sample_rows` samples the rows in order: row `k` is sampled given the tokens before it, and the next row is looked at only while the sampled token equals draft `k` (and is not an end token). So a pass yields the accepted drafts plus one token the model chose; the result is exactly what plain decoding samples (each token still comes from the model's distribution given the true prefix; with a deterministic drafter no rejection sampling is needed). Penalties see the accepted tokens; the `min_tokens` ban counts them; a constraint advances once per kept token.
4. **Commit.** The tokens go out one by one with the usual stop checks; `computed` advances past the accepted drafts. When some drafts were rejected and the sequence goes on, `model.rewind` puts its recurrent state back to the last kept row (one call for the whole step). The K/V written for rejected rows are simply overwritten later.

Drafts never cost a preemption and are cleared after every step. `draft_tokens` / `accepted_tokens` count proposals and acceptances.

Numerics: a pass with draft rows runs the multi-row matvec builds, whose sums are ordered differently from the one-row build, so greedy output can differ from plain decoding at near ties (as vLLM's output depends on the batch). Tests: `drafts_change_nothing_in_the_output`, `good_drafts_save_passes`, `a_model_without_draft_rows_turns_speculation_off`; on the GPU `draft_rows_roll_back_to_the_accepted_state` (bellows-model).

### Drafting with the MTP head

With [`Engine::speculate_mtp`](api.md#enginespeculate_mtp) the drafts come from the model, after each pass, for the next (`Seq::proposed`):

1. **Keep.** Every pass runs with `Batch::keep_hidden`, so the model keeps each row's final-normed hidden state.
2. **Feed and draft** (`mtp_pass`, after sampling and `rewind`). For every sequence of the pass that is not done: its rows from the pass's first position up to the new `computed` (rejected draft rows excluded), each with the token that followed it (`tokens[from + 1..=computed]`, the last being the token just sampled). The head attends over every earlier position, so prefill chunks are fed too. Decoding sequences, up to `draft_seqs` of them, also ask for drafts: `min(tokens, max_tokens - generated - 1, max_model_len - len)`. Blocks for the rows that feed drafts back (up to position `computed + drafts - 2`) are taken now (the next pass needs them anyway); when none are free the drafts are cut to what the table covers. All sequences go to one `mtp_draft` call. With a lookup drafter, a sequence whose lookup drafts something asks the head for none and keeps the lookup drafts.
3. **Use.** `draft_for` at the next schedule takes the proposal (capped as for a drafter) and clears it. A preempted sequence drops its proposal; a sequence not scheduled keeps it (its tokens did not change).

The head's own KV cache uses the sequences' block tables, so prefix-cached blocks carry the head's K/V from the sequence that computed them. Its rows past the accepted ones are overwritten later, like the model's. A wrong or missing head K/V only lowers acceptance: drafts are checked as any others. Tests: `mtp_drafts_change_nothing_and_feed_every_position` (the fake's head checks it is fed every position in order with the tokens that follow, and that the draft rows have blocks; right, wrong and wrong-every-3rd heads, with and without a lookup that drafts every other step) and `mtp_needs_a_head`.

## Recurrent state slots

A recurrent model (`recurrent() == true`) keeps per-sequence state outside the KV cache. The engine hands out slot ids `0..max_seqs()` (lowest first): one per running sequence on admission, returned on finish, abort, failure or preemption, and passes them in `Batch::states`. A readmitted sequence starts again at position 0, and the model is expected to reset the slot at position 0 (the test fake does exactly that). Non-recurrent models receive slots too and ignore them.

## Sampling

`Sampler::sample(logits, seen)` per token, in this order:

1. **Penalties** (only when one is not neutral; on a copy): for each distinct token `t` in `seen` (the whole sequence: prompt **and** generated tokens) with `n` occurrences: if `repetition_penalty != 1`, a positive logit is divided by it and a negative one multiplied; then `presence_penalty + frequency_penalty * n` is subtracted.
2. **Greedy**: if `temperature <= 0` or `top_k == 1`, return the arg-max of the (penalised) logits; ties go to the lowest id.
3. **Temperature**: weights `w_i = exp((l_i - max) / temperature)` in f64 (the most likely token has weight 1).
4. **Candidates**:
   * `0 < top_k < vocab`: the `top_k` highest logits (selection, not a full sort);
   * else if `top_p < 1` or `min_p > 0`: every token;
   * else: plain sampling by inverse CDF over the whole vocabulary (one random number), done.
5. **min-p**: drop candidates with `w_i < min_p` (that is, probability below `min_p` times the top probability, after temperature).
6. **top-p**: over the remaining candidates (their mass renormalised), keep the smallest most-likely-first set whose cumulative weight reaches `top_p` of their total. With more than 1024 candidates the 1024 heaviest are tried first and the full set is sorted only if they do not reach the mass.
7. **Draw**: one uniform number in [0, 1) from splitmix64, inverse CDF over the kept weights, skipping zero weights (so a draw of exactly 0 cannot pick a masked token). If nothing is left, arg-max.

Cost: O(vocab) per token, plus O(k log k) for the kept set; no full vocabulary sort in the common case.

**Seeds**: a `Sampler` per sequence, seeded from `seed` or from the clock at `Engine::add`. Each draw consumes one 64-bit step, so a seeded request repeats exactly as long as the logits repeat. bellows-server gives choice `i` of an `n > 1` request the seed `seed + i`.

**Logprobs** are computed from the raw logits row (before penalties, temperature and any constraint mask): `log_softmax` in f64, the chosen token's value, and the `k` most likely tokens (ties to the lower id). The event comes right before the token.

### Constrained sampling

For a request with a `Constraint` (`sample_constrained`):

1. If `forced()` returns a token, it is taken without sampling (bellows-server's reasoning budget writes `</think>` this way).
2. If `only()` returns ids, all other logits become `-inf` and the sampler runs once.
3. Otherwise sample normally; if `allows(token)`, done. If not, set that logit to `-inf` and sample again, up to 16 times (`MAX_REJECTIONS`).
4. Still nothing: call `allows` once for every token not yet masked, mask the refused ones, and sample from the rest. If no token is allowed at all, sample unconstrained.
5. `advance(token)` with the chosen token.

Greedy decoding stays exact (the best allowed token wins). Each rejection consumes random draws, so a seeded constrained run differs from the unconstrained one with the same seed.

## The engine thread

`EngineHandle::spawn_with` moves the `Engine` to a thread named `bellows-engine` and returns a handle with a `std::sync::mpsc` sender, a shared `EngineStats` snapshot, and an atomic pending counter.

Thread loop:

1. If the engine has no work, block on `recv()`; when the channel is closed (handle dropped or `shutdown`), exit.
2. Add every request already in the channel (`try_recv`).
3. `step()`, then publish `stats()` under the mutex.
4. If `fatal()` is set: print `bellows: engine stopped: {why}` to stderr, `add` every request still in the channel (each gets the `Unavailable` stop error instead of a silently closed channel), call `on_fatal(why)` if given, exit the loop.
5. If the step computed nothing but work remains (all running sequences blocked on memory), sleep 1 ms.

Requests and events never block on the HTTP side: the sink runs on this thread, so sinks must be quick and non-blocking.

### `max_pending`

`submit` increments the pending count and wraps the sink; the count is decremented exactly once, at the first `Finished` or `Error` event or the first time the sink returns `false`. `has_room(n)` is `max_pending == 0 || pending + n <= max_pending`. The cap is advisory: `submit` itself never refuses for it; bellows-server calls `has_room(n)` for all `n` engine requests of one HTTP request before submitting any of them and answers 503 when there is no room.

## Fatal stop on a lost device

When `forward` fails, the planned sequences fail with `forward pass failed: {e}`. The engine then asks `device_lost()`. If it is true (the Vulkan device was lost, or a submission ran past the GPU timeout; see [bellows-model](../bellows-model/index.md) and [bellows-vk](../bellows-vk/index.md)), the engine:

1. sends `Error("the GPU is unusable: {e}")` to every running and waiting request,
2. empties both queues and records the reason (`fatal()`),
3. refuses every later `add` with the same error.

On a handle, the thread then prints the reason, calls `on_fatal`, and exits; `stopped()` turns true and `submit` fails with `the engine has stopped`. Nothing on the device works after a loss, so recovery is a process restart: `bellows serve` installs an `on_fatal` that exits with status 70 so a supervisor restarts it.

Test: `a_lost_device_fails_everything_and_stops_the_engine` (a fake whose `forward` always fails and whose `device_lost` is true).
