---
title: Testing
parent: bellows-engine
grand_parent: Crates
nav_order: 6
---

## Running the tests

```bash
cargo test --release -p bellows-engine
```

No GPU, model files or network are needed: the tests drive the engine with fake models. Result on 2026-12-04: `tests/engine.rs` 22 passed, `tests/sampler.rs` 4 passed; no unit tests in `src/`.

### The fake model (`tests/engine.rs`)

`Fake` simulates a paged KV cache: every row writes its token into the slot its block table names, and the "next token" is the sum of the tokens the row can read back through its table (positions `0..=p`) modulo the vocabulary (97, EOS 96). Wrong block tables, positions, chunk boundaries or recompute after preemption all change the output, which is compared with the same formula computed directly (`expected`). The fake also asserts, on every forward pass, that the batch respects `max_batch_tokens` and `max_seqs`, that no row writes into a block another sequence of the batch can read (prefix-cache sharing safety), and, in its variants, that a non-causal model gets whole prompts and a recurrent model gets distinct, continuing state slots.

| Test | Checks |
|---|---|
| `one_request_generates_and_stops_at_length` | output, `Length`/`Stop`, all blocks returned |
| `long_prompts_are_chunked` | a 30-token prompt with an 8-token budget; no pass exceeds the budget |
| `many_requests_with_few_blocks_preempt_and_still_match` | 10 requests in 14 blocks: preemptions happen, every output is still exact, every block returned |
| `stop_tokens_min_tokens_and_ignore_eos` | `stop_tokens` ends with `Stop`; before `min_tokens` neither a stop token nor EOS is ever emitted |
| `embeddings_and_aborts` | `Embed` gives the hidden row and `Done`; a sink returning `false` stops after one token |
| `bad_requests_get_errors` | empty, too long (64 tokens with `max_model_len` 64), out-of-vocabulary prompts |
| `handle_runs_requests_on_a_thread` | five requests through `EngineHandle`, `shutdown` waits for them |
| `prefix_cache_reuses_blocks_and_keeps_outputs` | the same prompt again hits 20 tokens; a shared 10-token prefix hits 8; outputs unchanged |
| `running_sequences_share_cached_blocks` | a second request shares the blocks of one still running |
| `prefix_cache_survives_eviction_pressure` | 12 blocks, many prompts: evicted and reused blocks keep outputs exact; the newest prompt is still cached |
| `prefix_cache_can_be_off` | `with_prefix_caching(.., false)`: no hits |
| `non_causal_models_get_whole_prompts` | an encoder gets whole prompts, never split, never cached; a prompt over the pass size is refused |
| `recurrent_models_hold_a_state_slot_and_skip_the_prefix_cache` | distinct slots, continuing state across chunks and preemptions, no prefix hits |
| `drafts_change_nothing_in_the_output` | speculative decoding with an oracle drafter (right, always wrong, wrong every 3rd position) on attention and recurrent fakes, 7 requests (3 ending in EOS) through 2 draft areas: outputs equal plain decoding; acceptance counts as expected; the recurrent fake checks every rewind continues its slot and fails without one |
| `good_drafts_save_passes` | one request with always-right drafts takes under a third of the passes |
| `a_model_without_draft_rows_turns_speculation_off` | `speculate` returns 0 when `draft_limits` is `(0, 0)` and nothing is drafted |
| `mtp_drafts_change_nothing_and_feed_every_position` | `speculate_mtp` with a fake MTP head (right, always wrong, wrong every 3rd) on attention and recurrent fakes, and on the recurrent fake with a lookup drafter first (right drafts after an even token count): outputs equal plain decoding; the head is fed every position in order with the tokens that follow, and the rows that feed drafts back have blocks; `keep_hidden` is set on every pass |
| `mtp_needs_a_head` | `speculate_mtp` returns 0 for a model without a head |
| `a_lost_device_fails_everything_and_stops_the_engine` | every request fails, `fatal()` set, later `add` refused; on a handle the hook runs, the thread stops, `pending()` is 0, and a later `submit` fails without counting |
| `the_handle_caps_pending_requests` | `max_pending: 2`: `has_room(1)` false while two are pending, true after they finish |
| `requests_longer_than_the_pool_are_refused` | a pool of 32 tokens under `max_model_len` 64: a request that can grow to 50 tokens gets the `KV blocks` error at `add`; one of 20 runs to `Length` |
| `a_panicking_sampler_fails_its_sequence` | a `Constraint` whose `allows` panics: the sequence ends with an `Internal` error and the engine finishes |
| `logprobs_come_before_their_tokens` | with `logprobs: Some(2)` each `Token` is preceded by its `Logprob`: the chosen token's log-probability and the runner-up (lowest other id) match the fake's one-hot logits |
| `presence_penalty_counts_prompt_and_output` | a presence penalty of 2 with greedy decoding: a token already in the prompt or the output is passed over for the lowest unseen id |
| `image_embeddings_follow_prefill_chunks` | a model with `prepare_images`: the image's 5 rows of embeddings reach the model once each, also when the prompt is cut into 4-row chunks; every row gets its 3D position (`positions`, then `p + delta` for generated tokens) |
| `images_for_a_text_model_are_a_request_error` | images for a model without `prepare_images` end in `ErrorKind::Request` ("this model takes no images") |
| `a_forward_error_fails_its_batch_and_the_engine_goes_on` | a failed forward pass with the device intact fails its sequences with `Internal` ("forward pass failed: ..."); the next request is served |

`tests/sampler.rs`: greedy arg-max, repetition penalty changing the greedy choice, `top_k: 1` is greedy and a seed repeats, `top_p` and `min_p` cutting the tail.

Not covered: logprobs (bellows-server's end-to-end tests cover them), presence/frequency penalties, constrained sampling inside the engine (covered end to end in bellows-server's `structured_output_and_forced_tool_calls`), images, a forward error without a lost device, `min_tokens` with an early EOS.

## Testing code built on the engine

* Write a fake `Model` like the one in [Usage](usage.md#1-a-model-for-tests): deterministic logits (one-hot on a function of the tokens read back through the block table) make every scheduling bug visible as a wrong token.
* Drive it synchronously with `engine.add(..)` and `while engine.has_work() { engine.step(); }`, with a guard on the number of steps (the tests assert fewer than 10 000) so a scheduling stall fails instead of hanging.
* For the handle, collect events in an `Arc<Mutex<Vec<Event>>>` and call `shutdown()` before asserting; to hold requests pending, make the sink wait on a mutex the test holds (as `the_handle_caps_pending_requests` does).
* To test the fatal path, make `forward` return `Err` and `device_lost` return `true`.
