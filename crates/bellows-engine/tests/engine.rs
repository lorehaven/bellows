//! Scheduler tests with a fake model that simulates a paged KV cache: every row writes its token
//! into its slot, and the "next token" is the sum of the tokens the row can read through its
//! block table (positions 0..=p), modulo the vocabulary. Wrong blocks, positions, chunking or
//! recompute after preemption all change the output, which is checked against the same formula
//! computed directly.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use bellows_engine::{
    Drafter, Engine, EngineHandle, ErrorKind, Event, FinishReason, HandleOptions, Model, Request,
    RequestKind, SamplingParams,
};
use bellows_model::dense::{Batch, BatchOutput, MtpSeq, NO_DRAFT, Output, Rewind, Row};

const VOCAB: usize = 97;
const EOS: u32 = 96;

struct Fake {
    blocks: u32,
    block_size: u32,
    max_len: u32,
    batch_tokens: u32,
    seqs: u32,
    cache: Mutex<HashMap<u32, u32>>,
    max_rows_seen: Mutex<usize>,
    causal: bool,
    /// Recurrent: the tokens each state slot has seen.
    recurrent: bool,
    states: Mutex<HashMap<u32, Vec<u32>>>,
    /// Draft rows per sequence and drafting sequences per pass; the state after each row of a
    /// drafting sequence, by (draft area, row), for `rewind`.
    drafts: (u32, u32),
    snapshots: Mutex<HashMap<(u32, u32), Vec<u32>>>,
    /// An MTP head drafting as [`Oracle`] with this `wrong`; the KV slots it has been fed.
    mtp: Option<usize>,
    mtp_slots: Mutex<std::collections::HashSet<u32>>,
}

impl Fake {
    fn new(blocks: u32, block_size: u32, batch_tokens: u32, seqs: u32) -> Self {
        Self {
            blocks,
            block_size,
            max_len: 64,
            batch_tokens,
            seqs,
            cache: Mutex::default(),
            max_rows_seen: Mutex::default(),
            causal: true,
            recurrent: false,
            states: Mutex::default(),
            drafts: (0, 0),
            snapshots: Mutex::default(),
            mtp: None,
            mtp_slots: Mutex::default(),
        }
    }
}

impl Model for Fake {
    #[allow(clippy::too_many_lines)]
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String> {
        let mut cache = self.cache.lock().unwrap();
        let mut seen = self.max_rows_seen.lock().unwrap();
        *seen = (*seen).max(batch.rows.len());
        assert_eq!(batch.keep_hidden, self.mtp.is_some());
        assert!(
            batch.rows.len() <= self.batch_tokens as usize
                && batch.tables.len() <= self.seqs as usize
        );
        if !self.causal {
            // Whole sequences: each starts at position 0 and ends on an output row.
            for (s, _) in batch.tables.iter().enumerate() {
                let rows: Vec<&Row> = batch.rows.iter().filter(|r| r.seq as usize == s).collect();
                assert!(
                    rows.iter()
                        .enumerate()
                        .all(|(i, r)| r.position as usize == i),
                    "sequence {s} is not whole"
                );
            }
            assert_eq!(batch.outputs.len(), batch.tables.len());
        }
        if self.recurrent {
            // One distinct slot per sequence; each pass continues where the slot left off.
            assert_eq!(batch.states.len(), batch.tables.len());
            let mut slots = batch.states.clone();
            slots.sort_unstable();
            slots.dedup();
            assert_eq!(slots.len(), batch.states.len(), "state slots repeated");
            assert!(batch.states.iter().all(|&s| s < self.seqs));
            let mut states = self.states.lock().unwrap();
            let mut snapshots = self.snapshots.lock().unwrap();
            let mut run_row: HashMap<u32, u32> = HashMap::new();
            for r in &batch.rows {
                let st = states.entry(batch.states[r.seq as usize]).or_default();
                if r.position == 0 {
                    st.clear();
                }
                assert_eq!(
                    st.len(),
                    r.position as usize,
                    "state slot does not continue the sequence"
                );
                st.push(r.token);
                let k = run_row.entry(r.seq).or_default();
                if let Some(&area) = batch.drafts.get(r.seq as usize)
                    && area != NO_DRAFT
                {
                    snapshots.insert((area, *k), st.clone());
                }
                *k += 1;
            }
        }
        if !batch.drafts.is_empty() {
            assert_eq!(batch.drafts.len(), batch.tables.len());
            let areas: Vec<u32> = batch
                .drafts
                .iter()
                .copied()
                .filter(|&d| d != NO_DRAFT)
                .collect();
            assert!(!areas.is_empty() && areas.len() <= self.drafts.1 as usize);
            assert!(areas.iter().all(|&a| a < self.drafts.1));
            for (seq, &d) in batch.drafts.iter().enumerate() {
                let rows = batch.rows.iter().filter(|r| r.seq as usize == seq).count();
                assert!(
                    d == NO_DRAFT || rows <= self.drafts.0 as usize + 1,
                    "{rows} rows"
                );
            }
        }
        // Blocks may be shared (prefix cache), but no row may write into a block that another
        // sequence of the batch can read.
        for t in &batch.tables {
            assert!(t.iter().all(|b| *b < self.blocks));
        }
        for r in &batch.rows {
            let b = batch.tables[r.seq as usize][(r.position / self.block_size) as usize];
            for (s, t) in batch.tables.iter().enumerate() {
                assert!(
                    s == r.seq as usize || !t.contains(&b),
                    "seq {} writes into block {b} shared with seq {s}",
                    r.seq
                );
            }
        }
        let slot = |seq: u32, p: u32| {
            batch.tables[seq as usize][(p / self.block_size) as usize] * self.block_size
                + p % self.block_size
        };
        let mut sums = Vec::with_capacity(batch.rows.len());
        for r in &batch.rows {
            cache.insert(slot(r.seq, r.position), r.token);
            let sum: u64 = (0..=r.position)
                .map(|p| u64::from(*cache.get(&slot(r.seq, p)).expect("slot never written")))
                .sum();
            sums.push(sum);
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
    fn num_blocks(&self) -> u32 {
        self.blocks
    }
    fn block_size(&self) -> u32 {
        self.block_size
    }
    fn max_model_len(&self) -> u32 {
        self.max_len
    }
    fn max_batch_tokens(&self) -> u32 {
        self.batch_tokens
    }
    fn causal(&self) -> bool {
        self.causal
    }
    fn recurrent(&self) -> bool {
        self.recurrent
    }
    fn max_seqs(&self) -> u32 {
        self.seqs
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn hidden_size(&self) -> usize {
        2
    }
    fn draft_limits(&self) -> (u32, u32) {
        self.drafts
    }
    fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }
    /// Checks that the head is fed every position in order with the tokens that follow them,
    /// and drafts from the tokens it can read.
    fn mtp_draft(&self, seqs: &[MtpSeq], _min_prob: f32) -> Result<Vec<Vec<u32>>, String> {
        let cache = self.cache.lock().unwrap();
        let mut fed = self.mtp_slots.lock().unwrap();
        let bs = self.block_size;
        let slot = |table: &[u32], p: u32| table[(p / bs) as usize] * bs + p % bs;
        let mut out = Vec::new();
        for s in seqs {
            assert_ne!(s.next.len(), 0);
            for p in 0..s.position {
                assert!(
                    fed.contains(&slot(&s.table, p)),
                    "position {p} was never fed: {s:?}"
                );
            }
            let mut tokens: Vec<u32> = (0..=s.position)
                .map(|p| cache[&slot(&s.table, p)])
                .collect();
            for (i, &t) in s.next.iter().enumerate() {
                let p = s.position + 1 + i as u32;
                if i + 1 < s.next.len() {
                    assert_eq!(cache.get(&slot(&s.table, p)), Some(&t), "{s:?}");
                }
                fed.insert(slot(&s.table, p - 1));
                tokens.push(t);
            }
            // The rows that feed drafts back must have blocks.
            let last = s.position + s.next.len() as u32 + s.drafts;
            assert!(
                last < 2 || ((last - 2) / bs) < s.table.len() as u32,
                "{s:?}"
            );
            out.push(
                Oracle {
                    wrong: self.mtp.unwrap(),
                }
                .draft(&tokens, s.drafts as usize),
            );
        }
        Ok(out)
    }
    fn rewind(&self, rewinds: &[Rewind]) -> Result<(), String> {
        if !self.recurrent {
            // Attention only: rejected K/V are overwritten when the positions come again.
            return Ok(());
        }
        let snapshots = self.snapshots.lock().unwrap();
        let mut states = self.states.lock().unwrap();
        for r in rewinds {
            assert!(r.row < self.drafts.0, "{r:?}");
            let snap = snapshots
                .get(&(r.draft, r.row))
                .expect("no snapshot to rewind to");
            states.insert(r.state, snap.clone());
        }
        Ok(())
    }
}

/// What the fake model must produce for `prompt`.
fn expected(prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    let mut tokens = prompt.to_vec();
    let mut out = Vec::new();
    while out.len() < max_tokens {
        let next = (tokens.iter().map(|&t| u64::from(t)).sum::<u64>() % VOCAB as u64) as u32;
        out.push(next);
        tokens.push(next);
        if next == EOS {
            break;
        }
    }
    out
}

type Log = Arc<Mutex<Vec<Event>>>;

fn request(prompt: Vec<u32>, max_tokens: usize) -> (Request, Log) {
    let log: Log = Arc::default();
    let sink = log.clone();
    let kind = RequestKind::Generate {
        params: SamplingParams::greedy(),
        max_tokens,
        min_tokens: 0,
        stop_tokens: vec![],
        ignore_eos: false,
        logprobs: None,
    };
    (
        Request {
            prompt,
            kind,
            constraint: None,
            images: Vec::new(),
            sink: Box::new(move |e| {
                sink.lock().unwrap().push(e);
                true
            }),
        },
        log,
    )
}

fn tokens(log: &Log) -> Vec<u32> {
    log.lock()
        .unwrap()
        .iter()
        .filter_map(|e| {
            if let Event::Token(t) = e {
                Some(*t)
            } else {
                None
            }
        })
        .collect()
}

fn finish(log: &Log) -> Option<FinishReason> {
    log.lock().unwrap().iter().find_map(|e| {
        if let Event::Finished(r) = e {
            Some(*r)
        } else {
            None
        }
    })
}

fn run<M: Model>(engine: &mut Engine<M>) {
    let mut guard = 0;
    while engine.has_work() {
        engine.step();
        guard += 1;
        assert!(guard < 10_000, "engine does not finish");
    }
}

fn prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i * 7 + seed * 13 + 1) % 90)
        .collect()
}

#[test]
fn one_request_generates_and_stops_at_length() {
    let mut engine = Engine::new(Fake::new(32, 4, 64, 8), [EOS]);
    let p = prompt(1, 5);
    let (r, log) = request(p.clone(), 6);
    engine.add(r);
    run(&mut engine);
    let want = expected(&p, 6);
    assert_eq!(tokens(&log), want);
    let reason = if want.last() == Some(&EOS) {
        FinishReason::Stop
    } else {
        FinishReason::Length
    };
    assert_eq!(finish(&log), Some(reason));
    assert_eq!(engine.stats().blocks_used, 0);
}

#[test]
fn long_prompts_are_chunked() {
    let fake = Fake::new(64, 4, 8, 4);
    let mut engine = Engine::new(fake, [EOS]);
    let p = prompt(2, 30);
    let (r, log) = request(p.clone(), 3);
    engine.add(r);
    run(&mut engine);
    assert_eq!(tokens(&log), expected(&p, 3));
    assert!(*engine.model().max_rows_seen.lock().unwrap() <= 8);
}

#[test]
fn many_requests_with_few_blocks_preempt_and_still_match() {
    // 14 blocks of 4 tokens; 10 requests of 6-17 prompt tokens + 20 generated cannot all fit.
    let mut engine = Engine::new(Fake::new(14, 4, 16, 6), [EOS]);
    let mut logs = Vec::new();
    for s in 0..10 {
        let p = prompt(s, 6 + s as usize);
        let (r, log) = request(p.clone(), 20);
        engine.add(r);
        logs.push((p, log));
    }
    run(&mut engine);
    for (p, log) in &logs {
        assert_eq!(tokens(log), expected(p, 20), "prompt {p:?}");
        assert!(finish(log).is_some());
    }
    let stats = engine.stats();
    assert!(stats.preemptions > 0, "the pool was meant to run out");
    assert_eq!(stats.blocks_used, 0);
    assert_eq!(stats.finished, 10);
}

#[test]
fn stop_tokens_min_tokens_and_ignore_eos() {
    let p = prompt(3, 4);
    let want = expected(&p, 10);
    let stop_at = want[2];
    let mut engine = Engine::new(Fake::new(32, 4, 64, 8), [EOS]);
    let (mut r, log) = request(p.clone(), 10);
    r.kind = RequestKind::Generate {
        params: SamplingParams::greedy(),
        max_tokens: 10,
        min_tokens: 0,
        stop_tokens: vec![stop_at],
        ignore_eos: false,
        logprobs: None,
    };
    engine.add(r);
    run(&mut engine);
    let first = want.iter().position(|&t| t == stop_at).unwrap();
    assert_eq!(tokens(&log), want[..=first]);
    assert_eq!(finish(&log), Some(FinishReason::Stop));

    // min_tokens keeps going past the stop token.
    let (mut r, log) = request(p, 10);
    r.kind = RequestKind::Generate {
        params: SamplingParams::greedy(),
        max_tokens: 10,
        min_tokens: first + 2,
        stop_tokens: vec![stop_at],
        ignore_eos: true,
        logprobs: None,
    };
    engine.add(r);
    run(&mut engine);
    let got = tokens(&log);
    assert!(got.len() > first + 1);
    // Before min_tokens the stop token is held back (vLLM), not emitted and passed over.
    assert!(!got[..first + 2].contains(&stop_at), "{got:?}");

    // EOS too, unless ignore_eos.
    let p = prompt(3, 4);
    let mut eos_engine = Engine::new(Fake::new(32, 4, 64, 8), [stop_at]);
    let (mut r, log) = request(p, 10);
    r.kind = RequestKind::Generate {
        params: SamplingParams::greedy(),
        max_tokens: 10,
        min_tokens: first + 2,
        stop_tokens: Vec::new(),
        ignore_eos: false,
        logprobs: None,
    };
    eos_engine.add(r);
    run(&mut eos_engine);
    let got = tokens(&log);
    assert!(!got[..first + 2].contains(&stop_at), "{got:?}");
}

#[test]
fn embeddings_and_aborts() {
    let mut engine = Engine::new(Fake::new(32, 4, 64, 8), [EOS]);
    let p = prompt(4, 9);
    let log: Log = Arc::default();
    let sink = log.clone();
    engine.add(Request {
        prompt: p.clone(),
        kind: RequestKind::Embed,
        constraint: None,
        images: Vec::new(),
        sink: Box::new(move |e| {
            sink.lock().unwrap().push(e);
            true
        }),
    });
    // A request whose client goes away after the first token.
    let gone: Log = Arc::default();
    let sink = gone.clone();
    let (mut r, _) = request(prompt(5, 3), 50);
    r.sink = Box::new(move |e| {
        sink.lock().unwrap().push(e);
        false
    });
    engine.add(r);
    run(&mut engine);
    let sum: u32 = p.iter().sum();
    assert_eq!(
        log.lock().unwrap()[0],
        Event::Embedding(vec![sum as f32, 0.0])
    );
    assert_eq!(finish(&log), Some(FinishReason::Done));
    assert_eq!(tokens(&gone).len(), 1);
    assert_eq!(engine.stats().blocks_used, 0);
}

#[test]
fn bad_requests_get_errors() {
    let mut engine = Engine::new(Fake::new(32, 4, 64, 8), [EOS]);
    for p in [vec![], vec![1; 64], vec![500]] {
        let (r, log) = request(p, 4);
        engine.add(r);
        assert!(matches!(
            log.lock().unwrap()[0],
            Event::Error(ErrorKind::Request, _)
        ));
    }
    assert!(!engine.has_work());
}

#[test]
fn handle_runs_requests_on_a_thread() {
    let handle = EngineHandle::spawn(Engine::new(Fake::new(32, 4, 64, 8), [EOS]));
    let mut logs = Vec::new();
    for s in 0..5 {
        let p = prompt(s, 5);
        let (r, log) = request(p.clone(), 8);
        handle.submit(r).unwrap();
        logs.push((p, log));
    }
    handle.shutdown();
    for (p, log) in logs {
        assert_eq!(tokens(&log), expected(&p, 8));
    }
}

#[test]
fn prefix_cache_reuses_blocks_and_keeps_outputs() {
    // Block size 4: a 21-token prompt has 5 full blocks before its last token.
    let mut engine = Engine::new(Fake::new(32, 4, 64, 8), [EOS]);
    let first = prompt(3, 21);
    let (r, log) = request(first.clone(), 6);
    engine.add(r);
    run(&mut engine);
    assert_eq!(tokens(&log), expected(&first, 6));
    assert_eq!(engine.stats().prefix_hits, 0);

    // The same prompt again: 20 tokens come from the cache.
    let (r, again) = request(first.clone(), 6);
    engine.add(r);
    run(&mut engine);
    assert_eq!(tokens(&again), expected(&first, 6));
    assert_eq!(engine.stats().prefix_hits, 20);

    // A prompt sharing the first 10 tokens: two full blocks (8 tokens) match.
    let mut other = first[..10].to_vec();
    other.extend(prompt(9, 7));
    let (r, log) = request(other.clone(), 6);
    engine.add(r);
    run(&mut engine);
    assert_eq!(tokens(&log), expected(&other, 6));
    assert_eq!(engine.stats().prefix_hits, 28);
    assert_eq!(
        engine.stats().blocks_used,
        0,
        "every block is back (idle cached blocks count as free)"
    );
}

#[test]
fn running_sequences_share_cached_blocks() {
    let mut engine = Engine::new(Fake::new(32, 4, 64, 8), [EOS]);
    let p = prompt(5, 17);
    let (r, a) = request(p.clone(), 20);
    engine.add(r);
    engine.step(); // the prompt is computed and its 4 full blocks registered
    let (r, b) = request(p.clone(), 20);
    engine.add(r);
    run(&mut engine);
    assert_eq!(tokens(&a), expected(&p, 20));
    assert_eq!(tokens(&b), expected(&p, 20));
    assert_eq!(engine.stats().prefix_hits, 16);
}

#[test]
fn prefix_cache_survives_eviction_pressure() {
    // 12 blocks of 4 and many different prompts: cached blocks get evicted and reused.
    let mut engine = Engine::new(Fake::new(12, 4, 32, 4), [EOS]);
    let mut logs = Vec::new();
    for round in 0..3 {
        for seed in 0..6u32 {
            let p = prompt(seed, 9 + seed as usize);
            let (r, log) = request(p.clone(), 5);
            engine.add(r);
            logs.push((p, log, round));
        }
        run(&mut engine);
    }
    for (p, log, round) in &logs {
        assert_eq!(tokens(log), expected(p, 5), "round {round}");
    }
    // The prompt that finished last is the newest in the LRU list: still cached.
    let last = logs.last().map(|l| l.0.clone()).unwrap_or_default();
    let before = engine.stats().prefix_hits;
    let (r, log) = request(last.clone(), 5);
    engine.add(r);
    run(&mut engine);
    assert_eq!(tokens(&log), expected(&last, 5));
    assert_eq!(
        engine.stats().prefix_hits - before,
        ((last.len() - 1) / 4 * 4) as u64
    );
}

#[test]
fn prefix_cache_can_be_off() {
    let mut engine = Engine::with_prefix_caching(Fake::new(32, 4, 64, 8), [EOS], false);
    let p = prompt(1, 21);
    for _ in 0..2 {
        let (r, log) = request(p.clone(), 4);
        engine.add(r);
        run(&mut engine);
        assert_eq!(tokens(&log), expected(&p, 4));
    }
    assert_eq!(engine.stats().prefix_hits, 0);
}

/// A model that is not causal (an encoder) gets whole prompts, never split and never from the
/// prefix cache, even when prompts share a prefix and the budget is tight.
#[test]
fn non_causal_models_get_whole_prompts() {
    let model = Fake {
        causal: false,
        ..Fake::new(64, 4, 12, 8)
    };
    let mut engine = Engine::new(model, [EOS]);
    let events = Arc::new(Mutex::new(Vec::new()));
    let prompts: Vec<Vec<u32>> = (0..5)
        .map(|i| vec![5, 6, 7, 8, 9, 10, 11, 20 + i])
        .collect();
    for (i, p) in prompts.iter().enumerate() {
        let sink = events.clone();
        engine.add(Request {
            prompt: p.clone(),
            kind: RequestKind::Embed,
            constraint: None,
            images: Vec::new(),
            sink: Box::new(move |e| {
                sink.lock().unwrap().push((i, e));
                true
            }),
        });
    }
    // Longer than a pass: refused up front.
    let sink = events.clone();
    engine.add(Request {
        prompt: vec![5; 13],
        kind: RequestKind::Embed,
        constraint: None,
        images: Vec::new(),
        sink: Box::new(move |e| {
            sink.lock().unwrap().push((99, e));
            true
        }),
    });
    while engine.step() > 0 {}
    let events = events.lock().unwrap();
    for i in 0..5 {
        assert!(
            events
                .iter()
                .any(|(j, e)| *j == i && matches!(e, Event::Embedding(_))),
            "prompt {i}"
        );
    }
    assert!(
        events
            .iter()
            .any(|(j, e)| *j == 99 && matches!(e, Event::Error(..)))
    );
    assert_eq!(engine.stats().prefix_hits, 0);
}

#[test]
fn recurrent_models_hold_a_state_slot_and_skip_the_prefix_cache() {
    let model = Fake {
        recurrent: true,
        ..Fake::new(14, 4, 16, 6)
    };
    let mut engine = Engine::new(model, [EOS]);
    let mut logs = Vec::new();
    // Shared prefixes (cache hits on a causal model) and preemptions from the small pool.
    for s in 0..10 {
        let mut p = prompt(1, 8);
        p.extend(prompt(s, 1 + s as usize));
        let (r, log) = request(p.clone(), 20);
        engine.add(r);
        logs.push((p, log));
    }
    run(&mut engine);
    for (p, log) in &logs {
        assert_eq!(tokens(log), expected(p, 20), "prompt {p:?}");
    }
    let stats = engine.stats();
    assert!(stats.preemptions > 0);
    assert_eq!(stats.prefix_hits, 0);
    assert_eq!(stats.finished, 10);
}

/// A fake whose GPU is gone: every forward fails and `device_lost` says so.
struct Lost(Fake);

impl Model for Lost {
    fn forward(&self, _batch: &Batch) -> Result<BatchOutput, String> {
        Err("gpu: device lost".into())
    }
    fn num_blocks(&self) -> u32 {
        self.0.blocks
    }
    fn block_size(&self) -> u32 {
        self.0.block_size
    }
    fn max_model_len(&self) -> u32 {
        self.0.max_len
    }
    fn max_batch_tokens(&self) -> u32 {
        self.0.batch_tokens
    }
    fn max_seqs(&self) -> u32 {
        self.0.seqs
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn hidden_size(&self) -> usize {
        2
    }
    fn device_lost(&self) -> bool {
        true
    }
}

#[test]
fn a_lost_device_fails_everything_and_stops_the_engine() {
    let mut engine = Engine::new(Lost(Fake::new(32, 4, 4, 1)), [EOS]);
    let (a, log_a) = request(prompt(4, 1), 5);
    let (b, log_b) = request(prompt(4, 2), 5);
    engine.add(a);
    engine.add(b);
    engine.step();
    assert!(engine.fatal().is_some());
    assert!(!engine.has_work());
    for log in [&log_a, &log_b] {
        assert!(
            log.lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, Event::Error(ErrorKind::Unavailable, _)))
        );
    }
    // New requests are refused at once.
    let (c, log_c) = request(prompt(4, 3), 5);
    engine.add(c);
    assert!(matches!(
        log_c.lock().unwrap()[..],
        [Event::Error(ErrorKind::Unavailable, _)]
    ));

    // On a handle, the hook runs and the thread stops.
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = EngineHandle::spawn_with(
        Engine::new(Lost(Fake::new(32, 4, 4, 1)), [EOS]),
        HandleOptions {
            max_pending: 0,
            on_fatal: Some(Box::new(move |why| tx.send(why.to_string()).unwrap())),
        },
    );
    let (r, _log) = request(prompt(4, 1), 5);
    handle.submit(r).unwrap();
    assert!(
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .contains("device lost")
    );
    for _ in 0..500 {
        if handle.stopped() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(handle.stopped());
    assert_eq!(handle.pending(), 0);
    // A submit after the stop fails and leaves nothing counted.
    let (r, _log) = request(prompt(4, 2), 5);
    assert!(handle.submit(r).is_err());
    assert_eq!(handle.pending(), 0);
}

#[test]
fn the_handle_caps_pending_requests() {
    let handle = EngineHandle::spawn_with(
        Engine::new(Fake::new(64, 4, 64, 8), [EOS]),
        HandleOptions {
            max_pending: 2,
            on_fatal: None,
        },
    );
    // Sinks wait on a gate, so both requests stay pending until it opens.
    let gate = Arc::new(Mutex::new(()));
    let held = gate.lock().unwrap();
    let mut logs = Vec::new();
    for i in 0..2 {
        let (mut r, log) = request(prompt(4, i + 1), 3);
        let (inner, g) = (log.clone(), gate.clone());
        r.sink = Box::new(move |e| {
            drop(g.lock().unwrap());
            inner.lock().unwrap().push(e);
            true
        });
        handle.submit(r).unwrap();
        logs.push(log);
    }
    assert_eq!(handle.pending(), 2);
    assert!(!handle.has_room(1));
    assert!(handle.has_room(0));
    drop(held);
    for _ in 0..500 {
        if handle.pending() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(handle.pending(), 0);
    assert!(handle.has_room(2));
    for log in &logs {
        assert!(matches!(
            log.lock().unwrap().last(),
            Some(Event::Finished(_))
        ));
    }
}

/// A request that could grow past the whole KV pool is refused up front (it would otherwise
/// wait forever for a block once nothing is left to preempt).
#[test]
fn requests_longer_than_the_pool_are_refused() {
    // 8 blocks of 4 = 32 tokens, below max_len 64.
    let mut engine = Engine::new(Fake::new(8, 4, 64, 8), [EOS]);
    let (r, log) = request(prompt(1, 10), 40);
    engine.add(r);
    let first = log.lock().unwrap()[0].clone();
    assert!(
        matches!(&first, Event::Error(ErrorKind::Request, m) if m.contains("KV blocks")),
        "{first:?}"
    );
    let (r, log) = request(prompt(1, 10), 10);
    engine.add(r);
    run(&mut engine);
    assert_eq!(finish(&log), Some(FinishReason::Length));
}

#[derive(Debug)]
struct Panics;

impl bellows_engine::Constraint for Panics {
    fn allows(&self, _: u32) -> bool {
        panic!("constraint bug (expected by the test)")
    }
    fn advance(&mut self, _: u32) {}
}

/// A panic in sampling (here a constraint) fails that sequence with an internal error instead
/// of leaving it scheduled without a token.
#[test]
fn a_panicking_sampler_fails_its_sequence() {
    let mut engine = Engine::new(Fake::new(32, 4, 64, 8), [EOS]);
    let (mut r, log) = request(prompt(2, 5), 4);
    r.constraint = Some(Box::new(Panics));
    engine.add(r);
    run(&mut engine);
    let events = log.lock().unwrap();
    assert!(
        matches!(events.last(), Some(Event::Error(ErrorKind::Internal, _))),
        "{events:?}"
    );
}

fn generate(
    prompt: Vec<u32>,
    max_tokens: usize,
    params: SamplingParams,
    logprobs: Option<usize>,
) -> (Request, Log) {
    let (mut r, log) = request(prompt, max_tokens);
    r.kind = RequestKind::Generate {
        params,
        max_tokens,
        min_tokens: 0,
        stop_tokens: vec![],
        ignore_eos: true,
        logprobs,
    };
    (r, log)
}

/// Each token is preceded by its `Logprob`: the fake's logits are 1 at the chosen token and 0
/// elsewhere, so its log-probability is `1 - ln(e + 96)` and the runner-up (ties: lowest id) has
/// `-ln(e + 96)`.
#[test]
fn logprobs_come_before_their_tokens() {
    let mut engine = Engine::new(Fake::new(64, 4, 32, 4), vec![EOS]);
    let p = prompt(3, 9);
    let (r, log) = generate(p.clone(), 5, SamplingParams::greedy(), Some(2));
    engine.add(r);
    run(&mut engine);
    let events = log.lock().unwrap().clone();
    let lse = (std::f64::consts::E + 96.0).ln();
    let want = expected(&p, 5);
    let mut n = 0;
    for pair in events.windows(2) {
        if let [Event::Logprob(lp), Event::Token(t)] = pair {
            assert_eq!(lp.token, *t);
            assert!((f64::from(lp.logprob) - (1.0 - lse)).abs() < 1e-5);
            assert_eq!(lp.top.len(), 2);
            assert_eq!(lp.top[0].0, *t);
            assert_eq!(
                lp.top[1].0,
                u32::from(*t == 0),
                "runner-up: the lowest other id"
            );
            assert!((f64::from(lp.top[1].1) + lse).abs() < 1e-5);
            n += 1;
        }
    }
    assert_eq!(n, 5);
    assert_eq!(tokens(&log), want);
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::Logprob(_)))
            .count(),
        5
    );
}

/// Penalties reach the sampler with the prompt and the generated tokens as "seen": a presence
/// penalty of 2 turns every seen token's 1 or 0 into -1 or -2, so greedy takes the model's
/// token only if unseen, else the lowest unseen id.
#[test]
fn presence_penalty_counts_prompt_and_output() {
    let mut engine = Engine::new(Fake::new(64, 4, 32, 4), vec![EOS]);
    // Sum 10: the model's first token, 10, is already in the prompt.
    let p = vec![10, 0];
    let params = SamplingParams {
        presence_penalty: 2.0,
        ..SamplingParams::greedy()
    };
    let (r, log) = generate(p.clone(), 8, params, None);
    engine.add(r);
    run(&mut engine);
    let mut seen = p.clone();
    let mut want = Vec::new();
    for _ in 0..8 {
        let target = (seen.iter().map(|&t| u64::from(t)).sum::<u64>() % VOCAB as u64) as u32;
        let next = if seen.contains(&target) {
            (0..VOCAB as u32).find(|t| !seen.contains(t)).unwrap()
        } else {
            target
        };
        want.push(next);
        seen.push(next);
    }
    assert_eq!(tokens(&log), want);
    assert_ne!(want, expected(&p, 8), "the penalty must change something");
}

/// A model with an image prompt: records the image embeddings and 3D positions it is given.
struct WithImage {
    inner: Fake,
    /// (position, embedding) per row that got one, and (position, rope3) per row.
    embeds: Mutex<Vec<(u32, Vec<f32>)>>,
    rope3: Mutex<Vec<(u32, [u32; 3])>>,
}

impl Model for WithImage {
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String> {
        if !batch.rope3.is_empty() {
            assert_eq!(batch.rope3.len(), batch.rows.len());
            self.rope3.lock().unwrap().extend(
                batch
                    .rows
                    .iter()
                    .zip(&batch.rope3)
                    .map(|(r, p)| (r.position, *p)),
            );
        }
        for (first, values) in &batch.embeds {
            for (k, chunk) in values.chunks(2).enumerate() {
                let row = &batch.rows[*first as usize + k];
                self.embeds
                    .lock()
                    .unwrap()
                    .push((row.position, chunk.to_vec()));
            }
        }
        self.inner.forward(batch)
    }
    fn prepare_images(
        &self,
        prompt: &[u32],
        images: &[bellows_model::vision::VisionInput],
    ) -> Result<bellows_model::vision::ImagePrompt, String> {
        assert_eq!(images.len(), 1);
        // Rows 3..8 are the image; text positions are (p, p+100, p+200), then p + 5 after the prompt.
        let embeds = vec![(
            3,
            (3..8)
                .flat_map(|p| [p as f32 * 10.0, p as f32 * 10.0 + 1.0])
                .collect(),
        )];
        let positions = (0..prompt.len() as u32)
            .map(|p| [p, p + 100, p + 200])
            .collect();
        Ok(bellows_model::vision::ImagePrompt {
            embeds,
            positions,
            delta: 5,
        })
    }
    fn num_blocks(&self) -> u32 {
        self.inner.blocks
    }
    fn block_size(&self) -> u32 {
        self.inner.block_size
    }
    fn max_model_len(&self) -> u32 {
        self.inner.max_len
    }
    fn max_batch_tokens(&self) -> u32 {
        self.inner.batch_tokens
    }
    fn max_seqs(&self) -> u32 {
        self.inner.seqs
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn hidden_size(&self) -> usize {
        2
    }
}

/// Image embeddings land on their rows even when the prompt is cut into chunks (4 rows per
/// pass here, so the image spans two), each once; every row gets its 3D position, and generated
/// tokens continue at `p + delta`.
#[test]
fn image_embeddings_follow_prefill_chunks() {
    let model = WithImage {
        inner: Fake::new(64, 4, 4, 2),
        embeds: Mutex::default(),
        rope3: Mutex::default(),
    };
    let mut engine = Engine::new(model, vec![EOS]);
    let p = prompt(2, 11);
    let (mut r, log) = generate(p.clone(), 3, SamplingParams::greedy(), None);
    r.images = vec![bellows_model::vision::VisionInput {
        patches: vec![0.0; 4],
        grid: [1, 2, 2],
    }];
    engine.add(r);
    run(&mut engine);
    assert_eq!(tokens(&log), expected(&p, 3));
    let model = engine.model();
    let mut embeds = model.embeds.lock().unwrap().clone();
    embeds.sort_by_key(|e| e.0);
    let want: Vec<(u32, Vec<f32>)> = (3..8)
        .map(|p| (p, vec![p as f32 * 10.0, p as f32 * 10.0 + 1.0]))
        .collect();
    assert_eq!(embeds, want);
    let rope3 = model.rope3.lock().unwrap().clone();
    // 11 prompt rows, then the 2 generated tokens that are fed back.
    assert_eq!(rope3.len(), 13);
    for (pos, r3) in rope3 {
        let want = if pos < 11 {
            [pos, pos + 100, pos + 200]
        } else {
            [pos + 5; 3]
        };
        assert_eq!(r3, want, "position {pos}");
    }
}

/// A text-only model refuses images as a request error.
#[test]
fn images_for_a_text_model_are_a_request_error() {
    let mut engine = Engine::new(Fake::new(64, 4, 32, 4), vec![EOS]);
    let (mut r, log) = request(prompt(0, 5), 2);
    r.images = vec![bellows_model::vision::VisionInput {
        patches: vec![0.0; 4],
        grid: [1, 2, 2],
    }];
    engine.add(r);
    run(&mut engine);
    assert!(
        matches!(&log.lock().unwrap()[..], [Event::Error(ErrorKind::Request, m)] if m.contains("takes no images"))
    );
}

/// A fake whose first forward fails without losing the device.
struct FailsOnce(Fake, Mutex<bool>);

impl Model for FailsOnce {
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String> {
        if std::mem::replace(&mut *self.1.lock().unwrap(), false) {
            return Err("out of memory".into());
        }
        self.0.forward(batch)
    }
    fn num_blocks(&self) -> u32 {
        self.0.blocks
    }
    fn block_size(&self) -> u32 {
        self.0.block_size
    }
    fn max_model_len(&self) -> u32 {
        self.0.max_len
    }
    fn max_batch_tokens(&self) -> u32 {
        self.0.batch_tokens
    }
    fn max_seqs(&self) -> u32 {
        self.0.seqs
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn hidden_size(&self) -> usize {
        2
    }
}

/// A failed forward pass without a lost device fails only the sequences in that pass, as an
/// internal error; the engine keeps serving.
#[test]
fn a_forward_error_fails_its_batch_and_the_engine_goes_on() {
    let mut engine = Engine::new(
        FailsOnce(Fake::new(64, 4, 32, 4), Mutex::new(true)),
        vec![EOS],
    );
    let (a, log_a) = request(prompt(1, 5), 3);
    engine.add(a);
    run(&mut engine);
    assert!(
        matches!(&log_a.lock().unwrap()[..], [Event::Error(ErrorKind::Internal, m)] if m == "forward pass failed: out of memory")
    );
    let p = prompt(2, 5);
    let (b, log_b) = request(p.clone(), 3);
    engine.add(b);
    run(&mut engine);
    assert_eq!(tokens(&log_b), expected(&p, 3));
    assert_eq!(finish(&log_b), Some(FinishReason::Length));
}

/// Drafts what the fake model will produce, wrong at every position divisible by `wrong` (never
/// with 0; always with 1).
#[derive(Debug)]
struct Oracle {
    wrong: usize,
}

impl Drafter for Oracle {
    fn draft(&self, tokens: &[u32], max: usize) -> Vec<u32> {
        let mut t = tokens.to_vec();
        let mut out = Vec::new();
        while out.len() < max {
            let next = (t.iter().map(|&x| u64::from(x)).sum::<u64>() % VOCAB as u64) as u32;
            let guess = if self.wrong > 0 && t.len().is_multiple_of(self.wrong) {
                (next + 1) % VOCAB as u32
            } else {
                next
            };
            out.push(guess);
            t.push(guess);
        }
        out
    }
}

/// Prompts whose output ends with EOS before `max_tokens`, and some that do not.
fn mixed_prompts(max_tokens: usize) -> Vec<Vec<u32>> {
    let mut stopping: Vec<Vec<u32>> = (0..400)
        .map(|s| prompt(s, 3 + s as usize % 9))
        .filter(|p| expected(p, max_tokens).len() < max_tokens)
        .take(3)
        .collect();
    assert_eq!(stopping.len(), 3, "no prompt reaches EOS");
    stopping.extend((0..4).map(|s| prompt(s + 50, 4 + s as usize)));
    stopping
}

#[test]
fn drafts_change_nothing_in_the_output() {
    for recurrent in [false, true] {
        for wrong in [0, 1, 3] {
            let model = Fake {
                recurrent,
                drafts: (4, 2),
                ..Fake::new(40, 4, 24, 4)
            };
            let mut engine = Engine::new(model, [EOS]);
            assert_eq!(engine.speculate(Box::new(Oracle { wrong }), 6), 4);
            let mut logs = Vec::new();
            for p in mixed_prompts(24) {
                let (r, log) = request(p.clone(), 24);
                engine.add(r);
                logs.push((p, log));
            }
            run(&mut engine);
            let case = format!("recurrent {recurrent}, wrong {wrong}");
            for (p, log) in &logs {
                assert_eq!(tokens(log), expected(p, 24), "{case}: prompt {p:?}");
            }
            let st = engine.stats();
            assert!(st.draft_tokens > 0, "{case}");
            match wrong {
                // All but the drafts past an EOS (3 prompts stop, at most 4 drafts each).
                0 => assert!(st.accepted_tokens + 12 >= st.draft_tokens, "{case}: {st:?}"),
                1 => assert_eq!(st.accepted_tokens, 0, "{case}"),
                _ => assert!(
                    st.accepted_tokens > 0 && st.accepted_tokens < st.draft_tokens,
                    "{case}"
                ),
            }
            assert_eq!(st.blocks_used, 0, "{case}");
        }
    }
}

#[test]
fn good_drafts_save_passes() {
    let steps = |drafts: bool| {
        let model = Fake {
            recurrent: true,
            drafts: (4, 1),
            ..Fake::new(40, 4, 24, 1)
        };
        let mut engine = Engine::new(model, [EOS]);
        if drafts {
            engine.speculate(Box::new(Oracle { wrong: 0 }), 4);
        }
        let p = (0..1000)
            .map(|s| prompt(s, 6))
            .find(|p| expected(p, 24).len() == 24)
            .unwrap();
        let (r, log) = request(p.clone(), 24);
        engine.add(r);
        run(&mut engine);
        assert_eq!(tokens(&log), expected(&p, 24));
        engine.stats().steps
    };
    let (plain, drafted) = (steps(false), steps(true));
    // One prompt pass, then 5 tokens a pass instead of 1.
    assert!(
        drafted * 3 < plain,
        "{drafted} passes with drafts, {plain} without"
    );
}

#[test]
fn a_model_without_draft_rows_turns_speculation_off() {
    let mut engine = Engine::new(Fake::new(32, 4, 64, 8), [EOS]);
    assert_eq!(engine.speculate(Box::new(Oracle { wrong: 0 }), 4), 0);
    let p = prompt(2, 5);
    let (r, log) = request(p.clone(), 10);
    engine.add(r);
    run(&mut engine);
    assert_eq!(tokens(&log), expected(&p, 10));
    assert_eq!(engine.stats().draft_tokens, 0);
}

/// Right drafts after an even number of tokens, none after an odd one.
#[derive(Debug)]
struct EvenOnly;

impl Drafter for EvenOnly {
    fn draft(&self, tokens: &[u32], max: usize) -> Vec<u32> {
        if tokens.len().is_multiple_of(2) {
            Oracle { wrong: 0 }.draft(tokens, max)
        } else {
            Vec::new()
        }
    }
}

#[test]
fn mtp_drafts_change_nothing_and_feed_every_position() {
    for (recurrent, lookup) in [(false, false), (true, false), (true, true)] {
        for wrong in [0, 1, 3] {
            let model = Fake {
                recurrent,
                drafts: (3, 2),
                mtp: Some(wrong),
                ..Fake::new(40, 4, 24, 4)
            };
            let mut engine = Engine::new(model, [EOS]);
            let first = lookup.then(|| (Box::new(EvenOnly) as Box<dyn Drafter>, 3));
            assert_eq!(engine.speculate_mtp(5, 0.0, first), 3);
            let mut logs = Vec::new();
            for p in mixed_prompts(24) {
                let (r, log) = request(p.clone(), 24);
                engine.add(r);
                logs.push((p, log));
            }
            run(&mut engine);
            let case = format!("recurrent {recurrent}, lookup {lookup}, wrong {wrong}");
            for (p, log) in &logs {
                assert_eq!(tokens(log), expected(p, 24), "{case}: prompt {p:?}");
            }
            let st = engine.stats();
            assert!(st.draft_tokens > 0, "{case}");
            match wrong {
                // Lookup drafts are right: a wrong head still gets some accepted.
                1 if lookup => assert!(
                    st.accepted_tokens > 0 && st.accepted_tokens < st.draft_tokens,
                    "{case}"
                ),
                0 => assert!(st.accepted_tokens + 9 >= st.draft_tokens, "{case}: {st:?}"),
                1 => assert_eq!(st.accepted_tokens, 0, "{case}"),
                _ => assert!(
                    st.accepted_tokens > 0 && st.accepted_tokens < st.draft_tokens,
                    "{case}"
                ),
            }
            assert_eq!(st.blocks_used, 0, "{case}");
        }
    }
}

#[test]
fn mtp_needs_a_head() {
    let mut engine = Engine::new(
        Fake {
            drafts: (3, 1),
            ..Fake::new(32, 4, 64, 8)
        },
        [EOS],
    );
    assert_eq!(engine.speculate_mtp(3, 0.0, None), 0);
}
