//! Times the MTP head: after a prefill of `context` tokens, alternates one decode pass and one
//! `mtp_draft` of `drafts` tokens, `reps` times; prints wall time per call and, with profiling,
//! GPU time per kernel of the drafting calls.
//! `cargo run --release -p bellows-model --example mtp_bench -- <model> [context] [drafts] [reps]`

use std::time::{Duration, Instant};

use bellows_model::dense::{Batch, DenseModel, ModelOptions, MtpSeq, Output, Row};
use bellows_vk::Context;

#[allow(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model = args
        .get(1)
        .ok_or("usage: mtp_bench <model> [context] [drafts] [reps]")?;
    let arg = |i: usize, d: usize| args.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (context, drafts, reps) = (arg(2, 2000), arg(3, 3), arg(4, 40));
    let dir = bellows_model::resolve(model)?;
    let ctx = Context::new(None)?;
    let options = ModelOptions {
        max_model_len: 8192,
        max_batch_tokens: 2048,
        max_seqs: 1,
        block_size: 16,
        kv_blocks: Some(8192 / 16),
        vision: false,
        mtp: true,
        ..ModelOptions::default()
    };
    let m = DenseModel::load(&ctx, &dir, options)?;
    let table: Vec<u32> = (0..512).collect();
    let vocab = m.vocab_size() as u32;
    let tokens: Vec<u32> = (0..context as u32)
        .map(|i| (i * 7919 + 13) % vocab.min(50_000))
        .collect();
    let forward = |rows: Vec<Row>| -> Result<u32, Box<dyn std::error::Error>> {
        let n = rows.len() as u32;
        let batch = Batch {
            outputs: vec![(n - 1, Output::Logits)],
            rows,
            tables: vec![table.clone()],
            states: vec![0],
            keep_hidden: true,
            ..Batch::default()
        };
        Ok(bellows_core::ops::argmax(&m.forward(&batch)?.logits) as u32)
    };
    let mut seq = tokens.clone();
    for from in (0..context).step_by(2048) {
        let to = (from + 2048).min(context);
        let rows = (from..to)
            .map(|p| Row {
                token: seq[p],
                position: p as u32,
                seq: 0,
            })
            .collect();
        let t = forward(rows)?;
        let next: Vec<u32> = if to == context {
            seq[from + 1..to].iter().copied().chain([t]).collect()
        } else {
            seq[from + 1..=to].to_vec()
        };
        if to == context {
            seq.push(t);
        }
        m.mtp_draft(
            &[MtpSeq {
                first_row: 0,
                next,
                position: from as u32,
                table: table.clone(),
                drafts: 0,
            }],
            0.0,
        )?;
    }
    let (mut fwd, mut draft) = (Duration::ZERO, Duration::ZERO);
    let profile = std::env::var_os("PROFILE").is_some();
    for i in 0..reps {
        if profile && i == 2 {
            ctx.set_profiling(true)?;
            let _ = ctx.take_profile();
        }
        let p = seq.len() - 1;
        let t0 = Instant::now();
        let t = forward(vec![Row {
            token: seq[p],
            position: p as u32,
            seq: 0,
        }])?;
        let t1 = Instant::now();
        seq.push(t);
        m.mtp_draft(
            &[MtpSeq {
                first_row: 0,
                next: vec![t],
                position: p as u32,
                table: table.clone(),
                drafts: drafts as u32,
            }],
            0.0,
        )?;
        if i >= 2 {
            fwd += t1 - t0;
            draft += t1.elapsed();
        }
    }
    let n = (reps - 2) as f64;
    println!(
        "decode pass {:.2} ms, mtp_draft({drafts}) {:.2} ms",
        fwd.as_secs_f64() * 1e3 / n,
        draft.as_secs_f64() * 1e3 / n
    );
    if profile {
        let kernels = ctx.take_profile();
        let gpu: f64 = kernels.iter().map(|k| k.total.as_secs_f64()).sum();
        println!("GPU {:.2} ms per decode + draft", gpu * 1e3 / n);
        for k in kernels.iter().take(16) {
            println!(
                "  {:<20} {:>8.3} ms/iter {:>6} calls/iter",
                k.name,
                k.total.as_secs_f64() * 1e3 / n,
                k.count as f64 / n
            );
        }
    }
    Ok(())
}
