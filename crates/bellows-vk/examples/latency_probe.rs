//! Measures how long tiny GPU submissions wait, as a desktop client sees it: a 4 KiB fill on
//! the graphics queue at the driver's default priority, every 4 ms, for `SECONDS` (default 20).
//! Run it while bellows works to see what bellows does to the desktop's GPU latency.
//!
//! `cargo run --release -p bellows-vk --example latency_probe [SECONDS]`
use bellows_vk::{Context, ContextOptions, MemoryKind, Priority, QueueKind};
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let seconds: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let ctx = Context::with_options(ContextOptions {
        priority: Priority::Medium,
        queue: QueueKind::Graphics,
        ..ContextOptions::default()
    })?;
    let info = ctx.info();
    eprintln!(
        "probe: {} queue family {} (compute only: {})",
        info.name, info.queue_family, info.compute_only_queue
    );
    let buf = ctx.buffer(4096, MemoryKind::Device)?;
    let mut waits = Vec::new();
    let end = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < end {
        let t = Instant::now();
        let mut rec = ctx.record()?;
        rec.fill(buf.slice(0, 4096)?, waits.len() as u32)?;
        rec.submit()?;
        waits.push(t.elapsed());
        std::thread::sleep(Duration::from_millis(4));
    }
    waits.sort();
    // Percentile `pct` of the waits, in ms.
    let at = |pct: usize| waits[(waits.len() - 1) * pct / 100].as_secs_f64() * 1e3;
    let over = |ms: f64| waits.iter().filter(|w| w.as_secs_f64() * 1e3 > ms).count();
    println!(
        "submissions {}  p50 {:.2} ms  p99 {:.2} ms  max {:.1} ms  over 16.7 ms: {}  over 100 ms: {}",
        waits.len(),
        at(50),
        at(99),
        at(100),
        over(16.7),
        over(100.0)
    );
    Ok(())
}
