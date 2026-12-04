//! Times the CPU matmul on Qwen3-0.6B shapes: weight streaming at one row (decode, GB/s) and
//! arithmetic at many rows (prefill, GFLOP/s).
//!
//! `cargo run --release -p bellows-core --example cpu_matmul_bench [threads]`

use bellows_core::cpu::{Matrix, Pool, matmul};
use std::time::Instant;

fn main() {
    let threads = std::env::args()
        .nth(1)
        .and_then(|t| t.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, std::num::NonZero::get));
    let pool = Pool::new(threads);
    println!("threads {threads}, fma: {}", cfg!(target_feature = "fma"));
    for &(name, n, k) in &[
        ("qkv", 4096, 1024),
        ("gate_up", 6144, 1024),
        ("down", 1024, 3072),
    ] {
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i % 97) as f32 - 48.0) / 100.0)
            .collect();
        let mat = Matrix::from_f32(&w, n, k, None);
        for &m in &[1usize, 8, 512, 2048] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) / 10.0).collect();
            let iters = if m >= 512 { 10 } else { 200 };
            let _ = matmul(&pool, x.clone(), m, &mat);
            let t = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(matmul(&pool, x.clone(), m, &mat));
            }
            let s = t.elapsed().as_secs_f64() / f64::from(iters);
            let gflops = 2.0 * (m * n * k) as f64 / s / 1e9;
            let gbs = (n * k * 2) as f64 / s / 1e9;
            println!(
                "{name:8} m={m:4}: {:8.1} us  {gflops:8.1} GFLOP/s  {gbs:6.1} GB/s weights",
                s * 1e6
            );
        }
    }
}
