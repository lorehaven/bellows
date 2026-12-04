---
title: "API: cpu"
parent: bellows-core
grand_parent: Crates
nav_order: 4
---

Module `bellows_core::cpu` (`crates/bellows-core/src/cpu.rs`): the fast CPU kernels behind `--device cpu`. Unlike [`ops`](api-ops.md), which is the slow, obviously correct reference, these are for serving. Two paths for the matrix product:

* **AVX-512 BF16** (private module `cpu_bf16`, `src/cpu_bf16.rs`), used when the CPU has `avx512f`, `avx512bw` and `avx512bf16` (Zen 4/5, Sapphire Rapids and later): `vdpbf16ps` multiplies bf16 pairs into f32 sums, about 1.7x the f32 FMA rate per core. Inputs are rounded to bf16, as vLLM's CPU backend does. It is entered through the crate's one `unsafe` call (below). `BELLOWS_CPU_BF16=0` turns it off.
* **f32**, everywhere else: plain loops shaped so LLVM vectorises them for the build's target CPU (`-C target-cpu`), with bf16 weights widened to f32.

## `Pool`

A fixed set of worker threads that live as long as the pool.

* `Pool::new(threads) -> Pool`: `threads` counts the caller, so `threads - 1` workers are spawned (at least 1 thread).
* `threads(&self) -> usize`.
* `map<T, F>(&self, tasks: usize, f: F) -> Vec<T>` where `F: Fn(usize) -> T + Send + Sync + 'static`, `T: Send + 'static`: runs `f(0..tasks)` on the workers and the calling thread, which take task indices from a shared counter, and returns the results in task order. Closures must own their data (`Arc`), as the workers outlive the call.

## Vector helpers

`fma(a, b, c)` (fused when the build has FMA), `bf16(bits) -> f32`, `dot(a, b)`, `dot_bf16(a, bits)`, `axpy(acc, w, v)` (`acc += w * v`), `axpy_bf16`. Each works in 16-lane accumulators and handles any length.

## `Matrix`

A weight matrix `[n, k]`, with an optional f32 bias of `n` values. It holds the rows as bf16 (`data: Arc<[u16]>`, for lookups and the f32 kernels) and/or the weight packed for the BF16 kernel (32-value bf16 vectors, the four rows of each quad interleaved so a 4 x 4 tile reads two contiguous streams).

* `Matrix::from_f32(values, n, k, bias)`: a linear layer. On a BF16 CPU only the packed form is kept (`data` is empty, so the weight is not held twice); elsewhere the rows.
* `Matrix::table_f32(values, n, k)`: a table that is looked up and multiplied (a tied embedding): rows, and packed on a BF16 CPU.
* `Matrix::lookup_f32(values, n, k)`: a table only looked up (an encoder's word embeddings): rows, never packed.
* `is_packed(&self)`, `row_f32(&self, i)` (row `i` as f32; panics on a matrix kept only packed), `bytes(&self)` (both forms and the bias).

## `matmul(pool, x: Vec<f32>, m, w: &Matrix) -> Vec<f32>`

`y[m, n] = x[m, k] · wᵀ (+ bias)`.

**BF16 path** (packed matrices): `x` is packed (rounded to bf16; large inputs on scoped threads), then pool tasks of (256 rows of `x`, up to 256 weight rows): a task's rows stay in L2 while its weight rows pass through L1 four at a time, in 4 x 4 register tiles of `vdpbf16ps` over blocks of 1024 values of `k`. The weight is therefore read from L3 once per 256 rows (64-row blocks read it 32 times for a 2048-row prefill and ran slower than 512 rows). Weight chunks shrink so every thread has about three tasks. The tiles are gathered into `y`, on scoped threads for large outputs (on one thread the gather cost more than the arithmetic).

**f32 path**: The work is split into tasks of weight-row chunks (multiples of 8) by blocks of 64 rows of `x`. With fewer than 4 rows each output is a `dot_bf16` (decode: bound by reading the weights). Otherwise 4 weight rows are converted to f32 once per task and multiplied with 4 rows of `x` at a time in a 4 x 4 register tile over 256-column blocks (`TILE_K`), then 64-column blocks, then the rest.

The fixed block length matters: with a run-time length LLVM spilled the 16 accumulators to the stack after every step (80 instead of 150-200 GFLOP/s per core). On a Ryzen 9 9950X the tile reaches about 155 GFLOP/s per thread with `x86-64-v4`, about 1.1 TFLOP/s on 16 threads; `x86-64-v3` about 0.75 TFLOP/s.

## `exp`, `silu`, `gelu`

f32 versions without library calls, so loops over them vectorise (the library `expf` is a call per value, and `ops::gelu` works in f64):

* `exp(x)`: Cody and Waite's reduction (`n = round(x / ln 2)`, `r = x - n ln 2` with `ln 2` split in two so `r` stays exact), a degree-6 Taylor polynomial for `e^r`, and `2^n` added to the exponent bits. Relative error below 5e-7. Inputs are clamped to `[-86, 88]`, where the exponent stays in normal numbers: never 0 or infinite.
* `silu(x) = x / (1 + exp(-x))`.
* `gelu(x)`: the exact (erf) GELU with Abramowitz and Stegun's 7.1.26 for `erf` (absolute error below 1.5e-7).

The tests compare them with the f64 library functions over `[-100, 100]`.

## `gemm_t(x, m, w, n, k) -> Vec<f32>`

`y[m, n] = x[m, k] · w[n, k]ᵀ` in f32 on the calling thread, with the same tile: the small products inside one attention task.

## `split(len, parts) -> Vec<(usize, usize)>`

`0..len` cut into at most `parts` contiguous, nearly equal spans (none empty; one empty span when `len` is 0).

## The one `unsafe` call

`bellows-core` denies `unsafe_code` and allows it on one private function, `cpu_bf16::call`, with one `unsafe` block. Nothing else in the crate is `unsafe` (no raw pointers, `transmute`, FFI or `unsafe impl`).

**What is unsafe.** The kernels use instructions only some x86-64 CPUs have, so they are compiled with `#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]`, which lets the compiler use those instructions anywhere in them. Running such a function on a CPU without the instructions is undefined behaviour (in practice `SIGILL`, an illegal instruction), so Rust makes calling it `unsafe` from code without the features: the caller has to prove the CPU has them. That is the whole obligation. The kernels themselves are safe Rust: inside a `#[target_feature]` function the intrinsics of those features need no `unsafe`, and memory is only reached through slices and `Vec`s with bounds checks.

**Why it is sound.** `call` asserts `available()` and only then calls `run`, the single `#[target_feature]` entry. `available()` runs `is_x86_feature_detected!` for the same three features, which checks CPUID and that the operating system saves the AVX-512 registers (XCR0), so it is false in a VM or kernel that has them off. The answer is cached in a `OnceLock` (the CPU does not change under a running process). When it is false the `assert!` panics before the `unsafe` block, so a caller that forgot to check gets a panic, never an illegal instruction. `BELLOWS_CPU_BF16=0` can only turn the path off.

**Why one call.** Every entry into feature code (zeroing a packed buffer, packing rows, one tile of a product) is a `Job` passed to `call`, so there is one block to audit rather than one per kernel. The public entry points (`pack`, `matmul_tile`, used by `matmul` and `Matrix`) are safe functions that check shapes, ranges and output sizes first.

**What would break it.** Enabling a feature in `run` that `available` does not check; calling another `#[target_feature]` function from outside `run`'s call tree (the compiler refuses that without `unsafe`, and the lints deny new `unsafe`); removing the `SAFETY` comment (`clippy::undocumented_unsafe_blocks` is denied).

**Tests.** The `cpu` unit tests run `matmul` on this path against the f32 reference for awkward shapes (rows and columns not multiples of 4, `k` not a multiple of 32, bias, one-row decode, multi-block prefill); `bellows-model`'s CPU tests run real models through it. `BELLOWS_CPU_BF16=0 cargo test` runs the same tests on the f32 kernels.

## Benchmark

`cargo run --release --example cpu_matmul_bench -p bellows-core -- <threads>` times `matmul` on Qwen3-0.6B's shapes at 1, 8 and 512 rows. Build with `RUSTFLAGS="-C target-cpu=native"` (or `x86-64-v4`) to see the target's speed of the f32 path; the BF16 path is picked at run time and does not depend on the build target.

Measured on lorien (Ryzen 9 9950X, a desktop on the `powersave` governor, runs vary by about 30%): the BF16 path reaches 330-430 GFLOP/s on one thread and 1.6-2.6 TFLOP/s on 16 (the f32 path 150-200 and about 1.1). Eight threads on one CCD reach about 1.8 TFLOP/s and both CCDs about 2.0, so something per CCD saturates; the all-core clock also drops from 5.2 to 4.3 GHz. vLLM's oneDNN reaches about 5 TFLOP/s on ossiriand's same CPU, so there is still room.
