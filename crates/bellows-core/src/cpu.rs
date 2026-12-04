//! Fast CPU kernels for `--device cpu`: a worker pool and the matrix product over bf16 weights.
//!
//! Plain std: work goes to long-lived worker threads as `'static` closures over
//! `Arc`-shared data (weights are shared once at load; a call's inputs are moved into an `Arc`),
//! and every task returns its piece of the result. The inner loops are written so the compiler
//! vectorises them: fixed-width lanes over `chunks_exact`, and [`fma`] compiles to a fused
//! multiply-add where the build targets one (`-C target-cpu=x86-64-v3` or newer; without it a
//! multiply and an add, never a slow library call).
//!
//! On CPUs with AVX-512 BF16 the weights of [`Matrix::from_f32`] are also packed for
//! [`crate::cpu_bf16`] and [`matmul`] multiplies there (inputs rounded to bf16, sums in f32, as
//! vLLM's CPU backend does); that module holds the crate's only `unsafe` call.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

/// Worker threads that run task lists; the calling thread works too.
#[derive(Debug)]
pub struct Pool {
    workers: Vec<Mutex<mpsc::Sender<Job>>>,
}

type Job = Box<dyn FnOnce() + Send>;

impl Pool {
    /// A pool of `threads` in all (the caller plus `threads - 1` workers).
    pub fn new(threads: usize) -> Self {
        let workers = (1..threads.max(1))
            .map(|i| {
                let (tx, rx) = mpsc::channel::<Job>();
                thread::Builder::new()
                    .name(format!("bellows-cpu-{i}"))
                    .spawn(move || {
                        for job in rx {
                            job();
                        }
                    })
                    .expect("spawn a CPU worker thread");
                Mutex::new(tx)
            })
            .collect();
        Self { workers }
    }

    /// Threads that share the work (workers + the caller).
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Runs `f(0..tasks)` on the pool and returns the results in task order. Tasks are handed
    /// out one at a time as threads become free, so uneven tasks balance themselves.
    pub fn map<T, F>(&self, tasks: usize, f: F) -> Vec<T>
    where
        T: Send + 'static,
        F: Fn(usize) -> T + Send + Sync + 'static,
    {
        if tasks == 0 {
            return Vec::new();
        }
        let f = Arc::new(f);
        let next = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = mpsc::channel::<(usize, T)>();
        for worker in self.workers.iter().take(tasks - 1) {
            let (f, next, tx) = (Arc::clone(&f), Arc::clone(&next), tx.clone());
            let job: Job = Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= tasks || tx.send((i, f(i))).is_err() {
                        break;
                    }
                }
            });
            // A worker that died (a task panicked) just takes no more work.
            let _ = worker.lock().map(|w| w.send(job));
        }
        let mut out: Vec<Option<T>> = (0..tasks).map(|_| None).collect();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= tasks {
                break;
            }
            out[i] = Some(f(i));
        }
        drop(tx);
        for (i, v) in rx {
            out[i] = Some(v);
        }
        out.into_iter()
            .map(|v| v.expect("a CPU task panicked"))
            .collect()
    }
}

/// `a * b + c`, fused where the target has FMA.
#[inline]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_feature = "fma")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        a * b + c
    }
}

#[inline]
pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// `e^x` in f32 without a library call, so loops over it vectorise. Cody and Waite's reduction:
/// `n = round(x / ln 2)`, `r = x - n ln 2` (with `ln 2` split in a high part exact in f32 and a
/// low part, so `r` keeps its precision for large `x`), then a degree-6 Taylor polynomial for
/// `e^r` on `|r| <= 0.35` and `2^n` added into the exponent bits. Relative error below 5e-7.
/// Inputs are clamped to `[-86, 88]`, where the exponent stays in normal numbers: the result is
/// never 0 or infinite (`e^-86` is about 4e-38).
#[inline]
pub fn exp(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    let x = x.clamp(-86.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = fma(n, -LN2_LO, fma(n, -LN2_HI, x));
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    f32::from_bits(p.to_bits().wrapping_add(((n as i32) << 23) as u32))
}

/// `x * sigmoid(x)` with [`exp`].
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// The exact (erf) GELU in f32, with Abramowitz and Stegun's 7.1.26 for `erf` (absolute error
/// below 1.5e-7) and [`exp`].
#[inline]
pub fn gelu(x: f32) -> f32 {
    let z = (x * std::f32::consts::FRAC_1_SQRT_2).abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf = (1.0 - poly * exp(-z * z)).copysign(x);
    0.5 * x * (1.0 + erf)
}

/// Lanes per accumulator: one AVX-512 register, two AVX2 ones.
const LANES: usize = 16;

/// Dot product of an f32 vector with an f32 vector.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (ac, at) = a.as_chunks::<LANES>();
    let (bc, bt) = b.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..LANES {
            acc[i] = fma(x[i], y[i], acc[i]);
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in at.iter().zip(bt) {
        s = fma(*x, *y, s);
    }
    s
}

/// Dot product of an f32 vector with a bf16 vector.
#[inline]
pub fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
    let (ac, at) = a.as_chunks::<LANES>();
    let (bc, bt) = b.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..LANES {
            acc[i] = fma(x[i], bf16(y[i]), acc[i]);
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in at.iter().zip(bt) {
        s = fma(*x, bf16(*y), s);
    }
    s
}

/// `acc += w * v`.
#[inline]
pub fn axpy(acc: &mut [f32], w: f32, v: &[f32]) {
    let (ac, at) = acc.as_chunks_mut::<LANES>();
    let (vc, vt) = v.as_chunks::<LANES>();
    for (a, x) in ac.iter_mut().zip(vc) {
        for i in 0..LANES {
            a[i] = fma(w, x[i], a[i]);
        }
    }
    for (a, x) in at.iter_mut().zip(vt) {
        *a = fma(w, *x, *a);
    }
}

/// `acc += w * v` over a bf16 vector.
#[inline]
pub fn axpy_bf16(acc: &mut [f32], w: f32, v: &[u16]) {
    let (ac, at) = acc.as_chunks_mut::<LANES>();
    let (vc, vt) = v.as_chunks::<LANES>();
    for (a, x) in ac.iter_mut().zip(vc) {
        for i in 0..LANES {
            a[i] = fma(w, bf16(x[i]), a[i]);
        }
    }
    for (a, x) in at.iter_mut().zip(vt) {
        *a = fma(w, bf16(*x), *a);
    }
}

/// Lanes of the matmul tile: 8 x (4 rows x 4 weight rows) accumulators fit the vector registers
/// of both AVX2 and AVX-512 builds (measured best of the tiles tried on Zen 5).
const TILE_LANES: usize = 8;
/// Columns per call of [`tile4x4`]. A length the compiler knows is what lets it keep the 16
/// accumulators in registers: with a run-time length it stored them after every FMA (2.5x
/// slower). 207 GFLOP/s per Zen 5 core with AVX-512, 90 with AVX2.
const TILE_K: usize = 256;

/// The 4 x 4 block of dot products of four `x` rows with four weight rows, over one `K`-column
/// block.
#[inline(never)]
fn tile4x4<const K: usize>(x: [&[f32; K]; 4], w: [&[f32; K]; 4]) -> [[f32; 4]; 4] {
    let mut acc = [[[0.0f32; TILE_LANES]; 4]; 4];
    let mut j = 0;
    while j < K {
        let xv: [[f32; TILE_LANES]; 4] =
            std::array::from_fn(|r| x[r][j..j + TILE_LANES].try_into().expect("lanes"));
        let wv: [[f32; TILE_LANES]; 4] =
            std::array::from_fn(|c| w[c][j..j + TILE_LANES].try_into().expect("lanes"));
        for r in 0..4 {
            for c in 0..4 {
                for i in 0..TILE_LANES {
                    acc[r][c][i] = fma(xv[r][i], wv[c][i], acc[r][c][i]);
                }
            }
        }
        j += TILE_LANES;
    }
    std::array::from_fn(|r| std::array::from_fn(|c| acc[r][c].iter().sum()))
}

/// [`tile4x4`] over the `K`-column blocks of `from..to` (row `r` of `x` is `x[r * k..][..k]`,
/// likewise for `w`), added to `out`; returns where the whole blocks end.
fn blocks4x4<const K: usize>(
    x: &[f32],
    w: &[f32],
    k: usize,
    from: usize,
    out: &mut [[f32; 4]; 4],
) -> usize {
    let whole = from + (k - from) / K * K;
    for b in (from..whole).step_by(K) {
        let xr: [&[f32; K]; 4] =
            std::array::from_fn(|r| x[r * k + b..][..K].try_into().expect("block"));
        let wr: [&[f32; K]; 4] =
            std::array::from_fn(|c| w[c * k + b..][..K].try_into().expect("block"));
        let t = tile4x4(xr, wr);
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] += t[r][c];
            }
        }
    }
    whole
}

/// The 4 x 4 block of dot products of four rows of `x` with four rows of `w` (row `r` is
/// `x[r * k..][..k]`, likewise for `w`): [`tile4x4`] over blocks of 256, then of 64 (head
/// dimensions), then the rest.
fn block4x4(x: &[f32], w: &[f32], k: usize) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    let done = blocks4x4::<TILE_K>(x, w, k, 0, &mut out);
    let done = blocks4x4::<64>(x, w, k, done, &mut out);
    if done < k {
        for (r, row) in out.iter_mut().enumerate() {
            for (c, o) in row.iter_mut().enumerate() {
                *o += dot(&x[r * k + done..(r + 1) * k], &w[c * k + done..(c + 1) * k]);
            }
        }
    }
    out
}

/// `y[m, n] = x[m, k] · w[n, k]ᵀ` in f32 on the calling thread (attention's small products).
pub fn gemm_t(x: &[f32], m: usize, w: &[f32], n: usize, k: usize) -> Vec<f32> {
    assert!(
        x.len() >= m * k && w.len() >= n * k,
        "gemm_t of {m} x {n} x {k}"
    );
    let mut y = vec![0.0f32; m * n];
    let (m4, n4) = (m / 4 * 4, n / 4 * 4);
    for r in (0..m4).step_by(4) {
        for c in (0..n4).step_by(4) {
            let t = block4x4(&x[r * k..][..4 * k], &w[c * k..][..4 * k], k);
            for (i, row) in t.iter().enumerate() {
                y[(r + i) * n + c..][..4].copy_from_slice(row);
            }
        }
    }
    for r in 0..m {
        let cols = if r < m4 { n4..n } else { 0..n };
        for c in cols {
            y[r * n + c] = dot(&x[r * k..][..k], &w[c * k..][..k]);
        }
    }
    y
}

/// A linear layer's weight `[n, k]` (HF `[out, in]`) in bf16, with an optional f32 bias `[n]`.
///
/// It holds the rows (`data`, bf16) for lookups and the f32 kernels, and/or the weight packed
/// for the AVX-512 BF16 kernel; [`from_f32`](Self::from_f32) keeps only the packed form when the
/// CPU has the instructions.
#[derive(Debug, Clone)]
pub struct Matrix {
    /// The rows in bf16; empty when only the packed form is kept.
    pub data: Arc<[u16]>,
    pub n: usize,
    pub k: usize,
    pub bias: Option<Arc<[f32]>>,
    packed: Option<Arc<crate::cpu_bf16::Packed>>,
}

impl Matrix {
    /// A linear layer from f32 values (rounded to bf16): packed for the BF16 kernel when the CPU
    /// has it (then without rows), else as rows.
    pub fn from_f32(values: &[f32], n: usize, k: usize, bias: Option<Vec<f32>>) -> Self {
        let fast = crate::cpu_bf16::available();
        Self::build(values, n, k, bias, !fast, fast)
    }

    /// A table that is both looked up by row and multiplied (a tied embedding): rows, and the
    /// packed form when the CPU has the BF16 kernel.
    pub fn table_f32(values: &[f32], n: usize, k: usize) -> Self {
        Self::build(values, n, k, None, true, crate::cpu_bf16::available())
    }

    /// A table only looked up by row ([`row_f32`](Self::row_f32)), never packed.
    pub fn lookup_f32(values: &[f32], n: usize, k: usize) -> Self {
        Self::build(values, n, k, None, true, false)
    }

    fn build(
        values: &[f32],
        n: usize,
        k: usize,
        bias: Option<Vec<f32>>,
        rows: bool,
        pack: bool,
    ) -> Self {
        assert_eq!(values.len(), n * k, "matrix of {n} x {k}");
        if let Some(b) = &bias {
            assert_eq!(b.len(), n, "bias of {n}");
        }
        let data: Vec<u16> = if rows {
            values.iter().map(|&v| crate::f32_to_bf16(v)).collect()
        } else {
            Vec::new()
        };
        let packed = pack.then(|| Arc::new(crate::cpu_bf16::pack(values, n, k)));
        Self {
            data: data.into(),
            n,
            k,
            bias: bias.map(Into::into),
            packed,
        }
    }

    /// Whether [`matmul`] uses the AVX-512 BF16 kernel for this matrix.
    pub fn is_packed(&self) -> bool {
        self.packed.is_some()
    }

    /// Row `row` of the weight as f32 (an embedding lookup). Panics for a matrix made by
    /// [`from_f32`](Self::from_f32) on a BF16 CPU (it keeps no rows).
    pub fn row_f32(&self, row: usize) -> impl Iterator<Item = f32> + '_ {
        assert!(
            !self.data.is_empty(),
            "row lookup in a matrix kept only packed"
        );
        self.data[row * self.k..][..self.k].iter().map(|&b| bf16(b))
    }

    pub fn bytes(&self) -> u64 {
        (self.data.len() * 2
            + self.packed.as_ref().map_or(0, |p| p.bytes())
            + self.bias.as_ref().map_or(0, |b| b.len() * 4)) as u64
    }
}

/// Rows of `x` per block of a task: they stay in cache while the task's weight rows stream past.
const ROW_BLOCK: usize = 64;

/// `y[m, n] = x[m, k] · wᵀ (+ bias)`, threaded over blocks of weight rows (and of `x` rows when
/// there are many).
pub fn matmul(pool: &Pool, x: Vec<f32>, m: usize, w: &Matrix) -> Vec<f32> {
    let (n, k) = (w.n, w.k);
    assert_eq!(x.len(), m * k, "matmul input of {m} x {k}");
    if m == 0 || n == 0 {
        return Vec::new();
    }
    // Weight rows per task: enough tasks for every thread several times over, in steps of 8.
    let m_blocks = m.div_ceil(ROW_BLOCK);
    let want = (pool.threads() * 4).div_ceil(m_blocks).max(1);
    let rows_per = n
        .div_ceil(want)
        .next_multiple_of(8)
        .min(n.next_multiple_of(8))
        .max(8);
    let n_tasks = n.div_ceil(rows_per);
    if let Some(wp) = &w.packed {
        return matmul_packed(pool, &x, m, w, Arc::clone(wp));
    }
    let x = Arc::new(x);
    let (data, bias) = (Arc::clone(&w.data), w.bias.clone());
    let tiles = pool.map(n_tasks * m_blocks, move |t| {
        let (nt, mb) = (t % n_tasks, t / n_tasks);
        let (n0, n1) = (nt * rows_per, ((nt + 1) * rows_per).min(n));
        let (m0, m1) = (mb * ROW_BLOCK, ((mb + 1) * ROW_BLOCK).min(m));
        let rows = m1 - m0;
        let width = n1 - n0;
        let mut tile = vec![0.0f32; rows * width];
        let bias_of = |j: usize| bias.as_ref().map_or(0.0, |b| b[j]);
        if rows < 4 {
            // Few rows: streaming the bf16 weights once is all that matters.
            for j in n0..n1 {
                let wrow = &data[j * k..][..k];
                for r in 0..rows {
                    tile[r * width + j - n0] = dot_bf16(&x[(m0 + r) * k..][..k], wrow) + bias_of(j);
                }
            }
            return tile;
        }
        let mut wf = vec![0.0f32; 4 * k];
        let mut j = n0;
        while j < n1 {
            let c = (n1 - j).min(4);
            for (cc, dst) in wf.chunks_mut(k).enumerate().take(c) {
                for (o, &v) in dst.iter_mut().zip(&data[(j + cc) * k..][..k]) {
                    *o = bf16(v);
                }
            }
            let wr = |cc: usize| &wf[cc * k..][..k];
            let mut r = 0;
            while r < rows {
                if c == 4 && r + 4 <= rows {
                    let d = block4x4(&x[(m0 + r) * k..][..4 * k], &wf, k);
                    for (i, row) in d.iter().enumerate() {
                        for (cc, v) in row.iter().enumerate() {
                            tile[(r + i) * width + j + cc - n0] = v + bias_of(j + cc);
                        }
                    }
                    r += 4;
                } else {
                    for cc in 0..c {
                        tile[r * width + j + cc - n0] =
                            dot(&x[(m0 + r) * k..][..k], wr(cc)) + bias_of(j + cc);
                    }
                    r += 1;
                }
            }
            j += c;
        }
        tile
    });
    let mut y = vec![0.0f32; m * n];
    for (t, tile) in tiles.iter().enumerate() {
        let (nt, mb) = (t % n_tasks, t / n_tasks);
        let (n0, n1) = (nt * rows_per, ((nt + 1) * rows_per).min(n));
        let m0 = mb * ROW_BLOCK;
        let width = n1 - n0;
        for (r, src) in tile.chunks(width).enumerate() {
            y[(m0 + r) * n + n0..][..width].copy_from_slice(src);
        }
    }
    y
}

/// Rows of `x` per task of [`matmul_packed`]: 256 rows of a 1024-wide input are 512 KiB of
/// bf16, half of a Zen 5 core's L2, where they stay while the task's weight rows stream past.
const PACKED_ROWS: usize = 256;

/// Most weight rows per task of [`matmul_packed`] (fewer when that leaves threads idle).
const PACKED_COLS: usize = 256;

/// Output values from which [`matmul_packed`] gathers the tiles into `y` on scoped threads.
const PARALLEL_GATHER: usize = 1 << 18;

/// [`matmul`] on the AVX-512 BF16 kernel (`x` rounded to bf16).
///
/// Tasks of ([`PACKED_ROWS`] rows of `x`, up to [`PACKED_COLS`] weight rows) on the pool: a
/// task's rows stay in L2 while its weight rows pass through L1 four at a time, so the whole
/// weight is read from L3 once per block of rows (with blocks of 64 rows, a 2048-row prefill
/// read it 32 times and ran slower than a 512-row one). The weight chunk shrinks so that every
/// thread has about three tasks (decode has one block of rows). The tiles are then gathered
/// into `y`; a large gather (prefill) runs on scoped threads, one row range of `y` each, as on
/// one thread it cost more than the arithmetic.
fn matmul_packed(
    pool: &Pool,
    x: &[f32],
    m: usize,
    w: &Matrix,
    wp: Arc<crate::cpu_bf16::Packed>,
) -> Vec<f32> {
    let (n, k) = (w.n, w.k);
    let m_blocks = m.div_ceil(PACKED_ROWS);
    let cols = n
        .div_ceil((pool.threads() * 3).div_ceil(m_blocks))
        .next_multiple_of(16)
        .clamp(16, PACKED_COLS);
    let n_tasks = n.div_ceil(cols);
    let xp = Arc::new(crate::cpu_bf16::pack(x, m, k));
    let bias = w.bias.clone();
    let span = move |t: usize| {
        let (nt, mb) = (t % n_tasks, t / n_tasks);
        (
            (nt * cols, ((nt + 1) * cols).min(n)),
            (mb * PACKED_ROWS, ((mb + 1) * PACKED_ROWS).min(m)),
        )
    };
    let tiles = pool.map(n_tasks * m_blocks, move |t| {
        let ((n0, n1), (m0, m1)) = span(t);
        let width = n1 - n0;
        let mut tile = vec![0.0f32; (m1 - m0) * width];
        crate::cpu_bf16::matmul_tile(&xp, &wp, (m0, m1), (n0, n1), &mut tile, width);
        if let Some(b) = &bias {
            for row in tile.chunks_mut(width) {
                for (v, b) in row.iter_mut().zip(&b[n0..n1]) {
                    *v += b;
                }
            }
        }
        tile
    });
    // Copies the tiles of row blocks `mb0..` into `ys` (rows from `mb0 * PACKED_ROWS`).
    let gather = |ys: &mut [f32], mb0: usize| {
        for (i, rows) in ys.chunks_mut(PACKED_ROWS * n).enumerate() {
            let mb = mb0 + i;
            for nt in 0..n_tasks {
                let ((n0, n1), _) = span(mb * n_tasks + nt);
                for (dst, src) in rows
                    .chunks_mut(n)
                    .zip(tiles[mb * n_tasks + nt].chunks(n1 - n0))
                {
                    dst[n0..n1].copy_from_slice(src);
                }
            }
        }
    };
    let mut y = vec![0.0f32; m * n];
    if m * n < PARALLEL_GATHER {
        gather(&mut y, 0);
        return y;
    }
    // Row ranges of whole blocks where there are several blocks, else of rows within one.
    if m_blocks > 1 {
        let per = m_blocks.div_ceil(pool.threads());
        std::thread::scope(|scope| {
            for (i, ys) in y.chunks_mut(per * PACKED_ROWS * n).enumerate() {
                let gather = &gather;
                scope.spawn(move || gather(ys, i * per));
            }
        });
    } else {
        let per = m.div_ceil(pool.threads());
        let tiles = &tiles;
        std::thread::scope(|scope| {
            for (i, ys) in y.chunks_mut(per * n).enumerate() {
                scope.spawn(move || {
                    for (nt, tile) in tiles.iter().enumerate() {
                        let ((n0, n1), _) = span(nt);
                        let src = tile.chunks(n1 - n0).skip(i * per);
                        for (dst, src) in ys.chunks_mut(n).zip(src) {
                            dst[n0..n1].copy_from_slice(src);
                        }
                    }
                });
            }
        });
    }
    y
}

/// Splits `0..len` into `parts` contiguous ranges of near-equal size.
pub fn split(len: usize, parts: usize) -> Vec<(usize, usize)> {
    let parts = parts.clamp(1, len.max(1));
    (0..parts)
        .map(|p| (p * len / parts, (p + 1) * len / parts))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000) as f32 / 500.0
                    - 1.0
            })
            .collect()
    }

    #[test]
    fn the_pool_returns_every_result_in_task_order() {
        let pool = Pool::new(4);
        assert_eq!(pool.threads(), 4);
        let out = pool.map(1000, |i| i * 2);
        assert_eq!(out, (0..1000).map(|i| i * 2).collect::<Vec<_>>());
        assert_eq!(pool.map(0, |i| i), Vec::<usize>::new());
        assert_eq!(Pool::new(1).map(3, |i| i + 1), vec![1, 2, 3]);
    }

    #[test]
    fn matmul_matches_the_reference_for_every_shape() {
        let pool = Pool::new(3);
        for &(m, n, k) in &[
            (1, 7, 5),
            (3, 64, 33),
            (4, 130, 64),
            (70, 40, 100),
            (129, 9, 17),
            (5, 1, 16),
        ] {
            let x = values(m * k, 1);
            let w = values(n * k, 2);
            let bias = values(n, 3);
            let mat = Matrix::from_f32(&w, n, k, Some(bias.clone()));
            let round = |v: &[f32]| -> Vec<f32> {
                v.iter().map(|&v| bf16(crate::f32_to_bf16(v))).collect()
            };
            // The BF16 kernel also rounds the input to bf16; the f32 kernels do not.
            let xq = if mat.is_packed() {
                round(&x)
            } else {
                x.clone()
            };
            let mut want = crate::ops::matmul_t(&xq, &round(&w), m, n, k);
            for row in want.chunks_mut(n) {
                crate::ops::add_in_place(row, &bias);
            }
            let got = matmul(&pool, x, m, &mat);
            assert!(
                crate::ops::max_abs_diff(&got, &want) < 1e-4,
                "{m} x {n} x {k}"
            );
        }
    }

    #[test]
    fn lookup_and_table_matrices_keep_their_rows() {
        let w = values(6 * 40, 4);
        for mat in [Matrix::lookup_f32(&w, 6, 40), Matrix::table_f32(&w, 6, 40)] {
            let row: Vec<f32> = mat.row_f32(5).collect();
            let want: Vec<f32> = w[5 * 40..]
                .iter()
                .map(|&v| bf16(crate::f32_to_bf16(v)))
                .collect();
            assert_eq!(row, want);
        }
        assert!(!Matrix::lookup_f32(&w, 6, 40).is_packed());
        assert_eq!(
            Matrix::table_f32(&w, 6, 40).is_packed(),
            crate::cpu_bf16::available()
        );
    }

    #[test]
    fn exp_silu_and_gelu_match_the_library_functions() {
        for i in -2000..=2000 {
            let x = i as f32 / 20.0;
            let want = f64::from(x.clamp(-86.0, 88.0)).exp();
            assert!((f64::from(exp(x)) / want - 1.0).abs() < 5e-7, "exp({x})");
            assert!(
                (silu(x) - crate::ops::silu(x)).abs() <= 1e-6 * x.abs().max(1.0),
                "silu({x})"
            );
            assert!(
                (gelu(x) - crate::ops::gelu(x)).abs() <= 2e-6 * x.abs().max(1.0),
                "gelu({x})"
            );
        }
        assert!(exp(-1000.0) > 0.0 && exp(-1000.0) < 1e-37 && exp(1000.0).is_finite());
        assert!(silu(-1000.0).abs() < 1e-30 && (silu(1000.0) - 1000.0).abs() < 1e-3);
    }

    #[test]
    fn gemm_t_matches_the_reference_for_every_shape() {
        for &(m, n, k) in &[
            (1, 1, 1),
            (4, 4, 128),
            (6, 9, 64),
            (16, 37, 128),
            (5, 8, 300),
            (3, 2, 70),
        ] {
            let x = values(m * k, 6);
            let w = values(n * k, 7);
            let want = crate::ops::matmul_t(&x, &w, m, n, k);
            assert!(
                crate::ops::max_abs_diff(&gemm_t(&x, m, &w, n, k), &want) < 1e-4,
                "{m} x {n} x {k}"
            );
        }
    }

    #[test]
    fn dot_and_axpy_cover_the_tail_lanes() {
        let a = values(37, 4);
        let b = values(37, 5);
        let bb: Vec<u16> = b.iter().map(|&v| crate::f32_to_bf16(v)).collect();
        let bq: Vec<f32> = bb.iter().map(|&v| bf16(v)).collect();
        let want: f32 = a.iter().zip(&bq).map(|(x, y)| x * y).sum();
        assert!((dot_bf16(&a, &bb) - want).abs() < 1e-4);
        assert!((dot(&a, &bq) - want).abs() < 1e-4);
        let mut acc = a.clone();
        axpy_bf16(&mut acc, 0.5, &bb);
        for i in 0..37 {
            assert!((acc[i] - (a[i] + 0.5 * bq[i])).abs() < 1e-6);
        }
    }

    #[test]
    fn split_covers_the_range() {
        assert_eq!(split(10, 3), vec![(0, 3), (3, 6), (6, 10)]);
        assert_eq!(split(2, 5), vec![(0, 1), (1, 2)]);
        assert_eq!(split(0, 4), vec![(0, 0)]);
    }
}
