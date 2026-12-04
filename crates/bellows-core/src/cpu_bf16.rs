//! The bf16 matrix product of [`crate::cpu`] on AVX-512 BF16 (`vdpbf16ps`: 32 bf16 products
//! summed into 16 f32 lanes per instruction; on a Zen 5 core about 1.7x the f32 FMA rate).
//!
//! # The one `unsafe` call
//!
//! The crate denies `unsafe_code` (the rest of the workspace forbids it); this module allows it
//! on one function, `call`, which holds one `unsafe` block. Nothing else in the crate is
//! `unsafe`: no raw pointers, no `transmute`, no FFI, no `unsafe impl`.
//!
//! **What is unsafe about it.** The AVX-512 BF16 instructions only exist on some x86-64 CPUs, so
//! the code that uses them lives in `run` and the functions it calls, which carry
//! `#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]`. That attribute lets the compiler
//! use those instructions anywhere in the function, not just at the intrinsics. Running such a
//! function on a CPU without them is undefined behaviour (in practice the process dies with
//! `SIGILL`, an illegal instruction). Rust therefore makes calling a `#[target_feature]`
//! function `unsafe` from code that does not have the same features, and it is up to the caller
//! to prove that the CPU has them. That is the only obligation: the functions themselves are
//! ordinary safe Rust (Rust lets a function with a target feature call that feature's
//! intrinsics without `unsafe`, and all memory goes through slices and `Vec`s with bounds
//! checks).
//!
//! **Why the call is sound.** `call` first asserts [`available`]. That runs
//! `is_x86_feature_detected!` for `avx512f`, `avx512bw` and `avx512bf16`. The standard library
//! macro reads CPUID *and* checks that the operating system saves the AVX-512 registers on
//! context switches (`XGETBV`/`XCR0`), so it is false in a VM or kernel that has them turned off.
//! The answer is cached in a `OnceLock`, as the CPU cannot change under a running process. If
//! the check is false, the `assert!` panics before the `unsafe` block, so even a future caller
//! that forgets to ask [`available`] gets a panic, never an illegal instruction.
//! `BELLOWS_CPU_BF16=0` can only turn the path off (`available` is then false), never on.
//!
//! **Why one call.** Every entry into feature code (zeroing a buffer, packing rows, a tile of
//! the product) goes through `call` as a `Job`, so there is one `unsafe` block to audit instead
//! of one per kernel. Callers outside this module ([`pack`], [`matmul_tile`]) are safe
//! functions that check their arguments (shapes, ranges, output size) and then use `call`.
//!
//! **What would break it.** Adding a feature to the `#[target_feature]` lists without adding it
//! to `available`'s checks; calling a `#[target_feature]` function from anywhere but `run`'s
//! call tree (the compiler refuses that outside an `unsafe` block, and the lints deny new ones);
//! or caching `available` across processes. Clippy's `undocumented_unsafe_blocks` is denied for
//! the crate, so the block cannot lose its `SAFETY` comment.
//!
//! **How it is tested.** The `cpu` tests compare [`crate::cpu::matmul`] on this path with the f32
//! reference for awkward shapes (rows and columns that are not multiples of 4, `k` that is not
//! a multiple of 32, a bias, one-row decode, multi-block prefill), and `bellows-model`'s CPU
//! tests run real models through it (Qwen3-Embedding against the reference with cosine above
//! 0.999, bge-reranker-v2-m3 within 0.05). With `BELLOWS_CPU_BF16=0` the same tests cover the
//! f32 kernels.
//!
//! # Numbers
//!
//! There is no safe bit-cast from integers to `__m512bh`, so bf16 vectors are made from f32
//! with `_mm512_cvtne2ps_pbh` (round to nearest even). That is exact for values that already are
//! bf16 (the weights) and the usual bf16 rounding for activations, as vLLM's CPU backend does;
//! the products are summed in f32.

#[cfg(target_arch = "x86_64")]
pub use x86::{Packed, available, matmul_tile, pack};

#[cfg(not(target_arch = "x86_64"))]
pub use other::{Packed, available, matmul_tile, pack};

#[cfg(not(target_arch = "x86_64"))]
mod other {
    /// Never made off x86-64.
    #[derive(Debug)]
    pub struct Packed;

    pub fn available() -> bool {
        false
    }

    pub fn pack(_values: &[f32], _rows: usize, _k: usize) -> Packed {
        unreachable!("bf16 packing without AVX-512 BF16")
    }

    pub fn matmul_tile(
        _x: &Packed,
        _w: &Packed,
        _rows: (usize, usize),
        _cols: (usize, usize),
        _out: &mut [f32],
        _stride: usize,
    ) {
        unreachable!("bf16 matmul without AVX-512 BF16")
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::{
        __m512, __m512bh, _mm512_cvtne2ps_pbh, _mm512_dpbf16_ps, _mm512_reduce_add_ps,
        _mm512_set_ps, _mm512_setzero_ps,
    };
    use std::sync::OnceLock;

    /// Lanes of one bf16 vector.
    const V: usize = 32;

    /// Vectors per k block of [`tile`].
    const KB: usize = 32;

    /// Rows of 32-value bf16 vectors: `rows` rows (a multiple of 4, padded with zeros) of `kv`
    /// vectors (`k` padded with zeros to a multiple of 32), the four rows of each quad
    /// interleaved: vector `j` of row `4q + i` is `v[(q * kv + j) * 4 + i]`. A 4 x 4 tile then
    /// reads two contiguous streams (a row quad and a weight quad) instead of eight.
    pub struct Packed {
        v: Vec<__m512bh>,
        rows: usize,
        kv: usize,
    }

    impl std::fmt::Debug for Packed {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Packed")
                .field("rows", &self.rows)
                .field("kv", &self.kv)
                .finish_non_exhaustive()
        }
    }

    impl Packed {
        pub fn bytes(&self) -> usize {
            self.v.len() * 64
        }
    }

    /// Whether the CPU runs AVX-512 F, BW and BF16 with OS support (`is_x86_feature_detected!`
    /// checks CPUID and XCR0), and `BELLOWS_CPU_BF16` is not `0`. Checked once per process.
    /// The safety of `call` rests on this: it must check every feature `run` enables.
    pub fn available() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("BELLOWS_CPU_BF16").map_or(true, |v| v.trim() != "0")
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512bf16")
        })
    }

    enum Job<'a> {
        Zeros {
            len: usize,
            out: &'a mut Vec<__m512bh>,
        },
        Pack {
            values: &'a [f32],
            k: usize,
            kv: usize,
            out: &'a mut [__m512bh],
        },
        Tile {
            x: &'a Packed,
            w: &'a Packed,
            rows: (usize, usize),
            cols: (usize, usize),
            out: &'a mut [f32],
            stride: usize,
        },
    }

    /// Runs a job in the AVX-512 code. This is the crate's only `unsafe` (see the module
    /// documentation): it panics instead when the CPU lacks the instructions.
    #[allow(unsafe_code)]
    fn call(job: Job<'_>) {
        assert!(available(), "AVX-512 BF16 kernels on a CPU without them");
        // SAFETY: calling a `#[target_feature]` function is unsafe only because the CPU must
        // support those features; nothing else about `run` is unsafe (it is safe Rust that only
        // touches memory through slices and `Vec`s). `run` enables exactly avx512f, avx512bw and
        // avx512bf16, and `available()` has just returned true, which means
        // `is_x86_feature_detected!` found all three in CPUID and found the OS saving the
        // AVX-512 register state (XCR0). The result cannot change while the process runs.
        unsafe { run(job) }
    }

    /// The entry into the feature code. The features listed here must match the checks in
    /// [`available`]; every other `#[target_feature]` function is called only from here, with
    /// the same or fewer features, which Rust allows without `unsafe`.
    #[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
    fn run(job: Job<'_>) {
        match job {
            Job::Zeros { len, out } => {
                *out = vec![_mm512_cvtne2ps_pbh(_mm512_setzero_ps(), _mm512_setzero_ps()); len];
            }
            Job::Pack { values, k, kv, out } => pack_rows(values, k, kv, out),
            Job::Tile {
                x,
                w,
                rows,
                cols,
                out,
                stride,
            } => tile(x, w, rows, cols, out, stride),
        }
    }

    /// Values from which [`pack`] runs on scoped threads (a prefill's activations).
    const PARALLEL_PACK: usize = 1 << 20;

    /// `values` (`rows` x `k`, row-major) as bf16 vectors, rows padded to a multiple of 4.
    /// Large inputs are packed on scoped threads, each filling its own run of row quads.
    pub fn pack(values: &[f32], rows: usize, k: usize) -> Packed {
        assert_eq!(values.len(), rows * k, "pack of {rows} x {k}");
        let mut out = Packed {
            v: Vec::new(),
            rows: rows.next_multiple_of(4),
            kv: k.div_ceil(V),
        };
        let kv = out.kv;
        call(Job::Zeros {
            len: out.rows * kv,
            out: &mut out.v,
        });
        if values.is_empty() {
            return out;
        }
        let threads = if values.len() < PARALLEL_PACK {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, std::num::NonZero::get)
                .min(16)
        };
        let quads = (out.rows / 4).div_ceil(threads);
        std::thread::scope(|scope| {
            for (dst, src) in out
                .v
                .chunks_mut(quads * 4 * kv)
                .zip(values.chunks(quads * 4 * k))
            {
                if threads == 1 {
                    call(Job::Pack {
                        values: src,
                        k,
                        kv,
                        out: dst,
                    });
                } else {
                    scope.spawn(move || {
                        call(Job::Pack {
                            values: src,
                            k,
                            kv,
                            out: dst,
                        });
                    });
                }
            }
        });
        out
    }

    /// `out[(r - rows.0) * stride + c - cols.0] = x[r] · w[c]` for `r` in `rows`, `c` in
    /// `cols`; both ranges start at multiples of 4 and end at most at the padded row counts,
    /// and `out` holds `rows.1 - rows.0` rows of `stride >= cols.1 - cols.0` values.
    pub fn matmul_tile(
        x: &Packed,
        w: &Packed,
        rows: (usize, usize),
        cols: (usize, usize),
        out: &mut [f32],
        stride: usize,
    ) {
        assert_eq!(x.kv, w.kv, "packed matmul of different widths");
        assert!(
            rows.0.is_multiple_of(4)
                && cols.0.is_multiple_of(4)
                && rows.1 <= x.rows
                && cols.1 <= w.rows,
            "packed tile {rows:?} x {cols:?}"
        );
        assert!(
            stride >= cols.1 - cols.0
                && out.len() >= (rows.1 - rows.0).saturating_sub(1) * stride + (cols.1 - cols.0),
            "packed tile output"
        );
        call(Job::Tile {
            x,
            w,
            rows,
            cols,
            out,
            stride,
        });
    }

    /// Packs the rows of `values` (`k` wide, starting at a quad boundary) into `out`, their
    /// quads' part of a [`Packed`] (already zeroed).
    #[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
    fn pack_rows(values: &[f32], k: usize, kv: usize, out: &mut [__m512bh]) {
        for (r, row) in values.chunks_exact(k.max(1)).enumerate() {
            let at = |j: usize| ((r / 4) * kv + j) * 4 + r % 4;
            let (whole, tail) = row.as_chunks::<V>();
            for (j, c) in whole.iter().enumerate() {
                out[at(j)] = _mm512_cvtne2ps_pbh(f32x16(&c[16..]), f32x16(&c[..16]));
            }
            if !tail.is_empty() {
                let mut c = [0.0f32; V];
                c[..tail.len()].copy_from_slice(tail);
                out[at(whole.len())] = _mm512_cvtne2ps_pbh(f32x16(&c[16..]), f32x16(&c[..16]));
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    fn f32x16(c: &[f32]) -> __m512 {
        let c: &[f32; 16] = c[..16].try_into().expect("16 values");
        _mm512_set_ps(
            c[15], c[14], c[13], c[12], c[11], c[10], c[9], c[8], c[7], c[6], c[5], c[4], c[3],
            c[2], c[1], c[0],
        )
    }

    /// 4 x 4 blocks: each weight quad is used against every row quad while it is in L1.
    #[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
    fn tile(
        x: &Packed,
        w: &Packed,
        rows: (usize, usize),
        cols: (usize, usize),
        out: &mut [f32],
        stride: usize,
    ) {
        let kv = x.kv;
        // Blocks of KB vectors (1024 values): a weight quad and a row quad of one block take
        // 2 x 8 KiB, so the weight quad stays in L1 while the row quads pass; partial sums are
        // added into `out`.
        for k0 in (0..kv).step_by(KB) {
            let len = KB.min(kv - k0);
            for c in (cols.0..cols.1).step_by(4) {
                let wq = &w.v[((c / 4) * kv + k0) * 4..][..len * 4];
                for r in (rows.0..rows.1).step_by(4) {
                    let xq = &x.v[((r / 4) * kv + k0) * 4..][..len * 4];
                    let mut acc = [[_mm512_setzero_ps(); 4]; 4];
                    for (xv, wv) in xq.as_chunks::<4>().0.iter().zip(wq.as_chunks::<4>().0) {
                        for i in 0..4 {
                            for cc in 0..4 {
                                acc[i][cc] = _mm512_dpbf16_ps(acc[i][cc], xv[i], wv[cc]);
                            }
                        }
                    }
                    for (i, row) in acc.iter().enumerate() {
                        if r + i >= rows.1 {
                            break;
                        }
                        for (cc, a) in row.iter().enumerate() {
                            if c + cc < cols.1 {
                                out[(r + i - rows.0) * stride + c + cc - cols.0] +=
                                    _mm512_reduce_add_ps(*a);
                            }
                        }
                    }
                }
            }
        }
    }
}
