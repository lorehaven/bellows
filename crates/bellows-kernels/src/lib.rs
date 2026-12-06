//! Compute kernels and their launchers.
//!
//! Sources are GLSL in `glsl/`, compiled by `scripts/shaders.sh` into the checked-in `spv/`
//! (so building needs no shader compiler). Each launcher validates sizes, packs push constants
//! and records one dispatch into a [`Recorder`]. Activations are f32; weights are bf16, fp8
//! e4m3 with block scales, int4 with group scales and zero points, or GGUF blocks (see
//! [`WeightFormat`]). Devices need 32- or 64-lane subgroups ([`Kernels::new`] refuses others).

use bellows_vk::{Buffer, BufferSlice, Context, Error, Kernel, Recorder, Result};
use std::collections::HashMap;

const EMBED: &[u8] = include_bytes!("../spv/embed.spv");
const RMSNORM: &[u8] = include_bytes!("../spv/rmsnorm.spv");
const MATMUL_BF16: &[u8] = include_bytes!("../spv/matmul_bf16.spv");
const MATVEC_BF16: &[u8] = include_bytes!("../spv/matvec_bf16.spv");
const MATVEC_FP8: &[u8] = include_bytes!("../spv/matvec_fp8.spv");
const MATMUL_COOP_FP8: &[u8] = include_bytes!("../spv/matmul_coop_fp8.spv");
const MATVEC_INT4: &[u8] = include_bytes!("../spv/matvec_int4.spv");
const MATMUL_COOP_INT4: &[u8] = include_bytes!("../spv/matmul_coop_int4.spv");
const MATMUL_COOP: &[u8] = include_bytes!("../spv/matmul_coop.spv");
const ATTENTION_COMBINE: &[u8] = include_bytes!("../spv/attention_combine.spv");
const FLASH_ATTENTION: &[u8] = include_bytes!("../spv/flash_attention.spv");
const QKV_ROPE_STORE: &[u8] = include_bytes!("../spv/qkv_rope_store.spv");
const PAGED_ATTENTION_FP8: &[u8] = include_bytes!("../spv/paged_attention_fp8.spv");
const FLASH_ATTENTION_FP8: &[u8] = include_bytes!("../spv/flash_attention_fp8.spv");
const QKV_ROPE_STORE_FP8: &[u8] = include_bytes!("../spv/qkv_rope_store_fp8.spv");
const ROPE: &[u8] = include_bytes!("../spv/rope.spv");
const PAGED_ATTENTION: &[u8] = include_bytes!("../spv/paged_attention.spv");
const KV_STORE: &[u8] = include_bytes!("../spv/kv_store.spv");
const GATHER_ROWS: &[u8] = include_bytes!("../spv/gather_rows.spv");
const ARGMAX: &[u8] = include_bytes!("../spv/argmax.spv");
const SILU_MUL: &[u8] = include_bytes!("../spv/silu_mul.spv");
const LAYERNORM: &[u8] = include_bytes!("../spv/layernorm.spv");
const GELU: &[u8] = include_bytes!("../spv/gelu.spv");
const CONV1D: &[u8] = include_bytes!("../spv/conv1d.spv");
const CONV_STATE: &[u8] = include_bytes!("../spv/conv_state.spv");
const GATED_DELTA: &[u8] = include_bytes!("../spv/gated_delta.spv");
const GATE_MUL: &[u8] = include_bytes!("../spv/gate_mul.spv");
const QUANT_FP8: &[u8] = include_bytes!("../spv/quant_fp8.spv");
const MATMUL_COOP_F8: &[u8] = include_bytes!("../spv/matmul_coop_f8.spv");
const MOE_MATVEC_BF16: &[u8] = include_bytes!("../spv/moe_matvec_bf16.spv");
const MOE_MATVEC_FP8: &[u8] = include_bytes!("../spv/moe_matvec_fp8.spv");
const MOE_MATVEC_INT4: &[u8] = include_bytes!("../spv/moe_matvec_int4.spv");
const MOE_ROUTE: &[u8] = include_bytes!("../spv/moe_route.spv");
const ZERO_U32: &[u8] = include_bytes!("../spv/zero_u32.spv");
const MOE_TILES: &[u8] = include_bytes!("../spv/moe_tiles.spv");
const MOE_COMBINE: &[u8] = include_bytes!("../spv/moe_combine.spv");
const MATVEC_GGUF: &[u8] = include_bytes!("../spv/matvec_gguf.spv");
const MATMUL_COOP_GGUF: &[u8] = include_bytes!("../spv/matmul_coop_gguf.spv");
const MOE_MATVEC_GGUF: &[u8] = include_bytes!("../spv/moe_matvec_gguf.spv");
const MOE_COOP_BF16: &[u8] = include_bytes!("../spv/moe_coop_bf16.spv");
const MOE_COOP_FP8: &[u8] = include_bytes!("../spv/moe_coop_fp8.spv");
const MOE_COOP_INT4: &[u8] = include_bytes!("../spv/moe_coop_int4.spv");
const MOE_COOP_GGUF: &[u8] = include_bytes!("../spv/moe_coop_gguf.spv");
const MATVEC_GGUF_Q8: &[u8] = include_bytes!("../spv/matvec_gguf_q8.spv");
const QUANT_Q8: &[u8] = include_bytes!("../spv/quant_q8.spv");

/// Names and bytes of every compiled kernel, for the freshness test.
pub const SPIRV: &[(&str, &[u8])] = &[
    ("embed", EMBED),
    ("rmsnorm", RMSNORM),
    ("matmul_bf16", MATMUL_BF16),
    ("matvec_bf16", MATVEC_BF16),
    ("matvec_fp8", MATVEC_FP8),
    ("matmul_coop_fp8", MATMUL_COOP_FP8),
    ("matvec_int4", MATVEC_INT4),
    ("matmul_coop_int4", MATMUL_COOP_INT4),
    ("matmul_coop", MATMUL_COOP),
    ("attention_combine", ATTENTION_COMBINE),
    ("flash_attention", FLASH_ATTENTION),
    ("qkv_rope_store", QKV_ROPE_STORE),
    ("paged_attention_fp8", PAGED_ATTENTION_FP8),
    ("flash_attention_fp8", FLASH_ATTENTION_FP8),
    ("qkv_rope_store_fp8", QKV_ROPE_STORE_FP8),
    ("rope", ROPE),
    ("paged_attention", PAGED_ATTENTION),
    ("kv_store", KV_STORE),
    ("gather_rows", GATHER_ROWS),
    ("argmax", ARGMAX),
    ("layernorm", LAYERNORM),
    ("gelu", GELU),
    ("conv1d", CONV1D),
    ("conv_state", CONV_STATE),
    ("gated_delta", GATED_DELTA),
    ("gate_mul", GATE_MUL),
    ("quant_fp8", QUANT_FP8),
    ("matmul_coop_f8", MATMUL_COOP_F8),
    ("moe_matvec_bf16", MOE_MATVEC_BF16),
    ("moe_matvec_fp8", MOE_MATVEC_FP8),
    ("moe_matvec_int4", MOE_MATVEC_INT4),
    ("moe_route", MOE_ROUTE),
    ("zero_u32", ZERO_U32),
    ("moe_tiles", MOE_TILES),
    ("moe_combine", MOE_COMBINE),
    ("matvec_gguf", MATVEC_GGUF),
    ("matmul_coop_gguf", MATMUL_COOP_GGUF),
    ("moe_matvec_gguf", MOE_MATVEC_GGUF),
    ("moe_coop_bf16", MOE_COOP_BF16),
    ("moe_coop_fp8", MOE_COOP_FP8),
    ("moe_coop_int4", MOE_COOP_INT4),
    ("moe_coop_gguf", MOE_COOP_GGUF),
    ("matvec_gguf_q8", MATVEC_GGUF_Q8),
    ("quant_q8", QUANT_Q8),
    ("silu_mul", SILU_MUL),
];

/// Rows of `x` one matmul workgroup handles (TM in `matmul_bf16.comp`).
const MATMUL_ROWS: u32 = 8;
/// Output columns per matmul workgroup.
const MATMUL_COLS: u32 = 4;

/// Output columns per matvec workgroup (COLS in `matvec_bf16.comp`).
const MATVEC_COLS: u32 = 4;
/// Rows of x the matvec variants are built for (NR): every count up to 6, so a pass of a few
/// rows (speculative decoding: 1 + drafts) does not run the 8-row build.
const MATVEC_ROWS: [u32; 7] = [1, 2, 3, 4, 5, 6, 8];

/// Output columns per thread group of a matvec build (CPT in `matvec.glsl`): with GGUF
/// weights (2-9 bytes per 8 weights against 32 bytes of x per row) builds for 2 rows and more
/// load x once for 4 columns, so 5 rows of the 27B's `IQ3_XXS` cost about what 1 does instead of
/// 2.8 times as much (`examples/gguf_matvec_bench.rs`). One row is fastest with one column, and
/// bf16 (16 bytes per 8 weights) gains nothing.
fn matvec_cpt(gguf: bool, nr: u32) -> u32 {
    if gguf && nr > 1 { 4 } else { 1 }
}
/// K step of the large-tile GEMM build (BK in `matmul_coop.comp`); every build needs K to be
/// a multiple of its own step.
const COOP_BK: u32 = 32;
/// Row multiple of the quantized activations of the float8 GEMM: a multiple of every build's
/// tile height.
const FP8_ACT_ROWS: u32 = 256;
/// Row tiles per group of the float8 GEMM's tile order (GROUP in `matmul_coop_f8.comp`).
const FP8_ACT_GROUP: u32 = 8;
/// Threads per GEMM workgroup (THREADS in `matmul_coop.comp`).
const COOP_THREADS: u32 = 256;

/// One build of the GEMM: its specialization and output tile.
#[derive(Debug)]
struct Coop {
    kernel: Kernel,
    /// Largest M this build is chosen for.
    max_rows: u32,
    bm: u32,
    bn: u32,
    bk: u32,
}

/// How a GEMM build arranges its subgroups.
#[derive(Debug, Clone, Copy)]
enum CoopShape {
    /// One 16-row strip, the subgroups side by side along N (M up to 16).
    Strip,
    /// The subgroups stacked along M, each two tiles wide (M up to 16 per subgroup).
    Stack,
    /// A 2 x (count / 2) subgroup grid of 4 x (8 / columns) accumulators: 128 x 128 tiles.
    Block,
}

impl Coop {
    /// Measured on RDNA3 with `examples/matmul_bench.rs`: the narrow builds keep enough
    /// workgroups in flight to stream the weight at near full bandwidth for few rows; the
    /// block build reuses fragments for compute-bound prefill.
    fn new(ctx: &Context, name: &str, spirv: &[u8], shape: CoopShape) -> Result<Self> {
        Self::with_spec(ctx, name, spirv, shape, &[])
    }

    /// As [`Coop::new`], with specialization constants after the five layout ones.
    fn with_spec(
        ctx: &Context,
        name: &str,
        spirv: &[u8],
        shape: CoopShape,
        extra: &[u32],
    ) -> Result<Self> {
        Self::build(ctx, name, spirv, shape, extra, false)
    }

    /// The mixture-of-experts builds (`moe_coop_*.comp`): expert lists and counts at bindings 5 and 6, and
    /// two more push constants.
    fn moe(
        ctx: &Context,
        name: &str,
        spirv: &[u8],
        shape: CoopShape,
        extra: &[u32],
    ) -> Result<Self> {
        Self::build(ctx, name, spirv, shape, extra, true)
    }

    fn build(
        ctx: &Context,
        name: &str,
        spirv: &[u8],
        shape: CoopShape,
        extra: &[u32],
        moe: bool,
    ) -> Result<Self> {
        let subgroups = (COOP_THREADS / ctx.info().subgroup_size.max(1)).clamp(2, 16);
        let (wm, wn, sgm, sgn, bk) = match shape {
            CoopShape::Strip => (1, 1, 1, subgroups, 128),
            CoopShape::Stack => (1, 2, subgroups, 1, 128),
            CoopShape::Block => (4, (8 / (subgroups / 2)).max(1), 2, subgroups / 2, COOP_BK),
        };
        let (bm, bn) = (sgm * wm * 16, sgn * wn * 16);
        let max_rows = match shape {
            CoopShape::Strip | CoopShape::Stack => bm,
            CoopShape::Block => u32::MAX,
        };
        let spec: Vec<u32> = [wm, wn, sgm, sgn, bk]
            .into_iter()
            .chain(extra.iter().copied())
            .collect();
        let kernel = if moe {
            ctx.kernel(name, spirv, 7, MATMUL_PUSH + 12, &spec)?
        } else {
            ctx.kernel(name, spirv, 5, MATMUL_PUSH, &spec)?
        };
        Ok(Self {
            kernel,
            max_rows,
            bm,
            bn,
            bk,
        })
    }
}

/// Push-constant bytes of the matvec and GEMM kernels (`weights.glsl`).
const MATMUL_PUSH: u32 = 36;

/// How a weight matrix `[n, k]` is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    /// bf16, two per uint.
    Bf16,
    /// float8 e4m3, four per uint, with f32 scales `[ceil(n / bn), ceil(k / bk)]`: per tensor
    /// (bn = n, bk = k), per output channel (bn = 1, bk = k) or per block (128 x 128).
    /// `bk` is a multiple of 8.
    Fp8 { bn: u32, bk: u32 },
    /// Unsigned 4-bit, eight per uint along k (k = 8j + i at bits 4i), with a uint per row and
    /// group of `group` along k holding `packHalf2x16(scale, zero)`: `w = (q - zero) * scale`.
    /// `group` is a multiple of 8. GPTQ/compressed-tensors and AWQ checkpoints load into it.
    Int4 { group: u32 },
    /// llama.cpp GGUF blocks of ggml type `ty` (see [`GGUF_TYPES`]), each row `k / qk` blocks
    /// in 4-byte aligned slots. The kernels for a type exist after [`Kernels::prepare_gguf`].
    Gguf { ty: u32 },
}

pub mod gguf_tables;

/// The i-quant tables as the GGUF kernels read them (binding 3): `iq2xxs_grid` as 512 words,
/// `iq3xxs_grid` as 256, the 16 IQ4 levels as f32 bits.
fn gguf_table_words() -> Vec<u32> {
    let mut w = Vec::with_capacity(512 + 256 + 16);
    for g in gguf_tables::IQ2XXS_GRID {
        w.push(g as u32);
        w.push((g >> 32) as u32);
    }
    w.extend(gguf_tables::IQ3XXS_GRID);
    w.extend(
        gguf_tables::IQ4NL_VALUES
            .iter()
            .map(|&v| f32::from(v).to_bits()),
    );
    w
}

/// GGUF types the kernels decode: (ggml type id, weights per block, bytes per block slot).
pub const GGUF_TYPES: [(u32, u32, u32); 12] = [
    (2, 32, 20),    // Q4_0
    (3, 32, 20),    // Q4_1
    (6, 32, 24),    // Q5_0
    (7, 32, 24),    // Q5_1
    (8, 32, 36),    // Q8_0
    (20, 32, 20),   // IQ4_NL
    (12, 256, 144), // Q4_K
    (13, 256, 176), // Q5_K
    (14, 256, 212), // Q6_K
    (23, 256, 136), // IQ4_XS
    (18, 256, 100), // IQ3_XXS
    (16, 256, 68),  // IQ2_XXS
];

/// Weights per block and bytes per slot of a GGUF type.
fn gguf_layout(ty: u32) -> Result<(u32, u32)> {
    GGUF_TYPES
        .iter()
        .find(|t| t.0 == ty)
        .map(|t| (t.1, t.2))
        .ok_or_else(|| Error::Usage(format!("GGUF type {ty} has no kernel")))
}

impl WeightFormat {
    /// Slot in the per-format kernel arrays; GGUF kernels live in [`GgufKernels`].
    fn index(self) -> usize {
        match self {
            Self::Bf16 | Self::Gguf { .. } => 0,
            Self::Fp8 { .. } => 1,
            Self::Int4 { .. } => 2,
        }
    }
}

/// A weight matrix on the device, as the matmul kernels take it.
#[derive(Debug, Clone, Copy)]
pub struct WeightRef<'a> {
    pub data: BufferSlice<'a>,
    /// Scales of the quantized formats.
    pub scales: Option<BufferSlice<'a>>,
    pub format: WeightFormat,
    /// f32 `[n]` added to every output row.
    pub bias: Option<BufferSlice<'a>>,
}

impl<'a> From<BufferSlice<'a>> for WeightRef<'a> {
    /// bf16 weights.
    fn from(data: BufferSlice<'a>) -> Self {
        Self {
            data,
            scales: None,
            format: WeightFormat::Bf16,
            bias: None,
        }
    }
}

/// Which matmul kernel runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatmulKind {
    /// Chosen from the shape: `Basic` when K is not a multiple of 8; matvec for up to 8 rows
    /// (FP8 weights: up to 2); else the GEMM if the device has cooperative matrices and K is a
    /// multiple of 32; else matvec in blocks of 8 rows. FP8 matvec reads 8 bytes of weights per
    /// 8 x values per row, so from 4 rows on it is bound by the x loads (about 210 GB/s at 8
    /// rows on an R9700, against about 490 for the GEMM).
    Auto,
    /// The first draft kernel (any even K).
    Basic,
    /// Matrix-vector, 8 weights per thread step (K % 8 == 0).
    Matvec,
    /// Cooperative-matrix GEMM (K % 32 == 0, device support needed).
    Coop,
}

/// Little-endian push-constant builder.
#[derive(Debug, Default)]
struct Push(Vec<u8>);

impl Push {
    fn u(mut self, v: u32) -> Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn f(mut self, v: f32) -> Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}

fn need(cond: bool, what: impl FnOnce() -> String) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(Error::Usage(what()))
    }
}

fn fits(slice: &BufferSlice<'_>, elems: u64, name: &str, kernel: &str) -> Result<()> {
    need(slice.len() >= elems * 4, || {
        format!(
            "{kernel}: {name} has {} bytes, needs {}",
            slice.len(),
            elems * 4
        )
    })
}

/// `slice` holds one or more whole units of `unit` 32-bit values (tables indexed by GPU data:
/// the indices cannot be checked here, only that the table is not cut). A unit of 0 is not
/// checked.
fn whole(slice: &BufferSlice<'_>, unit: u64, name: &str, kernel: &str) -> Result<()> {
    let bytes = unit * 4;
    need(
        bytes == 0 || (slice.len() >= bytes && slice.len().is_multiple_of(bytes)),
        || {
            format!(
                "{kernel}: {name} has {} bytes, not whole units of {bytes}",
                slice.len()
            )
        },
    )
}

/// Spreads `blocks` workgroups over x and y so neither exceeds the device limit.
fn spread(ctx: &Context, blocks: u32) -> [u32; 2] {
    let max_x = ctx.info().max_workgroup_count[0].min(65_535);
    if blocks <= max_x {
        [blocks, 1]
    } else {
        [max_x, blocks.div_ceil(max_x)]
    }
}

/// GGUF matmul kernels, per ggml type, built on request (a model uses a few of the types).
#[derive(Debug, Default)]
struct GgufKernels {
    /// [`gguf_table_words`] on the device, once a type is prepared.
    tables: Option<bellows_vk::Buffer>,
    matvec: HashMap<u32, Vec<Kernel>>,
    coop: HashMap<u32, Vec<Coop>>,
    moe: HashMap<u32, Vec<Kernel>>,
    /// The mixture-of-experts GEMM per type, on devices with cooperative matrices.
    moe_coop: HashMap<u32, Coop>,
    /// The int8-activation `IQ3_XXS` matvec (per row count), `quant_q8` and its scratch, on
    /// devices with accelerated packed int8 dot products.
    q8: Option<Q8Kernels>,
}

#[derive(Debug)]
struct Q8Kernels {
    matvec: Vec<Kernel>,
    quant: Kernel,
    /// int8 x `[Q8_MAX_ELEMS]` bytes and its block scales `[Q8_MAX_ELEMS / 32]` floats.
    q: Buffer,
    d: Buffer,
}

/// Elements of x (rows times k) the int8 scratch takes; larger inputs use the f32 matvec.
const Q8_MAX_ELEMS: u64 = 64 * 32768;

/// All kernels, built once per context.
#[derive(Debug)]
pub struct Kernels {
    gguf: GgufKernels,
    ctx: Context,
    embed: Kernel,
    rmsnorm: Kernel,
    matmul_bf16: Kernel,
    /// Per weight format (see [`WeightFormat::index`]), per row count.
    matvec: [Vec<Kernel>; 3],
    /// GEMM builds per weight format, narrowest first; the last takes any M.
    matmul_coop: Option<[Vec<Coop>; 3]>,
    /// The float8 x float8 GEMM builds (narrowest first) and the activation quantizer, on
    /// devices with e4m3 cooperative matrices.
    fp8_act: Option<(Vec<Coop>, Kernel)>,
    /// Room for the quantized activations of `MatmulKind::Auto`'s float8 path (bytes, scales),
    /// set by [`Kernels::set_fp8_act_scratch`].
    fp8_scratch: Option<(Buffer, Buffer)>,
    rope: Kernel,
    /// Per [`KvFormat`], per keys per subgroup step (1, 2, 4).
    paged_attention: [[Kernel; 3]; 2],
    attention_combine: Kernel,
    subgroup_size: u32,
    flash: [Flash; 2],
    qkv_rope_store: [Kernel; 2],
    kv_store: Kernel,
    gather_rows: Kernel,
    argmax: Kernel,
    silu_mul: Kernel,
    layernorm: Kernel,
    gelu: Kernel,
    conv1d: Kernel,
    conv_state: Kernel,
    gated_delta: Kernel,
    gate_mul: Kernel,
    /// Per weight format, builds of [`MOE_ROWS`] pairs per workgroup.
    moe_matvec: [Vec<Kernel>; 3],
    /// Per weight format, the mixture-of-experts GEMM (the 128 x 128 block build), on devices with cooperative
    /// matrices.
    moe_coop: Option<[Coop; 3]>,
    moe_route: Kernel,
    zero_u32: Kernel,
    moe_tiles: Kernel,
    moe_combine: Kernel,
}

/// How the mixture-of-experts matvec cuts `pairs` spread over `experts` into tiles (an expert's next `nr`
/// pairs): the kernel variant index, `nr`, the tile count upper bound (at most `min(experts,
/// pairs)` experts have pairs, each with one partly filled tile at most) and the grid's `y`
/// and total tile slots (`y` times its `z`; the slots past the bound hold no tile).
fn moe_tile_grid(pairs: u32, experts: u32) -> (usize, u32, u32, u32, u32) {
    // Measured on the R9700 with Qwen3.5-35B-A3B's shapes (examples/moe_bench.rs): one pair
    // per workgroup is fastest up to 16 rows of top 8 (128 pairs), then two share each weight
    // load up to 48 rows, four beyond; eight only pays where the GEMM would take over (which
    // may be unavailable).
    let i = if u64::from(pairs) * 2 <= u64::from(experts) {
        0
    } else if u64::from(pairs) <= u64::from(experts) * 3 / 2 {
        1
    } else if u64::from(pairs) < u64::from(experts) * MOE_GEMM_PAIRS_PER_EXPERT {
        2
    } else {
        3
    };
    let nr = MOE_ROWS[i];
    let used = experts.min(pairs);
    let tiles = (pairs + used * (nr - 1)).div_ceil(nr);
    let gy = tiles.min(65_535);
    (i, nr, tiles, gy, gy * tiles.div_ceil(gy))
}

impl Kernels {
    /// Builds the kernels.
    #[allow(clippy::too_many_lines)]
    pub fn new(ctx: &Context) -> Result<Self> {
        // The attention kernels hold a 256-dim head in at most 4 words per lane over at most 4
        // subgroups of a 128-thread workgroup, and the GEMM tiles assume 32 or 64 lanes: other
        // subgroup sizes would compute wrong results, so they are refused.
        let sgs = ctx.info().subgroup_size;
        if sgs != 32 && sgs != 64 {
            return Err(Error::Usage(format!(
                "{}: subgroups of {sgs} lanes are not supported (bellows' kernels need 32 or 64)",
                ctx.info().name
            )));
        }
        Ok(Self {
            gguf: GgufKernels::default(),
            ctx: ctx.clone(),
            embed: ctx.kernel("embed", EMBED, 3, 12, &[])?,
            rmsnorm: ctx.kernel("rmsnorm", RMSNORM, 3, 16, &[])?,
            matmul_bf16: ctx.kernel("matmul_bf16", MATMUL_BF16, 3, 16, &[])?,
            matvec: {
                let rows = |f: &str, spirv: &[u8]| -> Result<Vec<Kernel>> {
                    MATVEC_ROWS
                        .iter()
                        .map(|&nr| {
                            ctx.kernel(
                                &format!("matvec_{f}x{nr}"),
                                spirv,
                                5,
                                MATMUL_PUSH,
                                &[nr, 0, matvec_cpt(false, nr)],
                            )
                        })
                        .collect()
                };
                [
                    rows("bf16", MATVEC_BF16)?,
                    rows("fp8", MATVEC_FP8)?,
                    rows("int4", MATVEC_INT4)?,
                ]
            },
            matmul_coop: if ctx.info().float16 && ctx.info().coop_f16.contains(&[16, 16, 16]) {
                let builds = |f: &str, spirv: &[u8]| -> Result<Vec<Coop>> {
                    Ok(vec![
                        Coop::new(
                            ctx,
                            &format!("matmul_coop_{f}_strip"),
                            spirv,
                            CoopShape::Strip,
                        )?,
                        Coop::new(
                            ctx,
                            &format!("matmul_coop_{f}_stack"),
                            spirv,
                            CoopShape::Stack,
                        )?,
                        Coop::new(
                            ctx,
                            &format!("matmul_coop_{f}_block"),
                            spirv,
                            CoopShape::Block,
                        )?,
                    ])
                };
                Some([
                    builds("bf16", MATMUL_COOP)?,
                    builds("fp8", MATMUL_COOP_FP8)?,
                    builds("int4", MATMUL_COOP_INT4)?,
                ])
            } else {
                None
            },
            fp8_act: if ctx.info().coop_fp8.contains(&[16, 16, 16]) {
                let subgroups = (COOP_THREADS / ctx.info().subgroup_size.max(1)).clamp(2, 16);
                // Measured on an R9700 (wave64, 4 subgroups) with examples/coop_sweep.rs: the
                // stack build (64 x 16 tiles, 256-byte slices) streams the weight at 530-570
                // GB/s for 8 to 64 rows; the block build (128 x 128, 128-byte slices, groups of 8
                // row tiles) reaches about 240 TFLOP/s on prefill shapes.
                let build =
                    |name: &str, [wm, wn, sgm, sgn, bk]: [u32; 5], max_rows: u32| -> Result<Coop> {
                        let kernel = ctx.kernel(
                            name,
                            MATMUL_COOP_F8,
                            6,
                            MATMUL_PUSH,
                            &[wm, wn, sgm, sgn, bk, FP8_ACT_GROUP],
                        )?;
                        Ok(Coop {
                            kernel,
                            max_rows,
                            bm: sgm * wm * 16,
                            bn: sgn * wn * 16,
                            bk,
                        })
                    };
                Some((
                    vec![
                        build(
                            "matmul_coop_f8_stack",
                            [1, 1, subgroups, 1, 256],
                            subgroups * 16,
                        )?,
                        build(
                            "matmul_coop_f8_block",
                            [4, 4, 2, subgroups / 2, 128],
                            u32::MAX,
                        )?,
                    ],
                    ctx.kernel("quant_fp8", QUANT_FP8, 3, 8, &[])?,
                ))
            } else {
                None
            },
            fp8_scratch: None,
            rope: ctx.kernel("rope", ROPE, 3, 12, &[])?,
            paged_attention: [
                [
                    ctx.kernel("paged_attention", PAGED_ATTENTION, 8, 40, &[1])?,
                    ctx.kernel("paged_attention_k2", PAGED_ATTENTION, 8, 40, &[2])?,
                    ctx.kernel("paged_attention_k4", PAGED_ATTENTION, 8, 40, &[4])?,
                ],
                [
                    ctx.kernel("paged_attention_fp8", PAGED_ATTENTION_FP8, 8, 40, &[1])?,
                    ctx.kernel("paged_attention_fp8_k2", PAGED_ATTENTION_FP8, 8, 40, &[2])?,
                    ctx.kernel("paged_attention_fp8_k4", PAGED_ATTENTION_FP8, 8, 40, &[4])?,
                ],
            ],
            subgroup_size: ctx.info().subgroup_size,
            attention_combine: ctx.kernel("attention_combine", ATTENTION_COMBINE, 3, 20, &[])?,
            flash: [
                Flash::new(ctx, "flash_attention", FLASH_ATTENTION, true)?,
                Flash::new(ctx, "flash_attention_fp8", FLASH_ATTENTION_FP8, false)?,
            ],
            qkv_rope_store: [
                ctx.kernel("qkv_rope_store", QKV_ROPE_STORE, 9, 36, &[])?,
                ctx.kernel("qkv_rope_store_fp8", QKV_ROPE_STORE_FP8, 9, 36, &[])?,
            ],
            kv_store: ctx.kernel("kv_store", KV_STORE, 3, 8, &[])?,
            gather_rows: ctx.kernel("gather_rows", GATHER_ROWS, 3, 8, &[])?,
            argmax: ctx.kernel("argmax", ARGMAX, 2, 8, &[])?,
            silu_mul: ctx.kernel("silu_mul", SILU_MUL, 2, 8, &[])?,
            layernorm: ctx.kernel("layernorm", LAYERNORM, 4, 12, &[])?,
            gelu: ctx.kernel("gelu", GELU, 1, 8, &[])?,
            conv1d: ctx.kernel("conv1d", CONV1D, 6, 12, &[CONV_KERNEL])?,
            conv_state: ctx.kernel("conv_state", CONV_STATE, 3, 12, &[CONV_KERNEL])?,
            gated_delta: ctx.kernel(
                "gated_delta",
                GATED_DELTA,
                8,
                36,
                &[DELTA_HEAD_DIM, DELTA_SPLIT],
            )?,
            gate_mul: ctx.kernel("gate_mul", GATE_MUL, 2, 20, &[])?,
            moe_matvec: {
                let rows = |f: &str, spirv: &[u8]| -> Result<Vec<Kernel>> {
                    MOE_ROWS
                        .iter()
                        .map(|&nr| {
                            ctx.kernel(
                                &format!("moe_matvec_{f}x{nr}"),
                                spirv,
                                7,
                                MATMUL_PUSH + 12,
                                &[nr],
                            )
                        })
                        .collect()
                };
                [
                    rows("bf16", MOE_MATVEC_BF16)?,
                    rows("fp8", MOE_MATVEC_FP8)?,
                    rows("int4", MOE_MATVEC_INT4)?,
                ]
            },
            moe_coop: if ctx.info().float16 && ctx.info().coop_f16.contains(&[16, 16, 16]) {
                let build = |f: &str, spirv: &[u8]| {
                    Coop::moe(ctx, &format!("moe_coop_{f}"), spirv, CoopShape::Block, &[])
                };
                Some([
                    build("bf16", MOE_COOP_BF16)?,
                    build("fp8", MOE_COOP_FP8)?,
                    build("int4", MOE_COOP_INT4)?,
                ])
            } else {
                None
            },
            moe_route: ctx.kernel("moe_route", MOE_ROUTE, 4, 20, &[])?,
            zero_u32: ctx.kernel("zero_u32", ZERO_U32, 1, 4, &[])?,
            moe_tiles: ctx.kernel("moe_tiles", MOE_TILES, 1, 12, &[])?,
            moe_combine: ctx.kernel("moe_combine", MOE_COMBINE, 3, 12, &[])?,
        })
    }

    /// `out[r, :] = table[ids[r], :]`; table bf16 `[vocab, dim]`.
    pub fn embed<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        ids: BufferSlice<'a>,
        table: BufferSlice<'a>,
        out: BufferSlice<'a>,
        rows: u32,
        dim: u32,
    ) -> Result<()> {
        self.embed_with(rec, ids, table, out, rows, dim, false)
    }

    /// [`embed`](Self::embed), adding to `out` instead (position embeddings).
    pub fn embed_add<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        ids: BufferSlice<'a>,
        table: BufferSlice<'a>,
        out: BufferSlice<'a>,
        rows: u32,
        dim: u32,
    ) -> Result<()> {
        self.embed_with(rec, ids, table, out, rows, dim, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn embed_with<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        ids: BufferSlice<'a>,
        table: BufferSlice<'a>,
        out: BufferSlice<'a>,
        rows: u32,
        dim: u32,
        accumulate: bool,
    ) -> Result<()> {
        need(dim.is_multiple_of(2), || "embed: odd dim".into())?;
        need(
            table.len() >= u64::from(dim) * 2 && table.len().is_multiple_of(u64::from(dim) * 2),
            || {
                format!(
                    "embed: a table of {} bytes is not rows of {dim} bf16 values",
                    table.len()
                )
            },
        )?;
        fits(&ids, u64::from(rows), "ids", "embed")?;
        fits(&out, u64::from(rows) * u64::from(dim), "out", "embed")?;
        let push = Push::default().u(rows).u(dim).u(u32::from(accumulate));
        rec.dispatch(
            &self.embed,
            &[ids, table, out],
            &push.0,
            [(dim / 2).div_ceil(256), rows, 1],
        )
    }

    /// Layer norm of `rows` rows of `dim` with weight and bias f32 `[dim]`. `out` may be `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        weight: BufferSlice<'a>,
        bias: BufferSlice<'a>,
        out: BufferSlice<'a>,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        let elems = u64::from(rows) * u64::from(dim);
        fits(&x, elems, "x", "layernorm")?;
        fits(&out, elems, "out", "layernorm")?;
        fits(&weight, u64::from(dim), "weight", "layernorm")?;
        fits(&bias, u64::from(dim), "bias", "layernorm")?;
        let push = Push::default().u(rows).u(dim).f(eps);
        let [gx, gy] = spread(&self.ctx, rows);
        rec.dispatch(
            &self.layernorm,
            &[x, weight, bias, out],
            &push.0,
            [gx, gy, 1],
        )
    }

    /// Causal depthwise convolution (width [`CONV_KERNEL`]) + `SiLU` of the first `channels`
    /// floats of rows of `stride`, continuing each sequence from its state: `info [rows, 3]` =
    /// (state slot, first row of the sequence in the batch, the position of that first row);
    /// each row's own position comes from `positions`. See `conv1d.comp`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        [x, w, state, info, positions, out]: [BufferSlice<'a>; 6],
        rows: u32,
        channels: u32,
        stride: u32,
    ) -> Result<()> {
        need(stride >= channels, || {
            "conv1d: stride below channels".into()
        })?;
        fits(
            &x,
            u64::from(rows.saturating_sub(1)) * u64::from(stride) + u64::from(channels),
            "x",
            "conv1d",
        )?;
        fits(
            &w,
            u64::from(channels) * u64::from(CONV_KERNEL),
            "w",
            "conv1d",
        )?;
        fits(&info, u64::from(rows) * 3, "info", "conv1d")?;
        fits(&out, u64::from(rows) * u64::from(channels), "out", "conv1d")?;
        fits(&positions, u64::from(rows), "positions", "conv1d")?;
        whole(
            &state,
            u64::from(CONV_KERNEL - 1) * u64::from(channels),
            "state (slots of K - 1 rows)",
            "conv1d",
        )?;
        let push = Push::default().u(rows).u(channels).u(stride);
        rec.dispatch(
            &self.conv1d,
            &[x, w, state, info, positions, out],
            &push.0,
            [channels.div_ceil(256), rows, 1],
        )
    }

    /// After [`conv1d`](Self::conv1d): each sequence's state keeps its last inputs. `seqs [n,
    /// SEQ_RUN]` = (first row, rows, state slot, first position, snapshot slot); a snapshot slot
    /// other than [`NO_SNAPSHOT`] also gets the state after each row but the last, in slots
    /// `snapshot + row`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_state<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        state: BufferSlice<'a>,
        seqs: BufferSlice<'a>,
        n: u32,
        channels: u32,
        stride: u32,
    ) -> Result<()> {
        need(stride >= channels, || {
            "conv_state: stride below channels".into()
        })?;
        fits(
            &seqs,
            u64::from(n) * u64::from(SEQ_RUN),
            "seqs",
            "conv_state",
        )?;
        fits(&x, u64::from(channels), "x", "conv_state")?;
        whole(
            &state,
            u64::from(CONV_KERNEL - 1) * u64::from(channels),
            "state (slots of K - 1 rows)",
            "conv_state",
        )?;
        let push = Push::default().u(n).u(channels).u(stride);
        rec.dispatch(
            &self.conv_state,
            &[x, state, seqs],
            &push.0,
            [channels.div_ceil(256), n, 1],
        )
    }

    /// The gated delta rule over each sequence's rows, gated RMS norm included (see
    /// `gated_delta.comp`): `[conv, proj, a_log, dt_bias, norm_w, state, seqs, out]`, `seqs` as
    /// in [`conv_state`](Self::conv_state) (snapshots of the state after each row but the last).
    pub fn gated_delta<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        buffers: [BufferSlice<'a>; 8],
        n: u32,
        shape: DeltaShape,
    ) -> Result<()> {
        let DeltaShape {
            k_heads,
            v_heads,
            channels,
            pstride,
            z_off,
            b_off,
            a_off,
            eps,
            tiled,
        } = shape;
        let d = DELTA_HEAD_DIM;
        need(
            k_heads > 0
                && v_heads.is_multiple_of(k_heads)
                && channels == (2 * k_heads + v_heads) * d,
            || format!("gated_delta: bad shape {shape:?}"),
        )?;
        need(
            z_off + v_heads * d <= pstride
                && b_off + v_heads <= pstride
                && a_off + v_heads <= pstride,
            || format!("gated_delta: offsets outside the row {shape:?}"),
        )?;
        let [conv, proj, a_log, dt_bias, norm_w, state, seqs, out] = &buffers;
        let op = "gated_delta";
        fits(seqs, u64::from(n) * u64::from(SEQ_RUN), "seqs", op)?;
        fits(conv, u64::from(channels), "conv", op)?;
        fits(proj, u64::from(pstride), "proj", op)?;
        fits(a_log, u64::from(v_heads), "a_log", op)?;
        fits(dt_bias, u64::from(v_heads), "dt_bias", op)?;
        fits(norm_w, u64::from(d), "norm_w", op)?;
        whole(
            state,
            u64::from(v_heads) * u64::from(d) * u64::from(d),
            "state (slots of nv x DK x DV)",
            op,
        )?;
        fits(out, u64::from(v_heads) * u64::from(d), "out", op)?;
        let push = Push::default()
            .u(k_heads)
            .u(v_heads)
            .u(channels)
            .u(pstride)
            .u(z_off)
            .u(b_off)
            .u(a_off)
            .f(eps)
            .u(u32::from(tiled));
        rec.dispatch(&self.gated_delta, &buffers, &push.0, [v_heads, n, 1])
    }

    /// Mixture-of-experts routing: zeroes `counts [E]`, then per row the softmax of `logits
    /// [rows, E]`, its top k (renormalised with `renorm`) into `weights [rows, top_k]`, and each
    /// pair id `row * top_k + slot` appended to `lists [E, cap]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        logits: BufferSlice<'a>,
        weights: BufferSlice<'a>,
        lists: BufferSlice<'a>,
        counts: BufferSlice<'a>,
        shape: MoeShape,
        renorm: bool,
    ) -> Result<()> {
        let MoeShape {
            rows,
            experts,
            top_k,
            cap,
        } = shape;
        need(
            experts > 0
                && experts <= MOE_MAX_EXPERTS
                && top_k > 0
                && top_k <= MOE_MAX_TOP_K.min(experts)
                && cap >= rows,
            || format!("moe_route: bad shape {shape:?}"),
        )?;
        fits(
            &logits,
            u64::from(rows) * u64::from(experts),
            "logits",
            "moe_route",
        )?;
        fits(
            &weights,
            u64::from(rows) * u64::from(top_k),
            "weights",
            "moe_route",
        )?;
        fits(
            &lists,
            u64::from(experts) * u64::from(cap),
            "lists",
            "moe_route",
        )?;
        let (_, nr, _, _, slots) = moe_tile_grid(rows * top_k, experts);
        fits(
            &counts,
            u64::from(experts) + u64::from(slots),
            "counts (the experts' counts and the tile table)",
            "moe_route",
        )?;
        // A compute dispatch, not `rec.fill`: a transfer command between compute ones is slower.
        rec.dispatch(
            &self.zero_u32,
            &[counts],
            &Push::default().u(experts).0,
            [experts.div_ceil(256), 1, 1],
        )?;
        let push = Push::default()
            .u(rows)
            .u(experts)
            .u(top_k)
            .u(cap)
            .u(u32::from(renorm));
        rec.dispatch(
            &self.moe_route,
            &[logits, weights, lists, counts],
            &push.0,
            [rows, 1, 1],
        )?;
        rec.dispatch(
            &self.moe_tiles,
            &[counts],
            &Push::default().u(experts).u(nr).u(slots).0,
            [1, 1, 1],
        )
    }

    /// The experts' matmuls after [`moe_route`](Self::moe_route): `w` stacks every expert's
    /// `[n, k]` weight (`[E * n, k]`); for each pair, `y[pair, :] (+)= W_e . x[pair / xdiv, :]`
    /// (`xdiv = top_k` reads the token rows, 1 the pairs' own rows). `y` has `rows * top_k` rows.
    /// From 6 pairs per expert it runs on the GEMM (see [`moe_uses_gemm`](Self::moe_uses_gemm)).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)] // checks, then one dispatch
    pub fn moe_matmul<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        w: impl Into<WeightRef<'a>>,
        y: BufferSlice<'a>,
        [lists, counts]: [BufferSlice<'a>; 2],
        shape: MoeShape,
        n: u32,
        k: u32,
        xdiv: u32,
        accumulate: bool,
    ) -> Result<()> {
        let w: WeightRef<'a> = w.into();
        let MoeShape {
            rows,
            experts,
            top_k,
            cap,
        } = shape;
        let pairs = rows * top_k;
        need(
            k.is_multiple_of(8) && rows > 0 && (xdiv == 1 || xdiv == top_k),
            || format!("moe_matmul: bad k {k} or xdiv {xdiv}"),
        )?;
        need(w.bias.is_none(), || "moe_matmul: no bias".into())?;
        need(
            experts > 0 && top_k > 0 && top_k <= experts && cap >= rows,
            || format!("moe_matmul: bad shape {shape:?}"),
        )?;
        fits(
            &lists,
            u64::from(experts) * u64::from(cap),
            "lists",
            "moe_matmul",
        )?;
        let (i, _, tiles, gy, slots) = moe_tile_grid(pairs, experts);
        fits(
            &counts,
            u64::from(experts) + u64::from(slots),
            "counts (the experts' counts and the tile table)",
            "moe_matmul",
        )?;
        let x_rows = if xdiv == 1 { pairs } else { rows };
        fits(&x, u64::from(x_rows) * u64::from(k), "x", "moe_matmul")?;
        fits(&y, u64::from(pairs) * u64::from(n), "y", "moe_matmul")?;
        let en = experts * n;
        let (wbytes, bn, bk) = match w.format {
            WeightFormat::Bf16 => (u64::from(en) * u64::from(k) * 2, en, k),
            WeightFormat::Fp8 { bn, bk } => {
                need(
                    bn > 0 && bk > 0 && bk.is_multiple_of(8) && (bn == 1 || n.is_multiple_of(bn)),
                    || format!("moe_matmul: fp8 blocks {bn} x {bk} cut experts of {n} rows"),
                )?;
                (u64::from(en) * u64::from(k), bn, bk)
            }
            WeightFormat::Int4 { group } => {
                need(group > 0 && group.is_multiple_of(8), || {
                    format!("moe_matmul: bad int4 group {group}")
                })?;
                (u64::from(en) * u64::from(k) / 2, 1, group)
            }
            WeightFormat::Gguf { ty } => {
                let (qk, slot) = gguf_layout(ty)?;
                need(k.is_multiple_of(qk), || {
                    format!("moe_matmul: k {k} is not whole GGUF blocks of {qk}")
                })?;
                (u64::from(en) * u64::from(k / qk) * u64::from(slot), 1, qk)
            }
        };
        need(w.data.len() >= wbytes, || {
            "moe_matmul: weight too small".into()
        })?;
        let kblocks = k.div_ceil(bk);
        let scales = match w.format {
            WeightFormat::Bf16 => w.data,
            WeightFormat::Gguf { ty } => self.gguf_tables(ty)?,
            _ => {
                let s = w.scales.ok_or_else(|| {
                    Error::Usage("moe_matmul: quantized weight without scales".into())
                })?;
                fits(
                    &s,
                    u64::from(en.div_ceil(bn)) * u64::from(kblocks),
                    "scales",
                    "moe_matmul",
                )?;
                s
            }
        };
        let push = Push::default()
            .u(pairs)
            .u(n)
            .u(k)
            .u(u32::from(accumulate))
            .u(bn)
            .u(bk)
            .u(kblocks)
            .u(0)
            .u(n)
            .u(cap)
            .u(xdiv)
            .u(experts);
        // From 6 pairs per expert (prefill): the GEMM on the matrix units.
        if let Some(c) = self.moe_coop_build(&w, pairs, experts, k) {
            let [gx, gy] = spread(&self.ctx, cap.div_ceil(c.bm) * n.div_ceil(c.bn));
            return rec.dispatch(
                &c.kernel,
                &[x, w.data, y, scales, y, lists, counts],
                &push.0,
                [gx, gy, experts],
            );
        }
        let kernel = match w.format {
            WeightFormat::Gguf { ty } => &self
                .gguf
                .moe
                .get(&ty)
                .ok_or_else(|| Self::gguf_missing(ty, "moe_matmul"))?[i],
            _ => &self.moe_matvec[w.format.index()][i],
        };
        rec.dispatch(
            kernel,
            &[x, w.data, y, scales, y, lists, counts],
            &push.0,
            [n.div_ceil(MATVEC_COLS), gy, tiles.div_ceil(gy)],
        )
    }

    /// Whether [`moe_matmul`](Self::moe_matmul) of weight `w` over `pairs` (rows times top k)
    /// spread over `experts`, with input width `k`, runs on the GEMM (the matrix units) rather
    /// than the matvec.
    pub fn moe_uses_gemm(&self, w: &WeightRef<'_>, pairs: u32, experts: u32, k: u32) -> bool {
        self.moe_coop_build(w, pairs, experts, k).is_some()
    }

    /// The mixture-of-experts GEMM, if it is used for `pairs` spread over `experts`: on devices with
    /// cooperative matrices, from 6 pairs per expert on average, unless `BELLOWS_MOE_GEMM=0`.
    /// Measured with 256 experts of Qwen3.5-35B-A3B's shapes (`examples/moe_bench.rs`, `Q4_K`
    /// gate|up and `Q6_K` down, tile table matvec): on an R9700 the matvec (4 pairs per
    /// workgroup) stays ahead up to 128 rows (2.1 against 2.5 ms) and the GEMM wins from about
    /// 192 to 256 (2.6 against 3.5 ms at 256); the 7900 XTX crosses at about 8.
    fn moe_coop_build(&self, w: &WeightRef<'_>, pairs: u32, experts: u32, k: u32) -> Option<&Coop> {
        if u64::from(pairs) < MOE_GEMM_PAIRS_PER_EXPERT * u64::from(experts)
            || std::env::var("BELLOWS_MOE_GEMM").is_ok_and(|v| v == "0")
        {
            return None;
        }
        let c = match w.format {
            WeightFormat::Gguf { ty } => self.gguf.moe_coop.get(&ty)?,
            f => &self.moe_coop.as_ref()?[f.index()],
        };
        k.is_multiple_of(c.bk).then_some(c)
    }

    /// `h[r, :] += sum_s weights[r, s] * y[r * top_k + s, :]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        h: BufferSlice<'a>,
        y: BufferSlice<'a>,
        weights: BufferSlice<'a>,
        rows: u32,
        dim: u32,
        top_k: u32,
    ) -> Result<()> {
        fits(&h, u64::from(rows) * u64::from(dim), "h", "moe_combine")?;
        fits(
            &y,
            u64::from(rows) * u64::from(top_k) * u64::from(dim),
            "y",
            "moe_combine",
        )?;
        fits(
            &weights,
            u64::from(rows) * u64::from(top_k),
            "weights",
            "moe_combine",
        )?;
        let push = Push::default().u(rows).u(dim).u(top_k);
        rec.dispatch(
            &self.moe_combine,
            &[h, y, weights],
            &push.0,
            [dim.div_ceil(256), rows, 1],
        )
    }

    /// `x[r, i] *= sigmoid(g[r * gstride + goff + i])` for `i < width`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_mul<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        g: BufferSlice<'a>,
        rows: u32,
        width: u32,
        gstride: u32,
        goff: u32,
    ) -> Result<()> {
        fits(&x, u64::from(rows) * u64::from(width), "x", "gate_mul")?;
        fits(
            &g,
            u64::from(rows.saturating_sub(1)) * u64::from(gstride) + u64::from(goff + width),
            "g",
            "gate_mul",
        )?;
        let push = Push::default().u(rows).u(width).u(gstride).u(goff).u(1);
        rec.dispatch(
            &self.gate_mul,
            &[x, g],
            &push.0,
            [width.div_ceil(256), rows, 1],
        )
    }

    /// `x[r, i] *= sigmoid(g[r])` for `i < width`: one gate per row (the shared expert's).
    pub fn row_gate_mul<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        g: BufferSlice<'a>,
        rows: u32,
        width: u32,
    ) -> Result<()> {
        fits(&x, u64::from(rows) * u64::from(width), "x", "row_gate_mul")?;
        fits(&g, u64::from(rows), "g", "row_gate_mul")?;
        let push = Push::default().u(rows).u(width).u(1).u(0).u(0);
        rec.dispatch(
            &self.gate_mul,
            &[x, g],
            &push.0,
            [width.div_ceil(256), rows, 1],
        )
    }

    /// Exact (erf) GELU of `n` values, in place.
    pub fn gelu<'a>(&'a self, rec: &mut Recorder<'a>, x: BufferSlice<'a>, n: u32) -> Result<()> {
        self.activation(rec, x, n, 0)
    }

    /// The tanh approximation of GELU (`gelu_pytorch_tanh`) of `n` values, in place.
    pub fn gelu_tanh<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        n: u32,
    ) -> Result<()> {
        self.activation(rec, x, n, 2)
    }

    /// `tanh` of `n` values, in place.
    pub fn tanh<'a>(&'a self, rec: &mut Recorder<'a>, x: BufferSlice<'a>, n: u32) -> Result<()> {
        self.activation(rec, x, n, 1)
    }

    fn activation<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        n: u32,
        op: u32,
    ) -> Result<()> {
        fits(&x, u64::from(n), "x", "activation")?;
        let push = Push::default().u(n).u(op);
        let [gx, gy] = spread(&self.ctx, n.div_ceil(256));
        rec.dispatch(&self.gelu, &[x], &push.0, [gx, gy, 1])
    }

    /// RMS norm of `rows` rows of `dim`, weight bf16 `[dim]`. `out` may be `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        weight: BufferSlice<'a>,
        out: BufferSlice<'a>,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        self.rmsnorm_offset(rec, x, weight, out, rows, dim, eps, 0.0)
    }

    /// [`rmsnorm`](Self::rmsnorm) scaling by `weight + offset` (Qwen3.5 norms are `1 + w`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_offset<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        weight: BufferSlice<'a>,
        out: BufferSlice<'a>,
        rows: u32,
        dim: u32,
        eps: f32,
        offset: f32,
    ) -> Result<()> {
        let elems = u64::from(rows) * u64::from(dim);
        fits(&x, elems, "x", "rmsnorm")?;
        fits(&out, elems, "out", "rmsnorm")?;
        need(weight.len() >= u64::from(dim) * 2, || {
            "rmsnorm: weight too small".into()
        })?;
        let push = Push::default().u(rows).u(dim).f(eps).f(offset);
        let [gx, gy] = spread(&self.ctx, rows);
        rec.dispatch(&self.rmsnorm, &[x, weight, out], &push.0, [gx, gy, 1])
    }

    /// `y[m, n] = x[m, :] . w[n, :]` (or `+=` with `accumulate`); w `[n, k]` in any
    /// [`WeightFormat`] (a plain slice is bf16).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        w: impl Into<WeightRef<'a>>,
        y: BufferSlice<'a>,
        m: u32,
        n: u32,
        k: u32,
        accumulate: bool,
    ) -> Result<()> {
        self.matmul_with(MatmulKind::Auto, rec, x, w, y, m, n, k, accumulate)
    }

    /// Whether the float8 x float8 GEMM ([`Kernels::matmul_fp8_act`]) runs on this device.
    pub fn has_fp8_act(&self) -> bool {
        self.fp8_act.is_some()
    }

    /// Rows of the quantized activations [`Kernels::quant_fp8`] writes for `m` rows: `m`
    /// rounded up to the GEMM's tile height (the extra rows are zero).
    pub fn fp8_act_rows(m: u32) -> u32 {
        m.div_ceil(FP8_ACT_ROWS) * FP8_ACT_ROWS
    }

    /// Quantizes `x` f32 `[m, k]` row by row to float8 e4m3 for [`Kernels::matmul_fp8_act`]:
    /// `q` bytes `[fp8_act_rows(m), k]`, `scales` f32 `[fp8_act_rows(m)]` (see
    /// `quant_fp8.comp`). `k % 4 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_fp8<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        q: BufferSlice<'a>,
        scales: BufferSlice<'a>,
        m: u32,
        k: u32,
    ) -> Result<()> {
        let (_, kernel) = self
            .fp8_act
            .as_ref()
            .ok_or_else(|| Error::Usage("quant_fp8: no float8 matrices on the device".into()))?;
        let rows = Self::fp8_act_rows(m);
        need(m > 0 && k.is_multiple_of(16), || {
            format!("quant_fp8: {m} rows of {k}")
        })?;
        fits(&x, u64::from(m) * u64::from(k), "x", "quant_fp8")?;
        fits(&q, u64::from(rows) * u64::from(k / 4), "q", "quant_fp8")?;
        fits(&scales, u64::from(rows), "scales", "quant_fp8")?;
        let push = Push::default().u(m).u(k);
        rec.dispatch(kernel, &[x, q, scales], &push.0, [rows, 1, 1])
    }

    /// Gives `MatmulKind::Auto` room for quantized activations: `q` at least
    /// `fp8_act_rows(m) * k` bytes and `scales` `fp8_act_rows(m)` floats for the largest `m`
    /// and `k` it should take to the float8 GEMM. Without it (or for larger shapes) FP8
    /// weights go through the f16 GEMM.
    pub fn set_fp8_act_scratch(&mut self, q: Buffer, scales: Buffer) {
        self.fp8_scratch = Some((q, scales));
    }

    /// The float8 build for `m` rows of `k`, if this weight and shape can take that path:
    /// FP8 with a scale constant along `k`, `n` a multiple of 16, a build whose slice divides `k`.
    fn fp8_act_build(&self, w: &WeightRef<'_>, m: u32, n: u32, k: u32) -> Option<&Coop> {
        let (builds, _) = self.fp8_act.as_ref()?;
        let WeightFormat::Fp8 { bn, bk } = w.format else {
            return None;
        };
        if !(bk >= k && (bn == 1 || bn >= n) && n.is_multiple_of(16) && k.is_multiple_of(16)) {
            return None;
        }
        builds
            .iter()
            .find(|c| m <= c.max_rows && k.is_multiple_of(c.bk))
    }

    /// `y [m, n] (+)= x W^T` from activations quantized by [`Kernels::quant_fp8`] (`q`,
    /// `qscales`) and FP8 weights scaled per output channel or per tensor, on the float8
    /// matrix units (see `matmul_coop_f8.comp`). `n % 16 == 0`, and `k` a multiple of 128
    /// (of 256 for up to 64 rows on wave64).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_fp8_act<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        q: BufferSlice<'a>,
        qscales: BufferSlice<'a>,
        w: WeightRef<'a>,
        y: BufferSlice<'a>,
        m: u32,
        n: u32,
        k: u32,
        accumulate: bool,
    ) -> Result<()> {
        self.fp8_act_core(rec, q, qscales, w, y, [m, n, k, n], accumulate)
    }

    #[allow(clippy::too_many_arguments)]
    fn fp8_act_core<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        q: BufferSlice<'a>,
        qscales: BufferSlice<'a>,
        w: WeightRef<'a>,
        y: BufferSlice<'a>,
        [m, n, k, ystride]: [u32; 4],
        accumulate: bool,
    ) -> Result<()> {
        need(self.fp8_act.is_some(), || {
            "matmul_fp8_act: no float8 matrices on the device".into()
        })?;
        let WeightFormat::Fp8 { bn, bk } = w.format else {
            return Err(Error::Usage("matmul_fp8_act: the weight is not FP8".into()));
        };
        need(m > 0 && ystride >= n, || {
            format!("matmul_fp8_act: {m} rows, ystride {ystride} < n {n}")
        })?;
        let c = self.fp8_act_build(&w, m, n, k).ok_or_else(|| {
            Error::Usage(format!(
                "matmul_fp8_act: no build for {m} x {n} x {k}, fp8 blocks {bn} x {bk}"
            ))
        })?;
        let rows = Self::fp8_act_rows(m);
        fits(
            &q,
            u64::from(rows) * u64::from(k / 4),
            "q",
            "matmul_fp8_act",
        )?;
        fits(&qscales, u64::from(rows), "qscales", "matmul_fp8_act")?;
        fits(
            &y,
            u64::from(m - 1) * u64::from(ystride) + u64::from(n),
            "y",
            "matmul_fp8_act",
        )?;
        need(w.data.len() >= u64::from(n) * u64::from(k), || {
            "matmul_fp8_act: weight too small".into()
        })?;
        let scales = w
            .scales
            .ok_or_else(|| Error::Usage("matmul_fp8_act: no scales".into()))?;
        fits(
            &scales,
            if bn == 1 { u64::from(n) } else { 1 },
            "scales",
            "matmul_fp8_act",
        )?;
        if let Some(b) = &w.bias {
            fits(b, u64::from(n), "bias", "matmul_fp8_act")?;
        }
        let push = Push::default()
            .u(m)
            .u(n)
            .u(k)
            .u(u32::from(accumulate))
            .u(bn)
            .u(bk)
            .u(1)
            .u(u32::from(w.bias.is_some()))
            .u(ystride);
        let [gx, gy] = spread(&self.ctx, n.div_ceil(c.bn) * m.div_ceil(c.bm));
        let bias = w.bias.unwrap_or(y);
        rec.dispatch(
            &c.kernel,
            &[q, w.data, y, scales, bias, qscales],
            &push.0,
            [gx, gy, 1],
        )
    }

    /// Most rows `MatmulKind::Auto` gives the matvec kernel when the GEMM can run instead.
    fn matvec_max_rows(format: WeightFormat) -> u32 {
        match format {
            WeightFormat::Fp8 { .. } => 2,
            _ => 8,
        }
    }

    /// Whether the cooperative-matrix GEMM is available.
    pub fn has_coop(&self) -> bool {
        self.matmul_coop.is_some()
    }

    /// Builds the GGUF matmul kernels of the given ggml types (decode, and the GEMM where the
    /// device has cooperative matrices; the `MoE` kernel with `moe`). Types already built are
    /// skipped.
    pub fn prepare_gguf(&mut self, types: &[u32], moe: bool) -> Result<()> {
        let ctx = self.ctx.clone();
        if self.gguf.tables.is_none() && !types.is_empty() {
            let words = gguf_table_words();
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.gguf.tables = Some(ctx.buffer_from(&bytes)?);
        }
        for &ty in types {
            gguf_layout(ty)?;
            if let std::collections::hash_map::Entry::Vacant(slot) = self.gguf.matvec.entry(ty) {
                let k = MATVEC_ROWS
                    .iter()
                    .map(|&nr| {
                        ctx.kernel(
                            &format!("matvec_gguf{ty}x{nr}"),
                            MATVEC_GGUF,
                            5,
                            MATMUL_PUSH,
                            &[nr, ty, matvec_cpt(true, nr)],
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                slot.insert(k);
            }
            if self.matmul_coop.is_some() && !self.gguf.coop.contains_key(&ty) {
                let b = [CoopShape::Strip, CoopShape::Stack, CoopShape::Block]
                    .iter()
                    .enumerate()
                    .map(|(i, &shape)| {
                        Coop::with_spec(
                            &ctx,
                            &format!("matmul_coop_gguf{ty}_{i}"),
                            MATMUL_COOP_GGUF,
                            shape,
                            &[ty],
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.gguf.coop.insert(ty, b);
            }
            if ty == 18 && self.gguf.q8.is_none() && ctx.info().integer_dot {
                let matvec = MATVEC_ROWS
                    .iter()
                    .map(|&nr| {
                        ctx.kernel(
                            &format!("matvec_gguf_q8_{ty}x{nr}"),
                            MATVEC_GGUF_Q8,
                            6,
                            MATMUL_PUSH,
                            &[nr, ty, matvec_cpt(true, nr)],
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.gguf.q8 = Some(Q8Kernels {
                    matvec,
                    quant: ctx.kernel("quant_q8", QUANT_Q8, 3, 8, &[])?,
                    q: ctx.buffer(Q8_MAX_ELEMS, bellows_vk::MemoryKind::Device)?,
                    d: ctx.buffer(Q8_MAX_ELEMS / 32 * 4, bellows_vk::MemoryKind::Device)?,
                });
            }
            if moe && !self.gguf.moe.contains_key(&ty) {
                let k = MOE_ROWS
                    .iter()
                    .map(|&nr| {
                        ctx.kernel(
                            &format!("moe_matvec_gguf{ty}x{nr}"),
                            MOE_MATVEC_GGUF,
                            7,
                            MATMUL_PUSH + 12,
                            &[nr, ty],
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.gguf.moe.insert(ty, k);
            }
            if moe && self.moe_coop.is_some() && !self.gguf.moe_coop.contains_key(&ty) {
                let c = Coop::moe(
                    &ctx,
                    &format!("moe_coop_gguf{ty}"),
                    MOE_COOP_GGUF,
                    CoopShape::Block,
                    &[ty],
                )?;
                self.gguf.moe_coop.insert(ty, c);
            }
        }
        Ok(())
    }

    /// Whether the matvec of ggml type `ty` quantizes x to int8 blocks of 32 first (`quant_q8`:
    /// scale `max |x| / 127`, values rounded half to even) and multiplies on the packed int8 dot
    /// instructions: `IQ3_XXS` on devices with them, unless `BELLOWS_Q8=0`. Results then differ
    /// from f32 x by that rounding (about 0.4% of the largest output on random data).
    pub fn gguf_int8_activations(&self, ty: u32) -> bool {
        ty == 18 && self.gguf.q8.is_some() && std::env::var("BELLOWS_Q8").map_or(true, |v| v != "0")
    }

    /// The tables buffer bound in the scales slot of the GGUF kernels.
    fn gguf_tables(&self, ty: u32) -> Result<BufferSlice<'_>> {
        self.gguf
            .tables
            .as_ref()
            .map(bellows_vk::Buffer::all)
            .ok_or_else(|| Self::gguf_missing(ty, "gguf tables"))
    }

    fn gguf_missing(ty: u32, what: &str) -> Error {
        Error::Usage(format!(
            "{what}: GGUF type {ty} not prepared (Kernels::prepare_gguf)"
        ))
    }

    /// [`matmul`](Self::matmul) with an explicit kernel choice (benchmarks and tests).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_with<'a>(
        &'a self,
        kind: MatmulKind,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        w: impl Into<WeightRef<'a>>,
        y: BufferSlice<'a>,
        m: u32,
        n: u32,
        k: u32,
        accumulate: bool,
    ) -> Result<()> {
        self.matmul_core(kind, rec, x, w.into(), y, [m, n, k, n], accumulate)
    }

    /// [`matmul`](Self::matmul) into columns of a wider output: rows of `y` are `ystride`
    /// floats apart (`y` starting at the first column). Parts of a fused weight stored in
    /// different formats write their column ranges this way.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_strided<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        w: impl Into<WeightRef<'a>>,
        y: BufferSlice<'a>,
        m: u32,
        n: u32,
        k: u32,
        ystride: u32,
        accumulate: bool,
    ) -> Result<()> {
        self.matmul_core(
            MatmulKind::Auto,
            rec,
            x,
            w.into(),
            y,
            [m, n, k, ystride],
            accumulate,
        )
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn matmul_core<'a>(
        &'a self,
        kind: MatmulKind,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        w: WeightRef<'a>,
        y: BufferSlice<'a>,
        [m, n, k, ystride]: [u32; 4],
        accumulate: bool,
    ) -> Result<()> {
        need(k.is_multiple_of(2) && m > 0 && ystride >= n, || {
            "matmul: odd k, no rows or ystride < n".into()
        })?;
        fits(&x, u64::from(m) * u64::from(k), "x", "matmul")?;
        fits(
            &y,
            u64::from(m - 1) * u64::from(ystride) + u64::from(n),
            "y",
            "matmul",
        )?;
        let (wbytes, bn, bk) = match w.format {
            WeightFormat::Bf16 => (u64::from(n) * u64::from(k) * 2, n, k),
            WeightFormat::Fp8 { bn, bk } => {
                need(
                    bn > 0 && bk > 0 && bk.is_multiple_of(8) && k.is_multiple_of(8),
                    || format!("matmul: bad fp8 blocks {bn} x {bk} for k {k}"),
                )?;
                (u64::from(n) * u64::from(k), bn, bk)
            }
            WeightFormat::Int4 { group } => {
                need(
                    group > 0 && group.is_multiple_of(8) && k.is_multiple_of(8),
                    || format!("matmul: bad int4 group {group} for k {k}"),
                )?;
                (u64::from(n) * u64::from(k) / 2, 1, group)
            }
            WeightFormat::Gguf { ty } => {
                let (qk, slot) = gguf_layout(ty)?;
                need(k.is_multiple_of(qk), || {
                    format!("matmul: k {k} is not whole GGUF blocks of {qk}")
                })?;
                (u64::from(n) * u64::from(k / qk) * u64::from(slot), 1, qk)
            }
        };
        need(w.data.len() >= wbytes, || "matmul: weight too small".into())?;
        let kblocks = k.div_ceil(bk);
        let scales = match w.format {
            WeightFormat::Bf16 => w.data,
            WeightFormat::Gguf { ty } => self.gguf_tables(ty)?,
            WeightFormat::Fp8 { .. } | WeightFormat::Int4 { .. } => {
                let s = w.scales.ok_or_else(|| {
                    Error::Usage("matmul: quantized weight without scales".into())
                })?;
                fits(
                    &s,
                    u64::from(n.div_ceil(bn)) * u64::from(kblocks),
                    "scales",
                    "matmul",
                )?;
                s
            }
        };
        let fi = w.format.index();
        if let Some(b) = &w.bias {
            fits(b, u64::from(n), "bias", "matmul")?;
        }
        let push = Push::default()
            .u(m)
            .u(n)
            .u(k)
            .u(u32::from(accumulate))
            .u(bn)
            .u(bk)
            .u(kblocks)
            .u(u32::from(w.bias.is_some()))
            .u(ystride);
        let wd = w.data;
        // Unused binding without a bias.
        let bias = w.bias.unwrap_or(y);
        // FP8 weights with a scale constant along K: quantize the rows to e4m3 and use the
        // float8 matrix units, when the device has them and scratch was set.
        if kind == MatmulKind::Auto
            && m > Self::matvec_max_rows(w.format)
            && let Some((sq, ss)) = &self.fp8_scratch
            && self.fp8_act_build(&w, m, n, k).is_some()
            && sq.size() >= u64::from(Self::fp8_act_rows(m)) * u64::from(k)
            && ss.size() >= 4 * u64::from(Self::fp8_act_rows(m))
        {
            self.quant_fp8(rec, x, sq.all(), ss.all(), m, k)?;
            return self.fp8_act_core(
                rec,
                sq.all(),
                ss.all(),
                w,
                y,
                [m, n, k, ystride],
                accumulate,
            );
        }
        let path = match kind {
            MatmulKind::Coop => Path::Coop,
            MatmulKind::Basic => Path::Basic,
            MatmulKind::Auto if !k.is_multiple_of(8) => Path::Basic,
            MatmulKind::Auto
                if m > Self::matvec_max_rows(w.format)
                    && self.matmul_coop.is_some()
                    && k.is_multiple_of(COOP_BK) =>
            {
                Path::Coop
            }
            MatmulKind::Matvec | MatmulKind::Auto => Path::Matvec,
        };
        match path {
            Path::Matvec => {
                need(k.is_multiple_of(8), || {
                    "matvec: k must be a multiple of 8".into()
                })?;
                let i = MATVEC_ROWS
                    .iter()
                    .position(|&r| r >= m)
                    .unwrap_or(MATVEC_ROWS.len() - 1);
                let rows = MATVEC_ROWS[i];
                let cpt = matvec_cpt(matches!(w.format, WeightFormat::Gguf { .. }), rows);
                let [gx, gy] = spread(&self.ctx, n.div_ceil(MATVEC_COLS * cpt));
                if let WeightFormat::Gguf { ty } = w.format
                    && self.gguf_int8_activations(ty)
                    && let Some(q8) = &self.gguf.q8
                    && u64::from(m) * u64::from(k) <= Q8_MAX_ELEMS
                {
                    let blocks = m * (k / 32);
                    let qpush = Push::default().u(m).u(k);
                    rec.dispatch(
                        &q8.quant,
                        &[x, q8.q.all(), q8.d.all()],
                        &qpush.0,
                        [blocks.div_ceil(64), 1, 1],
                    )?;
                    return rec.dispatch(
                        &q8.matvec[i],
                        &[q8.q.all(), wd, y, scales, bias, q8.d.all()],
                        &push.0,
                        [gx, gy, m.div_ceil(rows)],
                    );
                }
                let kernel = match w.format {
                    WeightFormat::Gguf { ty } => &self
                        .gguf
                        .matvec
                        .get(&ty)
                        .ok_or_else(|| Self::gguf_missing(ty, "matvec"))?[i],
                    _ => &self.matvec[fi][i],
                };
                rec.dispatch(
                    kernel,
                    &[x, wd, y, scales, bias],
                    &push.0,
                    [gx, gy, m.div_ceil(rows)],
                )
            }
            Path::Coop => {
                let all = self
                    .matmul_coop
                    .as_ref()
                    .ok_or_else(|| Error::Usage("matmul_coop: no device support".into()))?;
                let builds: &[Coop] = match w.format {
                    WeightFormat::Gguf { ty } => self
                        .gguf
                        .coop
                        .get(&ty)
                        .ok_or_else(|| Self::gguf_missing(ty, "matmul_coop"))?,
                    _ => &all[fi],
                };
                need(k.is_multiple_of(COOP_BK), || {
                    "matmul_coop: k must be a multiple of 32".into()
                })?;
                // The last build takes any `m` and every `k` that is whole 32-value blocks, so
                // this only fails if the build list changes.
                let c = builds
                    .iter()
                    .find(|c| m <= c.max_rows && k.is_multiple_of(c.bk))
                    .ok_or_else(|| Error::Usage("matmul_coop: no build fits".into()))?;
                let [gx, gy] = spread(&self.ctx, n.div_ceil(c.bn) * m.div_ceil(c.bm));
                rec.dispatch(&c.kernel, &[x, wd, y, scales, bias], &push.0, [gx, gy, 1])
            }
            Path::Basic => {
                need(
                    w.format == WeightFormat::Bf16 && w.bias.is_none() && ystride == n,
                    || "matmul: the basic kernel takes bf16 without bias only".into(),
                )?;
                let push = Push::default().u(m).u(n).u(k).u(u32::from(accumulate));
                let [gx, gy] = spread(&self.ctx, n.div_ceil(MATMUL_COLS));
                rec.dispatch(
                    &self.matmul_bf16,
                    &[x, wd, y],
                    &push.0,
                    [gx, gy, m.div_ceil(MATMUL_ROWS)],
                )
            }
        }
    }

    /// Rotary embedding in place on `x [rows, heads, dim]` at `positions [rows]`, with the cos/sin
    /// table from `bellows_core::ops::rope_table`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        positions: BufferSlice<'a>,
        table: BufferSlice<'a>,
        rows: u32,
        heads: u32,
        dim: u32,
    ) -> Result<()> {
        fits(
            &x,
            u64::from(rows) * u64::from(heads) * u64::from(dim),
            "x",
            "rope",
        )?;
        fits(&positions, u64::from(rows), "positions", "rope")?;
        need(dim.is_multiple_of(2), || {
            format!("rope: odd head dim {dim}")
        })?;
        whole(
            &table,
            u64::from(dim),
            "table (cos/sin rows of dim values)",
            "rope",
        )?;
        let push = Push::default().u(rows).u(heads).u(dim);
        rec.dispatch(
            &self.rope,
            &[x, positions, table],
            &push.0,
            [(dim / 2).div_ceil(64), heads, rows],
        )
    }

    /// Causal attention of `rows` query rows over the paged KV cache (one row per decode, or the
    /// rows of a prefill chunk). `rowmap` restricts it to the listed rows (the others being done
    /// by [`flash_attention`](Self::flash_attention)). With `scratch` (see
    /// [`attention_scratch_bytes`]) long contexts are split across workgroups.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn paged_attention<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        q: BufferSlice<'a>,
        k_pool: BufferSlice<'a>,
        v_pool: BufferSlice<'a>,
        out: BufferSlice<'a>,
        info: BufferSlice<'a>,
        tables: BufferSlice<'a>,
        rowmap: Option<(BufferSlice<'a>, u32)>,
        scratch: Option<BufferSlice<'a>>,
        shape: AttentionShape,
    ) -> Result<()> {
        let AttentionShape {
            rows,
            hq,
            hkv,
            dim,
            block_size,
            max_blocks,
            scale,
            max_keys,
            kv,
        } = shape;
        need(
            dim <= 256
                && dim.is_multiple_of(4)
                && hkv > 0
                && hq > 0
                && hq.is_multiple_of(hkv)
                && block_size > 0,
            || format!("paged_attention: bad shape {shape:?}"),
        )?;
        kv_pools_fit(
            &k_pool,
            &v_pool,
            block_size,
            hkv,
            dim,
            kv,
            "paged_attention",
        )?;
        let q_elems = u64::from(rows) * u64::from(hq) * u64::from(dim);
        fits(&q, q_elems, "q", "paged_attention")?;
        fits(&out, q_elems, "out", "paged_attention")?;
        fits(&info, u64::from(rows) * 2, "info", "paged_attention")?;
        whole(
            &tables,
            u64::from(max_blocks),
            "tables (rows of max_blocks)",
            "paged_attention",
        )?;
        let (map, listed) = match rowmap {
            Some((m, n)) => {
                fits(&m, u64::from(n), "rowmap", "paged_attention")?;
                (Some(m), n)
            }
            None => (None, rows),
        };
        if listed == 0 {
            return Ok(());
        }
        let gblocks = (hq / hkv).div_ceil(ATTENTION_GROUP);
        let workgroups = hkv * gblocks * listed;
        // Flash decoding: with few workgroups and long contexts, split the keys across more.
        let per_split = |splits: u32| {
            u64::from(listed) * u64::from(hq) * u64::from(splits) * u64::from(dim + 2) * 4
        };
        let mut splits = ATTENTION_TARGET_WORKGROUPS
            .div_ceil(workgroups)
            .min(max_keys.div_ceil(ATTENTION_MIN_CHUNK))
            .clamp(1, ATTENTION_MAX_SPLITS);
        match &scratch {
            Some(s) => splits = splits.min((s.len() / per_split(1).max(1)) as u32).max(1),
            None => splits = 1,
        }
        let chunk = if splits > 1 {
            max_keys.div_ceil(splits)
        } else {
            u32::MAX
        };
        let push = Push::default()
            .u(rows)
            .u(hq)
            .u(hkv)
            .u(dim)
            .u(block_size)
            .u(max_blocks)
            .f(scale)
            .u(splits)
            .u(chunk)
            .u(u32::from(map.is_some()));
        let part = match scratch {
            Some(s) if splits > 1 => s.prefix(per_split(splits))?,
            _ => out,
        };
        // Unused binding when nothing is mapped.
        let map_slice = map.unwrap_or(info);
        // Rows narrower than a subgroup: KPI = subgroup size / words keys per subgroup step
        // (builds for 2 and 4; otherwise one key, extra lanes idle).
        let words = dim * kv.bytes() as u32 / 4;
        let sgs = self.subgroup_size;
        let build =
            match (words < sgs && sgs.is_multiple_of(words) && words >= 8).then(|| sgs / words) {
                Some(2) => 1,
                Some(4) => 2,
                _ => 0,
            };
        rec.dispatch(
            &self.paged_attention[kv.index()][build],
            &[q, k_pool, v_pool, out, info, tables, part, map_slice],
            &push.0,
            [hkv * gblocks, listed, splits],
        )?;
        if splits > 1 {
            let push = Push::default()
                .u(rows)
                .u(hq)
                .u(dim)
                .u(splits)
                .u(u32::from(map.is_some()));
            rec.dispatch(
                &self.attention_combine,
                &[part, out, map_slice],
                &push.0,
                [hq, listed, 1],
            )?;
        }
        Ok(())
    }

    /// Query rows per [`flash_attention`](Self::flash_attention) block, or None if the device
    /// has no prefill attention build for heads of `dim`.
    pub fn flash_block_rows(&self, dim: u32, kv: KvFormat) -> Option<u32> {
        let f = &self.flash[kv.index()];
        f.builds
            .iter()
            .any(|(d, _)| *d == dim)
            .then_some(f.block_rows)
    }

    /// Prefill attention for `n` blocks of consecutive query rows: `blocks` uint [n, 4] =
    /// (first row, rows <= [`flash_block_rows`](Self::flash_block_rows), sequence, position of
    /// the first row). Writes those rows of `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        q: BufferSlice<'a>,
        k_pool: BufferSlice<'a>,
        v_pool: BufferSlice<'a>,
        out: BufferSlice<'a>,
        tables: BufferSlice<'a>,
        blocks: BufferSlice<'a>,
        n: u32,
        shape: AttentionShape,
    ) -> Result<()> {
        self.flash_with(
            rec,
            [q, k_pool, v_pool, out, tables, blocks],
            n,
            shape,
            true,
        )
    }

    /// [`flash_attention`](Self::flash_attention) without the causal mask (encoders): every row
    /// sees all keys of its sequence, and the fourth value of each `blocks` entry is the
    /// sequence's key count. f16 KV only.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_bidirectional<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        q: BufferSlice<'a>,
        k_pool: BufferSlice<'a>,
        v_pool: BufferSlice<'a>,
        out: BufferSlice<'a>,
        tables: BufferSlice<'a>,
        blocks: BufferSlice<'a>,
        n: u32,
        shape: AttentionShape,
    ) -> Result<()> {
        self.flash_with(
            rec,
            [q, k_pool, v_pool, out, tables, blocks],
            n,
            shape,
            false,
        )
    }

    fn flash_with<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        [q, k_pool, v_pool, out, tables, blocks]: [BufferSlice<'a>; 6],
        n: u32,
        shape: AttentionShape,
        causal: bool,
    ) -> Result<()> {
        let AttentionShape {
            rows,
            hq,
            hkv,
            dim,
            block_size,
            max_blocks,
            scale,
            kv,
            ..
        } = shape;
        let f = &self.flash[kv.index()];
        let kernel = if causal { &f.builds } else { &f.bidirectional }
            .iter()
            .find(|(d, _)| *d == dim)
            .map(|(_, k)| k)
            .ok_or_else(|| {
                Error::Usage(format!(
                    "flash_attention: no build for head dim {dim} (causal {causal}, {kv:?})"
                ))
            })?;
        need(
            hkv > 0 && hq > 0 && hq.is_multiple_of(hkv) && block_size > 0,
            || format!("flash_attention: bad shape {shape:?}"),
        )?;
        kv_pools_fit(
            &k_pool,
            &v_pool,
            block_size,
            hkv,
            dim,
            kv,
            "flash_attention",
        )?;
        let q_elems = u64::from(rows) * u64::from(hq) * u64::from(dim);
        fits(&q, q_elems, "q", "flash_attention")?;
        fits(&out, q_elems, "out", "flash_attention")?;
        fits(&blocks, u64::from(n) * 4, "blocks", "flash_attention")?;
        whole(
            &tables,
            u64::from(max_blocks),
            "tables (rows of max_blocks)",
            "flash_attention",
        )?;
        if n == 0 {
            return Ok(());
        }
        let push = Push::default()
            .u(rows)
            .u(hq)
            .u(hkv)
            .u(block_size)
            .u(max_blocks)
            .f(scale);
        rec.dispatch(
            kernel,
            &[q, k_pool, v_pool, out, tables, blocks],
            &push.0,
            [hq, n, 1],
        )
    }

    /// After the fused QKV projection `qkv [rows, (hq + 2 hkv) * dim]`: the query heads get the
    /// per-head RMS norm (if `norms` gives the q and k weights, bf16 `[dim]`) and the rotary
    /// embedding into `q [rows, hq, dim]`; the key heads the same into the K cache at `slots`;
    /// the value heads go to the V cache unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_rope_store<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        qkv: BufferSlice<'a>,
        positions: BufferSlice<'a>,
        table: BufferSlice<'a>,
        slots: BufferSlice<'a>,
        norms: Option<(BufferSlice<'a>, BufferSlice<'a>, f32)>,
        q: BufferSlice<'a>,
        k_pool: BufferSlice<'a>,
        v_pool: BufferSlice<'a>,
        rows: u32,
        hq: u32,
        hkv: u32,
        dim: u32,
        kv: KvFormat,
    ) -> Result<()> {
        let layout = QkvLayout {
            rot: dim,
            stride: (hq + 2 * hkv) * dim,
            norm_offset: 0.0,
        };
        self.qkv_rope_store_with(
            rec,
            [qkv, positions, table, slots],
            norms,
            q,
            k_pool,
            v_pool,
            rows,
            hq,
            hkv,
            dim,
            kv,
            layout,
        )
    }

    /// [`qkv_rope_store`](Self::qkv_rope_store) with partial rotary dims and a wider input row.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_rope_store_with<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        [qkv, positions, table, slots]: [BufferSlice<'a>; 4],
        norms: Option<(BufferSlice<'a>, BufferSlice<'a>, f32)>,
        q: BufferSlice<'a>,
        k_pool: BufferSlice<'a>,
        v_pool: BufferSlice<'a>,
        rows: u32,
        hq: u32,
        hkv: u32,
        dim: u32,
        kv: KvFormat,
        layout: QkvLayout,
    ) -> Result<()> {
        let QkvLayout {
            rot,
            stride,
            norm_offset,
        } = layout;
        need(dim <= 256 && dim.is_multiple_of(4), || {
            format!("qkv_rope_store: bad head dim {dim}")
        })?;
        need(
            rot <= dim && rot.is_multiple_of(2) && stride >= (hq + 2 * hkv) * dim,
            || format!("qkv_rope_store: bad layout {layout:?} for dim {dim}"),
        )?;
        let r = u64::from(rows);
        fits(
            &qkv,
            r.saturating_sub(1) * u64::from(stride) + u64::from(hq + 2 * hkv) * u64::from(dim),
            "qkv",
            "qkv_rope_store",
        )?;
        fits(
            &q,
            r * u64::from(hq) * u64::from(dim),
            "q",
            "qkv_rope_store",
        )?;
        fits(&positions, r, "positions", "qkv_rope_store")?;
        fits(&slots, r, "slots", "qkv_rope_store")?;
        whole(
            &table,
            u64::from(rot),
            "table (cos/sin rows of rot values)",
            "qkv_rope_store",
        )?;
        kv_pools_fit(&k_pool, &v_pool, 1, hkv, dim, kv, "qkv_rope_store")?;
        let (qn, kn, eps, norm) = match norms {
            Some((qn, kn, eps)) => {
                need(
                    qn.len() >= u64::from(dim) * 2 && kn.len() >= u64::from(dim) * 2,
                    || "qkv_rope_store: norm weight too small".into(),
                )?;
                (qn, kn, eps, 1)
            }
            None => (table, table, 0.0, 0),
        };
        let push = Push::default()
            .u(rows)
            .u(hq)
            .u(hkv)
            .u(dim)
            .f(eps)
            .u(norm)
            .u(rot)
            .u(stride)
            .f(norm_offset);
        rec.dispatch(
            &self.qkv_rope_store[kv.index()],
            &[qkv, positions, table, slots, qn, kn, q, k_pool, v_pool],
            &push.0,
            [hq + 2 * hkv, rows, 1],
        )
    }

    /// `pool[slots[r], :] = f16(src[r, :])` for `rows` rows of `width` values. f16 caches only
    /// (`kv` must be [`KvFormat::F16`]; the model writes through
    /// [`qkv_rope_store`](Self::qkv_rope_store), which handles both formats).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        src: BufferSlice<'a>,
        slots: BufferSlice<'a>,
        pool: BufferSlice<'a>,
        rows: u32,
        width: u32,
        kv: KvFormat,
    ) -> Result<()> {
        need(kv == KvFormat::F16, || {
            "kv_store: writes f16 caches only (fp8 caches are written by qkv_rope_store)".into()
        })?;
        need(width.is_multiple_of(2), || "kv_store: odd width".into())?;
        need(
            pool.len() >= u64::from(width) * 2 && pool.len().is_multiple_of(u64::from(width) * 2),
            || {
                format!(
                    "kv_store: a pool of {} bytes is not rows of {width} f16 values",
                    pool.len()
                )
            },
        )?;
        fits(&src, u64::from(rows) * u64::from(width), "src", "kv_store")?;
        fits(&slots, u64::from(rows), "slots", "kv_store")?;
        let push = Push::default().u(rows).u(width);
        rec.dispatch(
            &self.kv_store,
            &[src, slots, pool],
            &push.0,
            [(width / 2).div_ceil(256), rows, 1],
        )
    }

    /// `out[i, :] = x[idx[i], :]` for `rows` rows of `width`.
    pub fn gather_rows<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        idx: BufferSlice<'a>,
        out: BufferSlice<'a>,
        rows: u32,
        width: u32,
    ) -> Result<()> {
        fits(&idx, u64::from(rows), "idx", "gather_rows")?;
        whole(&x, u64::from(width), "x (rows of width)", "gather_rows")?;
        fits(
            &out,
            u64::from(rows) * u64::from(width),
            "out",
            "gather_rows",
        )?;
        let push = Push::default().u(rows).u(width);
        rec.dispatch(
            &self.gather_rows,
            &[x, idx, out],
            &push.0,
            [width.div_ceil(256), rows, 1],
        )
    }

    /// Greedy pick per row of `x` (`rows` x `n`): `out[2r]` is the first index of the largest
    /// value (NaN skipped; 0 when the row has no number), `out[2r + 1]` the bits of its softmax
    /// probability (f32). One workgroup per row.
    pub fn argmax<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        x: BufferSlice<'a>,
        out: BufferSlice<'a>,
        rows: u32,
        n: u32,
    ) -> Result<()> {
        need(n > 0, || "argmax: n = 0".to_string())?;
        fits(&x, u64::from(rows) * u64::from(n), "x", "argmax")?;
        fits(&out, 2 * u64::from(rows), "out", "argmax")?;
        let push = Push::default().u(rows).u(n);
        rec.dispatch(&self.argmax, &[x, out], &push.0, [1, rows, 1])
    }

    /// `out[r, i] = silu(gu[r, i]) * gu[r, inter + i]`.
    pub fn silu_mul<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        gu: BufferSlice<'a>,
        out: BufferSlice<'a>,
        rows: u32,
        inter: u32,
    ) -> Result<()> {
        fits(
            &gu,
            u64::from(rows) * u64::from(inter) * 2,
            "gu",
            "silu_mul",
        )?;
        fits(&out, u64::from(rows) * u64::from(inter), "out", "silu_mul")?;
        let push = Push::default().u(rows).u(inter);
        rec.dispatch(
            &self.silu_mul,
            &[gu, out],
            &push.0,
            [inter.div_ceil(256), rows, 1],
        )
    }
}

/// Pairs per workgroup of the mixture-of-experts matvec builds.
const MOE_ROWS: [u32; 4] = [1, 2, 4, 8];
/// From this many pairs per expert the mixture of experts runs on the GEMM (see `Kernels::moe_coop_build`).
const MOE_GEMM_PAIRS_PER_EXPERT: u64 = 6;

/// Most experts the routing kernel takes.
pub const MOE_MAX_EXPERTS: u32 = 1024;
/// Most experts per token the routing kernel takes.
pub const MOE_MAX_TOP_K: u32 = 16;

/// Shape of a mixture-of-experts layer's batch for the `moe_*` kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeShape {
    /// Token rows; there are `rows * top_k` (row, expert) pairs.
    pub rows: u32,
    pub experts: u32,
    pub top_k: u32,
    /// Capacity of each expert's pair list (at least `rows`: a row picks an expert once).
    pub cap: u32,
}

/// Width of the short convolution of gated `DeltaNet` layers (the one build).
pub const CONV_KERNEL: u32 = 4;
/// Words per sequence run of [`Kernels::conv_state`] and [`Kernels::gated_delta`]: first row,
/// rows, state slot, first position, snapshot slot ([`NO_SNAPSHOT`] for none).
pub const SEQ_RUN: u32 = 5;
/// A run's snapshot slot when it keeps no per-row states (no draft rows).
pub const NO_SNAPSHOT: u32 = u32::MAX;
/// Key and value head size of gated `DeltaNet` layers (the one build).
pub const DELTA_HEAD_DIM: u32 = 128;

/// Threads per state column in `gated_delta.comp` (the workgroup is `DELTA_HEAD_DIM` x this):
/// each holds `DELTA_HEAD_DIM / DELTA_SPLIT` state values, so more waves fit than with whole
/// columns per thread.
pub const DELTA_SPLIT: u32 = 4;

/// Sizes and offsets of a gated `DeltaNet` layer for [`Kernels::gated_delta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaShape {
    pub k_heads: u32,
    pub v_heads: u32,
    /// Channels of the convolution output: `2 * k_heads * dim + v_heads * dim`.
    pub channels: u32,
    /// Floats per projection row, and where z `[v_heads, dim]`, b and a `[v_heads]` start.
    pub pstride: u32,
    pub z_off: u32,
    pub b_off: u32,
    pub a_off: u32,
    pub eps: f32,
    /// Value heads in llama.cpp's tiled order (GGUF): head h reads key head `h % k_heads`
    /// instead of `h / (v_heads / k_heads)`.
    pub tiled: bool,
}

/// Where q/k/v sit in a projection row, and how many dims rotate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QkvLayout {
    /// Leading dims of each q/k head that get the rotary embedding (the table has `rot / 2`
    /// pairs per position).
    pub rot: u32,
    /// Floats per input row (at least `(hq + 2 hkv) * dim`).
    pub stride: u32,
    /// Added to the q/k norm weights (1 for Qwen3.5).
    pub norm_offset: f32,
}

/// Shape of one attention call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionShape {
    pub rows: u32,
    pub hq: u32,
    pub hkv: u32,
    pub dim: u32,
    /// Tokens per KV block.
    pub block_size: u32,
    /// Columns of the block table.
    pub max_blocks: u32,
    pub scale: f32,
    /// Longest context (position + 1) of any row, to size the key splits.
    pub max_keys: u32,
    /// How the KV cache stores values.
    pub kv: KvFormat,
}

/// Element type of the paged KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFormat {
    /// Two f16 per uint.
    #[default]
    F16,
    /// Four float8 e4m3 per uint (scale 1, saturating at +-448), as vLLM's `--kv-cache-dtype fp8`.
    Fp8,
}

impl KvFormat {
    /// Bytes per cached value.
    pub fn bytes(self) -> u64 {
        match self {
            Self::F16 => 2,
            Self::Fp8 => 1,
        }
    }

    fn index(self) -> usize {
        match self {
            Self::F16 => 0,
            Self::Fp8 => 1,
        }
    }
}

/// The prefill attention builds, one per head dimension (none without cooperative matrices or
/// when the shared memory does not fit).
#[derive(Debug)]
struct Flash {
    builds: Vec<(u32, Kernel)>,
    /// Not causal (encoders).
    bidirectional: Vec<(u32, Kernel)>,
    block_rows: u32,
}

impl Flash {
    const DIMS: [u32; 3] = [64, 128, 256];

    fn new(ctx: &Context, name: &str, spirv: &[u8], bidirectional: bool) -> Result<Self> {
        let info = ctx.info();
        let mut builds = Vec::new();
        let mut bidi = Vec::new();
        let subgroups = (256 / info.subgroup_size.max(1)).max(1);
        // Every subgroup needs 4 lanes per row of its 16 (shuffles in groups of 4).
        if !(info.float16 && info.coop_f16.contains(&[16, 16, 16]) && info.subgroup_size >= 16) {
            return Ok(Self {
                builds,
                bidirectional: bidi,
                block_rows: 0,
            });
        }
        for dim in Self::DIMS {
            if Self::shared_bytes(dim, subgroups) > u64::from(info.max_shared_memory) {
                continue;
            }
            builds.push((
                dim,
                ctx.kernel(
                    &format!("{name}_d{dim}"),
                    spirv,
                    6,
                    24,
                    &[dim, subgroups, 1],
                )?,
            ));
            if bidirectional {
                bidi.push((
                    dim,
                    ctx.kernel(
                        &format!("{name}_bidi_d{dim}"),
                        spirv,
                        6,
                        24,
                        &[dim, subgroups, 0],
                    )?,
                ));
            }
        }
        Ok(Self {
            builds,
            bidirectional: bidi,
            block_rows: subgroups * 16,
        })
    }

    /// Shared memory of `flash_attention.comp` (kv, ss, ps, cs, rm, rl).
    fn shared_bytes(dim: u32, subgroups: u32) -> u64 {
        let ld2 = u64::from(dim / 2 + 4);
        let bq = u64::from(subgroups) * 16;
        let kv = (bq * ld2).max(2 * 32 * ld2) * 4;
        kv + u64::from(subgroups) * (16 * 32 * 4 + 16 * 40 * 2 + 16 * 16 * 4 + 2 * 16 * 4)
    }
}

/// Runs of at least this many consecutive rows of a sequence go to the prefill attention.
pub const FLASH_MIN_ROWS: usize = 16;

/// The K and V pools must be the same size and hold whole blocks of `block_size` slots of
/// `hkv * dim` values (the block ids in the tables are device data and cannot be checked here).
/// The kernel family a matmul runs on ([`MatmulKind::Auto`] resolved).
enum Path {
    Matvec,
    Coop,
    Basic,
}

fn kv_pools_fit(
    k: &BufferSlice<'_>,
    v: &BufferSlice<'_>,
    block_size: u32,
    hkv: u32,
    dim: u32,
    kv: KvFormat,
    op: &str,
) -> Result<()> {
    let block = u64::from(block_size) * u64::from(hkv) * u64::from(dim) * kv.bytes();
    need(
        k.len() == v.len() && block > 0 && k.len() >= block && k.len().is_multiple_of(block),
        || {
            format!(
                "{op}: KV pools of {} and {} bytes are not whole blocks of {block} bytes",
                k.len(),
                v.len()
            )
        },
    )
}

/// Splits a batch's rows, given as (sequence, position), between the two attention kernels:
/// runs of [`FLASH_MIN_ROWS`] or more consecutive positions of one sequence become
/// [`flash_attention`](Kernels::flash_attention) blocks (first row, rows, sequence, first
/// position) of at most `block_rows` rows; the other row indices go to the row map of
/// [`paged_attention`](Kernels::paged_attention). With `block_rows` None everything is mapped.
pub fn attention_plan(rows: &[(u32, u32)], block_rows: Option<u32>) -> (Vec<u32>, Vec<u32>) {
    let mut blocks = Vec::new();
    let mut mapped = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        let (seq, pos) = rows[i];
        let mut end = i + 1;
        while end < rows.len() && rows[end] == (seq, pos + (end - i) as u32) {
            end += 1;
        }
        match block_rows {
            Some(b) if b > 0 && end - i >= FLASH_MIN_ROWS => {
                for start in (i..end).step_by(b as usize) {
                    let n = (end - start).min(b as usize);
                    blocks.extend([start as u32, n as u32, seq, pos + (start - i) as u32]);
                }
            }
            _ => mapped.extend(i as u32..end as u32),
        }
        i = end;
    }
    (blocks, mapped)
}

/// Query heads per attention workgroup (MAXG in `paged_attention.comp`).
const ATTENTION_GROUP: u32 = 8;
/// Workgroups the attention aims for before splitting keys (a few per compute unit).
const ATTENTION_TARGET_WORKGROUPS: u32 = 256;
/// Most key splits (MAXS in `attention_combine.comp`).
const ATTENTION_MAX_SPLITS: u32 = 256;
/// Fewest keys per split.
const ATTENTION_MIN_CHUNK: u32 = 32;

/// Bytes of attention scratch that allow every key split the launcher may choose, for `hq`
/// heads of `dim`. Splits happen only while workgroups (rows * kv heads * query-head groups of
/// 8) are under the target,
/// and then number at most target / workgroups + 1, so rows * splits <= 2 * target.
pub fn attention_scratch_bytes(hq: u32, dim: u32) -> u64 {
    2 * u64::from(ATTENTION_TARGET_WORKGROUPS) * u64::from(hq) * u64::from(dim + 2) * 4
}
