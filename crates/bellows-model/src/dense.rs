//! The Llama-family decoders on the GPU (Qwen2/2.5 with q/k/v biases, Qwen3, Qwen3-MoE, Qwen3.5,
//! Llama, Mistral), running batches over a paged KV cache.
//!
//! A [`Batch`] is a flat list of rows (token, position, sequence); rows of one sequence are
//! consecutive positions, and a batch freely mixes prefill chunks with single decode tokens.
//! Per layer: `rmsnorm -> q,k,v -> [q/k norm] -> rope -> store k,v in their blocks -> paged
//! attention -> o (+= residual) -> rmsnorm -> gate|up (fused) -> silu*mul -> down (+= residual)`.
//! At the end the rows that want output are gathered, normed, and either projected to logits or
//! returned as hidden states (embeddings).
//!
//! The KV cache is a pool of `num_blocks` blocks of `block_size` tokens per layer, stored as f16
//! or float8 e4m3 ([`ModelOptions::kv`]).
//!
//! Qwen3.5 hybrids mix two kinds of layer. Attention layers there have an output gate (`q_proj`
//! rows are reordered at load so one projection row is `[q | k | v | gate]`) and rotate only the
//! leading `rotary_dim` dims. Gated `DeltaNet` layers keep a recurrent state per sequence instead of
//! KV: `[Batch::states]` names each sequence's state slot, and a sequence whose first row is
//! position 0 starts from a zero state. Their pass is `rmsnorm -> qkv|z|b|a (fused) -> causal
//! conv + SiLU (continuing from the slot's conv state) -> conv state update -> gated delta rule
//! with the gated norm -> out (+= residual)`.
//!
//! Mixture-of-experts MLPs (Qwen3-MoE): `router -> softmax top-k (per-expert pair lists built
//! on the GPU) -> every expert's gate|up for its pairs -> silu*mul -> down -> weighted sum
//! (+= residual)`. The experts' weights are stacked into one matrix per projection.
//! Which blocks belong to which sequence is the caller's business (the engine's block manager);
//! the model only reads the block tables it is given.

use std::sync::Mutex;

use bellows_core::{f32_bytes, f32_to_f16, ops, u32_bytes};
pub use bellows_kernels::KvFormat;
use bellows_kernels::{
    AttentionShape, DeltaShape, Kernels, MoeShape, QkvLayout, WeightFormat, WeightRef,
};
use bellows_vk::{Buffer, Context, MemoryKind};

use crate::config::{LayerKind, LinearAttention, ModelConfig};
use crate::safetensors::{Checkpoint, Linear, LinearFormat};
use crate::vision::{ImagePrompt, VisionConfig, VisionInput, VisionTower};
use crate::{Error, Result};

/// Sizing of a loaded model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelOptions {
    /// Longest sequence (prompt + output).
    pub max_model_len: u32,
    /// Most rows (tokens) in one forward pass.
    pub max_batch_tokens: u32,
    /// Most sequences in one forward pass.
    pub max_seqs: u32,
    /// Tokens per KV block.
    pub block_size: u32,
    /// Share of device memory for weights + activations + KV cache (vLLM's meaning).
    pub gpu_memory_utilization: f32,
    /// Exact number of KV blocks instead of deriving it from `gpu_memory_utilization`.
    pub kv_blocks: Option<u32>,
    /// Element type of the KV cache.
    pub kv: KvFormat,
    /// Load the vision tower when the checkpoint has one (images in prompts).
    pub vision: bool,
    /// Device memory left free for other processes (the desktop, other models), where the
    /// driver reports what they hold (`VK_EXT_memory_budget`).
    pub reserve_bytes: u64,
    /// FP8 weights scaled per output channel or per tensor: quantize the activations to e4m3
    /// row by row and multiply on the float8 matrix units, on devices that have them (RDNA4),
    /// as vLLM does for FP8-dynamic checkpoints. Otherwise (and with `BELLOWS_FP8_ACT=0`,
    /// whatever this says) such weights go through the f16 GEMM with unquantized activations.
    pub fp8_activations: bool,
    /// Speculative decoding: draft rows one sequence may add to a pass, and sequences per pass
    /// that may have them. Models with recurrent state keep a state snapshot per draft row of
    /// each (`draft_rows * draft_seqs` more state slots) to roll a rejected draft back
    /// ([`DenseModel::rewind`]); attention needs nothing, rejected K/V are just overwritten.
    pub draft_rows: u32,
    pub draft_seqs: u32,
    /// Load the checkpoint's multi-token-prediction head (`mtp.*`, Qwen3.5), when it has one,
    /// for drafting with [`DenseModel::mtp_draft`]: one more attention layer with its own KV
    /// cache.
    pub mtp: bool,
}

/// Bytes the model may still allocate: up to `gpu_memory_utilization` of the heap, and, where
/// the driver reports a live budget, no more than what is free on the device less
/// `reserve_bytes`. Errors when nothing is left, naming what holds the memory.
pub(crate) fn device_room(ctx: &Context, o: &ModelOptions, what: &str) -> Result<u64> {
    let gib = |v: u64| v as f64 / f64::from(1u32 << 30);
    let cap = (ctx.info().device_local_bytes as f64 * f64::from(o.gpu_memory_utilization)) as u64;
    let used = ctx.allocated_bytes();
    let Some(cap_room) = cap.checked_sub(used) else {
        return Err(Error::Format(format!(
            "{what} takes {:.2} GiB, more than the {:.2} GiB budget (--gpu-memory-utilization)",
            gib(used),
            gib(cap)
        )));
    };
    let Some(live) = ctx.memory_budget() else {
        return Ok(cap_room);
    };
    let others = live.heap.saturating_sub(live.budget);
    live.available().checked_sub(o.reserve_bytes).map(|r| r.min(cap_room)).ok_or_else(|| {
        Error::Format(format!(
            "{what}: only {:.2} GiB of device memory is free ({:.2} GiB held by other processes, \
             {:.2} GiB by bellows), less than the {:.2} GiB reserve (--gpu-memory-reserve)",
            gib(live.available()),
            gib(others),
            gib(live.usage),
            gib(o.reserve_bytes)
        ))
    })
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            max_model_len: 4096,
            max_batch_tokens: 2048,
            max_seqs: 64,
            block_size: 16,
            gpu_memory_utilization: 0.9,
            kv_blocks: None,
            kv: KvFormat::F16,
            vision: true,
            reserve_bytes: 1 << 30,
            fp8_activations: true,
            draft_rows: 0,
            draft_seqs: 0,
            mtp: false,
        }
    }
}

/// One token of a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    pub token: u32,
    pub position: u32,
    /// Index into [`Batch::tables`].
    pub seq: u32,
}

/// What a row should return.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    /// Logits over the vocabulary.
    Logits,
    /// Hidden state after the final norm (embedding models pool this).
    Hidden,
}

/// A forward pass.
#[derive(Debug, Clone, Default)]
pub struct Batch {
    pub rows: Vec<Row>,
    /// Block ids of each sequence, in position order; must cover every row's position.
    pub tables: Vec<Vec<u32>>,
    /// Rows that return something, with what.
    pub outputs: Vec<(u32, Output)>,
    /// Recurrent state slot of each sequence (`< max_seqs`, distinct), for models with linear
    /// attention layers; others ignore it.
    pub states: Vec<u32>,
    /// Multimodal rotary positions (t, h, w), one per row, or empty for `position` everywhere.
    pub rope3: Vec<[u32; 3]>,
    /// Input embeddings replacing the token embeddings of rows `first..` (image features): first
    /// row and `rows * hidden` values.
    pub embeds: Vec<(u32, Vec<f32>)>,
    /// Per sequence, the draft area (`< draft_seqs`, distinct) of a sequence whose last rows are
    /// drafts, or [`NO_DRAFT`]; empty when none has drafts. Recurrent models keep the state after
    /// each of its rows there, for [`DenseModel::rewind`]; others ignore it.
    pub drafts: Vec<u32>,
    /// Keep the final-normed hidden state of every row on the device, for the
    /// [`DenseModel::mtp_draft`] that follows (models with an MTP head).
    pub keep_hidden: bool,
}

/// What a forward pass runs: the model, or its MTP head with, per row, the kept row whose
/// hidden state it takes.
#[derive(Debug, Clone, Copy)]
enum Pass<'a> {
    Main,
    Mtp(&'a [u32]),
}

/// One sequence's work for [`DenseModel::mtp_draft`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpSeq {
    /// The first of this sequence's rows in the last forward pass (run with
    /// [`Batch::keep_hidden`]) that the head continues from; one row per token of `next`.
    pub first_row: u32,
    /// The token that followed each of those rows: the next prompt token, an accepted draft,
    /// and last the token just sampled.
    pub next: Vec<u32>,
    /// Position of the first of those rows.
    pub position: u32,
    /// The sequence's block table; it must cover the positions of the rows that feed drafts
    /// back too (up to `position + next.len() + drafts - 2`).
    pub table: Vec<u32>,
    /// Draft tokens wanted after the last token of `next` (0: only fill the head's KV cache).
    pub drafts: u32,
}

/// [`Batch::drafts`] of a sequence without draft rows.
pub const NO_DRAFT: u32 = u32::MAX;

/// Rolls a sequence's recurrent state back to an earlier row of its last pass: the state as it
/// was after row `row` of the run (0 = its first row), kept in draft area `draft`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rewind {
    pub state: u32,
    pub draft: u32,
    pub row: u32,
}

/// Results in the order of [`Batch::outputs`] (each list holds only its kind).
#[derive(Debug, Clone, Default)]
pub struct BatchOutput {
    /// `vocab` values per `Logits` output.
    pub logits: Vec<f32>,
    /// `hidden` values per `Hidden` output.
    pub hidden: Vec<f32>,
}

/// Rows × layers per GPU submission of a forward pass (see `DenseModel::forward`).
const SUBMIT_ROWS: u32 = 4096;

/// A linear layer's weight on the device, in its checkpoint's format.
pub(crate) struct Weight {
    data: Buffer,
    scales: Option<Buffer>,
    format: WeightFormat,
    bias: Option<Buffer>,
    /// Output rows of this part.
    rows: u32,
    /// Further row ranges stored in other formats (a GGUF file's fused q/k/v or gate/up in
    /// different types), each writing the next columns of the output.
    more: Vec<Weight>,
}

impl Weight {
    /// Uploads the runs of [`Linear::stack_runs`] (bias over all their rows).
    pub(crate) fn upload_runs(
        ctx: &Context,
        runs: &[Linear],
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let mut parts = Vec::with_capacity(runs.len());
        let mut at = 0;
        for r in runs {
            let n = r.shape[0];
            parts.push(Self::upload(ctx, r, bias.map(|b| &b[at..at + n]))?);
            at += n;
        }
        let mut parts = parts.into_iter();
        let mut first = parts
            .next()
            .ok_or_else(|| Error::Format("a weight of no parts".into()))?;
        first.more = parts.collect();
        Ok(first)
    }

    /// `y = x · wᵀ` (or `+=`) over all parts: [`Kernels::matmul`] for one part, else each part
    /// into its columns.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul<'a>(
        &'a self,
        k: &'a Kernels,
        rec: &mut bellows_vk::Recorder<'a>,
        x: bellows_vk::BufferSlice<'a>,
        y: bellows_vk::BufferSlice<'a>,
        m: u32,
        n: u32,
        kdim: u32,
        accumulate: bool,
    ) -> Result<()> {
        if self.more.is_empty() {
            return Ok(k.matmul(rec, x, self.get(), y, m, n, kdim, accumulate)?);
        }
        let mut col = 0u32;
        for part in std::iter::once(self).chain(&self.more) {
            let ys = y.suffix(u64::from(col) * 4)?;
            k.matmul_strided(rec, x, part.part(), ys, m, part.rows, kdim, n, accumulate)?;
            col += part.rows;
        }
        if col != n {
            return Err(Error::Format(format!(
                "weight parts of {col} rows for {n} outputs"
            )));
        }
        Ok(())
    }
    pub(crate) fn upload(ctx: &Context, w: &Linear, bias: Option<&[f32]>) -> Result<Self> {
        let format = match w.format {
            LinearFormat::Bf16 => WeightFormat::Bf16,
            LinearFormat::Fp8 { bn, bk } => WeightFormat::Fp8 {
                bn: bn as u32,
                bk: bk as u32,
            },
            LinearFormat::Int4 { group } => WeightFormat::Int4 {
                group: group as u32,
            },
            LinearFormat::Gguf(ty) => WeightFormat::Gguf { ty: ty.id() },
        };
        let scales = match (&w.scales, w.format) {
            // (scale, zero) pairs to packHalf2x16 words.
            (Some(s), LinearFormat::Int4 { .. }) => {
                let words: Vec<u32> = s
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|[scale, zero]| {
                        u32::from(f32_to_f16(*scale)) | (u32::from(f32_to_f16(*zero)) << 16)
                    })
                    .collect();
                Some(ctx.buffer_from(&u32_bytes(&words))?)
            }
            (Some(s), _) => Some(ctx.buffer_from(&f32_bytes(s))?),
            (None, _) => None,
        };
        let bias = match bias {
            Some(b) => Some(ctx.buffer_from(&f32_bytes(b))?),
            None => None,
        };
        Ok(Self {
            data: ctx.buffer_from(&w.bytes)?,
            scales,
            format,
            bias,
            rows: w.shape[0] as u32,
            more: Vec::new(),
        })
    }

    /// The input size `k` if this weight can take the float8 GEMM: a single FP8 part whose scale
    /// is constant along `k` (per output channel or per tensor).
    fn fp8_act_k(&self) -> Option<u32> {
        let WeightFormat::Fp8 { bn, bk } = self.format else {
            return None;
        };
        if !self.more.is_empty() || self.rows == 0 {
            return None;
        }
        let k = (self.data.size() / u64::from(self.rows)) as u32;
        (bk >= k && (bn == 1 || bn >= self.rows)).then_some(k)
    }

    /// The weight for a single-kernel matmul; weights of several parts go through
    /// [`matmul`](Self::matmul).
    pub(crate) fn get(&self) -> WeightRef<'_> {
        debug_assert!(
            self.more.is_empty(),
            "a weight of several parts used as one"
        );
        self.part()
    }

    fn part(&self) -> WeightRef<'_> {
        WeightRef {
            data: self.data.all(),
            scales: self.scales.as_ref().map(Buffer::all),
            format: self.format,
            bias: self.bias.as_ref().map(Buffer::all),
        }
    }
}

struct Layer {
    input_norm: Buffer,
    post_norm: Buffer,
    mixer: Mixer,
    ffn: Ffn,
}

/// The multi-token-prediction head (Qwen3.5's `mtp.*`): the next token's embedding and the
/// model's final hidden state, each normed, concatenated and projected by `fc`; one full
/// attention decoder layer; its own final norm; the model's LM head.
struct Mtp {
    fc: Weight,
    enorm: Buffer,
    hnorm: Buffer,
    norm: Buffer,
    layer: Layer,
}

/// Width of the dense MLP workspaces: the dense MLP's or the shared expert's intermediate size.
fn ffn_width(c: &ModelConfig) -> usize {
    c.intermediate
        .max(c.moe.map_or(0, |m| m.shared_intermediate))
        .max(1)
}

/// The MLP: dense `SwiGLU`, or a mixture of experts.
#[allow(clippy::large_enum_variant)] // one per layer
enum Ffn {
    /// gate and up stacked `[2 * intermediate, hidden]`, down.
    Dense { gate_up: Weight, down: Weight },
    /// Router `[experts, hidden]`; every expert's gate and up stacked `[experts * 2 * moe_inter,
    /// hidden]` (expert e's gate then up), every expert's down `[experts * hidden, moe_inter]`.
    /// `shared`: the shared expert's gate and up stacked `[2 * shared_inter, hidden]`, its
    /// down, and its gate `[1, hidden]` (Qwen3.5-MoE).
    Moe {
        router: Weight,
        gate_up: Weight,
        down: Weight,
        shared: Option<[Weight; 3]>,
    },
}

enum Mixer {
    Attention(AttentionLayer),
    Linear(DeltaLayer),
}

struct AttentionLayer {
    /// q, k and v projections stacked: `[(hq + 2 hkv) * dim, hidden]` (then the output gate's
    /// `hq * dim` rows when gated).
    qkv: Weight,
    o: Weight,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    k_cache: Buffer,
    v_cache: Buffer,
}

/// A gated `DeltaNet` layer.
struct DeltaLayer {
    /// `in_proj_qkv`, z, b and a stacked: `[conv_dim + v_heads * v_dim + 2 v_heads, hidden]`.
    proj: Weight,
    /// f32 `[conv_dim, kernel]`.
    conv: Buffer,
    a_log: Buffer,
    dt_bias: Buffer,
    /// Gated norm weight, f32 `[v_dim]`.
    norm: Buffer,
    out: Weight,
    /// f32 `[slots, kernel - 1, conv_dim]`: one slot per sequence, then the draft snapshots
    /// (`state_slots`).
    conv_state: Buffer,
    /// f32 `[slots, v_heads, k_dim, v_dim]`.
    state: Buffer,
}

/// Activations and per-batch inputs, sized for the largest batch; reused between passes.
struct Workspace {
    ids: Buffer,
    positions: Buffer,
    info: Buffer,
    slots: Buffer,
    tables: Buffer,
    out_rows: Buffer,
    /// Prefill attention blocks and the rows left to the paged kernel.
    attn_blocks: Buffer,
    attn_rowmap: Buffer,
    /// Linear attention: per-sequence `(first row, rows, state slot, first position)` and per-row
    /// `(state slot, first row of its sequence, first position)`.
    seqs: Buffer,
    conv_info: Buffer,
    /// Per-row rotary table and row ids, for batches with multimodal positions; injected
    /// embeddings.
    rope_rows: Buffer,
    rope_ids: Buffer,
    embeds: Buffer,
    /// Linear attention activations: projection, convolution output, delta rule output.
    proj: Buffer,
    conv: Buffer,
    delta: Buffer,
    h: Buffer,
    xn: Buffer,
    /// Output of the stacked q/k/v projection.
    qkv: Buffer,
    q: Buffer,
    attn: Buffer,
    gate_up: Buffer,
    /// The shared expert's gate logit of every row.
    shared_gate: Buffer,
    /// Mixture of experts: router logits, top-k weights, per-expert pair lists and counts, and
    /// the pairs' activations.
    router: Buffer,
    moe_weights: Buffer,
    moe_lists: Buffer,
    moe_counts: Buffer,
    moe_gate_up: Buffer,
    moe_act: Buffer,
    moe_y: Buffer,
    act: Buffer,
    gathered: Buffer,
    logits: Buffer,
    /// Partial softmax states of split attention.
    attn_scratch: Buffer,
    /// The MTP head: the model's final-normed hidden state of every row of the last pass (and,
    /// after an MTP pass, the head's own output rows, for the next draft); the normed embedding
    /// and hidden rows stacked, then interleaved into rows of `2 * hidden`; which kept row each
    /// MTP row reads, and the interleave order. One float each without the head.
    mtp_in: Buffer,
    mtp_stack: Buffer,
    mtp_cat: Buffer,
    mtp_idx: Buffer,
    mtp_mix: Buffer,
    /// The head's greedy picks (index, probability bits) per logits row, and their host copy.
    mtp_pick: Buffer,
    mtp_pick_host: Buffer,
    /// Host-visible copies of the outputs, filled in the forward's own command buffer.
    logits_host: Buffer,
    hidden_host: Buffer,
}

pub struct DenseModel {
    pub config: ModelConfig,
    pub options: ModelOptions,
    ctx: Context,
    kernels: Kernels,
    embed: Buffer,
    lm_head: Option<Weight>,
    final_norm: Buffer,
    rope: Buffer,
    layers: Vec<Layer>,
    mtp: Option<Mtp>,
    vision: Option<VisionTower>,
    num_blocks: u32,
    max_blocks_per_seq: u32,
    work: Mutex<Workspace>,
}

impl std::fmt::Debug for DenseModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseModel")
            .field("architecture", &self.config.architecture)
            .field("layers", &self.layers.len())
            .field("num_blocks", &self.num_blocks)
            .finish_non_exhaustive()
    }
}

/// Tensor name prefix: causal-LM checkpoints use `model.`, bare encoders none.
/// Logits rows one pass can return: one per sequence, and no more than its rows (a pass has at
/// most `max_seqs` sequences and `max_batch_tokens` rows), so the buffers do not grow with
/// `max_seqs` past the batch.
/// Most logits rows of a pass: one per sequence, and each draft row.
fn logit_rows(o: &ModelOptions) -> u64 {
    u64::from(o.max_seqs + o.draft_rows * o.draft_seqs.min(o.max_seqs))
        .min(u64::from(o.max_batch_tokens))
}

/// State slots of a recurrent model: one per sequence, then the draft snapshots.
fn state_slots(o: &ModelOptions) -> u64 {
    u64::from(o.max_seqs) + u64::from(o.draft_rows) * u64::from(o.draft_seqs.min(o.max_seqs))
}

pub(crate) fn prefix(ckpt: &Checkpoint) -> &'static str {
    if ckpt.has("model.language_model.embed_tokens.weight") {
        // Multimodal checkpoints (Qwen3.5): the language model under `model.language_model.`.
        "model.language_model."
    } else if ckpt.has("model.embed_tokens.weight") {
        "model."
    } else {
        ""
    }
}

impl DenseModel {
    /// Whether the GPU hung or was lost (every later forward fails too).
    pub fn device_lost(&self) -> bool {
        self.ctx.is_lost()
    }

    /// Loads the weights, allocates the workspace, then gives the KV cache what is left of the
    /// memory budget.
    #[allow(clippy::too_many_lines)]
    pub fn load(ctx: &Context, dir: &std::path::Path, options: ModelOptions) -> Result<Self> {
        let config = ModelConfig::from_dir(dir)?;
        config.check_dense()?;
        let o = &options;
        if o.block_size == 0 || o.max_batch_tokens == 0 || o.max_seqs == 0 || o.max_model_len == 0 {
            return Err(Error::Format(format!("bad options {o:?}")));
        }
        if let Some(w) = config.sliding_window
            && o.max_model_len as usize > w
        {
            return Err(Error::Unsupported(format!(
                "sliding-window attention: the model sees {w} tokens back; set --max-model-len to at most {w}"
            )));
        }
        let ckpt = Checkpoint::open(dir)?;
        check_weights_fit(ctx, &options, &ckpt)?;
        let p = prefix(&ckpt);
        let c = &config;
        let upload = |name: &str, shape: &[usize]| -> Result<Buffer> {
            let (bytes, got) = ckpt.bf16(name)?;
            if got != shape {
                return Err(Error::Format(format!(
                    "{name}: shape {got:?}, expected {shape:?}"
                )));
            }
            Ok(ctx.buffer_from(&bytes)?)
        };
        let (h, qd, kvd) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let lin_sizes = match c.linear {
            Some(l) => {
                let d = bellows_kernels::DELTA_HEAD_DIM as usize;
                if l.k_dim != d
                    || l.v_dim != d
                    || l.conv_kernel != bellows_kernels::CONV_KERNEL as usize
                    || !l.v_heads.is_multiple_of(l.k_heads)
                {
                    return Err(Error::Unsupported(format!(
                        "linear attention of shape {l:?}"
                    )));
                }
                Some(l)
            }
            None => None,
        };
        if c.rotary_dim > c.head_dim || !c.rotary_dim.is_multiple_of(2) {
            return Err(Error::Unsupported(format!(
                "rotary dim {} of head dim {}",
                c.rotary_dim, c.head_dim
            )));
        }
        let f32_buf = |name: &str, len: usize| -> Result<Buffer> {
            let v = ckpt.f32(name)?;
            if v.len() != len {
                return Err(Error::Format(format!(
                    "{name}: {} values, expected {len}",
                    v.len()
                )));
            }
            Ok(ctx.buffer_from(&f32_bytes(&v))?)
        };
        // Linear weights in their stored format; several stacked along the output dimension
        // become one matmul.
        // Biases stack the same way; a part without one adds zeros.
        let read_linear =
            |parts: &[(String, [usize; 2])]| -> Result<(Vec<Linear>, Option<Vec<f32>>)> {
                let mut read = Vec::with_capacity(parts.len());
                let mut biases = Vec::with_capacity(parts.len());
                for (name, shape) in parts {
                    let w = ckpt.linear(name)?;
                    if w.shape != shape {
                        return Err(Error::Format(format!(
                            "{name}: shape {:?}, expected {shape:?}",
                            w.shape
                        )));
                    }
                    let b = ckpt.bias_of(name)?;
                    if b.as_ref().is_some_and(|b| b.len() != shape[0]) {
                        return Err(Error::Format(format!(
                            "{name}: bias does not match {shape:?}"
                        )));
                    }
                    biases.push((b, shape[0]));
                    read.push(w);
                }
                let bias: Option<Vec<f32>> = biases.iter().any(|b| b.0.is_some()).then(|| {
                    biases
                        .iter()
                        .flat_map(|(b, n)| b.clone().unwrap_or_else(|| vec![0.0; *n]))
                        .collect()
                });
                Ok((Linear::stack_runs(read)?, bias))
            };
        let linear = |parts: &[(String, [usize; 2])]| -> Result<Weight> {
            let (w, bias) = read_linear(parts)?;
            Weight::upload_runs(ctx, &w, bias.as_deref())
        };
        let has_mtp = o.mtp && ckpt.has("mtp.fc.weight");
        if has_mtp && c.moe.is_some() {
            return Err(Error::Unsupported(
                "the multi-token-prediction head of a mixture-of-experts model".into(),
            ));
        }
        let mut weights = Vec::with_capacity(c.layers + 1);
        // The decoder layers, then the MTP head's layer (full attention, dense MLP).
        for l in 0..c.layers + usize::from(has_mtp) {
            let mtp_layer = l == c.layers;
            let n = |s: &str| {
                if mtp_layer {
                    format!("mtp.layers.0.{s}")
                } else {
                    format!("{p}layers.{l}.{s}")
                }
            };
            let ffn = match c.moe {
                Some(m) if !mtp_layer && c.moe_layers[l] => {
                    let mi = m.intermediate;
                    let ex = |e: usize, s: &str| n(&format!("mlp.experts.{e}.{s}_proj.weight"));
                    let gate_up: Vec<(String, [usize; 2])> = (0..m.experts)
                        .flat_map(|e| [(ex(e, "gate"), [mi, h]), (ex(e, "up"), [mi, h])])
                        .collect();
                    let down: Vec<(String, [usize; 2])> =
                        (0..m.experts).map(|e| (ex(e, "down"), [h, mi])).collect();
                    // The MoE kernels index experts in one buffer of one format: experts whose
                    // tensors differ in type (possible in GGUF) would be several parts.
                    let expert_weight = |parts: &[(String, [usize; 2])],
                                         what: &str|
                     -> Result<Weight> {
                        let w = linear(parts)?;
                        if !w.more.is_empty() {
                            return Err(Error::Unsupported(format!(
                                "layer {l}: expert {what} tensors of different types (one format per layer is needed)"
                            )));
                        }
                        Ok(w)
                    };
                    let si = m.shared_intermediate;
                    let shared = if si > 0 {
                        Some([
                            linear(&[
                                (n("mlp.shared_expert.gate_proj.weight"), [si, h]),
                                (n("mlp.shared_expert.up_proj.weight"), [si, h]),
                            ])?,
                            linear(&[(n("mlp.shared_expert.down_proj.weight"), [h, si])])?,
                            linear(&[(n("mlp.shared_expert_gate.weight"), [1, h])])?,
                        ])
                    } else {
                        None
                    };
                    Ffn::Moe {
                        router: linear(&[(n("mlp.gate.weight"), [m.experts, h])])?,
                        gate_up: expert_weight(&gate_up, "gate/up")?,
                        down: expert_weight(&down, "down")?,
                        shared,
                    }
                }
                _ => Ffn::Dense {
                    gate_up: linear(&[
                        (n("mlp.gate_proj.weight"), [c.intermediate, h]),
                        (n("mlp.up_proj.weight"), [c.intermediate, h]),
                    ])?,
                    down: linear(&[(n("mlp.down_proj.weight"), [h, c.intermediate])])?,
                },
            };
            let kind = if mtp_layer {
                LayerKind::Attention
            } else {
                c.layer_kinds[l]
            };
            let mixer = match kind {
                LayerKind::Attention => {
                    let qkv = if c.attn_output_gate {
                        gated_qkv(&ckpt, &n, c)?
                    } else {
                        read_linear(&[
                            (n("self_attn.q_proj.weight"), [qd, h]),
                            (n("self_attn.k_proj.weight"), [kvd, h]),
                            (n("self_attn.v_proj.weight"), [kvd, h]),
                        ])?
                    };
                    PendingMixer::Attention {
                        qkv: Weight::upload_runs(ctx, &qkv.0, qkv.1.as_deref())?,
                        o: linear(&[(n("self_attn.o_proj.weight"), [h, qd])])?,
                        q_norm: if c.qk_norm {
                            Some(upload(&n("self_attn.q_norm.weight"), &[c.head_dim])?)
                        } else {
                            None
                        },
                        k_norm: if c.qk_norm {
                            Some(upload(&n("self_attn.k_norm.weight"), &[c.head_dim])?)
                        } else {
                            None
                        },
                    }
                }
                LayerKind::Linear => {
                    let la = lin_sizes
                        .ok_or_else(|| Error::Format("linear layer without sizes".into()))?;
                    let (cd, vd, nv) = (la.conv_dim(), la.value_dim(), la.v_heads);
                    let proj = read_linear(&[
                        (n("linear_attn.in_proj_qkv.weight"), [cd, h]),
                        (n("linear_attn.in_proj_z.weight"), [vd, h]),
                        (n("linear_attn.in_proj_b.weight"), [nv, h]),
                        (n("linear_attn.in_proj_a.weight"), [nv, h]),
                    ])?;
                    PendingMixer::Linear {
                        proj: Weight::upload_runs(ctx, &proj.0, proj.1.as_deref())?,
                        conv: f32_buf(&n("linear_attn.conv1d.weight"), cd * la.conv_kernel)?,
                        a_log: f32_buf(&n("linear_attn.A_log"), nv)?,
                        dt_bias: f32_buf(&n("linear_attn.dt_bias"), nv)?,
                        norm: f32_buf(&n("linear_attn.norm.weight"), la.v_dim)?,
                        out: linear(&[(n("linear_attn.out_proj.weight"), [h, vd])])?,
                    }
                }
            };
            weights.push((
                upload(&n("input_layernorm.weight"), &[h])?,
                upload(&n("post_attention_layernorm.weight"), &[h])?,
                mixer,
                ffn,
            ));
        }
        let embed = upload(&format!("{p}embed_tokens.weight"), &[c.vocab, h])?;
        let lm_head = if c.tie_embeddings {
            None
        } else {
            Some(linear(&[("lm_head.weight".into(), [c.vocab, h])])?)
        };
        let final_norm = upload(&format!("{p}norm.weight"), &[h])?;
        let mtp_parts = if has_mtp {
            Some((
                linear(&[("mtp.fc.weight".into(), [h, 2 * h])])?,
                upload("mtp.pre_fc_norm_embedding.weight", &[h])?,
                upload("mtp.pre_fc_norm_hidden.weight", &[h])?,
                upload("mtp.norm.weight", &[h])?,
            ))
        } else {
            None
        };
        let rope = ctx.buffer_from(&f32_bytes(&ops::rope_table_scaled(
            o.max_model_len as usize,
            c.rotary_dim,
            c.rope_theta,
            c.rope_scaling,
        )))?;
        let mut kernels = Kernels::new(ctx)?;
        kernels.prepare_gguf(&ckpt.gguf_types(), c.moe.is_some())?;
        let vision_config = if crate::gguf_model::is_gguf(dir) {
            None
        } else {
            VisionConfig::from_dir(dir)?
        };
        let vision = match vision_config {
            Some(vc) if o.vision && ckpt.has("model.visual.patch_embed.proj.weight") => {
                if vc.out_hidden != h {
                    return Err(Error::Format(format!(
                        "vision output {} for hidden size {h}",
                        vc.out_hidden
                    )));
                }
                Some(VisionTower::load(ctx, &ckpt, vc)?)
            }
            _ => None,
        };
        // A tensor no part of the load read is a part of the model bellows does not run:
        // refuse rather than compute without it. Left out on purpose: the vision tower and MTP
        // head when not loaded, compressed-tensors' shape records, a tied head's copy.
        let unread = ckpt.unread(|n| {
            (vision.is_none() && n.starts_with("model.visual."))
                || (!has_mtp && n.starts_with("mtp."))
                || n.ends_with(".weight_shape")
                || (c.tie_embeddings && n == "lm_head.weight")
        });
        if !unread.is_empty() {
            return Err(Error::Unsupported(format!(
                "{} ({}): tensors bellows does not use: {}",
                c.model_type,
                c.architecture,
                unread.join(", ")
            )));
        }

        let rows = u64::from(o.max_batch_tokens);
        let seqs = u64::from(o.max_seqs);
        let max_blocks_per_seq = o.max_model_len.div_ceil(o.block_size);
        // Each workspace buffer must fit the room left (budget, live free memory, reserve):
        // RADV would place an oversized one in system memory instead of failing, slowly. The
        // message names the options to lower.
        let gib = |v: u64| v as f64 / f64::from(1u32 << 30);
        let too_big = |what: String| {
            Error::Format(format!(
                "the workspace for --max-num-batched-tokens {rows} and --max-num-seqs {seqs} does not fit \
                 after the weights ({what}); lower them"
            ))
        };
        let alloc = |bytes: u64, kind: MemoryKind| -> Result<Buffer> {
            let room = device_room(ctx, o, "the weights and workspace")?;
            if bytes > room {
                return Err(too_big(format!(
                    "a {:.2} GiB buffer, {:.2} GiB left",
                    gib(bytes),
                    gib(room)
                )));
            }
            ctx.buffer(bytes, kind).map_err(|e| match e {
                bellows_vk::Error::Vk { code: -1 | -2, .. } => too_big(e.to_string()),
                e => Error::Gpu(e),
            })
        };
        let dev = |floats: u64| alloc(floats * 4, MemoryKind::Device);
        let up = |words: u64| alloc(words * 4, MemoryKind::Upload);
        let work = Workspace {
            // Device buffers first: an oversized batch fails on them before the host-visible ones
            // (which can run to gigabytes) are allocated.
            proj: dev(rows * lin_sizes.map_or(1, |l| proj_width(&l)) as u64)?,
            conv: dev(rows * lin_sizes.map_or(1, |l| l.conv_dim()) as u64)?,
            delta: dev(rows * lin_sizes.map_or(1, |l| l.value_dim()) as u64)?,
            h: dev(rows * h as u64)?,
            xn: dev(rows * h as u64)?,
            q: dev(rows * qd as u64)?,
            qkv: dev(rows * (qkv_width(c)) as u64)?,
            attn: dev(rows * qd as u64)?,
            gate_up: dev(rows * 2 * ffn_width(c) as u64)?,
            shared_gate: dev(rows)?,
            router: dev(rows * c.moe.map_or(1, |m| m.experts) as u64)?,
            moe_weights: dev(rows * c.moe.map_or(1, |m| m.top_k) as u64)?,
            moe_lists: dev(rows * c.moe.map_or(1, |m| m.experts) as u64)?,
            // The experts' counts, then the matvec's tile table (one tile per pair, one more per expert).
            moe_counts: dev(c
                .moe
                .map_or(1, |m| 2 * m.experts + rows as usize * m.top_k + 8)
                as u64)?,
            moe_gate_up: dev(rows * c.moe.map_or(1, |m| m.top_k * 2 * m.intermediate) as u64)?,
            moe_act: dev(rows * c.moe.map_or(1, |m| m.top_k * m.intermediate) as u64)?,
            moe_y: dev(rows * c.moe.map_or(1, |m| m.top_k * c.hidden) as u64)?,
            act: dev(rows * ffn_width(c) as u64)?,
            gathered: dev(rows * h as u64)?,
            logits: dev(logit_rows(o) * c.vocab as u64)?,
            attn_scratch: alloc(
                bellows_kernels::attention_scratch_bytes(c.heads as u32, c.head_dim as u32),
                MemoryKind::Device,
            )?,
            ids: up(rows)?,
            positions: up(rows)?,
            info: up(rows * 2)?,
            slots: up(rows)?,
            tables: up(seqs * u64::from(max_blocks_per_seq))?,
            out_rows: up(rows)?,
            attn_blocks: up(rows * 4)?,
            attn_rowmap: up(rows)?,
            seqs: up(seqs * u64::from(bellows_kernels::SEQ_RUN))?,
            conv_info: up(rows * 3)?,
            rope_rows: up(rows * c.rotary_dim as u64)?,
            rope_ids: up(rows)?,
            embeds: up(rows * h as u64)?,
            mtp_in: dev(if has_mtp { rows * h as u64 } else { 1 })?,
            mtp_stack: dev(if has_mtp { 2 * rows * h as u64 } else { 1 })?,
            mtp_cat: dev(if has_mtp { 2 * rows * h as u64 } else { 1 })?,
            mtp_idx: up(if has_mtp { rows } else { 1 })?,
            mtp_mix: up(if has_mtp { 2 * rows } else { 1 })?,
            mtp_pick: dev(if has_mtp { 2 * logit_rows(o) } else { 1 })?,
            mtp_pick_host: alloc(
                if has_mtp { 2 * logit_rows(o) * 4 } else { 4 },
                MemoryKind::Readback,
            )?,
            logits_host: alloc(logit_rows(o) * c.vocab as u64 * 4, MemoryKind::Readback)?,
            hidden_host: alloc(rows * h as u64 * 4, MemoryKind::Readback)?,
        };

        // Quantized activations for the float8 GEMM (see `Kernels::set_fp8_act_scratch`), sized
        // for the largest input of a weight that can take it; none without float8 matrices on
        // the device or such weights, or when turned off (`ModelOptions::fp8_activations`).
        if o.fp8_activations
            && kernels.has_fp8_act()
            && std::env::var_os("BELLOWS_FP8_ACT").is_none_or(|v| v != "0")
        {
            let mut fp8_k = lm_head.as_ref().and_then(Weight::fp8_act_k);
            for (_, _, mixer, ffn) in &weights {
                let mut ws: Vec<&Weight> = match mixer {
                    PendingMixer::Attention { qkv, o, .. } => vec![qkv, o],
                    PendingMixer::Linear { proj, out, .. } => vec![proj, out],
                };
                match ffn {
                    Ffn::Dense { gate_up, down } => ws.extend([gate_up, down]),
                    Ffn::Moe { router, shared, .. } => {
                        ws.push(router);
                        ws.extend(shared.iter().flatten());
                    }
                }
                fp8_k = ws
                    .into_iter()
                    .filter_map(Weight::fp8_act_k)
                    .chain(fp8_k)
                    .max();
            }
            if let Some(kmax) = fp8_k {
                let r = u64::from(Kernels::fp8_act_rows(o.max_batch_tokens));
                kernels.set_fp8_act_scratch(
                    alloc(r * u64::from(kmax), MemoryKind::Device)?,
                    alloc(r * 4, MemoryKind::Device)?,
                );
            }
        }

        // Recurrent state of linear layers: one slot per sequence of a batch, and the snapshots of
        // draft rows. Refused up front when it leaves no room for one sequence's KV cache, naming
        // a --max-num-seqs that fits.
        let slots = state_slots(o);
        let snapshots = slots - seqs;
        if let Some(la) = lin_sizes {
            let linear_layers = c
                .layer_kinds
                .iter()
                .filter(|k| **k == LayerKind::Linear)
                .count() as u64;
            let per_seq = 4
                * linear_layers
                * ((la.conv_kernel - 1) * la.conv_dim() + la.v_heads * la.k_dim * la.v_dim) as u64;
            let attention_layers = c
                .layer_kinds
                .iter()
                .filter(|k| **k == LayerKind::Attention)
                .count() as u64
                + u64::from(has_mtp);
            let one_seq_kv = u64::from(max_blocks_per_seq)
                * u64::from(o.block_size)
                * kvd as u64
                * o.kv.bytes()
                * 2
                * attention_layers;
            let room = device_room(ctx, o, "the weights and workspace")?;
            if slots * per_seq + one_seq_kv > room {
                let fits = (room.saturating_sub(one_seq_kv) / per_seq).saturating_sub(snapshots);
                let drafts = if snapshots > 0 {
                    format!(" and {snapshots} draft snapshots")
                } else {
                    String::new()
                };
                return Err(Error::Format(format!(
                    "the recurrent state of {seqs} sequences{drafts} takes {:.2} GiB ({:.1} MiB each) but {:.2} GiB is \
                     left after the weights; {}",
                    gib(slots * per_seq),
                    per_seq as f64 / f64::from(1u32 << 20),
                    gib(room),
                    if fits == 0 {
                        "lower --max-model-len or raise --gpu-memory-utilization".to_string()
                    } else {
                        format!("use --max-num-seqs {} or less", fits.min(seqs - 1))
                    }
                )));
            }
        }
        let mut states = Vec::new();
        if let Some(la) = lin_sizes {
            for _ in c.layer_kinds.iter().filter(|k| **k == LayerKind::Linear) {
                let conv = slots * ((la.conv_kernel - 1) * la.conv_dim()) as u64;
                let state = slots * (la.v_heads * la.k_dim * la.v_dim) as u64;
                states.push((dev(conv)?, dev(state)?));
            }
        }
        // KV cache: K and V, every attention layer (the MTP head's too).
        let attention_layers = c
            .layer_kinds
            .iter()
            .filter(|k| **k == LayerKind::Attention)
            .count()
            + usize::from(has_mtp);
        let block_bytes_per_buffer = u64::from(o.block_size) * kvd as u64 * o.kv.bytes();
        let block_bytes = block_bytes_per_buffer * 2 * attention_layers.max(1) as u64;
        let free = device_room(ctx, o, "the weights and workspace")?;
        let by_range = u64::from(ctx.info().max_storage_buffer_range) / block_bytes_per_buffer;
        let num_blocks = match o.kv_blocks {
            // An explicit count (--num-gpu-blocks-override) must still fit.
            Some(n) if u64::from(n) > by_range => {
                return Err(Error::Format(format!(
                    "{n} KV blocks exceed the device's largest buffer ({by_range} blocks of {block_bytes_per_buffer} bytes)"
                )));
            }
            Some(n) if u64::from(n) * block_bytes > free => {
                return Err(Error::Format(format!(
                    "{n} KV blocks need {:.2} GiB, more than the {:.2} GiB left",
                    (u64::from(n) * block_bytes) as f64 / f64::from(1u32 << 30),
                    free as f64 / f64::from(1u32 << 30)
                )));
            }
            Some(n) => n,
            None => (free / block_bytes).min(by_range) as u32,
        };
        if num_blocks < max_blocks_per_seq {
            return Err(Error::Format(format!(
                "{num_blocks} KV blocks cannot hold one sequence of max_model_len {}; \
                 lower --max-model-len or raise --gpu-memory-utilization",
                o.max_model_len
            )));
        }
        let pool = u64::from(num_blocks) * block_bytes_per_buffer;
        let mut layers = Vec::with_capacity(weights.len());
        let mut states = states.into_iter();
        for (input_norm, post_norm, mixer, ffn) in weights {
            let mixer = match mixer {
                PendingMixer::Attention {
                    qkv,
                    o,
                    q_norm,
                    k_norm,
                } => Mixer::Attention(AttentionLayer {
                    qkv,
                    o,
                    q_norm,
                    k_norm,
                    k_cache: ctx.buffer(pool, MemoryKind::Device)?,
                    v_cache: ctx.buffer(pool, MemoryKind::Device)?,
                }),
                PendingMixer::Linear {
                    proj,
                    conv,
                    a_log,
                    dt_bias,
                    norm,
                    out,
                } => {
                    let (conv_state, state) = states
                        .next()
                        .ok_or_else(|| Error::Format("state count".into()))?;
                    Mixer::Linear(DeltaLayer {
                        proj,
                        conv,
                        a_log,
                        dt_bias,
                        norm,
                        out,
                        conv_state,
                        state,
                    })
                }
            };
            layers.push(Layer {
                input_norm,
                post_norm,
                mixer,
                ffn,
            });
        }
        let mtp = match mtp_parts {
            Some((fc, enorm, hnorm, norm)) => Some(Mtp {
                fc,
                enorm,
                hnorm,
                norm,
                layer: layers
                    .pop()
                    .ok_or_else(|| Error::Format("no MTP layer".into()))?,
            }),
            None => None,
        };
        Ok(Self {
            config,
            options,
            ctx: ctx.clone(),
            kernels,
            embed,
            lm_head,
            final_norm,
            rope,
            layers,
            mtp,
            vision,
            num_blocks,
            max_blocks_per_seq,
            work: Mutex::new(work),
        })
    }

    /// KV blocks in the pool.
    pub fn num_blocks(&self) -> u32 {
        self.num_blocks
    }

    pub fn block_size(&self) -> u32 {
        self.options.block_size
    }

    /// Hidden size (length of a `Hidden` output).
    pub fn hidden_size(&self) -> usize {
        self.config.hidden
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab
    }

    /// Bytes of device memory in use.
    pub fn device_bytes(&self) -> u64 {
        self.ctx.allocated_bytes()
    }

    /// The vision tower's settings, when it is loaded.
    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision.as_ref().map(|v| &v.config)
    }

    /// Runs the vision tower over a prompt's images (in order) and places the results: each
    /// image takes the next run of `image_token` tokens, which must have its embedding count.
    pub fn prepare_images(&self, prompt: &[u32], images: &[VisionInput]) -> Result<ImagePrompt> {
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| Error::Unsupported("this model takes no images".into()))?;
        let vc = &tower.config;
        let mut embeds = Vec::with_capacity(images.len());
        let mut at = 0;
        for img in images {
            let first = prompt[at..]
                .iter()
                .position(|&t| t == vc.image_token)
                .map(|i| at + i)
                .ok_or_else(|| {
                    Error::Format("more images than placeholders in the prompt".into())
                })?;
            let n = img.tokens(vc.merge);
            if prompt.len() < first + n
                || prompt[first..first + n]
                    .iter()
                    .any(|&t| t != vc.image_token)
            {
                return Err(Error::Format(format!(
                    "an image needs {n} placeholder tokens in the prompt"
                )));
            }
            embeds.push((first, tower.encode(&self.kernels, img)?));
            at = first + n;
        }
        if prompt[at..].contains(&vc.image_token) {
            return Err(Error::Format(
                "more placeholders than images in the prompt".into(),
            ));
        }
        let (positions, delta) = match self.config.mrope_section {
            Some(_) => {
                let grids: Vec<[u32; 3]> = images.iter().map(|i| i.grid).collect();
                crate::vision::mrope_positions(prompt, vc.image_token, &grids, vc.merge)?
            }
            None => (Vec::new(), 0),
        };
        Ok(ImagePrompt {
            embeds,
            positions,
            delta,
        })
    }

    /// Whether layers keep per-sequence recurrent state ([`Batch::states`] is needed).
    pub fn recurrent(&self) -> bool {
        self.config.linear.is_some()
    }

    #[allow(clippy::too_many_lines)]
    fn check(&self, batch: &Batch) -> Result<()> {
        let o = &self.options;
        let bad = |m: String| Err(Error::Format(m));
        if batch.rows.is_empty() || batch.rows.len() > o.max_batch_tokens as usize {
            return bad(format!(
                "{} rows (1..={} allowed)",
                batch.rows.len(),
                o.max_batch_tokens
            ));
        }
        if batch.tables.len() > o.max_seqs as usize {
            return bad(format!(
                "{} sequences (max {})",
                batch.tables.len(),
                o.max_seqs
            ));
        }
        let logits = batch
            .outputs
            .iter()
            .filter(|(_, k)| *k == Output::Logits)
            .count();
        if logits as u64 > logit_rows(o) {
            return bad(format!("{logits} logits outputs (max {})", logit_rows(o)));
        }
        for t in &batch.tables {
            if t.len() > self.max_blocks_per_seq as usize {
                return bad("block table longer than max_model_len".into());
            }
            if let Some(b) = t.iter().find(|&&b| b >= self.num_blocks) {
                return bad(format!("block {b} outside the pool of {}", self.num_blocks));
            }
        }
        for r in &batch.rows {
            let Some(table) = batch.tables.get(r.seq as usize) else {
                return bad(format!("row of sequence {} without a table", r.seq));
            };
            if r.token as usize >= self.config.vocab {
                return bad(format!("token {} is outside the vocabulary", r.token));
            }
            if r.position >= o.max_model_len || (r.position / o.block_size) as usize >= table.len()
            {
                return bad(format!(
                    "position {} not covered by its block table",
                    r.position
                ));
            }
        }
        if let Some((i, _)) = batch
            .outputs
            .iter()
            .find(|(i, _)| *i as usize >= batch.rows.len())
        {
            return bad(format!("output row {i} out of range"));
        }
        let n_logits = batch
            .outputs
            .iter()
            .filter(|(_, k)| *k == Output::Logits)
            .count() as u64;
        if n_logits > logit_rows(o) {
            return bad(format!(
                "{n_logits} logits outputs; at most {} per pass",
                logit_rows(o)
            ));
        }
        if !batch.rope3.is_empty() && batch.rope3.len() != batch.rows.len() {
            return bad(format!(
                "{} multimodal positions for {} rows",
                batch.rope3.len(),
                batch.rows.len()
            ));
        }
        let h = self.config.hidden;
        for (first, e) in &batch.embeds {
            if e.is_empty() || e.len() % h != 0 || *first as usize + e.len() / h > batch.rows.len()
            {
                return bad(format!(
                    "embeddings for rows {first}.. do not fit the batch"
                ));
            }
        }
        if self.recurrent() {
            if batch.states.len() != batch.tables.len() {
                return bad(format!(
                    "{} state slots for {} sequences",
                    batch.states.len(),
                    batch.tables.len()
                ));
            }
            let mut seen = vec![false; o.max_seqs as usize];
            for &s in &batch.states {
                match seen.get_mut(s as usize) {
                    Some(f) if !*f => *f = true,
                    _ => return bad(format!("state slot {s} out of range or repeated")),
                }
            }
            // Rows of a sequence: consecutive, consecutive positions, one run per sequence.
            let mut done = vec![false; batch.tables.len()];
            for (i, r) in batch.rows.iter().enumerate() {
                let prev = i.checked_sub(1).map(|j| batch.rows[j]);
                match prev {
                    Some(p) if p.seq == r.seq => {
                        if r.position != p.position + 1 {
                            return bad("rows of a sequence must be consecutive positions".into());
                        }
                    }
                    _ => {
                        if std::mem::replace(&mut done[r.seq as usize], true) {
                            return bad(format!("sequence {} split across the batch", r.seq));
                        }
                    }
                }
            }
            if !batch.drafts.is_empty() {
                if batch.drafts.len() != batch.tables.len() {
                    return bad(format!(
                        "{} draft areas for {} sequences",
                        batch.drafts.len(),
                        batch.tables.len()
                    ));
                }
                let mut taken = vec![false; o.draft_seqs as usize];
                for (seq, &d) in batch.drafts.iter().enumerate() {
                    if d == NO_DRAFT {
                        continue;
                    }
                    match taken.get_mut(d as usize) {
                        Some(f) if !*f => *f = true,
                        _ => return bad(format!("draft area {d} out of range or repeated")),
                    }
                    let rows = batch.rows.iter().filter(|r| r.seq as usize == seq).count();
                    if rows > o.draft_rows as usize + 1 {
                        return bad(format!(
                            "{rows} rows with a draft area; at most {} (--speculative tokens + 1)",
                            o.draft_rows + 1
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether the MTP head is loaded ([`ModelOptions::mtp`] and a checkpoint that has one).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Drafts with the MTP head after a forward pass that kept its hidden states. For each
    /// sequence, one head pass over its rows of that pass (row `first_row + i` with token
    /// `next[i]` at position `position + i`) writes the head's K/V there and, from the last
    /// row, predicts the first draft; each further draft is one more head pass of one row,
    /// fed the head's own output and the draft before it (vLLM's MTP proposer). Drafts are
    /// greedy; a sequence stops drafting at a pick whose probability is below `min_prob` (the
    /// pick is dropped; 0 keeps every draft). Returns the drafts per sequence, in order.
    #[allow(clippy::too_many_lines)]
    pub fn mtp_draft(&self, seqs: &[MtpSeq], min_prob: f32) -> Result<Vec<Vec<u32>>> {
        if self.mtp.is_none() {
            return Err(Error::Unsupported("the model has no MTP head".into()));
        }
        let bs = self.options.block_size;
        let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); seqs.len()];
        // Sequences that stopped at an unsure pick.
        let mut stopped = vec![false; seqs.len()];
        if seqs.is_empty() {
            return Ok(drafts);
        }
        for s in seqs {
            // The last draft is predicted, never fed back: the rows reach one position less.
            let last = (s.position + s.next.len() as u32 + s.drafts).saturating_sub(2);
            if s.next.is_empty()
                || last >= self.options.max_model_len
                || (last / bs) as usize >= s.table.len()
            {
                return Err(Error::Format(format!(
                    "MTP work at position {} with {} tokens and {} drafts: not covered by its {} blocks",
                    s.position,
                    s.next.len(),
                    s.drafts,
                    s.table.len()
                )));
            }
        }
        // First pass: every sequence's rows; logits from the last row of those that draft.
        let mut batch = Batch {
            tables: seqs.iter().map(|s| s.table.clone()).collect(),
            states: (0..seqs.len() as u32).collect(),
            ..Batch::default()
        };
        let mut kept = Vec::new();
        // (sequence, position of its last row) of the rows that give logits, in output order.
        let mut drafting: Vec<(usize, u32)> = Vec::new();
        for (i, s) in seqs.iter().enumerate() {
            for (j, &token) in s.next.iter().enumerate() {
                batch.rows.push(Row {
                    token,
                    position: s.position + j as u32,
                    seq: i as u32,
                });
                kept.push(s.first_row + j as u32);
            }
            if s.drafts > 0 {
                batch
                    .outputs
                    .push((batch.rows.len() as u32 - 1, Output::Logits));
                drafting.push((i, s.position + s.next.len() as u32 - 1));
            }
        }
        if drafting.is_empty() {
            self.check(&batch)?;
            self.run(&batch, Pass::Mtp(&kept))?;
            return Ok(drafts);
        }
        self.check(&batch)?;
        let (_, picks) = self.run(&batch, Pass::Mtp(&kept))?;
        for (&(i, _), (t, p)) in drafting.iter().zip(picks) {
            if p < min_prob {
                stopped[i] = true;
            } else {
                drafts[i].push(t);
            }
        }
        // Further drafts: one row per sequence that wants more, from the head's last output
        // (kept rows 0.. in output order).
        let mut step = 1;
        loop {
            let next: Vec<(usize, usize, u32)> = drafting
                .iter()
                .enumerate()
                .filter(|(_, (i, _))| !stopped[*i] && drafts[*i].len() < seqs[*i].drafts as usize)
                .map(|(k, &(i, p))| (k, i, p + step))
                .collect();
            if next.is_empty() {
                break;
            }
            let batch = Batch {
                rows: next
                    .iter()
                    .enumerate()
                    .map(|(r, &(_, i, position))| Row {
                        token: *drafts[i].last().expect("a first draft"),
                        position,
                        seq: r as u32,
                    })
                    .collect(),
                tables: next
                    .iter()
                    .map(|&(_, i, _)| seqs[i].table.clone())
                    .collect(),
                outputs: (0..next.len() as u32)
                    .map(|r| (r, Output::Logits))
                    .collect(),
                states: (0..next.len() as u32).collect(),
                ..Batch::default()
            };
            let kept: Vec<u32> = next.iter().map(|&(k, ..)| k as u32).collect();
            self.check(&batch)?;
            let (_, picks) = self.run(&batch, Pass::Mtp(&kept))?;
            for (&(_, i, _), (t, p)) in next.iter().zip(picks) {
                if p < min_prob {
                    stopped[i] = true;
                } else {
                    drafts[i].push(t);
                }
            }
            // The output rows are now the kept rows, in this pass's order.
            drafting = next.iter().map(|&(_, i, p)| (i, p - step)).collect();
            step += 1;
        }
        Ok(drafts)
    }

    /// Rolls sequences' recurrent state back after rejected drafts: each to the state after
    /// row `row` of its last pass, which ran with draft area `draft` ([`Batch::drafts`]). Rows
    /// past it are forgotten; their K/V are overwritten when the positions are computed again.
    /// Nothing to do for models without recurrent state.
    pub fn rewind(&self, rewinds: &[Rewind]) -> Result<()> {
        if !self.recurrent() || rewinds.is_empty() {
            return Ok(());
        }
        let o = &self.options;
        for r in rewinds {
            if r.state >= o.max_seqs
                || r.draft >= o.draft_seqs.min(o.max_seqs)
                || r.row >= o.draft_rows
            {
                return Err(Error::Format(format!("bad rewind {r:?}")));
            }
        }
        let mut rec = self.ctx.record()?;
        for layer in &self.layers {
            let Mixer::Linear(dl) = &layer.mixer else {
                continue;
            };
            for buf in [&dl.conv_state, &dl.state] {
                let slot = buf.size() / state_slots(o);
                for r in rewinds {
                    let from = u64::from(o.max_seqs + r.draft * o.draft_rows + r.row);
                    rec.copy(
                        buf.slice(from * slot, slot)?,
                        buf.slice(u64::from(r.state) * slot, slot)?,
                    )?;
                }
            }
        }
        rec.submit()?;
        Ok(())
    }

    /// Runs one batch.
    pub fn forward(&self, batch: &Batch) -> Result<BatchOutput> {
        self.check(batch)?;
        if batch.keep_hidden && self.mtp.is_none() {
            return Err(Error::Format("keep_hidden without an MTP head".into()));
        }
        Ok(self.run(batch, Pass::Main)?.0)
    }

    #[allow(clippy::too_many_lines)]
    /// A forward pass; an MTP pass returns, instead of logits, the greedy pick and its
    /// probability per logits row.
    fn run(&self, batch: &Batch, pass: Pass<'_>) -> Result<(BatchOutput, Vec<(u32, f32)>)> {
        let w = self
            .work
            .lock()
            .map_err(|_| Error::Format("workspace lock poisoned".into()))?;
        let c = &self.config;
        let k = &self.kernels;
        let bs = self.options.block_size;
        let rows = batch.rows.len() as u32;
        let (h, hq, hkv, d, inter) = (
            c.hidden as u32,
            c.heads as u32,
            c.kv_heads as u32,
            c.head_dim as u32,
            c.intermediate as u32,
        );
        let b = |n: u32| u64::from(n) * 4;

        // Per-batch inputs.
        let mbs = self.max_blocks_per_seq as usize;
        let qkv_w = qkv_width(c) as u32;
        let rot = c.rotary_dim as u32;
        let norm_off = if c.norm_plus_one { 1.0 } else { 0.0 };
        // Runs of rows per sequence, for the linear layers.
        let mut seq_runs: Vec<u32> = Vec::new();
        let mut conv_info: Vec<u32> = Vec::with_capacity(batch.rows.len() * 3);
        // The MTP head has no linear layers.
        if self.recurrent() && matches!(pass, Pass::Main) {
            for (i, r) in batch.rows.iter().enumerate() {
                if i == 0 || batch.rows[i - 1].seq != r.seq {
                    let snapshot = match batch.drafts.get(r.seq as usize) {
                        Some(&d) if d != NO_DRAFT => {
                            self.options.max_seqs + d * self.options.draft_rows
                        }
                        _ => bellows_kernels::NO_SNAPSHOT,
                    };
                    let state = batch.states[r.seq as usize];
                    seq_runs.extend([i as u32, 0, state, r.position, snapshot]);
                }
                let run = seq_runs.len() - bellows_kernels::SEQ_RUN as usize;
                seq_runs[run + 1] += 1;
                conv_info.extend([seq_runs[run + 2], seq_runs[run], seq_runs[run + 3]]);
            }
            self.ctx.upload(&w.seqs, 0, &u32_bytes(&seq_runs))?;
            self.ctx.upload(&w.conv_info, 0, &u32_bytes(&conv_info))?;
        }
        let n_runs = (seq_runs.len() / bellows_kernels::SEQ_RUN as usize) as u32;
        let mut tables = vec![0u32; batch.tables.len() * mbs];
        for (s, t) in batch.tables.iter().enumerate() {
            tables[s * mbs..][..t.len()].copy_from_slice(t);
        }
        let ids: Vec<u32> = batch.rows.iter().map(|r| r.token).collect();
        let positions: Vec<u32> = batch.rows.iter().map(|r| r.position).collect();
        let info: Vec<u32> = batch
            .rows
            .iter()
            .flat_map(|r| [r.seq, r.position])
            .collect();
        let slots: Vec<u32> = batch
            .rows
            .iter()
            .map(|r| {
                batch.tables[r.seq as usize][(r.position / bs) as usize] * bs + r.position % bs
            })
            .collect();
        // Logits rows first, then hidden rows.
        let mut out_rows: Vec<u32> = batch
            .outputs
            .iter()
            .filter(|(_, k)| *k == Output::Logits)
            .map(|(i, _)| *i)
            .collect();
        let n_logits = out_rows.len() as u32;
        out_rows.extend(
            batch
                .outputs
                .iter()
                .filter(|(_, k)| *k == Output::Hidden)
                .map(|(i, _)| *i),
        );
        let n_out = out_rows.len() as u32;
        self.ctx.upload(&w.ids, 0, &u32_bytes(&ids))?;
        self.ctx.upload(&w.positions, 0, &u32_bytes(&positions))?;
        self.ctx.upload(&w.info, 0, &u32_bytes(&info))?;
        self.ctx.upload(&w.slots, 0, &u32_bytes(&slots))?;
        if !tables.is_empty() {
            self.ctx.upload(&w.tables, 0, &u32_bytes(&tables))?;
        }
        if n_out > 0 {
            self.ctx.upload(&w.out_rows, 0, &u32_bytes(&out_rows))?;
        }
        let pairs: Vec<(u32, u32)> = batch.rows.iter().map(|r| (r.seq, r.position)).collect();
        let (attn_blocks, attn_rows) =
            bellows_kernels::attention_plan(&pairs, k.flash_block_rows(d, self.options.kv));
        if !attn_blocks.is_empty() {
            self.ctx
                .upload(&w.attn_blocks, 0, &u32_bytes(&attn_blocks))?;
        }
        if !attn_rows.is_empty() {
            self.ctx.upload(&w.attn_rowmap, 0, &u32_bytes(&attn_rows))?;
        }
        let n_blocks = (attn_blocks.len() / 4) as u32;
        let n_mapped = attn_rows.len() as u32;
        // Decode-only batches map every row to itself: skip the indirection.
        let rowmap = (n_blocks > 0)
            .then(|| -> Result<_> { Ok((w.attn_rowmap.slice(0, b(n_mapped.max(1)))?, n_mapped)) });
        let rowmap = rowmap.transpose()?;

        let hs = w.h.slice(0, b(rows * h))?;
        let xn = w.xn.slice(0, b(rows * h))?;
        let q = w.q.slice(0, b(rows * hq * d))?;
        let qkv = w.qkv.slice(0, b(rows * qkv_w))?;
        let attn = w.attn.slice(0, b(rows * hq * d))?;
        let gu = w.gate_up.slice(0, b(rows * 2 * ffn_width(c) as u32))?;
        let act = w.act.slice(0, b(rows * ffn_width(c) as u32))?;
        let pos = w.positions.slice(0, b(rows))?;
        let slots_s = w.slots.slice(0, b(rows))?;
        let info_s = w.info.slice(0, b(rows * 2))?;
        let tables_s = w.tables.slice(0, b((tables.len() as u32).max(1)))?;
        let shape = AttentionShape {
            rows,
            hq,
            hkv,
            dim: d,
            block_size: bs,
            max_blocks: self.max_blocks_per_seq,
            scale: 1.0 / (d as f32).sqrt(),
            max_keys: batch.rows.iter().map(|r| r.position + 1).max().unwrap_or(1),
            kv: self.options.kv,
        };

        // Multimodal positions: a rotary table for this batch's rows, looked up by row.
        let (rope_tab, rope_pos) = if batch.rope3.is_empty() {
            (self.rope.all(), pos)
        } else {
            let section = c.mrope_section.unwrap_or([c.rotary_dim / 2, 0, 0]);
            let table =
                crate::vision::mrope_table(&batch.rope3, c.rotary_dim, c.rope_theta, section);
            self.ctx.upload(&w.rope_rows, 0, &f32_bytes(&table))?;
            self.ctx
                .upload(&w.rope_ids, 0, &u32_bytes(&(0..rows).collect::<Vec<u32>>()))?;
            (
                w.rope_rows.slice(0, b(rows * rot))?,
                w.rope_ids.slice(0, b(rows))?,
            )
        };
        for (first, e) in &batch.embeds {
            self.ctx.upload(&w.embeds, b(first * h), &f32_bytes(e))?;
        }

        let norm_off_mtp = norm_off;
        let mtp_inputs = match (pass, &self.mtp) {
            (Pass::Mtp(kept), Some(_)) => {
                if kept.len() != rows as usize {
                    return Err(Error::Format(format!(
                        "{} kept rows for {rows} MTP rows",
                        kept.len()
                    )));
                }
                self.ctx.upload(&w.mtp_idx, 0, &u32_bytes(kept))?;
                let mix: Vec<u32> = (0..rows).flat_map(|r| [r, rows + r]).collect();
                self.ctx.upload(&w.mtp_mix, 0, &u32_bytes(&mix))?;
                true
            }
            (Pass::Mtp(_), None) => {
                return Err(Error::Unsupported("the model has no MTP head".into()));
            }
            (Pass::Main, _) => false,
        };
        let mut rec = self.ctx.record()?;
        if let (true, Some(mtp)) = (mtp_inputs, &self.mtp) {
            // fc([enorm(embed(token)), hnorm(kept hidden)]): the two halves stacked as rows
            // 0..rows and rows..2 rows, then interleaved into rows of 2 * hidden.
            let stack = w.mtp_stack.slice(0, b(2 * rows * h))?;
            let (emb, hid) = (
                w.mtp_stack.slice(0, b(rows * h))?,
                w.mtp_stack.slice(b(rows * h), b(rows * h))?,
            );
            k.embed(
                &mut rec,
                w.ids.slice(0, b(rows))?,
                self.embed.all(),
                emb,
                rows,
                h,
            )?;
            k.gather_rows(
                &mut rec,
                w.mtp_in.all(),
                w.mtp_idx.slice(0, b(rows))?,
                hid,
                rows,
                h,
            )?;
            k.rmsnorm_offset(
                &mut rec,
                emb,
                mtp.enorm.all(),
                emb,
                rows,
                h,
                c.rms_eps,
                norm_off_mtp,
            )?;
            k.rmsnorm_offset(
                &mut rec,
                hid,
                mtp.hnorm.all(),
                hid,
                rows,
                h,
                c.rms_eps,
                norm_off_mtp,
            )?;
            let cat = w.mtp_cat.slice(0, b(2 * rows * h))?;
            k.gather_rows(
                &mut rec,
                stack,
                w.mtp_mix.slice(0, b(2 * rows))?,
                cat,
                2 * rows,
                h,
            )?;
            mtp.fc.matmul(k, &mut rec, cat, hs, rows, h, 2 * h, false)?;
        } else {
            k.embed(
                &mut rec,
                w.ids.slice(0, b(rows))?,
                self.embed.all(),
                hs,
                rows,
                h,
            )?;
        }
        for (first, e) in &batch.embeds {
            let at = b(first * h);
            let len = e.len() as u64 * 4;
            rec.copy(w.embeds.slice(at, len)?, w.h.slice(at, len)?)?;
        }
        // Layers per submission: a submission past a few seconds is taken for a hang and the
        // driver resets the GPU ring (a 27B prefill of 2048 rows is ~2 s on lorien).
        let group = (SUBMIT_ROWS / rows.max(1)).max(1) as usize;
        let layers: &[Layer] = match (pass, &self.mtp) {
            (Pass::Mtp(_), Some(mtp)) => std::slice::from_ref(&mtp.layer),
            _ => &self.layers,
        };
        for (i, layer) in layers.iter().enumerate() {
            if i > 0 && i % group == 0 {
                rec = rec.resubmit()?;
            }
            k.rmsnorm_offset(
                &mut rec,
                hs,
                layer.input_norm.all(),
                xn,
                rows,
                h,
                c.rms_eps,
                norm_off,
            )?;
            match &layer.mixer {
                Mixer::Attention(a) => {
                    a.qkv.matmul(k, &mut rec, xn, qkv, rows, qkv_w, h, false)?;
                    let norms = match (&a.q_norm, &a.k_norm) {
                        (Some(qw), Some(kw)) => Some((qw.all(), kw.all(), c.rms_eps)),
                        _ => None,
                    };
                    k.qkv_rope_store_with(
                        &mut rec,
                        [qkv, rope_pos, rope_tab, slots_s],
                        norms,
                        q,
                        a.k_cache.all(),
                        a.v_cache.all(),
                        rows,
                        hq,
                        hkv,
                        d,
                        self.options.kv,
                        QkvLayout {
                            rot,
                            stride: qkv_w,
                            norm_offset: norm_off,
                        },
                    )?;
                    if n_blocks > 0 {
                        k.flash_attention(
                            &mut rec,
                            q,
                            a.k_cache.all(),
                            a.v_cache.all(),
                            attn,
                            tables_s,
                            w.attn_blocks.slice(0, b(n_blocks * 4))?,
                            n_blocks,
                            shape,
                        )?;
                    }
                    k.paged_attention(
                        &mut rec,
                        q,
                        a.k_cache.all(),
                        a.v_cache.all(),
                        attn,
                        info_s,
                        tables_s,
                        rowmap,
                        Some(w.attn_scratch.all()),
                        shape,
                    )?;
                    if c.attn_output_gate {
                        k.gate_mul(&mut rec, attn, qkv, rows, hq * d, qkv_w, (hq + 2 * hkv) * d)?;
                    }
                    a.o.matmul(k, &mut rec, attn, hs, rows, h, hq * d, true)?;
                }
                Mixer::Linear(dl) => {
                    let la = c.linear.expect("linear sizes");
                    let (pw, cd, vd) = (
                        proj_width(&la) as u32,
                        la.conv_dim() as u32,
                        la.value_dim() as u32,
                    );
                    let nv = la.v_heads as u32;
                    let proj = w.proj.slice(0, b(rows * pw))?;
                    let conv = w.conv.slice(0, b(rows * cd))?;
                    let delta = w.delta.slice(0, b(rows * vd))?;
                    let runs = w.seqs.slice(0, b(n_runs * bellows_kernels::SEQ_RUN))?;
                    dl.proj.matmul(k, &mut rec, xn, proj, rows, pw, h, false)?;
                    k.conv1d(
                        &mut rec,
                        [
                            proj,
                            dl.conv.all(),
                            dl.conv_state.all(),
                            w.conv_info.slice(0, b(rows * 3))?,
                            pos,
                            conv,
                        ],
                        rows,
                        cd,
                        pw,
                    )?;
                    k.conv_state(&mut rec, proj, dl.conv_state.all(), runs, n_runs, cd, pw)?;
                    let shape = DeltaShape {
                        k_heads: la.k_heads as u32,
                        v_heads: nv,
                        channels: cd,
                        pstride: pw,
                        z_off: cd,
                        b_off: cd + vd,
                        a_off: cd + vd + nv,
                        eps: c.rms_eps,
                        tiled: la.tiled,
                    };
                    k.gated_delta(
                        &mut rec,
                        [
                            conv,
                            proj,
                            dl.a_log.all(),
                            dl.dt_bias.all(),
                            dl.norm.all(),
                            dl.state.all(),
                            runs,
                            delta,
                        ],
                        n_runs,
                        shape,
                    )?;
                    dl.out.matmul(k, &mut rec, delta, hs, rows, h, vd, true)?;
                }
            }
            k.rmsnorm_offset(
                &mut rec,
                hs,
                layer.post_norm.all(),
                xn,
                rows,
                h,
                c.rms_eps,
                norm_off,
            )?;
            match &layer.ffn {
                Ffn::Dense { gate_up, down } => {
                    gate_up.matmul(k, &mut rec, xn, gu, rows, 2 * inter, h, false)?;
                    k.silu_mul(&mut rec, gu, act, rows, inter)?;
                    down.matmul(k, &mut rec, act, hs, rows, h, inter, true)?;
                }
                Ffn::Moe {
                    router,
                    gate_up,
                    down,
                    shared,
                } => {
                    let m = c.moe.expect("moe sizes");
                    let (ne, tk, mi) = (m.experts as u32, m.top_k as u32, m.intermediate as u32);
                    let shape = MoeShape {
                        rows,
                        experts: ne,
                        top_k: tk,
                        cap: rows,
                    };
                    let logits = w.router.slice(0, b(rows * ne))?;
                    let weights = w.moe_weights.slice(0, b(rows * tk))?;
                    let lists = w.moe_lists.slice(0, b(rows * ne))?;
                    let counts = w.moe_counts.slice(0, b(2 * ne + rows * tk + 8))?;
                    let pairs = rows * tk;
                    let mgu = w.moe_gate_up.slice(0, b(pairs * 2 * mi))?;
                    let mact = w.moe_act.slice(0, b(pairs * mi))?;
                    let my = w.moe_y.slice(0, b(pairs * h))?;
                    k.matmul(&mut rec, xn, router.get(), logits, rows, ne, h, false)?;
                    k.moe_route(&mut rec, logits, weights, lists, counts, shape, m.norm_topk)?;
                    k.moe_matmul(
                        &mut rec,
                        xn,
                        gate_up.get(),
                        mgu,
                        [lists, counts],
                        shape,
                        2 * mi,
                        h,
                        tk,
                        false,
                    )?;
                    k.silu_mul(&mut rec, mgu, mact, pairs, mi)?;
                    k.moe_matmul(
                        &mut rec,
                        mact,
                        down.get(),
                        my,
                        [lists, counts],
                        shape,
                        h,
                        mi,
                        1,
                        false,
                    )?;
                    k.moe_combine(&mut rec, hs, my, weights, rows, h, tk)?;
                    if let Some([s_gate_up, s_down, s_gate]) = shared {
                        // hs += sigmoid(gate · xn) * down(silu(gate) * up): the row's scalar gate
                        // scales the activation before the (accumulating) down projection.
                        let si = m.shared_intermediate as u32;
                        let sg = w.shared_gate.slice(0, b(rows))?;
                        s_gate_up.matmul(k, &mut rec, xn, gu, rows, 2 * si, h, false)?;
                        k.silu_mul(&mut rec, gu, act, rows, si)?;
                        s_gate.matmul(k, &mut rec, xn, sg, rows, 1, h, false)?;
                        k.row_gate_mul(&mut rec, act, sg, rows, si)?;
                        s_down.matmul(k, &mut rec, act, hs, rows, h, si, true)?;
                    }
                }
            }
        }
        if batch.keep_hidden {
            // The final-normed hidden state of every row, for the MTP head.
            k.rmsnorm_offset(
                &mut rec,
                hs,
                self.final_norm.all(),
                w.mtp_in.slice(0, b(rows * h))?,
                rows,
                h,
                c.rms_eps,
                norm_off,
            )?;
        }
        let final_norm = match (pass, &self.mtp) {
            (Pass::Mtp(_), Some(mtp)) => &mtp.norm,
            _ => &self.final_norm,
        };
        let mut out = BatchOutput::default();
        if n_out == 0 {
            rec.submit()?;
            return Ok((out, Vec::new()));
        }
        let gathered = w.gathered.slice(0, b(n_out * h))?;
        k.gather_rows(
            &mut rec,
            hs,
            w.out_rows.slice(0, b(n_out))?,
            gathered,
            n_out,
            h,
        )?;
        k.rmsnorm_offset(
            &mut rec,
            gathered,
            final_norm.all(),
            gathered,
            n_out,
            h,
            c.rms_eps,
            norm_off,
        )?;
        if matches!(pass, Pass::Mtp(_)) {
            // The head's output rows feed the next draft (kept rows 0..n_out).
            rec.copy(gathered, w.mtp_in.slice(0, b(n_out * h))?)?;
        }
        let vocab = c.vocab as u32;
        if n_logits > 0 {
            let head = self
                .lm_head
                .as_ref()
                .map_or_else(|| WeightRef::from(self.embed.all()), Weight::get);
            let logits = w.logits.slice(0, b(n_logits * vocab))?;
            k.matmul(
                &mut rec,
                w.gathered.slice(0, b(n_logits * h))?,
                head,
                logits,
                n_logits,
                vocab,
                h,
                false,
            )?;
            if matches!(pass, Pass::Mtp(_)) {
                let pick = w.mtp_pick.slice(0, b(2 * n_logits))?;
                k.argmax(&mut rec, logits, pick, n_logits, vocab)?;
                rec.copy(pick, w.mtp_pick_host.slice(0, b(2 * n_logits))?)?;
            } else {
                rec.copy(logits, w.logits_host.slice(0, b(n_logits * vocab))?)?;
            }
        }
        let n_hidden = n_out - n_logits;
        if n_hidden > 0 {
            rec.copy(
                w.gathered.slice(b(n_logits * h), b(n_hidden * h))?,
                w.hidden_host.slice(0, b(n_hidden * h))?,
            )?;
        }
        rec.submit()?;
        let mut picks = Vec::new();
        if n_logits > 0 && matches!(pass, Pass::Mtp(_)) {
            let raw = w.mtp_pick_host.read_f32(0, (2 * n_logits) as usize)?;
            picks = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[id, p]| (id.to_bits(), p))
                .collect();
        } else if n_logits > 0 {
            out.logits = w.logits_host.read_f32(0, (n_logits * vocab) as usize)?;
        }
        if n_hidden > 0 {
            out.hidden = w.hidden_host.read_f32(0, (n_hidden * h) as usize)?;
        }
        Ok((out, picks))
    }
}

/// A layer's token mixer between reading the weights and allocating the caches.
enum PendingMixer {
    Attention {
        qkv: Weight,
        o: Weight,
        q_norm: Option<Buffer>,
        k_norm: Option<Buffer>,
    },
    Linear {
        proj: Weight,
        conv: Buffer,
        a_log: Buffer,
        dt_bias: Buffer,
        norm: Buffer,
        out: Weight,
    },
}

/// Floats per row of the stacked attention projection.
fn qkv_width(c: &ModelConfig) -> usize {
    let gate = if c.attn_output_gate { c.heads } else { 0 };
    (c.heads + 2 * c.kv_heads + gate) * c.head_dim
}

/// Floats per row of a linear layer's stacked projection (qkv, z, b, a).
fn proj_width(l: &LinearAttention) -> usize {
    l.conv_dim() + l.value_dim() + 2 * l.v_heads
}

/// Gated attention's projection: `q_proj` holds `[query, gate]` per head; reordered to
/// `[queries | k | v | gates]` so q/k/v sit where the ungated layout has them.
fn gated_qkv(
    ckpt: &Checkpoint,
    n: &impl Fn(&str) -> String,
    c: &ModelConfig,
) -> Result<(Vec<Linear>, Option<Vec<f32>>)> {
    let (h, d, hq) = (c.hidden, c.head_dim, c.heads);
    let names = [
        n("self_attn.q_proj.weight"),
        n("self_attn.k_proj.weight"),
        n("self_attn.v_proj.weight"),
    ];
    for name in &names {
        if ckpt.bias_of(name)?.is_some() {
            return Err(Error::Unsupported(format!(
                "{name}: bias with a gated attention output"
            )));
        }
    }
    let q = ckpt.linear(&names[0])?;
    let k = ckpt.linear(&names[1])?;
    let v = ckpt.linear(&names[2])?;
    let kvd = c.kv_heads * d;
    if q.shape != [2 * hq * d, h] || k.shape != [kvd, h] || v.shape != [kvd, h] {
        return Err(Error::Format(format!(
            "gated attention shapes {:?} {:?} {:?}",
            q.shape, k.shape, v.shape
        )));
    }
    let mut parts = Vec::with_capacity(2 * hq + 2);
    for i in 0..hq {
        parts.push(q.rows(2 * i * d, d)?);
    }
    parts.push(k);
    parts.push(v);
    for i in 0..hq {
        parts.push(q.rows(2 * i * d + d, d)?);
    }
    Ok((Linear::stack_runs(parts)?, None))
}

/// Refuses before loading when the checkpoint cannot fit the device room, rather than letting
/// allocations push other processes' memory out of VRAM.
pub(crate) fn check_weights_fit(ctx: &Context, o: &ModelOptions, ckpt: &Checkpoint) -> Result<()> {
    let room = device_room(ctx, o, "loading")?;
    let need = ckpt.file_bytes();
    if need > room {
        let gib = |v: u64| v as f64 / f64::from(1u32 << 30);
        return Err(Error::Format(format!(
            "the checkpoint is {:.2} GiB but only {:.2} GiB of device memory may be used \
             (--gpu-memory-utilization, --gpu-memory-reserve and other processes' use)",
            gib(need),
            gib(room)
        )));
    }
    Ok(())
}
