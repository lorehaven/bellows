//! RoBERTa-family encoders with a sequence-classification head (XLM-RoBERTa cross-encoders
//! such as BAAI/bge-reranker-v2-m3), on the GPU and on the CPU.
//!
//! Per sequence: word + position (+ token type 0) embeddings -> layer norm -> per layer
//! `q,k,v (bias) -> attention over the whole sequence -> o (bias, += residual) -> layer norm ->
//! dense (bias) -> gelu -> dense (bias, += residual) -> layer norm` (post-norm), then the head on
//! the first token (`<s>`): `dense -> tanh -> out_proj`, one logit per label.
//!
//! The GPU model runs the engine's [`Batch`]es: every sequence must arrive whole, in one pass
//! (the engine does this for models that are not causal). K and V go through the same paged
//! cache and kernels as the decoder (an identity rotary table, then bidirectional flash
//! attention); the pool only holds one batch, since a sequence lives for a single pass.

use std::sync::Mutex;

use bellows_core::{f32_bytes, ops, u32_bytes};
use bellows_kernels::{AttentionShape, Kernels, KvFormat};
use bellows_vk::{Buffer, Context, MemoryKind};
use quench_serde::Value;

use crate::dense::{Batch, BatchOutput, ModelOptions, Output, Weight};
use crate::safetensors::Checkpoint;
use crate::{Error, Result};

/// What the encoder reads from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub architecture: String,
    pub model_type: String,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub vocab: usize,
    /// Rows of the position table.
    pub max_positions: usize,
    /// Position ids start here (`RoBERTa`: `pad_token_id + 1`).
    pub position_offset: usize,
    pub eps: f32,
    pub labels: usize,
}

impl EncoderConfig {
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let v = quench_serde::json::parse(text)
            .map_err(|e| Error::Format(format!("config.json: {e}")))?;
        let num = |k: &str| v.get(k).and_then(Value::as_u64).map(|n| n as usize);
        let req = |k: &str| num(k).ok_or_else(|| Error::Format(format!("config.json has no {k}")));
        let architecture = v
            .pointer("/architectures/0")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let model_type = v
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if !matches!(model_type.as_str(), "xlm-roberta" | "roberta")
            || !architecture.ends_with("ForSequenceClassification")
        {
            return Err(Error::Unsupported(format!(
                "encoder {architecture} ({model_type}): only RoBERTa/XLM-RoBERTa sequence classifiers (rerankers) for now"
            )));
        }
        if let Some(act) = v
            .get("hidden_act")
            .and_then(Value::as_str)
            .filter(|a| *a != "gelu")
        {
            return Err(Error::Unsupported(format!("hidden_act {act}")));
        }
        if v.get("position_embedding_type")
            .and_then(Value::as_str)
            .is_some_and(|t| t != "absolute")
        {
            return Err(Error::Unsupported("relative position embeddings".into()));
        }
        let labels = match v.get("id2label").and_then(Value::as_object) {
            Some(m) => m.len(),
            None => num("num_labels").unwrap_or(2),
        };
        let (max_positions, position_offset) = (
            req("max_position_embeddings")?,
            num("pad_token_id").unwrap_or(1) + 1,
        );
        if position_offset >= max_positions {
            return Err(Error::Format(format!(
                "pad_token_id {} leaves no positions of {max_positions}",
                position_offset - 1
            )));
        }
        Ok(Self {
            hidden: req("hidden_size")?,
            intermediate: req("intermediate_size")?,
            layers: req("num_hidden_layers")?,
            heads: req("num_attention_heads")?,
            vocab: req("vocab_size")?,
            max_positions,
            position_offset,
            eps: v
                .get("layer_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-5) as f32,
            labels,
            architecture,
            model_type,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// Longest sequence the position table allows.
    pub fn max_len(&self) -> usize {
        self.max_positions - self.position_offset
    }
}

/// Whether a model directory holds an encoder this module runs.
pub fn is_encoder(dir: &std::path::Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| quench_serde::json::parse(&t).ok())
        .and_then(|v| {
            v.get("model_type")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .is_some_and(|t| matches!(t.as_str(), "xlm-roberta" | "roberta" | "bert"))
}

/// Tensor name prefix of the encoder body (`roberta.` in classification checkpoints).
pub(crate) fn body_prefix(ckpt: &Checkpoint) -> &'static str {
    if ckpt.has("roberta.embeddings.word_embeddings.weight") {
        "roberta."
    } else {
        ""
    }
}

/// Names of one layer's tensors (`.weight`; biases next to them).
pub(crate) struct Names {
    pub(crate) q: String,
    pub(crate) k: String,
    pub(crate) v: String,
    pub(crate) o: String,
    pub(crate) attn_norm: String,
    pub(crate) up: String,
    pub(crate) down: String,
    pub(crate) out_norm: String,
}

pub(crate) fn names(p: &str, l: usize) -> Names {
    let n = |s: &str| format!("{p}encoder.layer.{l}.{s}");
    Names {
        q: n("attention.self.query.weight"),
        k: n("attention.self.key.weight"),
        v: n("attention.self.value.weight"),
        o: n("attention.output.dense.weight"),
        attn_norm: n("attention.output.LayerNorm"),
        up: n("intermediate.dense.weight"),
        down: n("output.dense.weight"),
        out_norm: n("output.LayerNorm"),
    }
}

/// The f32 tensor and its shape check.
pub(crate) fn f32_tensor(ckpt: &Checkpoint, name: &str, len: usize) -> Result<Vec<f32>> {
    let v = ckpt.f32(name)?;
    if v.len() != len {
        return Err(Error::Format(format!(
            "{name}: {} values, expected {len}",
            v.len()
        )));
    }
    Ok(v)
}

/// Position embeddings with the (single) token type embedding folded in.
pub(crate) fn positions_with_type_f32(
    ckpt: &Checkpoint,
    p: &str,
    c: &EncoderConfig,
) -> Result<Vec<f32>> {
    let mut pos = f32_tensor(
        ckpt,
        &format!("{p}embeddings.position_embeddings.weight"),
        c.max_positions * c.hidden,
    )?;
    let name = format!("{p}embeddings.token_type_embeddings.weight");
    if ckpt.has(&name) {
        let t = ckpt.f32(&name)?;
        if t.len() < c.hidden {
            return Err(Error::Format(format!(
                "{name}: {} values, expected at least {}",
                t.len(),
                c.hidden
            )));
        }
        for row in pos.chunks_mut(c.hidden) {
            ops::add_in_place(row, &t[..c.hidden]);
        }
    }
    Ok(pos)
}

/// [`positions_with_type_f32`] as bf16 bytes.
fn positions_with_type(ckpt: &Checkpoint, p: &str, c: &EncoderConfig) -> Result<Vec<u8>> {
    Ok(positions_with_type_f32(ckpt, p, c)?
        .iter()
        .flat_map(|&v| bellows_core::f32_to_bf16(v).to_le_bytes())
        .collect())
}

// ------------------------------------------------------------------------------- GPU

struct Norm {
    w: Buffer,
    b: Buffer,
}

struct Layer {
    qkv: Weight,
    o: Weight,
    attn_norm: Norm,
    up: Weight,
    down: Weight,
    out_norm: Norm,
    k_cache: Buffer,
    v_cache: Buffer,
}

struct Workspace {
    ids: Buffer,
    pos_ids: Buffer,
    positions: Buffer,
    slots: Buffer,
    tables: Buffer,
    cls_rows: Buffer,
    attn_blocks: Buffer,
    h: Buffer,
    qkv: Buffer,
    q: Buffer,
    attn: Buffer,
    inter: Buffer,
    cls: Buffer,
    pooled: Buffer,
    logits: Buffer,
    logits_host: Buffer,
}

pub struct EncoderModel {
    pub config: EncoderConfig,
    pub options: ModelOptions,
    ctx: Context,
    kernels: Kernels,
    word: Buffer,
    position: Buffer,
    embed_norm: Norm,
    identity_rope: Buffer,
    layers: Vec<Layer>,
    head_dense: Weight,
    head_out: Weight,
    num_blocks: u32,
    max_blocks_per_seq: u32,
    flash_rows: u32,
    work: Mutex<Workspace>,
}

impl std::fmt::Debug for EncoderModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncoderModel")
            .field("architecture", &self.config.architecture)
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

impl EncoderModel {
    /// Whether the GPU hung or was lost (every later forward fails too).
    pub fn device_lost(&self) -> bool {
        self.ctx.is_lost()
    }

    /// Loads the model. `options.max_model_len` is capped by the position table; the KV pool
    /// holds one full batch.
    #[allow(clippy::too_many_lines)]
    pub fn load(ctx: &Context, dir: &std::path::Path, mut options: ModelOptions) -> Result<Self> {
        if options.block_size == 0
            || options.max_batch_tokens == 0
            || options.max_seqs == 0
            || options.max_model_len == 0
        {
            return Err(Error::Format(format!("bad options {options:?}")));
        }
        let config = EncoderConfig::from_dir(dir)?;
        let c = &config;
        if options.kv != KvFormat::F16 {
            return Err(Error::Unsupported("an fp8 KV cache for encoders".into()));
        }
        options.max_model_len = options.max_model_len.min(c.max_len() as u32);
        options.max_batch_tokens = options.max_batch_tokens.max(options.max_model_len);
        let o = &options;
        let kernels = Kernels::new(ctx)?;
        let d = c.head_dim() as u32;
        let flash_rows = kernels.flash_block_rows(d, KvFormat::F16).ok_or_else(|| {
            Error::Unsupported(format!(
                "encoder attention needs cooperative matrices (head dim {d})"
            ))
        })?;
        let ckpt = Checkpoint::open(dir)?;
        crate::dense::check_weights_fit(ctx, &options, &ckpt)?;
        let p = body_prefix(&ckpt);
        let h = c.hidden;
        let norm = |prefix: &str| -> Result<Norm> {
            Ok(Norm {
                w: ctx.buffer_from(&f32_bytes(&f32_tensor(
                    &ckpt,
                    &format!("{prefix}.weight"),
                    h,
                )?))?,
                b: ctx.buffer_from(&f32_bytes(&f32_tensor(
                    &ckpt,
                    &format!("{prefix}.bias"),
                    h,
                )?))?,
            })
        };
        let linear = |parts: &[(&str, [usize; 2])]| -> Result<Weight> {
            let mut read = Vec::new();
            let mut bias = Vec::new();
            for (name, shape) in parts {
                let w = ckpt.linear(name)?;
                if w.shape != shape {
                    return Err(Error::Format(format!(
                        "{name}: shape {:?}, expected {shape:?}",
                        w.shape
                    )));
                }
                bias.extend(
                    ckpt.bias_of(name)?
                        .ok_or_else(|| Error::Format(format!("{name}: no bias")))?,
                );
                read.push(w);
            }
            let w = if read.len() == 1 {
                read.pop().expect("one part")
            } else {
                crate::safetensors::Linear::stack(read)?
            };
            Weight::upload(ctx, &w, Some(&bias))
        };
        let mut layers = Vec::with_capacity(c.layers);
        let rows = u64::from(o.max_batch_tokens);
        let seqs = u64::from(o.max_seqs);
        let bs = o.block_size;
        let max_blocks_per_seq = o.max_model_len.div_ceil(bs);
        // One full batch: every row in a block of its own sequence.
        let num_blocks = o
            .kv_blocks
            .unwrap_or(o.max_batch_tokens.div_ceil(bs) + o.max_seqs);
        let pool = u64::from(num_blocks) * u64::from(bs) * h as u64 * KvFormat::F16.bytes();
        // The pools and the weights (bounded by the file size) must fit before anything is
        // allocated, and each pool in one buffer.
        if pool > u64::from(ctx.info().max_storage_buffer_range) {
            return Err(Error::Format(format!(
                "{num_blocks} KV blocks exceed the device's largest buffer"
            )));
        }
        let room = crate::dense::device_room(ctx, o, "the encoder")?;
        let need = 2 * pool * c.layers as u64 + ckpt.file_bytes();
        if need > room {
            return Err(Error::Format(format!(
                "the encoder needs about {:.2} GiB (weights and {num_blocks} KV blocks), more than the {:.2} GiB left",
                need as f64 / f64::from(1u32 << 30),
                room as f64 / f64::from(1u32 << 30)
            )));
        }
        for l in 0..c.layers {
            let n = names(p, l);
            layers.push(Layer {
                qkv: linear(&[
                    (n.q.as_str(), [h, h]),
                    (n.k.as_str(), [h, h]),
                    (n.v.as_str(), [h, h]),
                ])?,
                o: linear(&[(n.o.as_str(), [h, h])])?,
                attn_norm: norm(&n.attn_norm)?,
                up: linear(&[(n.up.as_str(), [c.intermediate, h])])?,
                down: linear(&[(n.down.as_str(), [h, c.intermediate])])?,
                out_norm: norm(&n.out_norm)?,
                k_cache: ctx.buffer(pool, MemoryKind::Device)?,
                v_cache: ctx.buffer(pool, MemoryKind::Device)?,
            });
        }
        let (word, shape) = ckpt.bf16(&format!("{p}embeddings.word_embeddings.weight"))?;
        if shape != [c.vocab, h] {
            return Err(Error::Format(format!(
                "word embeddings {shape:?}, expected [{}, {h}]",
                c.vocab
            )));
        }
        let identity: Vec<f32> = (0..c.max_positions * c.head_dim() / 2)
            .flat_map(|_| [1.0f32, 0.0])
            .collect();
        let dev = |floats: u64| -> Result<Buffer> {
            Ok(ctx.buffer(floats.max(1) * 4, MemoryKind::Device)?)
        };
        let up = |words: u64| -> Result<Buffer> {
            Ok(ctx.buffer(words.max(1) * 4, MemoryKind::Upload)?)
        };
        let labels = c.labels as u64;
        let work = Workspace {
            ids: up(rows)?,
            pos_ids: up(rows)?,
            positions: up(rows)?,
            slots: up(rows)?,
            tables: up(seqs * u64::from(max_blocks_per_seq))?,
            cls_rows: up(seqs)?,
            attn_blocks: up(rows * 4)?,
            h: dev(rows * h as u64)?,
            qkv: dev(rows * 3 * h as u64)?,
            q: dev(rows * h as u64)?,
            attn: dev(rows * h as u64)?,
            inter: dev(rows * c.intermediate as u64)?,
            cls: dev(seqs * h as u64)?,
            pooled: dev(seqs * h as u64)?,
            logits: dev(seqs * labels)?,
            logits_host: ctx.buffer(seqs * labels * 4, MemoryKind::Readback)?,
        };
        let model = Self {
            word: ctx.buffer_from(&word)?,
            position: ctx.buffer_from(&positions_with_type(&ckpt, p, c)?)?,
            embed_norm: norm(&format!("{p}embeddings.LayerNorm"))?,
            identity_rope: ctx.buffer_from(&f32_bytes(&identity))?,
            layers,
            head_dense: linear(&[("classifier.dense.weight", [h, h])])?,
            head_out: linear(&[("classifier.out_proj.weight", [c.labels, h])])?,
            num_blocks,
            max_blocks_per_seq,
            flash_rows,
            work: Mutex::new(work),
            kernels,
            ctx: ctx.clone(),
            config,
            options,
        };
        crate::dense::device_room(ctx, &model.options, "the encoder")?;
        Ok(model)
    }

    pub fn num_blocks(&self) -> u32 {
        self.num_blocks
    }

    pub fn block_size(&self) -> u32 {
        self.options.block_size
    }

    /// Logits per output (one per label).
    pub fn labels(&self) -> usize {
        self.config.labels
    }

    /// Device memory in use.
    pub fn device_bytes(&self) -> u64 {
        self.ctx.allocated_bytes()
    }

    /// The sequences of a batch as (first row, length), checked to be whole: positions
    /// `0..len` in order, an output on the last row.
    fn sequences(&self, batch: &Batch) -> Result<Vec<(usize, usize)>> {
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
        if let Some(t) = batch
            .tables
            .iter()
            .find(|t| t.len() > self.max_blocks_per_seq as usize)
        {
            return bad(format!(
                "a block table of {} blocks (max {})",
                t.len(),
                self.max_blocks_per_seq
            ));
        }
        let mut seqs: Vec<(usize, usize)> = Vec::new();
        for (i, r) in batch.rows.iter().enumerate() {
            if r.token as usize >= self.config.vocab {
                return bad(format!("token {} is outside the vocabulary", r.token));
            }
            let table = batch
                .tables
                .get(r.seq as usize)
                .ok_or_else(|| Error::Format("row without a table".into()))?;
            if (r.position / o.block_size) as usize >= table.len()
                || table.iter().any(|&b| b >= self.num_blocks)
            {
                return bad(format!(
                    "position {} not covered by its block table",
                    r.position
                ));
            }
            if r.position == 0 {
                if r.seq as usize != seqs.len() {
                    return bad("encoder sequences must come in table order".into());
                }
                seqs.push((i, 1));
            } else {
                match seqs.last_mut() {
                    Some((first, len))
                        if batch.rows[*first].seq == r.seq && *len == r.position as usize =>
                    {
                        *len += 1;
                    }
                    _ => return bad(
                        "an encoder needs whole sequences in one pass (positions 0..len in order)"
                            .into(),
                    ),
                }
            }
        }
        if seqs.len() != batch.tables.len()
            || seqs.iter().any(|&(_, l)| l > o.max_model_len as usize)
        {
            return bad("sequence count or length does not match the batch".into());
        }
        let ends: Vec<u32> = seqs.iter().map(|&(f, l)| (f + l - 1) as u32).collect();
        if batch
            .outputs
            .iter()
            .any(|(i, k)| *k != Output::Hidden || !ends.contains(i))
        {
            return bad("encoder outputs are Hidden, on the last row of a sequence".into());
        }
        Ok(seqs)
    }

    /// Runs one batch of whole sequences; returns `labels` logits per output (as `hidden`).
    #[allow(clippy::too_many_lines)]
    pub fn forward(&self, batch: &Batch) -> Result<BatchOutput> {
        let seqs = self.sequences(batch)?;
        let w = self
            .work
            .lock()
            .map_err(|_| Error::Format("workspace lock poisoned".into()))?;
        let c = &self.config;
        let k = &self.kernels;
        let bs = self.options.block_size;
        let rows = batch.rows.len() as u32;
        let (h, heads, d, inter) = (
            c.hidden as u32,
            c.heads as u32,
            c.head_dim() as u32,
            c.intermediate as u32,
        );
        let b = |n: u32| u64::from(n) * 4;

        let mbs = self.max_blocks_per_seq as usize;
        let mut tables = vec![0u32; batch.tables.len() * mbs];
        for (s, t) in batch.tables.iter().enumerate() {
            tables[s * mbs..][..t.len()].copy_from_slice(t);
        }
        let ids: Vec<u32> = batch.rows.iter().map(|r| r.token).collect();
        let positions: Vec<u32> = batch.rows.iter().map(|r| r.position).collect();
        let pos_ids: Vec<u32> = positions
            .iter()
            .map(|&p| p + c.position_offset as u32)
            .collect();
        let slots: Vec<u32> = batch
            .rows
            .iter()
            .map(|r| {
                batch.tables[r.seq as usize][(r.position / bs) as usize] * bs + r.position % bs
            })
            .collect();
        let mut blocks = Vec::new();
        for (s, &(first, len)) in seqs.iter().enumerate() {
            for start in (0..len).step_by(self.flash_rows as usize) {
                blocks.extend([
                    (first + start) as u32,
                    (len - start).min(self.flash_rows as usize) as u32,
                    s as u32,
                    len as u32,
                ]);
            }
        }
        // Outputs in batch order: the first row of their sequence.
        let cls_rows: Vec<u32> = batch
            .outputs
            .iter()
            .map(|(i, _)| {
                seqs.iter()
                    .find(|&&(f, l)| (f + l - 1) as u32 == *i)
                    .map_or(0, |&(f, _)| f as u32)
            })
            .collect();
        let n_out = cls_rows.len() as u32;
        let n_blocks = (blocks.len() / 4) as u32;
        self.ctx.upload(&w.ids, 0, &u32_bytes(&ids))?;
        self.ctx.upload(&w.pos_ids, 0, &u32_bytes(&pos_ids))?;
        self.ctx.upload(&w.positions, 0, &u32_bytes(&positions))?;
        self.ctx.upload(&w.slots, 0, &u32_bytes(&slots))?;
        self.ctx.upload(&w.tables, 0, &u32_bytes(&tables))?;
        self.ctx.upload(&w.attn_blocks, 0, &u32_bytes(&blocks))?;
        if n_out > 0 {
            self.ctx.upload(&w.cls_rows, 0, &u32_bytes(&cls_rows))?;
        }

        let hs = w.h.slice(0, b(rows * h))?;
        let qkv = w.qkv.slice(0, b(rows * 3 * h))?;
        let q = w.q.slice(0, b(rows * h))?;
        let attn = w.attn.slice(0, b(rows * h))?;
        let act = w.inter.slice(0, b(rows * inter))?;
        let tables_s = w.tables.slice(0, b((tables.len() as u32).max(1)))?;
        let shape = AttentionShape {
            rows,
            hq: heads,
            hkv: heads,
            dim: d,
            block_size: bs,
            max_blocks: self.max_blocks_per_seq,
            scale: 1.0 / (d as f32).sqrt(),
            max_keys: seqs.iter().map(|s| s.1 as u32).max().unwrap_or(1),
            kv: KvFormat::F16,
        };

        let mut rec = self.ctx.record()?;
        k.embed(
            &mut rec,
            w.ids.slice(0, b(rows))?,
            self.word.all(),
            hs,
            rows,
            h,
        )?;
        k.embed_add(
            &mut rec,
            w.pos_ids.slice(0, b(rows))?,
            self.position.all(),
            hs,
            rows,
            h,
        )?;
        k.layernorm(
            &mut rec,
            hs,
            self.embed_norm.w.all(),
            self.embed_norm.b.all(),
            hs,
            rows,
            h,
            c.eps,
        )?;
        for layer in &self.layers {
            k.matmul(&mut rec, hs, layer.qkv.get(), qkv, rows, 3 * h, h, false)?;
            k.qkv_rope_store(
                &mut rec,
                qkv,
                w.positions.slice(0, b(rows))?,
                self.identity_rope.all(),
                w.slots.slice(0, b(rows))?,
                None,
                q,
                layer.k_cache.all(),
                layer.v_cache.all(),
                rows,
                heads,
                heads,
                d,
                KvFormat::F16,
            )?;
            k.flash_attention_bidirectional(
                &mut rec,
                q,
                layer.k_cache.all(),
                layer.v_cache.all(),
                attn,
                tables_s,
                w.attn_blocks.slice(0, b(n_blocks * 4))?,
                n_blocks,
                shape,
            )?;
            k.matmul(&mut rec, attn, layer.o.get(), hs, rows, h, h, true)?;
            k.layernorm(
                &mut rec,
                hs,
                layer.attn_norm.w.all(),
                layer.attn_norm.b.all(),
                hs,
                rows,
                h,
                c.eps,
            )?;
            k.matmul(&mut rec, hs, layer.up.get(), act, rows, inter, h, false)?;
            k.gelu(&mut rec, act, rows * inter)?;
            k.matmul(&mut rec, act, layer.down.get(), hs, rows, h, inter, true)?;
            k.layernorm(
                &mut rec,
                hs,
                layer.out_norm.w.all(),
                layer.out_norm.b.all(),
                hs,
                rows,
                h,
                c.eps,
            )?;
        }
        let mut out = BatchOutput::default();
        if n_out == 0 {
            rec.submit()?;
            return Ok(out);
        }
        let labels = c.labels as u32;
        let cls = w.cls.slice(0, b(n_out * h))?;
        let pooled = w.pooled.slice(0, b(n_out * h))?;
        let logits = w.logits.slice(0, b(n_out * labels))?;
        k.gather_rows(&mut rec, hs, w.cls_rows.slice(0, b(n_out))?, cls, n_out, h)?;
        k.matmul(
            &mut rec,
            cls,
            self.head_dense.get(),
            pooled,
            n_out,
            h,
            h,
            false,
        )?;
        k.tanh(&mut rec, pooled, n_out * h)?;
        k.matmul(
            &mut rec,
            pooled,
            self.head_out.get(),
            logits,
            n_out,
            labels,
            h,
            false,
        )?;
        rec.copy(logits, w.logits_host.slice(0, b(n_out * labels))?)?;
        rec.submit()?;
        out.hidden = w.logits_host.read_f32(0, (n_out * labels) as usize)?;
        Ok(out)
    }
}

// ------------------------------------------------------------------------------- CPU

struct RefLinear {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl RefLinear {
    fn load(ckpt: &Checkpoint, name: &str) -> Result<Self> {
        Ok(Self {
            w: ckpt.f32(name)?,
            b: ckpt
                .bias_of(name)?
                .ok_or_else(|| Error::Format(format!("{name}: no bias")))?,
        })
    }

    fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let n = self.b.len();
        let k = self.w.len() / n;
        let mut y = ops::matmul_t(x, &self.w, rows, n, k);
        for row in y.chunks_mut(n) {
            ops::add_in_place(row, &self.b);
        }
        y
    }
}

struct RefLayer {
    q: RefLinear,
    k: RefLinear,
    v: RefLinear,
    o: RefLinear,
    attn_norm: (Vec<f32>, Vec<f32>),
    up: RefLinear,
    down: RefLinear,
    out_norm: (Vec<f32>, Vec<f32>),
}

/// The encoder on the CPU in f32, straight from the checkpoint (to check the GPU).
pub struct ReferenceEncoder {
    pub config: EncoderConfig,
    word: Vec<f32>,
    position: Vec<f32>,
    token_type: Vec<f32>,
    embed_norm: (Vec<f32>, Vec<f32>),
    layers: Vec<RefLayer>,
    head_dense: RefLinear,
    head_out: RefLinear,
}

impl std::fmt::Debug for ReferenceEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReferenceEncoder")
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

impl ReferenceEncoder {
    pub fn load(dir: &std::path::Path) -> Result<Self> {
        let config = EncoderConfig::from_dir(dir)?;
        let ckpt = Checkpoint::open(dir)?;
        let p = body_prefix(&ckpt);
        let norm = |prefix: &str| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((
                ckpt.f32(&format!("{prefix}.weight"))?,
                ckpt.f32(&format!("{prefix}.bias"))?,
            ))
        };
        let mut layers = Vec::with_capacity(config.layers);
        for l in 0..config.layers {
            let n = names(p, l);
            layers.push(RefLayer {
                q: RefLinear::load(&ckpt, &n.q)?,
                k: RefLinear::load(&ckpt, &n.k)?,
                v: RefLinear::load(&ckpt, &n.v)?,
                o: RefLinear::load(&ckpt, &n.o)?,
                attn_norm: norm(&n.attn_norm)?,
                up: RefLinear::load(&ckpt, &n.up)?,
                down: RefLinear::load(&ckpt, &n.down)?,
                out_norm: norm(&n.out_norm)?,
            });
        }
        let tt = format!("{p}embeddings.token_type_embeddings.weight");
        Ok(Self {
            word: ckpt.f32(&format!("{p}embeddings.word_embeddings.weight"))?,
            position: ckpt.f32(&format!("{p}embeddings.position_embeddings.weight"))?,
            token_type: if ckpt.has(&tt) {
                ckpt.f32(&tt)?[..config.hidden].to_vec()
            } else {
                vec![0.0; config.hidden]
            },
            embed_norm: norm(&format!("{p}embeddings.LayerNorm"))?,
            layers,
            head_dense: RefLinear::load(&ckpt, "classifier.dense.weight")?,
            head_out: RefLinear::load(&ckpt, "classifier.out_proj.weight")?,
            config,
        })
    }

    /// The classifier logits of one sequence.
    pub fn forward(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let c = &self.config;
        let (h, heads, d) = (c.hidden, c.heads, c.head_dim());
        let rows = tokens.len();
        if rows == 0 || rows > c.max_len() {
            return Err(Error::Format(format!(
                "{rows} tokens (1..={} allowed)",
                c.max_len()
            )));
        }
        let mut x = Vec::with_capacity(rows * h);
        for (p, &t) in tokens.iter().enumerate() {
            let pos = &self.position[(p + c.position_offset) * h..][..h];
            let word = &self.word[t as usize * h..][..h];
            x.extend((0..h).map(|i| word[i] + pos[i] + self.token_type[i]));
        }
        let mut x = ops::layernorm(&x, &self.embed_norm.0, &self.embed_norm.1, h, c.eps);
        for l in &self.layers {
            let q = l.q.apply(&x, rows);
            let k = l.k.apply(&x, rows);
            let v = l.v.apply(&x, rows);
            let a = ops::attention_bidirectional(
                &q,
                &k,
                &v,
                rows,
                heads,
                heads,
                d,
                rows,
                1.0 / (d as f32).sqrt(),
            );
            ops::add_in_place(&mut x, &l.o.apply(&a, rows));
            x = ops::layernorm(&x, &l.attn_norm.0, &l.attn_norm.1, h, c.eps);
            let mut u = l.up.apply(&x, rows);
            for v in &mut u {
                *v = ops::gelu(*v);
            }
            ops::add_in_place(&mut x, &l.down.apply(&u, rows));
            x = ops::layernorm(&x, &l.out_norm.0, &l.out_norm.1, h, c.eps);
        }
        let mut pooled = self.head_dense.apply(&x[..h], 1);
        for v in &mut pooled {
            *v = v.tanh();
        }
        Ok(self.head_out.apply(&pooled, 1))
    }
}
