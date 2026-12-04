//! The models on the CPU (`--device cpu`): [`CpuModel`] for the decoders (Qwen2/2.5, Qwen3,
//! Llama, Mistral; generation and embeddings) and [`CpuEncoder`] for the RoBERTa-family
//! cross-encoders. They run the engine's [`Batch`]es like the GPU models: the same rows, block
//! tables and outputs, so the scheduler, prefix cache and sampler work unchanged.
//!
//! Weights are kept in bf16 whatever the checkpoint stores (FP8, int4 and GGUF weights are
//! dequantized at load), compute is f32. The decoder's KV cache is a pool of blocks in RAM, in
//! bf16, sized by [`CpuOptions::kv_bytes`]. The matrix products and attention run on a
//! [`Pool`] of worker threads ([`bellows_core::cpu`]).
//!
//! Not on the CPU yet: the Qwen3.5 hybrids (gated `DeltaNet` layers), mixture-of-experts MLPs and
//! images; loading such a model is refused with what to use instead.

use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use bellows_core::cpu::{self, Matrix, Pool};
use bellows_core::ops;

use crate::config::{LayerKind, ModelConfig};
use crate::dense::{Batch, BatchOutput, ModelOptions, Output};
use crate::encoder::EncoderConfig;
use crate::safetensors::Checkpoint;
use crate::{Error, Result};

/// What the CPU adds to [`ModelOptions`] (whose GPU fields it ignores).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuOptions {
    /// Threads that run the work (the engine thread is one of them).
    pub threads: usize,
    /// Bytes of RAM for the KV cache (vLLM's `VLLM_CPU_KVCACHE_SPACE`), unless
    /// [`ModelOptions::kv_blocks`] gives the block count.
    pub kv_bytes: u64,
}

impl Default for CpuOptions {
    fn default() -> Self {
        Self {
            threads: default_threads(),
            kv_bytes: 4 << 30,
        }
    }
}

/// Physical cores this process may run on: the matrix products gain nothing from a core's
/// second hardware thread (measured slower on Zen 5), so one thread per core. Falls back to
/// the logical count where the topology cannot be read.
pub fn default_threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let mut cores = std::collections::BTreeSet::new();
    let Ok(dir) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return logical;
    };
    for entry in dir.flatten() {
        let name = entry.file_name();
        if !name
            .to_str()
            .and_then(|n| n.strip_prefix("cpu"))
            .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
        {
            continue;
        }
        let read = |f: &str| std::fs::read_to_string(entry.path().join("topology").join(f)).ok();
        if let (Some(core), Some(pkg)) = (read("core_id"), read("physical_package_id")) {
            cores.insert((pkg.trim().to_string(), core.trim().to_string()));
        }
    }
    if cores.is_empty() {
        logical
    } else {
        logical.min(cores.len()).max(1)
    }
}

/// The RMS norm weights with Qwen3.5's `1 +` folded in.
fn norm(ckpt: &Checkpoint, config: &ModelConfig, name: &str) -> Result<Vec<f32>> {
    let mut w = ckpt.f32(name)?;
    if config.norm_plus_one {
        for v in &mut w {
            *v += 1.0;
        }
    }
    Ok(w)
}

/// Linear weights stacked by rows into one matrix (q|k|v, gate|up), with their biases (zero
/// where a part has none, no bias when none has one). Each part's shape is checked.
fn stacked(ckpt: &Checkpoint, parts: &[(&str, usize)], k: usize) -> Result<Matrix> {
    stacked_as(ckpt, parts, k, Matrix::from_f32)
}

/// How [`stacked_as`] makes the matrix from (values, rows, columns, bias).
type MakeMatrix = fn(&[f32], usize, usize, Option<Vec<f32>>) -> Matrix;

/// [`stacked`], made by `make` (a table that is looked up by row needs its rows).
fn stacked_as(
    ckpt: &Checkpoint,
    parts: &[(&str, usize)],
    k: usize,
    make: MakeMatrix,
) -> Result<Matrix> {
    let mut values = Vec::new();
    let mut bias = Vec::new();
    let mut any_bias = false;
    let mut n = 0;
    for &(name, rows) in parts {
        let w = ckpt.f32(name)?;
        if w.len() != rows * k {
            return Err(Error::Format(format!(
                "{name}: {} values, expected {rows} x {k}",
                w.len()
            )));
        }
        values.extend(w);
        match ckpt.bias_of(name)? {
            Some(b) if b.len() == rows => {
                any_bias = true;
                bias.extend(b);
            }
            Some(b) => {
                return Err(Error::Format(format!(
                    "{name}: bias of {}, expected {rows}",
                    b.len()
                )));
            }
            None => bias.extend(std::iter::repeat_n(0.0, rows)),
        }
        n += rows;
    }
    Ok(make(&values, n, k, any_bias.then_some(bias)))
}

/// Time per kind of work, kept when `BELLOWS_CPU_PROFILE` is set and printed when the model
/// is dropped (where a CPU forward pass spends its time; there is no GPU-style timestamp).
#[derive(Debug, Default)]
struct Profile {
    on: bool,
    parts: Mutex<Vec<(&'static str, Duration, u64)>>,
}

impl Profile {
    fn from_env() -> Self {
        Self {
            on: std::env::var_os("BELLOWS_CPU_PROFILE").is_some(),
            parts: Mutex::default(),
        }
    }

    fn time<T>(&self, name: &'static str, f: impl FnOnce() -> T) -> T {
        if !self.on {
            return f();
        }
        let started = Instant::now();
        let out = f();
        self.add(name, started.elapsed());
        out
    }

    fn add(&self, name: &'static str, took: Duration) {
        if !self.on {
            return;
        }
        if let Ok(mut parts) = self.parts.lock() {
            match parts.iter_mut().find(|p| p.0 == name) {
                Some(p) => {
                    p.1 += took;
                    p.2 += 1;
                }
                None => parts.push((name, took, 1)),
            }
        }
    }

    fn report(&self) {
        let Ok(parts) = self.parts.lock() else { return };
        let total: f64 = parts
            .iter()
            .filter(|p| p.0 == "forward")
            .map(|p| p.1.as_secs_f64())
            .sum();
        if !self.on || total == 0.0 {
            return;
        }
        eprintln!("bellows: CPU time per part (of {total:.2}s in forward passes):");
        for (name, took, count) in parts.iter() {
            eprintln!(
                "  {name:<10} {:>9.1} ms {:>5.1}%  {count:>7} calls",
                took.as_secs_f64() * 1e3,
                100.0 * took.as_secs_f64() / total
            );
        }
    }
}

// ------------------------------------------------------------------------------- decoder

struct Layer {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    /// `[q | k | v]` rows.
    qkv: Matrix,
    q_norm: Option<Arc<[f32]>>,
    k_norm: Option<Arc<[f32]>>,
    o: Matrix,
    /// `[gate | up]` rows.
    gate_up: Matrix,
    down: Matrix,
}

/// One layer's KV blocks: `[blocks, block_size, kv_heads, head_dim]` in bf16, keys then values.
#[derive(Debug)]
struct Kv {
    k: Vec<u16>,
    v: Vec<u16>,
}

/// A decoder on the CPU.
pub struct CpuModel {
    pub config: ModelConfig,
    pub options: ModelOptions,
    pool: Pool,
    embed: Matrix,
    lm_head: Option<Matrix>,
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
    /// `(cos, sin)` per position and rotary pair, `max_model_len` positions.
    rope: Arc<[f32]>,
    kv: Vec<Arc<RwLock<Kv>>>,
    num_blocks: u32,
    profile: Profile,
}

impl Drop for CpuModel {
    fn drop(&mut self) {
        self.profile.report();
    }
}

impl std::fmt::Debug for CpuModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuModel")
            .field("layers", &self.layers.len())
            .field("threads", &self.pool.threads())
            .field("num_blocks", &self.num_blocks)
            .finish_non_exhaustive()
    }
}

/// Why a checkpoint cannot run on the CPU, if it cannot.
pub fn cpu_unsupported(config: &ModelConfig) -> Option<String> {
    if config.layer_kinds.contains(&LayerKind::Linear) {
        return Some("gated DeltaNet (linear attention) layers".into());
    }
    if config.moe.is_some() {
        return Some("mixture-of-experts MLPs".into());
    }
    if config.attn_output_gate {
        return Some("gated attention output".into());
    }
    None
}

impl CpuModel {
    /// Loads the weights (as bf16) and allocates the KV pool.
    #[allow(clippy::too_many_lines)]
    pub fn load(dir: &std::path::Path, options: ModelOptions, cpu: CpuOptions) -> Result<Self> {
        let config = ModelConfig::from_dir(dir)?;
        config.check_dense()?;
        if let Some(what) = cpu_unsupported(&config) {
            return Err(Error::Unsupported(format!(
                "{what} on the CPU ({}); run this model on a GPU",
                config.architecture
            )));
        }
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
        let c = &config;
        let (h, hq, hkv, d, inter) = (c.hidden, c.heads, c.kv_heads, c.head_dim, c.intermediate);
        let ckpt = Checkpoint::open(dir)?;
        let p = crate::dense::prefix(&ckpt);
        let mut layers = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let name = |s: &str| format!("{p}layers.{l}.{s}");
            let qk_norm = |s: &str| -> Result<Option<Arc<[f32]>>> {
                if c.qk_norm {
                    Ok(Some(norm(&ckpt, c, &name(s))?.into()))
                } else {
                    Ok(None)
                }
            };
            let (q, k, v) = (
                name("self_attn.q_proj.weight"),
                name("self_attn.k_proj.weight"),
                name("self_attn.v_proj.weight"),
            );
            let (g, u) = (name("mlp.gate_proj.weight"), name("mlp.up_proj.weight"));
            layers.push(Layer {
                input_norm: norm(&ckpt, c, &name("input_layernorm.weight"))?,
                post_norm: norm(&ckpt, c, &name("post_attention_layernorm.weight"))?,
                qkv: stacked(&ckpt, &[(&q, hq * d), (&k, hkv * d), (&v, hkv * d)], h)?,
                q_norm: qk_norm("self_attn.q_norm.weight")?,
                k_norm: qk_norm("self_attn.k_norm.weight")?,
                o: stacked(&ckpt, &[(&name("self_attn.o_proj.weight"), h)], hq * d)?,
                gate_up: stacked(&ckpt, &[(&g, inter), (&u, inter)], h)?,
                down: stacked(&ckpt, &[(&name("mlp.down_proj.weight"), h)], inter)?,
            });
        }
        // Looked up by row; when tied it is also the logits' weight.
        let table: MakeMatrix = if c.tie_embeddings {
            |v, n, k, _| Matrix::table_f32(v, n, k)
        } else {
            |v, n, k, _| Matrix::lookup_f32(v, n, k)
        };
        let embed = stacked_as(
            &ckpt,
            &[(&format!("{p}embed_tokens.weight"), c.vocab)],
            h,
            table,
        )?;
        let lm_head = if c.tie_embeddings {
            None
        } else {
            Some(stacked(&ckpt, &[("lm_head.weight", c.vocab)], h)?)
        };
        let rope: Arc<[f32]> = ops::rope_table_scaled(
            o.max_model_len as usize,
            c.rotary_dim,
            c.rope_theta,
            c.rope_scaling,
        )
        .into();
        let block_elems = o.block_size as usize * hkv * d;
        let block_bytes = (2 * 2 * block_elems * c.layers) as u64;
        let num_blocks = match o.kv_blocks {
            Some(n) => n,
            None => (cpu.kv_bytes / block_bytes).min(u64::from(u32::MAX)) as u32,
        };
        let one_seq = o.max_model_len.div_ceil(o.block_size);
        if num_blocks < one_seq {
            return Err(Error::Format(format!(
                "the KV cache holds {num_blocks} blocks of {} tokens, fewer than one sequence of --max-model-len {} needs ({one_seq}); \
                 give it more memory (VLLM_CPU_KVCACHE_SPACE / --cpu-kv-cache-space, {:.2} GiB per 1000 tokens) or lower --max-model-len",
                o.block_size,
                o.max_model_len,
                1000.0 * block_bytes as f64 / f64::from(o.block_size) / f64::from(1u32 << 30)
            )));
        }
        let kv = (0..c.layers)
            .map(|_| {
                let n = num_blocks as usize * block_elems;
                Arc::new(RwLock::new(Kv {
                    k: vec![0; n],
                    v: vec![0; n],
                }))
            })
            .collect();
        Ok(Self {
            final_norm: norm(&ckpt, c, &format!("{p}norm.weight"))?,
            pool: Pool::new(cpu.threads),
            embed,
            lm_head,
            layers,
            rope,
            kv,
            num_blocks,
            profile: Profile::from_env(),
            config,
            options,
        })
    }

    pub fn num_blocks(&self) -> u32 {
        self.num_blocks
    }

    pub fn block_size(&self) -> u32 {
        self.options.block_size
    }

    pub fn hidden_size(&self) -> usize {
        self.config.hidden
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// RAM held by the weights and the KV cache.
    pub fn bytes(&self) -> u64 {
        let weights: u64 = self
            .layers
            .iter()
            .map(|l| l.qkv.bytes() + l.o.bytes() + l.gate_up.bytes() + l.down.bytes())
            .sum::<u64>()
            + self.embed.bytes()
            + self.lm_head.as_ref().map_or(0, Matrix::bytes);
        let c = &self.config;
        weights
            + u64::from(self.num_blocks)
                * u64::from(self.options.block_size)
                * (c.kv_heads * c.head_dim * 4 * c.layers) as u64
    }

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
        if !batch.embeds.is_empty() || !batch.rope3.is_empty() {
            return bad("images are not supported on the CPU".into());
        }
        if let Some(b) = batch
            .tables
            .iter()
            .flatten()
            .find(|&&b| b >= self.num_blocks)
        {
            return bad(format!("block {b} outside the pool of {}", self.num_blocks));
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
        Ok(())
    }

    /// RMS norm of every row of `x` (hidden-size rows).
    fn rmsnorm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let (h, eps) = (self.config.hidden, self.config.rms_eps);
        map_rows(self.pool.threads(), x, h, h, |row, out| {
            out.copy_from_slice(&ops::rmsnorm(row, w, h, eps));
        })
    }

    /// Runs one batch.
    pub fn forward(&self, batch: &Batch) -> Result<BatchOutput> {
        self.check(batch)?;
        self.profile.time("forward", || self.forward_checked(batch))
    }

    #[allow(clippy::too_many_lines)]
    fn forward_checked(&self, batch: &Batch) -> Result<BatchOutput> {
        let pr = &self.profile;
        let c = &self.config;
        let (h, hq, hkv, d, inter) = (c.hidden, c.heads, c.kv_heads, c.head_dim, c.intermediate);
        let rows = batch.rows.len();
        let bs = self.options.block_size as usize;
        let qkv_w = (hq + 2 * hkv) * d;
        // The cache slot of each row, and its (sequence, position).
        let slots: Vec<usize> = batch
            .rows
            .iter()
            .map(|r| {
                batch.tables[r.seq as usize][r.position as usize / bs] as usize * bs
                    + r.position as usize % bs
            })
            .collect();
        let tables: Arc<Vec<Vec<u32>>> = Arc::new(batch.tables.clone());
        let info: Arc<[(u32, u32)]> = batch.rows.iter().map(|r| (r.seq, r.position)).collect();

        let mut x: Vec<f32> = Vec::with_capacity(rows * h);
        for r in &batch.rows {
            x.extend(self.embed.row_f32(r.token as usize));
        }
        for (layer, kv) in self.layers.iter().zip(&self.kv) {
            let xn = pr.time("norm", || self.rmsnorm(&x, &layer.input_norm));
            let qkv = pr.time("matmul", || cpu::matmul(&self.pool, xn, rows, &layer.qkv));
            let store = Instant::now();
            // Per row: q and k heads normed and rotated, k and v rounded to bf16, written
            // straight into `q` and `kvb` (`[rows, 2, kv_heads, head_dim]`) by scoped threads
            // when the batch is large; then k and v are copied into their cache slots.
            let kvw = hkv * d;
            let mut q = vec![0.0f32; rows * hq * d];
            let mut kvb = vec![0u16; rows * 2 * kvw];
            {
                let (qn, kn) = (layer.q_norm.as_deref(), layer.k_norm.as_deref());
                let (eps, rot, rope, info) = (c.rms_eps, c.rotary_dim, &*self.rope, &*info);
                let one = |i: usize, qo: &mut [f32], kvo: &mut [u16]| {
                    let row = &qkv[i * qkv_w..][..qkv_w];
                    qo.copy_from_slice(&row[..hq * d]);
                    let mut ks = row[hq * d..(hq + hkv) * d].to_vec();
                    if let (Some(qn), Some(kn)) = (qn, kn) {
                        for head in qo.chunks_mut(d) {
                            rms_in_place(head, qn, eps);
                        }
                        for head in ks.chunks_mut(d) {
                            rms_in_place(head, kn, eps);
                        }
                    }
                    let pos = info[i].1 as usize;
                    rotate(qo, d, rot, rope, pos);
                    rotate(&mut ks, d, rot, rope, pos);
                    for (o, &x) in kvo.iter_mut().zip(ks.iter().chain(&row[(hq + hkv) * d..])) {
                        *o = bellows_core::f32_to_bf16(x);
                    }
                };
                let span = |r0: usize, qs: &mut [f32], kvs: &mut [u16]| {
                    for (j, (qo, kvo)) in qs
                        .chunks_mut(hq * d)
                        .zip(kvs.chunks_mut(2 * kvw))
                        .enumerate()
                    {
                        one(r0 + j, qo, kvo);
                    }
                };
                if rows * qkv_w < PARALLEL_ROWS {
                    span(0, &mut q, &mut kvb);
                } else {
                    let per = rows.div_ceil(self.pool.threads());
                    std::thread::scope(|scope| {
                        for (t, (qs, kvs)) in q
                            .chunks_mut(per * hq * d)
                            .zip(kvb.chunks_mut(per * 2 * kvw))
                            .enumerate()
                        {
                            let span = &span;
                            scope.spawn(move || span(t * per, qs, kvs));
                        }
                    });
                }
            }
            {
                let mut cache = kv
                    .write()
                    .map_err(|_| Error::Format("KV cache lock poisoned".into()))?;
                for (slot, src) in slots.iter().zip(kvb.chunks(2 * kvw)) {
                    let at = slot * kvw;
                    cache.k[at..][..kvw].copy_from_slice(&src[..kvw]);
                    cache.v[at..][..kvw].copy_from_slice(&src[kvw..]);
                }
            }
            pr.add("rope+kv", store.elapsed());
            let attn = pr.time("attention", || self.attention(q, kv, &tables, &info));
            let o = pr.time("matmul", || cpu::matmul(&self.pool, attn, rows, &layer.o));
            ops::add_in_place(&mut x, &o);
            let xn = pr.time("norm", || self.rmsnorm(&x, &layer.post_norm));
            let gu = pr.time("matmul", || {
                cpu::matmul(&self.pool, xn, rows, &layer.gate_up)
            });
            let act = pr.time("silu", || {
                map_rows(self.pool.threads(), &gu, 2 * inter, inter, |row, out| {
                    for ((o, g), u) in out.iter_mut().zip(&row[..inter]).zip(&row[inter..]) {
                        *o = cpu::silu(*g) * u;
                    }
                })
            });
            let y = pr.time("matmul", || cpu::matmul(&self.pool, act, rows, &layer.down));
            ops::add_in_place(&mut x, &y);
        }

        let mut out = BatchOutput::default();
        let pick = |kind: Output| -> Vec<f32> {
            let mut v = Vec::new();
            for (i, _) in batch.outputs.iter().filter(|(_, k)| *k == kind) {
                v.extend(ops::rmsnorm(
                    &x[*i as usize * h..][..h],
                    &self.final_norm,
                    h,
                    c.rms_eps,
                ));
            }
            v
        };
        let logit_rows = pick(Output::Logits);
        if !logit_rows.is_empty() {
            let n = logit_rows.len() / h;
            out.logits = pr.time("logits", || {
                cpu::matmul(
                    &self.pool,
                    logit_rows,
                    n,
                    self.lm_head.as_ref().unwrap_or(&self.embed),
                )
            });
        }
        out.hidden = pick(Output::Hidden);
        Ok(out)
    }

    /// Causal attention of every row over its sequence's cached keys and values. One task per
    /// (run of up to [`ATTN_ROWS`] consecutive rows of one sequence, KV head): each key and
    /// value is converted from bf16 once and used by all the task's rows and query heads.
    fn attention(
        &self,
        q: Vec<f32>,
        kv: &Arc<RwLock<Kv>>,
        tables: &Arc<Vec<Vec<u32>>>,
        info: &Arc<[(u32, u32)]>,
    ) -> Vec<f32> {
        let c = &self.config;
        let (hq, hkv, d) = (c.heads, c.kv_heads, c.head_dim);
        let group = hq / hkv;
        let bs = self.options.block_size as usize;
        let rows = info.len();
        let scale = 1.0 / (d as f32).sqrt();
        // Runs of consecutive rows of one sequence (consecutive positions).
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for i in 0..rows {
            match runs.last_mut() {
                Some((first, len))
                    if *len < ATTN_ROWS
                        && info[*first].0 == info[i].0
                        && info[i - 1].1 + 1 == info[i].1 =>
                {
                    *len += 1;
                }
                _ => runs.push((i, 1)),
            }
        }
        let n_runs = runs.len();
        let runs: Arc<[(usize, usize)]> = runs.into();
        let q = Arc::new(q);
        let (kv, tables, info, runs2) = (
            Arc::clone(kv),
            Arc::clone(tables),
            Arc::clone(info),
            Arc::clone(&runs),
        );
        let parts = self.pool.map(n_runs * hkv, move |t| {
            let (run, kh) = (t / hkv, t % hkv);
            let (first, len) = runs2[run];
            let (seq, pos0) = info[first];
            let table = &tables[seq as usize];
            let keys = pos0 as usize + len;
            let cache = kv.read().expect("KV cache lock");
            let heads = len * group;
            // The task's keys as f32 rows and its values transposed (`[d, keys]`), converted once.
            let mut kf = vec![0.0f32; keys * d];
            let mut vt = vec![0.0f32; d * keys];
            for key in 0..keys {
                let at = ((table[key / bs] as usize * bs + key % bs) * hkv + kh) * d;
                for (o, &b) in kf[key * d..][..d].iter_mut().zip(&cache.k[at..][..d]) {
                    *o = cpu::bf16(b);
                }
                for (j, &b) in cache.v[at..][..d].iter().enumerate() {
                    vt[j * keys + key] = cpu::bf16(b);
                }
            }
            drop(cache);
            // The query heads of the task's rows, `[(row, head), d]`.
            let mut qs = Vec::with_capacity(heads * d);
            for r in 0..len {
                qs.extend_from_slice(&q[((first + r) * hq + kh * group) * d..][..group * d]);
            }
            let mut scores = cpu::gemm_t(&qs, heads, &kf, keys, d);
            // Softmax over the keys each row may see (up to its own position).
            for (hh, row) in scores.chunks_mut(keys).enumerate() {
                let visible = pos0 as usize + hh / group + 1;
                let max = row[..visible]
                    .iter()
                    .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let mut sum = 0.0;
                for s in &mut row[..visible] {
                    *s = cpu::exp((*s - max) * scale);
                    sum += *s;
                }
                let inv = 1.0 / sum;
                for s in &mut row[..visible] {
                    *s *= inv;
                }
                row[visible..].fill(0.0);
            }
            cpu::gemm_t(&scores, heads, &vt, d, keys)
        });
        let mut attn = vec![0.0f32; rows * hq * d];
        for (t, part) in parts.into_iter().enumerate() {
            let (run, kh) = (t / hkv, t % hkv);
            let (first, len) = runs[run];
            for r in 0..len {
                attn[((first + r) * hq + kh * group) * d..][..group * d]
                    .copy_from_slice(&part[r * group * d..][..group * d]);
            }
        }
        attn
    }
}

/// Input values from which [`map_rows`] splits the work over scoped threads.
const PARALLEL_ROWS: usize = 1 << 16;

/// `out` row `i` (`out_w` values) = `f(x row i)` (`in_w` values). Large inputs run on up to
/// `threads` scoped threads, each writing its own rows of `out` (no gathering); small ones
/// (decode) on the calling thread, where spawning would cost more than the work.
fn map_rows(
    threads: usize,
    x: &[f32],
    in_w: usize,
    out_w: usize,
    f: impl Fn(&[f32], &mut [f32]) + Sync,
) -> Vec<f32> {
    let rows = x.len() / in_w.max(1);
    let mut out = vec![0.0f32; rows * out_w];
    let each = |xs: &[f32], os: &mut [f32]| {
        for (xr, or) in xs.chunks_exact(in_w).zip(os.chunks_exact_mut(out_w)) {
            f(xr, or);
        }
    };
    if x.len() < PARALLEL_ROWS || threads <= 1 {
        each(x, &mut out);
        return out;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (xs, os) in x.chunks(per * in_w).zip(out.chunks_mut(per * out_w)) {
            let each = &each;
            scope.spawn(move || each(xs, os));
        }
    });
    out
}

/// Bidirectional attention of the encoder: one task per (sequence, head), as two small matrix
/// products over the sequence. `qkv` rows are `[q | k | v]`, `h` values each.
fn encoder_attention(
    pool: &Pool,
    qkv: &Arc<Vec<f32>>,
    seqs: &Arc<[(usize, usize)]>,
    rows: usize,
    h: usize,
    heads: usize,
    d: usize,
) -> Vec<f32> {
    let scale = 1.0 / (d as f32).sqrt();
    let (qkv, spans) = (Arc::clone(qkv), Arc::clone(seqs));
    let parts = pool.map(seqs.len() * heads, move |t| {
        let (first, len) = spans[t / heads];
        let head = t % heads;
        let mut qs = Vec::with_capacity(len * d);
        let mut ks = Vec::with_capacity(len * d);
        let mut vt = vec![0.0f32; d * len];
        for r in 0..len {
            let base = (first + r) * 3 * h + head * d;
            qs.extend_from_slice(&qkv[base..][..d]);
            ks.extend_from_slice(&qkv[base + h..][..d]);
            for (j, &v) in qkv[base + 2 * h..][..d].iter().enumerate() {
                vt[j * len + r] = v;
            }
        }
        let mut scores = cpu::gemm_t(&qs, len, &ks, len, d);
        for row in scores.chunks_mut(len) {
            let max = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum = 0.0;
            for s in row.iter_mut() {
                *s = cpu::exp((*s - max) * scale);
                sum += *s;
            }
            let inv = 1.0 / sum;
            for s in row.iter_mut() {
                *s *= inv;
            }
        }
        cpu::gemm_t(&scores, len, &vt, d, len)
    });
    let mut attn = vec![0.0f32; rows * h];
    for (t, part) in parts.into_iter().enumerate() {
        let (first, len) = seqs[t / heads];
        let head = t % heads;
        for r in 0..len {
            attn[(first + r) * h + head * d..][..d].copy_from_slice(&part[r * d..][..d]);
        }
    }
    attn
}

/// Rows per attention task: their keys are converted once for all of them.
const ATTN_ROWS: usize = 16;

/// RMS norm of one head in place.
fn rms_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (mean + eps).sqrt();
    for (v, g) in x.iter_mut().zip(w) {
        *v *= s * g;
    }
}

/// Rotate-half `RoPE` of the first `rot` dims of each head of one row at `pos`.
fn rotate(x: &mut [f32], dim: usize, rot: usize, table: &[f32], pos: usize) {
    let half = rot / 2;
    let t = &table[pos * half * 2..][..half * 2];
    for head in x.chunks_mut(dim) {
        for i in 0..half {
            let (c, s) = (t[2 * i], t[2 * i + 1]);
            let (x0, x1) = (head[i], head[i + half]);
            head[i] = x0 * c - x1 * s;
            head[i + half] = x1 * c + x0 * s;
        }
    }
}

// ------------------------------------------------------------------------------- encoder

struct EncoderLayer {
    /// `[q | k | v]` rows with biases.
    qkv: Matrix,
    o: Matrix,
    attn_norm: (Vec<f32>, Vec<f32>),
    up: Matrix,
    down: Matrix,
    out_norm: (Vec<f32>, Vec<f32>),
}

/// A RoBERTa-family cross-encoder on the CPU: same batches and outputs as
/// [`EncoderModel`](crate::encoder::EncoderModel) (whole sequences, `labels` logits per output as
/// `hidden`).
pub struct CpuEncoder {
    pub config: EncoderConfig,
    pub options: ModelOptions,
    pool: Pool,
    word: Matrix,
    /// Position embeddings with the token type folded in, `[max_positions, hidden]`.
    position: Vec<f32>,
    embed_norm: (Vec<f32>, Vec<f32>),
    layers: Vec<EncoderLayer>,
    head_dense: Matrix,
    head_out: Matrix,
    num_blocks: u32,
    profile: Profile,
}

impl Drop for CpuEncoder {
    fn drop(&mut self) {
        self.profile.report();
    }
}

impl std::fmt::Debug for CpuEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuEncoder")
            .field("layers", &self.layers.len())
            .field("threads", &self.pool.threads())
            .finish_non_exhaustive()
    }
}

impl CpuEncoder {
    /// Loads the model; `options.max_model_len` is capped by the position table.
    pub fn load(dir: &std::path::Path, mut options: ModelOptions, cpu: CpuOptions) -> Result<Self> {
        if options.block_size == 0
            || options.max_batch_tokens == 0
            || options.max_seqs == 0
            || options.max_model_len == 0
        {
            return Err(Error::Format(format!("bad options {options:?}")));
        }
        let config = EncoderConfig::from_dir(dir)?;
        let c = &config;
        options.max_model_len = options.max_model_len.min(c.max_len() as u32);
        options.max_batch_tokens = options.max_batch_tokens.max(options.max_model_len);
        let ckpt = Checkpoint::open(dir)?;
        let p = crate::encoder::body_prefix(&ckpt);
        let h = c.hidden;
        let norm = |prefix: &str| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((
                crate::encoder::f32_tensor(&ckpt, &format!("{prefix}.weight"), h)?,
                crate::encoder::f32_tensor(&ckpt, &format!("{prefix}.bias"), h)?,
            ))
        };
        let need_bias = |m: Matrix, name: &str| -> Result<Matrix> {
            if m.bias.is_none() {
                Err(Error::Format(format!("{name}: no bias")))
            } else {
                Ok(m)
            }
        };
        let mut layers = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let n = crate::encoder::names(p, l);
            layers.push(EncoderLayer {
                qkv: need_bias(stacked(&ckpt, &[(&n.q, h), (&n.k, h), (&n.v, h)], h)?, &n.q)?,
                o: need_bias(stacked(&ckpt, &[(&n.o, h)], h)?, &n.o)?,
                attn_norm: norm(&n.attn_norm)?,
                up: need_bias(stacked(&ckpt, &[(&n.up, c.intermediate)], h)?, &n.up)?,
                down: need_bias(stacked(&ckpt, &[(&n.down, h)], c.intermediate)?, &n.down)?,
                out_norm: norm(&n.out_norm)?,
            });
        }
        let position = crate::encoder::positions_with_type_f32(&ckpt, p, c)?;
        let o = &options;
        Ok(Self {
            word: stacked_as(
                &ckpt,
                &[(&format!("{p}embeddings.word_embeddings.weight"), c.vocab)],
                h,
                |v, n, k, _| Matrix::lookup_f32(v, n, k),
            )?,
            position,
            embed_norm: norm(&format!("{p}embeddings.LayerNorm"))?,
            layers,
            head_dense: stacked(&ckpt, &[("classifier.dense.weight", h)], h)?,
            head_out: stacked(&ckpt, &[("classifier.out_proj.weight", c.labels)], h)?,
            pool: Pool::new(cpu.threads),
            profile: Profile::from_env(),
            // Nothing is cached: the blocks only satisfy the engine's bookkeeping (one batch).
            num_blocks: o
                .kv_blocks
                .unwrap_or(o.max_batch_tokens.div_ceil(o.block_size) + o.max_seqs),
            config,
            options,
        })
    }

    pub fn num_blocks(&self) -> u32 {
        self.num_blocks
    }

    pub fn block_size(&self) -> u32 {
        self.options.block_size
    }

    pub fn labels(&self) -> usize {
        self.config.labels
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// The sequences of a batch as (first row, length), checked as the GPU encoder does.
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
        let mut seqs: Vec<(usize, usize)> = Vec::new();
        for (i, r) in batch.rows.iter().enumerate() {
            if r.token as usize >= self.config.vocab {
                return bad(format!("token {} is outside the vocabulary", r.token));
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
    pub fn forward(&self, batch: &Batch) -> Result<BatchOutput> {
        let seqs = self.sequences(batch)?;
        Ok(self
            .profile
            .time("forward", || self.forward_checked(batch, &seqs)))
    }

    fn forward_checked(&self, batch: &Batch, seqs: &[(usize, usize)]) -> BatchOutput {
        let (c, pr, pool) = (&self.config, &self.profile, &self.pool);
        let (h, heads, d) = (c.hidden, c.heads, c.head_dim());
        let rows = batch.rows.len();
        let mut x = Vec::with_capacity(rows * h);
        for r in &batch.rows {
            let pos = &self.position[(r.position as usize + c.position_offset) * h..][..h];
            x.extend(
                self.word
                    .row_f32(r.token as usize)
                    .zip(pos)
                    .map(|(w, p)| w + p),
            );
        }
        let layernorm = |x: Vec<f32>, (w, b): &(Vec<f32>, Vec<f32>)| {
            pr.time("norm", || {
                map_rows(pool.threads(), &x, h, h, |row, out| {
                    out.copy_from_slice(&ops::layernorm(row, w, b, h, c.eps));
                })
            })
        };
        let mut x = layernorm(x, &self.embed_norm);
        let seq_spans: Arc<[(usize, usize)]> = seqs.into();
        for l in &self.layers {
            let qkv = Arc::new(pr.time("matmul", || cpu::matmul(pool, x.clone(), rows, &l.qkv)));
            let attn = pr.time("attention", || {
                encoder_attention(pool, &qkv, &seq_spans, rows, h, heads, d)
            });
            let o = pr.time("matmul", || cpu::matmul(pool, attn, rows, &l.o));
            ops::add_in_place(&mut x, &o);
            x = layernorm(x, &l.attn_norm);
            let u = pr.time("matmul", || cpu::matmul(pool, x.clone(), rows, &l.up));
            let u = pr.time("gelu", || {
                map_rows(
                    pool.threads(),
                    &u,
                    c.intermediate,
                    c.intermediate,
                    |row, out| {
                        for (o, &v) in out.iter_mut().zip(row) {
                            *o = cpu::gelu(v);
                        }
                    },
                )
            });
            let y = pr.time("matmul", || cpu::matmul(pool, u, rows, &l.down));
            ops::add_in_place(&mut x, &y);
            x = layernorm(x, &l.out_norm);
        }
        // The head on each output sequence's first token.
        let cls: Vec<f32> = batch
            .outputs
            .iter()
            .flat_map(|(i, _)| {
                let first = seqs
                    .iter()
                    .find(|&&(f, l)| (f + l - 1) as u32 == *i)
                    .map_or(0, |&(f, _)| f);
                x[first * h..][..h].to_vec()
            })
            .collect();
        let n = batch.outputs.len();
        let mut out = BatchOutput::default();
        if n > 0 {
            let mut pooled = cpu::matmul(&self.pool, cls, n, &self.head_dense);
            for v in &mut pooled {
                *v = v.tanh();
            }
            out.hidden = cpu::matmul(&self.pool, pooled, n, &self.head_out);
        }
        out
    }
}
