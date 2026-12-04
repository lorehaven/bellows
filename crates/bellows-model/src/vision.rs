//! The Qwen3.5 / Qwen3-VL vision encoder: image preprocessing, the vision transformer on the GPU
//! (and on the CPU as a reference), and the 3D rotary positions of a prompt with images.
//!
//! Preprocessing follows HF's `Qwen2VLImageProcessorFast`: RGBA is composited onto white, the
//! image is resized (antialiased bicubic, as PIL and torchvision) to sides that are multiples of
//! `patch * merge` within the pixel budget, scaled to `[-1, 1]` (mean and std 0.5), repeated as
//! `temporal` frames and cut into patches, ordered so each 2x2 group the merger joins is
//! consecutive. A patch is `[channel, frame, y, x]`, the layout of the patch-embedding conv.
//!
//! The tower: `patch embed (+ bilinearly interpolated learned positions) -> blocks of
//! layernorm -> qkv -> 2D rotary -> bidirectional attention within the image -> proj (+=) ->
//! layernorm -> fc1 -> GELU (tanh) -> fc2 (+=) -> merger: layernorm -> 2x2 patches joined ->
//! fc1 -> GELU -> fc2`, giving one embedding of the text model's width per merged patch.
//!
//! In the prompt, an image is `<|vision_start|>` + one `<|image_pad|>` per merged patch +
//! `<|vision_end|>`; the pads' embeddings are replaced by the tower's output, and positions
//! become (t, h, w) triples ([`mrope_positions`]).

use bellows_core::{f32_bytes, ops, u32_bytes};
use bellows_kernels::{AttentionShape, Kernels, KvFormat, QkvLayout};
use bellows_vk::{Buffer, Context, MemoryKind};
use quench_serde::Value;

use crate::dense::Weight;
use crate::safetensors::Checkpoint;
use crate::{Error, Result};

const PREFIX: &str = "model.visual.";
const NORM_EPS: f32 = 1e-6;

/// Vision tower and image preprocessing settings (`config.json` `vision_config` and
/// `preprocessor_config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    /// Width of the merged embeddings (the text model's hidden size).
    pub out_hidden: usize,
    pub patch: usize,
    pub temporal: usize,
    pub merge: usize,
    pub channels: usize,
    /// Learned position embeddings, a square grid.
    pub positions: usize,
    pub image_token: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_pixels: u64,
    pub max_pixels: u64,
}

impl VisionConfig {
    /// `None` for a checkpoint without a vision tower.
    pub fn from_dir(dir: &std::path::Path) -> Result<Option<Self>> {
        let read = |name: &str| -> Result<Option<Value>> {
            match std::fs::read_to_string(dir.join(name)) {
                Ok(t) => Ok(Some(
                    quench_serde::json::parse(&t)
                        .map_err(|e| Error::Format(format!("{name}: {e}")))?,
                )),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(Error::Io(format!("{}: {e}", dir.join(name).display()))),
            }
        };
        let Some(config) = read("config.json")? else {
            return Ok(None);
        };
        let Some(v) = config.get("vision_config").filter(|v| v.is_object()) else {
            return Ok(None);
        };
        let pre = read("preprocessor_config.json")?.unwrap_or(Value::Null);
        let num = |o: &Value, k: &str| o.get(k).and_then(Value::as_u64);
        let req = |k: &str| {
            num(v, k)
                .map(|n| n as usize)
                .ok_or_else(|| Error::Format(format!("vision_config has no {k}")))
        };
        let id = |k: &str| {
            num(&config, k)
                .map(|n| n as u32)
                .ok_or_else(|| Error::Format(format!("config.json has no {k}")))
        };
        let triple = |k: &str| -> [f32; 3] {
            match pre.get(k).and_then(Value::as_array) {
                Some(a) if a.len() == 3 => {
                    let f = |i: usize| a[i].as_f64().unwrap_or(0.5) as f32;
                    [f(0), f(1), f(2)]
                }
                _ => [0.5; 3],
            }
        };
        let size = pre.get("size");
        let act = v
            .get("hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("gelu_pytorch_tanh");
        if act != "gelu_pytorch_tanh" {
            return Err(Error::Unsupported(format!("vision activation {act}")));
        }
        if v.get("deepstack_visual_indexes")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
        {
            return Err(Error::Unsupported("deepstack vision features".into()));
        }
        Ok(Some(Self {
            depth: req("depth")?,
            hidden: req("hidden_size")?,
            heads: req("num_heads")?,
            intermediate: req("intermediate_size")?,
            out_hidden: req("out_hidden_size")?,
            patch: req("patch_size")?,
            temporal: num(v, "temporal_patch_size").unwrap_or(2) as usize,
            merge: num(v, "spatial_merge_size").unwrap_or(2) as usize,
            channels: num(v, "in_channels").unwrap_or(3) as usize,
            positions: req("num_position_embeddings")?,
            image_token: id("image_token_id")?,
            vision_start: id("vision_start_token_id")?,
            vision_end: id("vision_end_token_id")?,
            mean: triple("image_mean"),
            std: triple("image_std"),
            min_pixels: size
                .and_then(|s| num(s, "shortest_edge"))
                .or_else(|| num(&pre, "min_pixels"))
                .unwrap_or(56 * 56),
            max_pixels: size
                .and_then(|s| num(s, "longest_edge"))
                .or_else(|| num(&pre, "max_pixels"))
                .unwrap_or(28 * 28 * 1280),
        }))
    }

    /// Values per patch: `channels * temporal * patch * patch`.
    pub fn patch_len(&self) -> usize {
        self.channels * self.temporal * self.patch * self.patch
    }

    fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
}

/// A preprocessed image: patches `[n, patch_len]` over a (t, h, w) grid of patches.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionInput {
    pub patches: Vec<f32>,
    pub grid: [u32; 3],
}

impl VisionInput {
    /// Patches (rows of the tower).
    pub fn patches_len(&self) -> usize {
        self.grid.iter().map(|&g| g as usize).product()
    }

    /// Embeddings it becomes, one `<|image_pad|>` token each.
    pub fn tokens(&self, merge: usize) -> usize {
        self.patches_len() / (merge * merge)
    }
}

/// HF's `smart_resize`: sides rounded to multiples of `factor` (ties to even, as Python's
/// `round`), then scaled into `[min_pixels, max_pixels]`.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32)> {
    let (h, w, f) = (f64::from(height), f64::from(width), f64::from(factor));
    if height == 0 || width == 0 || h.max(w) / h.min(w) > 200.0 {
        return Err(Error::Format(format!(
            "image of {width}x{height}: aspect ratio over 200"
        )));
    }
    let mut hb = ((h / f).round_ties_even() * f).max(f);
    let mut wb = ((w / f).round_ties_even() * f).max(f);
    if hb * wb > max_pixels as f64 {
        let beta = (h * w / max_pixels as f64).sqrt();
        hb = f.max((h / beta / f).floor() * f);
        wb = f.max((w / beta / f).floor() * f);
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    Ok((hb as u32, wb as u32))
}

/// PIL's bicubic kernel (a = -0.5).
fn bicubic(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// Resampling weights from `src` to `dst` samples, PIL's antialiased scheme: per output sample,
/// the first input index and its weights.
fn resample_weights(src: usize, dst: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = src as f64 / dst as f64;
    let ss = scale.max(1.0);
    let support = 2.0 * ss;
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5).floor().max(0.0)) as usize;
            let hi = ((center + support + 0.5).floor() as usize).min(src);
            let mut w: Vec<f64> = (lo..hi)
                .map(|x| bicubic((x as f64 - center + 0.5) / ss))
                .collect();
            let sum: f64 = w.iter().sum();
            if sum != 0.0 {
                for v in &mut w {
                    *v /= sum;
                }
            }
            (lo, w)
        })
        .collect()
}

/// One resampling pass along x of 8-bit RGB `[h, w, 3]` (rounded and clamped to 8 bits, as PIL).
fn resize_x(rgb: &[u8], w: usize, h: usize, nw: usize) -> Vec<u8> {
    let weights = resample_weights(w, nw);
    let mut out = vec![0u8; h * nw * 3];
    for y in 0..h {
        for (x, (lo, ws)) in weights.iter().enumerate() {
            for c in 0..3 {
                let s: f64 = ws
                    .iter()
                    .enumerate()
                    .map(|(j, wt)| wt * f64::from(rgb[(y * w + lo + j) * 3 + c]))
                    .sum();
                out[(y * nw + x) * 3 + c] = s.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn resize_y(rgb: &[u8], w: usize, h: usize, nh: usize) -> Vec<u8> {
    let weights = resample_weights(h, nh);
    let mut out = vec![0u8; nh * w * 3];
    for (y, (lo, ws)) in weights.iter().enumerate() {
        for x in 0..w {
            for c in 0..3 {
                let s: f64 = ws
                    .iter()
                    .enumerate()
                    .map(|(j, wt)| wt * f64::from(rgb[((lo + j) * w + x) * 3 + c]))
                    .sum();
                out[(y * w + x) * 3 + c] = s.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Preprocesses straight-alpha RGBA pixels (`width * height * 4` bytes) for the tower.
pub fn preprocess(rgba: &[u8], width: u32, height: u32, c: &VisionConfig) -> Result<VisionInput> {
    let (w, h) = (width as usize, height as usize);
    if rgba.len() != w * h * 4 {
        return Err(Error::Format(format!(
            "{} bytes for a {width}x{height} RGBA image",
            rgba.len()
        )));
    }
    if c.channels != 3 {
        return Err(Error::Unsupported(format!("{} image channels", c.channels)));
    }
    // Onto white, as HF's convert_rgb.
    let rgb: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| {
            let a = u32::from(p[3]);
            [0, 1, 2].map(|i| ((u32::from(p[i]) * a + 255 * (255 - a) + 127) / 255) as u8)
        })
        .collect();
    let factor = (c.patch * c.merge) as u32;
    let (nh, nw) = smart_resize(height, width, factor, c.min_pixels, c.max_pixels)?;
    let (nh, nw) = (nh as usize, nw as usize);
    let mut img = rgb;
    if nw != w {
        img = resize_x(&img, w, h, nw);
    }
    if nh != h {
        img = resize_y(&img, nw, h, nh);
    }
    let (p, m, t) = (c.patch, c.merge, c.temporal);
    let (gh, gw) = (nh / p, nw / p);
    let plen = c.patch_len();
    let mut patches = Vec::with_capacity(gh * gw * plen);
    // Merge groups row by row, then the 2x2 patches of a group, each [channel, frame, y, x].
    for bh in 0..gh / m {
        for bw in 0..gw / m {
            for ih in 0..m {
                for iw in 0..m {
                    let (py, px) = ((bh * m + ih) * p, (bw * m + iw) * p);
                    for ch in 0..3 {
                        for _frame in 0..t {
                            for y in 0..p {
                                for x in 0..p {
                                    let v =
                                        f32::from(img[((py + y) * nw + px + x) * 3 + ch]) / 255.0;
                                    patches.push((v - c.mean[ch]) / c.std[ch]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(VisionInput {
        patches,
        grid: [1, gh as u32, gw as u32],
    })
}

/// (row, column) of each patch, in the tower's (merge-grouped) order.
fn patch_coords(grid: [u32; 3], merge: usize) -> Vec<(usize, usize)> {
    let [t, h, w] = grid.map(|g| g as usize);
    let mut out = Vec::with_capacity(t * h * w);
    for _ in 0..t {
        for bh in 0..h / merge {
            for bw in 0..w / merge {
                for ih in 0..merge {
                    for iw in 0..merge {
                        out.push((bh * merge + ih, bw * merge + iw));
                    }
                }
            }
        }
    }
    out
}

/// torch.linspace(0, end, steps) in f32.
fn linspace(end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![0.0];
    }
    let step = end / (steps - 1) as f32;
    let half = steps / 2;
    (0..steps)
        .map(|i| {
            if i < half {
                i as f32 * step
            } else {
                end - (steps - 1 - i) as f32 * step
            }
        })
        .collect()
}

/// The learned position embeddings (`table [side * side, dim]`) bilinearly interpolated to the
/// grid, rows in the tower's order.
fn position_embeddings(table: &[f32], dim: usize, grid: [u32; 3], merge: usize) -> Vec<f32> {
    let side = ((table.len() / dim) as f64).sqrt() as usize;
    let [_, h, w] = grid.map(|g| g as usize);
    let hs = linspace((side - 1) as f32, h);
    let ws = linspace((side - 1) as f32, w);
    let mut out = Vec::with_capacity(patch_coords(grid, merge).len() * dim);
    for (r, c) in patch_coords(grid, merge) {
        let (y, x) = (hs[r], ws[c]);
        let (y0, x0) = (y as usize, x as usize);
        let (y1, x1) = ((y0 + 1).min(side - 1), (x0 + 1).min(side - 1));
        let (dy, dx) = (y - y0 as f32, x - x0 as f32);
        let corners = [
            (y0 * side + x0, (1.0 - dy) * (1.0 - dx)),
            (y0 * side + x1, (1.0 - dy) * dx),
            (y1 * side + x0, dy * (1.0 - dx)),
            (y1 * side + x1, dy * dx),
        ];
        for i in 0..dim {
            out.push(
                corners
                    .iter()
                    .map(|&(at, wt)| table[at * dim + i] * wt)
                    .sum(),
            );
        }
    }
    out
}

/// The 2D rotary table: per patch, `head_dim / 2` (cos, sin) pairs, the first half rotating by
/// the patch's row, the second by its column (theta 10000 over `head_dim / 2`).
fn rotary_table(grid: [u32; 3], merge: usize, head_dim: usize) -> Vec<f32> {
    let quarter = head_dim / 4;
    let inv: Vec<f64> = (0..quarter)
        .map(|j| 1.0 / 10_000f64.powf((2 * j) as f64 / (head_dim / 2) as f64))
        .collect();
    let mut out = Vec::new();
    for (r, c) in patch_coords(grid, merge) {
        for i in 0..2 * quarter {
            let angle = if i < quarter {
                r as f64 * inv[i]
            } else {
                c as f64 * inv[i - quarter]
            };
            out.push(angle.cos() as f32);
            out.push(angle.sin() as f32);
        }
    }
    out
}

/// 3D (t, h, w) rotary positions of a prompt (HF's `get_rope_index`): text tokens advance all
/// three by one; each run of `image_token` takes the next grid of `grids`, its tokens at
/// (p, p + row, p + column) of the merged grid, and moves p on by the larger merged side.
/// Returns the positions and the offset of what follows (position = index + delta).
pub fn mrope_positions(
    tokens: &[u32],
    image_token: u32,
    grids: &[[u32; 3]],
    merge: usize,
) -> Result<(Vec<[u32; 3]>, i64)> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut grids = grids.iter();
    let mut p = 0u32;
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] != image_token {
            out.push([p; 3]);
            p += 1;
            i += 1;
            continue;
        }
        let g = grids
            .next()
            .ok_or_else(|| Error::Format("more images in the prompt than given".into()))?;
        let (t, h, w) = (g[0] as usize, g[1] as usize / merge, g[2] as usize / merge);
        let n = t * h * w;
        if tokens.len() < i + n || tokens[i..i + n].iter().any(|&x| x != image_token) {
            return Err(Error::Format(format!(
                "an image needs {n} placeholder tokens"
            )));
        }
        for ti in 0..t {
            for r in 0..h {
                for c in 0..w {
                    let _ = ti;
                    out.push([p, p + r as u32, p + c as u32]);
                }
            }
        }
        p += h.max(w) as u32;
        i += n;
    }
    if grids.next().is_some() {
        return Err(Error::Format(
            "fewer images in the prompt than given".into(),
        ));
    }
    Ok((out, i64::from(p) - tokens.len() as i64))
}

/// The rotary table of rows with (t, h, w) positions, interleaved as Qwen3.5: frequency pair
/// `i` (of `rot / 2`) turns by h when `i % 3 == 1` and `i < 3 * section[1]`, by w when
/// `i % 3 == 2` and `i < 3 * section[2]`, else by t. Row `r` holds `rot / 2` (cos, sin) pairs.
pub fn mrope_table(
    positions: &[[u32; 3]],
    rot: usize,
    theta: f64,
    section: [usize; 3],
) -> Vec<f32> {
    let half = rot / 2;
    let inv: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / rot as f64))
        .collect();
    let mut out = Vec::with_capacity(positions.len() * rot);
    for p in positions {
        for (i, f) in inv.iter().enumerate() {
            let axis = if i % 3 == 1 && i < 3 * section[1] {
                1
            } else if i % 3 == 2 && i < 3 * section[2] {
                2
            } else {
                0
            };
            let angle = f64::from(p[axis]) * f;
            out.push(angle.cos() as f32);
            out.push(angle.sin() as f32);
        }
    }
    out
}

/// What a prompt's images become for the text model: the embeddings that replace each run of
/// placeholder tokens (first token, `tokens * hidden` values), the prompt's (t, h, w) positions,
/// and the offset of the positions after it (position = token index + `delta`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImagePrompt {
    pub embeds: Vec<(usize, Vec<f32>)>,
    pub positions: Vec<[u32; 3]>,
    pub delta: i64,
}

impl ImagePrompt {
    /// Rotary position of token `p` of the sequence.
    pub fn position(&self, p: usize) -> [u32; 3] {
        self.positions
            .get(p)
            .copied()
            .unwrap_or_else(|| [(p as i64 + self.delta).max(0) as u32; 3])
    }
}

struct Norm {
    w: Buffer,
    b: Buffer,
}

struct Block {
    norm1: Norm,
    qkv: Weight,
    proj: Weight,
    norm2: Norm,
    fc1: Weight,
    fc2: Weight,
}

/// The vision tower on the GPU.
pub struct VisionTower {
    pub config: VisionConfig,
    ctx: Context,
    patch_embed: Weight,
    /// Learned positions `[positions, hidden]`, kept on the host (interpolated per image).
    pos_table: Vec<f32>,
    blocks: Vec<Block>,
    merger_norm: Norm,
    merger_fc1: Weight,
    merger_fc2: Weight,
}

impl std::fmt::Debug for VisionTower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionTower")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// Reads a linear layer (weight and bias) of the tower, reshaped to `[n, k]`.
fn tower_linear(
    ckpt: &Checkpoint,
    name: &str,
    n: usize,
    k: usize,
) -> Result<(crate::safetensors::Linear, Option<Vec<f32>>)> {
    let mut w = ckpt.linear(&format!("{PREFIX}{name}.weight"))?;
    if w.shape.iter().product::<usize>() != n * k {
        return Err(Error::Format(format!(
            "{name}: shape {:?}, expected {n} x {k}",
            w.shape
        )));
    }
    w.shape = vec![n, k];
    let b = ckpt.bias_of(&format!("{PREFIX}{name}.weight"))?;
    if b.as_ref().is_some_and(|b| b.len() != n) {
        return Err(Error::Format(format!("{name}: bias of the wrong size")));
    }
    Ok((w, b))
}

impl VisionTower {
    pub fn load(ctx: &Context, ckpt: &Checkpoint, config: VisionConfig) -> Result<Self> {
        let c = &config;
        let (h, inter) = (c.hidden, c.intermediate);
        let lin = |name: &str, n: usize, k: usize| -> Result<Weight> {
            let (w, b) = tower_linear(ckpt, name, n, k)?;
            Weight::upload(ctx, &w, b.as_deref())
        };
        let norm = |name: &str, n: usize| -> Result<Norm> {
            let w = ckpt.f32(&format!("{PREFIX}{name}.weight"))?;
            let b = ckpt.f32(&format!("{PREFIX}{name}.bias"))?;
            if w.len() != n || b.len() != n {
                return Err(Error::Format(format!("{name}: norm of the wrong size")));
            }
            Ok(Norm {
                w: ctx.buffer_from(&f32_bytes(&w))?,
                b: ctx.buffer_from(&f32_bytes(&b))?,
            })
        };
        let blocks = (0..c.depth)
            .map(|i| -> Result<Block> {
                let p = |s: &str| format!("blocks.{i}.{s}");
                Ok(Block {
                    norm1: norm(&p("norm1"), h)?,
                    qkv: lin(&p("attn.qkv"), 3 * h, h)?,
                    proj: lin(&p("attn.proj"), h, h)?,
                    norm2: norm(&p("norm2"), h)?,
                    fc1: lin(&p("mlp.linear_fc1"), inter, h)?,
                    fc2: lin(&p("mlp.linear_fc2"), h, inter)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let merged = h * c.merge * c.merge;
        let pos_table = ckpt.f32(&format!("{PREFIX}pos_embed.weight"))?;
        if pos_table.len() != c.positions * h {
            return Err(Error::Format("pos_embed of the wrong size".into()));
        }
        Ok(Self {
            patch_embed: lin("patch_embed.proj", h, c.patch_len())?,
            pos_table,
            blocks,
            merger_norm: norm("merger.norm", h)?,
            merger_fc1: lin("merger.linear_fc1", merged, merged)?,
            merger_fc2: lin("merger.linear_fc2", c.out_hidden, merged)?,
            ctx: ctx.clone(),
            config,
        })
    }

    /// The image's embeddings, `[tokens, out_hidden]`.
    #[allow(clippy::too_many_lines)]
    pub fn encode(&self, kernels: &Kernels, input: &VisionInput) -> Result<Vec<f32>> {
        let c = &self.config;
        let n = input.patches_len();
        let merge2 = c.merge * c.merge;
        if n == 0
            || !n.is_multiple_of(merge2)
            || input.patches.len() != n * c.patch_len()
            || input.grid[0] != 1
        {
            return Err(Error::Format(format!(
                "image input of grid {:?} and {} values",
                input.grid,
                input.patches.len()
            )));
        }
        let (h, heads, d, inter) = (
            c.hidden as u32,
            c.heads as u32,
            c.head_dim() as u32,
            c.intermediate as u32,
        );
        let rows = n as u32;
        let out_rows = (n / merge2) as u32;
        let merged = h * merge2 as u32;
        let ctx = &self.ctx;
        let bs = 16u32;
        let nblocks = rows.div_ceil(bs);
        let flash_rows = kernels
            .flash_block_rows(d, KvFormat::F16)
            .ok_or_else(|| Error::Unsupported(format!("vision head dim {d}")))?;
        let dev = |floats: u64| -> Result<Buffer> {
            Ok(ctx.buffer(floats.max(1) * 4, MemoryKind::Device)?)
        };
        let r = u64::from(rows);
        // The buffers below are per image (they scale with its size, up to the preprocessor's
        // max_pixels). Refuse an image that would not fit in the free device memory instead of
        // failing an allocation midway.
        let need = 4
            * (input.patches.len() as u64
                + r * u64::from(h) * 7
                + r * u64::from(inter.max(merged))
                + 2 * u64::from(out_rows) * c.out_hidden as u64)
            + 4 * u64::from(nblocks * bs) * u64::from(h);
        if let Some(live) = ctx.memory_budget()
            && live.available() < need
        {
            return Err(Error::Format(format!(
                "an image of {rows} patches needs {:.2} GiB of scratch, only {:.2} GiB is free",
                need as f64 / f64::from(1u32 << 30),
                live.available() as f64 / f64::from(1u32 << 30)
            )));
        }
        let x = ctx.buffer_from(&f32_bytes(&input.patches))?;
        let hs = ctx.buffer_from(&f32_bytes(&position_embeddings(
            &self.pos_table,
            c.hidden,
            input.grid,
            c.merge,
        )))?;
        let table =
            ctx.buffer_from(&f32_bytes(&rotary_table(input.grid, c.merge, c.head_dim())))?;
        let ids: Vec<u32> = (0..rows).collect();
        let positions = ctx.buffer_from(&u32_bytes(&ids))?;
        let tables = ctx.buffer_from(&u32_bytes(&(0..nblocks).collect::<Vec<u32>>()))?;
        let mut attn_blocks = Vec::new();
        for start in (0..rows).step_by(flash_rows as usize) {
            attn_blocks.extend([start, (rows - start).min(flash_rows), 0, rows]);
        }
        let n_attn = (attn_blocks.len() / 4) as u32;
        let attn_blocks = ctx.buffer_from(&u32_bytes(&attn_blocks))?;
        let xn = dev(r * u64::from(h))?;
        let qkv = dev(r * 3 * u64::from(h))?;
        let q = dev(r * u64::from(h))?;
        let attn = dev(r * u64::from(h))?;
        let act = dev(r * u64::from(inter.max(merged)))?;
        let out = dev(u64::from(out_rows) * c.out_hidden as u64)?;
        let cache_bytes = u64::from(nblocks * bs) * u64::from(h) * 2;
        let k_cache = ctx.buffer(cache_bytes, MemoryKind::Device)?;
        let v_cache = ctx.buffer(cache_bytes, MemoryKind::Device)?;
        let host = ctx.buffer(
            u64::from(out_rows) * c.out_hidden as u64 * 4,
            MemoryKind::Readback,
        )?;
        let shape = AttentionShape {
            rows,
            hq: heads,
            hkv: heads,
            dim: d,
            block_size: bs,
            max_blocks: nblocks,
            scale: 1.0 / (d as f32).sqrt(),
            max_keys: rows,
            kv: KvFormat::F16,
        };
        let k = kernels;
        let mut rec = ctx.record()?;
        k.matmul(
            &mut rec,
            x.all(),
            self.patch_embed.get(),
            hs.all(),
            rows,
            h,
            c.patch_len() as u32,
            true,
        )?;
        for blk in &self.blocks {
            k.layernorm(
                &mut rec,
                hs.all(),
                blk.norm1.w.all(),
                blk.norm1.b.all(),
                xn.all(),
                rows,
                h,
                NORM_EPS,
            )?;
            k.matmul(
                &mut rec,
                xn.all(),
                blk.qkv.get(),
                qkv.all(),
                rows,
                3 * h,
                h,
                false,
            )?;
            k.qkv_rope_store_with(
                &mut rec,
                [qkv.all(), positions.all(), table.all(), positions.all()],
                None,
                q.all(),
                k_cache.all(),
                v_cache.all(),
                rows,
                heads,
                heads,
                d,
                KvFormat::F16,
                QkvLayout {
                    rot: d,
                    stride: 3 * h,
                    norm_offset: 0.0,
                },
            )?;
            k.flash_attention_bidirectional(
                &mut rec,
                q.all(),
                k_cache.all(),
                v_cache.all(),
                attn.all(),
                tables.all(),
                attn_blocks.all(),
                n_attn,
                shape,
            )?;
            k.matmul(
                &mut rec,
                attn.all(),
                blk.proj.get(),
                hs.all(),
                rows,
                h,
                h,
                true,
            )?;
            k.layernorm(
                &mut rec,
                hs.all(),
                blk.norm2.w.all(),
                blk.norm2.b.all(),
                xn.all(),
                rows,
                h,
                NORM_EPS,
            )?;
            let a = act.slice(0, r * u64::from(inter) * 4)?;
            k.matmul(&mut rec, xn.all(), blk.fc1.get(), a, rows, inter, h, false)?;
            k.gelu_tanh(&mut rec, a, rows * inter)?;
            k.matmul(&mut rec, a, blk.fc2.get(), hs.all(), rows, h, inter, true)?;
        }
        k.layernorm(
            &mut rec,
            hs.all(),
            self.merger_norm.w.all(),
            self.merger_norm.b.all(),
            xn.all(),
            rows,
            h,
            NORM_EPS,
        )?;
        let m1 = act.slice(0, u64::from(out_rows) * u64::from(merged) * 4)?;
        k.matmul(
            &mut rec,
            xn.all(),
            self.merger_fc1.get(),
            m1,
            out_rows,
            merged,
            merged,
            false,
        )?;
        k.gelu(&mut rec, m1, out_rows * merged)?;
        k.matmul(
            &mut rec,
            m1,
            self.merger_fc2.get(),
            out.all(),
            out_rows,
            c.out_hidden as u32,
            merged,
            false,
        )?;
        rec.copy(out.all(), host.all())?;
        rec.submit()?;
        Ok(host.read_f32(0, out_rows as usize * c.out_hidden)?)
    }
}

/// The tower on the CPU in f32 (tests).
pub struct ReferenceVision {
    pub config: VisionConfig,
    patch_embed: (Vec<f32>, Vec<f32>),
    pos_table: Vec<f32>,
    blocks: Vec<RefBlock>,
    merger_norm: (Vec<f32>, Vec<f32>),
    merger_fc1: (Vec<f32>, Vec<f32>),
    merger_fc2: (Vec<f32>, Vec<f32>),
}

impl std::fmt::Debug for ReferenceVision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReferenceVision").finish_non_exhaustive()
    }
}

struct RefBlock {
    norm1: (Vec<f32>, Vec<f32>),
    qkv: (Vec<f32>, Vec<f32>),
    proj: (Vec<f32>, Vec<f32>),
    norm2: (Vec<f32>, Vec<f32>),
    fc1: (Vec<f32>, Vec<f32>),
    fc2: (Vec<f32>, Vec<f32>),
}

fn linear(x: &[f32], (w, b): &(Vec<f32>, Vec<f32>), rows: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = ops::matmul_t(x, w, rows, n, k);
    for row in y.chunks_mut(n) {
        ops::add_in_place(row, b);
    }
    y
}

impl ReferenceVision {
    pub fn load(dir: &std::path::Path) -> Result<Self> {
        let config =
            VisionConfig::from_dir(dir)?.ok_or_else(|| Error::Format("no vision tower".into()))?;
        let ckpt = Checkpoint::open(dir)?;
        let t = |name: &str| ckpt.f32(&format!("{PREFIX}{name}"));
        let wb = |name: &str| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((t(&format!("{name}.weight"))?, t(&format!("{name}.bias"))?))
        };
        let blocks = (0..config.depth)
            .map(|i| -> Result<RefBlock> {
                let p = |s: &str| format!("blocks.{i}.{s}");
                Ok(RefBlock {
                    norm1: wb(&p("norm1"))?,
                    qkv: wb(&p("attn.qkv"))?,
                    proj: wb(&p("attn.proj"))?,
                    norm2: wb(&p("norm2"))?,
                    fc1: wb(&p("mlp.linear_fc1"))?,
                    fc2: wb(&p("mlp.linear_fc2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch_embed: wb("patch_embed.proj")?,
            pos_table: t("pos_embed.weight")?,
            blocks,
            merger_norm: wb("merger.norm")?,
            merger_fc1: wb("merger.linear_fc1")?,
            merger_fc2: wb("merger.linear_fc2")?,
            config,
        })
    }

    pub fn encode(&self, input: &VisionInput) -> Result<Vec<f32>> {
        let c = &self.config;
        let n = input.patches_len();
        let (h, heads, d) = (c.hidden, c.heads, c.head_dim());
        let mut x = linear(&input.patches, &self.patch_embed, n, h, c.patch_len());
        ops::add_in_place(
            &mut x,
            &position_embeddings(&self.pos_table, h, input.grid, c.merge),
        );
        let table = rotary_table(input.grid, c.merge, d);
        let half = d / 2;
        for b in &self.blocks {
            let xn = ops::layernorm(&x, &b.norm1.0, &b.norm1.1, h, NORM_EPS);
            let qkv = linear(&xn, &b.qkv, n, 3 * h, h);
            let mut q = Vec::with_capacity(n * h);
            let mut k = Vec::with_capacity(n * h);
            let mut v = Vec::with_capacity(n * h);
            for row in qkv.chunks(3 * h) {
                q.extend_from_slice(&row[..h]);
                k.extend_from_slice(&row[h..2 * h]);
                v.extend_from_slice(&row[2 * h..]);
            }
            for t in [&mut q, &mut k] {
                for (r, row) in t.chunks_mut(h).enumerate() {
                    for head in row.chunks_mut(d) {
                        for i in 0..half {
                            let (cs, sn) =
                                (table[(r * half + i) * 2], table[(r * half + i) * 2 + 1]);
                            let (x0, x1) = (head[i], head[i + half]);
                            head[i] = x0 * cs - x1 * sn;
                            head[i + half] = x1 * cs + x0 * sn;
                        }
                    }
                }
            }
            let attn = ops::attention_bidirectional(
                &q,
                &k,
                &v,
                n,
                heads,
                heads,
                d,
                n,
                1.0 / (d as f32).sqrt(),
            );
            ops::add_in_place(&mut x, &linear(&attn, &b.proj, n, h, h));
            let xn = ops::layernorm(&x, &b.norm2.0, &b.norm2.1, h, NORM_EPS);
            let mut a = linear(&xn, &b.fc1, n, c.intermediate, h);
            for v in &mut a {
                *v = ops::gelu_tanh(*v);
            }
            ops::add_in_place(&mut x, &linear(&a, &b.fc2, n, h, c.intermediate));
        }
        let merged = h * c.merge * c.merge;
        let rows = n / (c.merge * c.merge);
        let xn = ops::layernorm(&x, &self.merger_norm.0, &self.merger_norm.1, h, NORM_EPS);
        let mut m = linear(&xn, &self.merger_fc1, rows, merged, merged);
        for v in &mut m {
            *v = ops::gelu(*v);
        }
        Ok(linear(&m, &self.merger_fc2, rows, c.out_hidden, merged))
    }
}
