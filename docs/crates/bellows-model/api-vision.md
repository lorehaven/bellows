---
title: "API: vision"
parent: bellows-model
nav_order: 10
---

`bellows_model::vision` (`src/vision.rs`): the Qwen3.5 / Qwen3-VL vision encoder: image preprocessing, the vision transformer on the GPU (and on the CPU as a reference), and the 3D rotary positions of a prompt with images.

Preprocessing follows HF's `Qwen2VLImageProcessorFast`: RGBA is composited onto white, the image is resized (antialiased bicubic, as PIL and torchvision) to sides that are multiples of `patch * merge` within the pixel budget, scaled with the configured mean and std (0.5 and 0.5 give `[-1, 1]`), repeated as `temporal` frames and cut into patches, ordered so each 2x2 group the merger joins is consecutive. A patch is `[channel, frame, y, x]`, the layout of the patch-embedding conv.

The tower: `patch embed (+ bilinearly interpolated learned positions) -> blocks of layernorm -> qkv -> 2D rotary -> bidirectional attention within the image -> proj (+=) -> layernorm -> fc1 -> GELU (tanh) -> fc2 (+=) -> merger: layernorm -> 2x2 patches joined -> fc1 -> GELU -> fc2`, giving one embedding of the text model's width per merged patch. Layer norms use epsilon `1e-6`.

In the prompt, an image is `<|vision_start|>` + one `<|image_pad|>` per merged patch + `<|vision_end|>`; the pads' embeddings are replaced by the tower's output, and positions become (t, h, w) triples ([`mrope_positions`](#mrope_positions)). Expanding the single `<|image_pad|>` a chat template writes into the right count is the server's job.

## `VisionConfig`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub depth: usize,          // vision_config.depth (required)
    pub hidden: usize,         // vision_config.hidden_size (required)
    pub heads: usize,          // vision_config.num_heads (required)
    pub intermediate: usize,   // vision_config.intermediate_size (required)
    pub out_hidden: usize,     // vision_config.out_hidden_size (required): the text model's hidden size
    pub patch: usize,          // vision_config.patch_size (required)
    pub temporal: usize,       // vision_config.temporal_patch_size, default 2
    pub merge: usize,          // vision_config.spatial_merge_size, default 2
    pub channels: usize,       // vision_config.in_channels, default 3
    pub positions: usize,      // vision_config.num_position_embeddings (required): a square grid
    pub image_token: u32,      // image_token_id (top level, required)
    pub vision_start: u32,     // vision_start_token_id (top level, required)
    pub vision_end: u32,       // vision_end_token_id (top level, required)
    pub mean: [f32; 3],        // preprocessor_config.json image_mean, default 0.5 each
    pub std: [f32; 3],         // preprocessor_config.json image_std, default 0.5 each
    pub min_pixels: u64,       // size.shortest_edge, else min_pixels, default 56 * 56 = 3136
    pub max_pixels: u64,       // size.longest_edge, else max_pixels, default 28 * 28 * 1280 = 1 003 520
}
```

Vision tower and image preprocessing settings (`config.json` `vision_config` and `preprocessor_config.json`). The fields are public; the server builds values by hand in its tests.

### `VisionConfig::from_dir`

```rust
pub fn from_dir(dir: &std::path::Path) -> Result<Option<Self>>
```

`Ok(None)` for a checkpoint without a vision tower: no `config.json` or no `vision_config` object. A missing `preprocessor_config.json` gives the defaults. Errors: `Io("{path}: {e}")` when either file exists but cannot be read; `Format("{file}: {e}")` for unparsable JSON; `Unsupported("vision activation {act}")` when `vision_config.hidden_act` is not `gelu_pytorch_tanh` (the default); `Unsupported("deepstack vision features")` when `deepstack_visual_indexes` is a non-empty array; `Format("vision_config has no {k}")`, `Format("config.json has no {k}")`.

### `VisionConfig::patch_len`

```rust
pub fn patch_len(&self) -> usize   // channels * temporal * patch * patch
```

Values per patch (1536 for Qwen3.5-0.8B: 3 * 2 * 16 * 16).

## `VisionInput`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct VisionInput {
    pub patches: Vec<f32>,   // [n, patch_len]
    pub grid: [u32; 3],      // (t, h, w) grid of patches
}
```

A preprocessed image: patches over a (t, h, w) grid. [`preprocess`](#preprocess) always gives `t = 1`.

### `VisionInput::patches_len`

```rust
pub fn patches_len(&self) -> usize   // t * h * w: rows of the tower
```

### `VisionInput::tokens`

```rust
pub fn tokens(&self, merge: usize) -> usize   // patches_len / (merge * merge)
```

Embeddings the image becomes, one `<|image_pad|>` token each.

## `smart_resize`

```rust
pub fn smart_resize(height: u32, width: u32, factor: u32, min_pixels: u64, max_pixels: u64) -> Result<(u32, u32)>
```

HF's `smart_resize`: sides rounded to multiples of `factor` (ties to even, as Python's `round`, at least `factor`), then, when the area is over `max_pixels`, both sides scaled by `sqrt(h * w / max_pixels)` and floored to multiples of `factor`; when under `min_pixels`, scaled up and ceiled. Returns `(height, width)`. `Format("image of {width}x{height}: aspect ratio over 200")` for a zero side or an aspect ratio above 200.

```rust
use bellows_model::vision::smart_resize;
assert_eq!(smart_resize(1000, 700, 32, 65_536, 16_777_216)?, (992, 704));
assert_eq!(smart_resize(100, 150, 32, 65_536, 16_777_216)?, (224, 320));    // raised to the minimum
assert_eq!(smart_resize(4000, 3000, 32, 65_536, 1_048_576)?, (1152, 864));  // lowered to the maximum
# Ok::<(), bellows_model::Error>(())
```

(From `tests/vision.rs`.)

## `preprocess`

```rust
pub fn preprocess(rgba: &[u8], width: u32, height: u32, c: &VisionConfig) -> Result<VisionInput>
```

Preprocesses straight-alpha RGBA pixels (`width * height * 4` bytes, e.g. `quench-image`'s `decode` output) for the tower: composite onto white (`(c * a + 255 * (255 - a) + 127) / 255`), `smart_resize` with factor `patch * merge`, a horizontal then a vertical resampling pass with PIL's antialiased bicubic kernel (`a = -0.5`, each pass rounded and clamped to 8 bits), `(v / 255 - mean) / std`, the image repeated `temporal` times, patches in merge-group order. Errors: `Format("{n} bytes for a {width}x{height} RGBA image")`; `Unsupported("{channels} image channels")` unless `channels` is 3; `smart_resize` errors.

## `mrope_positions`

```rust
pub fn mrope_positions(tokens: &[u32], image_token: u32, grids: &[[u32; 3]], merge: usize) -> Result<(Vec<[u32; 3]>, i64)>
```

3D (t, h, w) rotary positions of a prompt (HF's `get_rope_index`): text tokens advance all three by one; each run of `image_token` takes the next grid of `grids`, its tokens at `(p, p + row, p + column)` of the merged grid (`h / merge` by `w / merge`), and moves `p` on by the larger merged side. Returns the positions (one per token) and `delta`, the offset of what follows: position = token index + `delta`. Errors: `Format("more images in the prompt than given")`, `Format("an image needs {n} placeholder tokens")`, `Format("fewer images in the prompt than given")`.

## `mrope_table`

```rust
pub fn mrope_table(positions: &[[u32; 3]], rot: usize, theta: f64, section: [usize; 3]) -> Vec<f32>
```

The rotary table of rows with (t, h, w) positions, interleaved as Qwen3.5: frequency pair `i` (of `rot / 2`, inverse frequency `theta^(-2i / rot)`) turns by h when `i % 3 == 1` and `i < 3 * section[1]`, by w when `i % 3 == 2` and `i < 3 * section[2]`, else by t. Row `r` holds `rot / 2` (cos, sin) pairs. `DenseModel::forward` builds it per batch when `Batch::rope3` is set. RoPE scaling is not applied.

## `ImagePrompt`

```rust
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImagePrompt {
    pub embeds: Vec<(usize, Vec<f32>)>,   // (first placeholder token, tokens * hidden values) per image
    pub positions: Vec<[u32; 3]>,         // the prompt's (t, h, w) positions, or empty
    pub delta: i64,                       // position = token index + delta after the prompt
}
```

What a prompt's images become for the text model, from [`DenseModel::prepare_images`](api-dense.md#densemodelprepare_images).

### `ImagePrompt::position`

```rust
pub fn position(&self, p: usize) -> [u32; 3]
```

Rotary position of token `p` of the sequence: `positions[p]` inside the prompt, else `max(p + delta, 0)` on all three axes (generated tokens).

## `VisionTower`

```rust
pub struct VisionTower {
    pub config: VisionConfig,
    // private: context, weights (in their checkpoint format), learned position table on the host
}
impl fmt::Debug for VisionTower;
```

The vision tower on the GPU. `DenseModel::load` loads it; it can also be loaded on its own (as `tests/vision.rs` does).

### `VisionTower::load`

```rust
pub fn load(ctx: &Context, ckpt: &Checkpoint, config: VisionConfig) -> Result<Self>
```

Reads `model.visual.*`: `patch_embed.proj` (the conv weight reshaped to `[hidden, patch_len]`), `pos_embed.weight` (`positions * hidden` values, kept on the host), per block `norm1`, `attn.qkv`, `attn.proj`, `norm2`, `mlp.linear_fc1`, `mlp.linear_fc2`, and `merger.norm`, `merger.linear_fc1`, `merger.linear_fc2`. Linear weights keep their checkpoint format (bf16, float8, int4); biases are optional. Errors: `Format("{name}: shape {shape:?}, expected {n} x {k}")`, `Format("{name}: bias of the wrong size")`, `Format("{name}: norm of the wrong size")`, `Format("pos_embed of the wrong size")`, checkpoint errors, `Gpu`. No memory check of its own.

### `VisionTower::encode`

```rust
pub fn encode(&self, kernels: &Kernels, input: &VisionInput) -> Result<Vec<f32>>
```

The image's embeddings, `[tokens, out_hidden]`. Allocates its activations, a scratch paged K/V cache (blocks of 16 rows) and a readback buffer per call (unlike the text model, which allocates nothing per pass), records the whole tower into one submission and waits. Errors: `Format("image input of grid {grid:?} and {n} values")` when the grid is empty, not a whole number of merge groups, does not match `patches.len()`, or has `t != 1`; `Unsupported("vision head dim {d}")` when the device has no flash-attention build for the head dim; `Gpu`.

## `ReferenceVision`

```rust
pub struct ReferenceVision {
    pub config: VisionConfig,
    // private: f32 weights
}
impl fmt::Debug for ReferenceVision;
```

The tower on the CPU in f32 (tests).

### `ReferenceVision::load`

```rust
pub fn load(dir: &std::path::Path) -> Result<Self>
```

`Format("no vision tower")` when `VisionConfig::from_dir` gives `None`; checkpoint errors. Every tower tensor needs its bias here (the GPU loader accepts missing biases).

### `ReferenceVision::encode`

```rust
pub fn encode(&self, input: &VisionInput) -> Result<Vec<f32>>
```

The same computation as `VisionTower::encode`, in f32. No input checks (a malformed input panics on slicing).
