---
title: "API: reference"
parent: bellows-model
nav_order: 8
---

`bellows_model::reference` (`src/reference.rs`): the dense decoder on the CPU, in f32, straight from the checkpoint. Slow; it exists to check the GPU path (same weights, same op order, so results agree to float rounding). It covers the Llama/Qwen family, biases, Qwen3-MoE and the Qwen3.5 hybrid: gated attention with partial rotary embeddings and gated `DeltaNet` linear attention, run token by token as HF's recurrent form does. How the tests use it is in [Testing](testing.md#the-cpu-reference).

## `ReferenceModel`

```rust
pub struct ReferenceModel {
    pub config: ModelConfig,
    // private: f32 embeddings, lm_head, final norm, layers
}
impl fmt::Debug for ReferenceModel;   // layers, ..
```

### `ReferenceModel::load`

```rust
pub fn load(dir: &std::path::Path) -> Result<Self>
```

Reads the config (`ModelConfig::from_dir`, `check_dense`) and every tensor the forward pass needs as f32 through [`Checkpoint::f32`](api-safetensors.md#checkpointf32): float8 and int4 weights are dequantized, GGUF tensors decoded with their transforms. Norm weights get the `+ 1` of Qwen3.5 (`norm_plus_one`) added here. Tensor names are those of [`DenseModel::load`](api-dense.md#densemodelload), with the same prefix detection. No shape checks beyond what the ops assume, and no memory check: the whole model is held in host memory as f32 (4 bytes per weight).

### `ReferenceModel::forward`

```rust
pub fn forward(&self, tokens: &[u32]) -> Result<ReferenceOutput>
```

Runs `tokens` from position 0 (no cache) and returns the last token's results. Same as `forward_with(tokens, &[], None)`.

### `ReferenceModel::forward_with`

```rust
pub fn forward_with(
    &self,
    tokens: &[u32],
    embeds: &[(usize, Vec<f32>)],
    positions: Option<&[[u32; 3]]>,
) -> Result<ReferenceOutput>
```

`forward` with input embeddings replacing those of some tokens (`(first token, n * hidden values)`, e.g. from [`ReferenceVision::encode`](api-vision.md#referencevisionencode)) and multimodal (t, h, w) rotary positions (a table from [`mrope_table`](api-vision.md#mrope_table) with `mrope_section`, or `[rotary_dim / 2, 0, 0]` when the config has none). Without `positions` the rotary table is `rope_table_scaled` with the config's `rope_scaling`.

Errors: `Format("no tokens")` for an empty input. Out-of-vocabulary tokens and embeddings that run past the input panic on slicing.

Details that match HF transformers: MoE top-k ties go to the lower expert index (as `torch.topk`); softplus uses torch's threshold of 20; the `DeltaNet` causal convolution starts from zeros; q and k are L2-normalised (epsilon `1e-6`) and q scaled by `1 / sqrt(k_dim)` before the delta rule; the gated RMS norm uses `rms_eps`. Value head `vh` uses key head `vh / (v_heads / k_heads)`; with [`LinearAttention::tiled`](api-config.md#linearattention) (GGUF) value head `vh` uses key head `vh % k_heads`, as the GPU kernel does. *Unverified:* no test runs the reference on a tiled GGUF file.

## `ReferenceOutput`

```rust
#[derive(Debug, Clone)]
pub struct ReferenceOutput {
    pub hidden: Vec<f32>,   // hidden state after the final norm (hidden values)
    pub logits: Vec<f32>,   // vocab values
}
```

Last-token results of a reference forward pass.

```rust
use bellows_model::reference::ReferenceModel;

let reference = ReferenceModel::load(&dir)?;
let want = reference.forward(&[785, 6722, 315, 9625, 374, 12095, 13])?;
let next = bellows_core::ops::argmax(&want.logits);
# Ok::<(), bellows_model::Error>(())
```
