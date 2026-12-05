---
title: Configuration
parent: bellows-model
nav_order: 12
---

The crate has no feature flags and reads no configuration file of its own. It is configured by [`ModelOptions`](#modeloptions) (passed to `DenseModel::load` and `EncoderModel::load`), by the model's own files, and by three environment variables in [`resolve`](api.md#resolve).

## `ModelOptions`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct ModelOptions {
    pub max_model_len: u32,
    pub max_batch_tokens: u32,
    pub max_seqs: u32,
    pub block_size: u32,
    pub gpu_memory_utilization: f32,
    pub kv_blocks: Option<u32>,
    pub kv: KvFormat,
    pub vision: bool,
    pub reserve_bytes: u64,
    pub fp8_activations: bool,
    pub draft_rows: u32,
    pub draft_seqs: u32,
    pub mtp: bool,
}
```

| Field | Default | Meaning | Checked range | `bellows serve` flag |
|---|---|---|---|---|
| `max_model_len` | 4096 | Longest sequence (prompt + output). Sizes the rotary table, block tables (`ceil(max_model_len / block_size)` blocks per sequence) and the one-sequence KV minimum. | `> 0` (dense); encoders cap it at `max_positions - position_offset` | `--max-model-len` (default there: the model's `max_position_embeddings`) |
| `max_batch_tokens` | 2048 | Most rows (tokens) in one forward pass. Sizes every per-row workspace buffer. | `> 0` (dense); encoders raise it to `max_model_len` | `--max-num-batched-tokens` (default 2048; raised to `max_model_len` for embedding models) |
| `max_seqs` | 64 | Most sequences in one forward pass; also the number of recurrent state slots and the most `Logits` outputs per pass. | `> 0` (dense) | `--max-num-seqs` (default 256) |
| `block_size` | 16 | Tokens per KV block. | `> 0` (dense) | `--block-size` (default 16) |
| `gpu_memory_utilization` | 0.9 | Share of the device-local heap that weights + activations + KV cache may take (vLLM's meaning). | not checked: values above 1.0 let the cap exceed the heap; values at or below 0 give a cap of 0 bytes, so the weights-fit check fails | `--gpu-memory-utilization` (default 0.9) |
| `kv_blocks` | `None` | Exact number of KV blocks instead of deriving it from the memory budget. Checked against the device room and `max_storage_buffer_range` like a derived count (an error, not a silent over-allocation); must still be at least `ceil(max_model_len / block_size)` for decoders. Encoders: blocks per layer (default `ceil(max_batch_tokens / block_size) + max_seqs`). | decoders: `>= ceil(max_model_len / block_size)` | `--num-gpu-blocks-override` |
| `kv` | `KvFormat::F16` | Element type of the KV cache: `F16` (2 bytes) or `Fp8` (1 byte, e4m3, scale 1). | encoders: `F16` only | `--kv-cache-dtype` (`auto`, `fp8`, `fp8_e4m3`) |
| `vision` | `true` | Load the vision tower when the checkpoint has one (images in prompts). | | `--limit-mm-per-prompt` (`image=0` turns it off) |
| `reserve_bytes` | `1 << 30` (1 GiB) | Device memory left free for other processes (the desktop, other models), where the driver reports what they hold (`VK_EXT_memory_budget`). Ignored when the driver has no live budget. | | `--gpu-memory-reserve` (GiB, default 1) |
| `fp8_activations` | `true` | FP8 weights scaled per output channel or per tensor: quantize the activations to e4m3 row by row and multiply on the float8 matrix units, on devices that have them (RDNA4), as vLLM does for FP8-dynamic checkpoints. Off (or no float8 matrices, or no such weights): those weights go through the f16 GEMM with unquantized activations. `BELLOWS_FP8_ACT=0` in the environment turns it off whatever this says. See [Memory](memory.md#workspace) for the scratch it takes. | | none (`serve` sets `true`; `BELLOWS_FP8_ACT=0`) |
| `draft_rows` | 0 | Speculative decoding: draft rows one sequence may add to a pass. Raises the logits rows of a pass by `draft_rows * min(draft_seqs, max_seqs)`; recurrent models keep a state snapshot per draft row of each drafting sequence (see [Memory](memory.md#recurrent-state)). | | `num_speculative_tokens` of `--speculative-config` |
| `draft_seqs` | 0 | Sequences per pass that may have draft rows (draft areas). | | `max_draft_seqs` of `--speculative-config` (default 1 for recurrent models, else 4) |
| `mtp` | `false` | Load the checkpoint's multi-token-prediction head (`mtp.*`, GGUF `blk.<n>.nextn.*` and the block's layer) when it has one, for [`mtp_draft`](api-dense.md#densemodelmtp_draft): its projection, norms and one full attention layer (with a KV cache like the other attention layers', so the KV blocks shrink a little). Without a head in the checkpoint nothing is loaded ([`has_mtp`](api-dense.md#densemodelhas_mtp) says which). | mixture-of-experts models: `Unsupported` | `"method": "mtp"` of `--speculative-config` |

`DenseModel::load` refuses zero `block_size`, `max_batch_tokens`, `max_seqs` or `max_model_len` with `Error::Format("bad options {options:?}")`. `EncoderModel::load` does not check them. The flag column is the mapping in `crates/bellows/src/main.rs` (`serve`); `bench`, `embed` and `generate` set fewer fields (for example `generate` uses `max_seqs: 1`). How the fields turn into allocations is in [Memory](memory.md).

```rust
use bellows_model::dense::{KvFormat, ModelOptions};

// A 32 k context, fp8 KV cache, no vision tower, 2 GiB left for the desktop.
let options = ModelOptions {
    max_model_len: 32_768,
    max_seqs: 16,
    kv: KvFormat::Fp8,
    vision: false,
    reserve_bytes: 2 << 30,
    ..ModelOptions::default()
};
```

## Files read

| File | Read by | What |
|---|---|---|
| `config.json` | `ModelConfig::from_dir`, `EncoderConfig::from_dir`, `VisionConfig::from_dir`, `is_encoder`, `resolve` (existence) | the architecture ([Architectures](architectures.md)) |
| `preprocessor_config.json` | `VisionConfig::from_dir` | `image_mean`, `image_std`, `size.shortest_edge` / `min_pixels`, `size.longest_edge` / `max_pixels` |
| `model.safetensors` or `model.safetensors.index.json` + shards | `Checkpoint::open` | tensors ([Formats](formats.md)) |
| `<name>.gguf` (+ `-NNNNN-of-NNNNN` shards) | `Gguf::open` via `Checkpoint::open`, `ModelConfig::from_dir` | metadata, tensors, tokenizer, chat template |
| `refs/main`, `snapshots/*` in the HF cache | `resolve` | the snapshot directory |

`tokenizer.json`, `generation_config.json` and chat templates of model directories are read by other crates (bellows-tokenizer, bellows-chat, the binary), not here. `quantization_config` in `config.json` is not read: quantized weights are recognised by their tensors (see [Formats](formats.md#quantized-linear-weights)).

## Environment variables

| Variable | Read by | Effect |
|---|---|---|
| `HF_HUB_CACHE` | `resolve` | HF cache directory (first choice). |
| `HF_HOME` | `resolve` | `$HF_HOME/hub` when `HF_HUB_CACHE` is unset. |
| `HOME` | `resolve` | `$HOME/.cache/huggingface/hub` when neither is set. |

Indirectly, through [bellows-vk](../bellows-vk/index.md): `BELLOWS_DEVICE` (device index when the caller passes none) and `BELLOWS_VULKAN_LIBRARY` (path of the Vulkan loader). Test-only variables are in [Testing](testing.md#environment-variables).
