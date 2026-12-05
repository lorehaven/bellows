---
title: Memory
parent: bellows-model
nav_order: 16
---

How `DenseModel::load` and `EncoderModel::load` size device memory, and how a forward pass uses it. All device memory is allocated at load time; `DenseModel::forward` allocates nothing. The vision tower's `encode` does allocate per image (its scratch scales with the image, up to the preprocessor's `max_pixels`); it first compares the bytes it needs with the free memory the driver reports and refuses the image (`an image of N patches needs X GiB of scratch, only Y GiB is free`) rather than fail midway. Without a live budget there is no check. Code: `src/dense.rs` (`device_room`, `check_weights_fit`, `DenseModel::load`, `Weight`, `forward`).

Terms: *device-local* memory is VRAM. `Context::allocated_bytes()` counts the device-local buffers this `Context` holds (host-visible upload and readback buffers are not counted). `device_local_bytes` is the size of the device-local heap. The *live budget* is `VK_EXT_memory_budget` as [bellows-vk](../bellows-vk/index.md) reports it: `heap`, `budget` (what this process may hold in total, other processes' use already subtracted) and `usage` (what this process holds now); `available = budget - usage`.

## The device room (`device_room`)

Every memory decision asks one question: how many bytes may the model still allocate? `device_room(ctx, options, what)`:

1. `cap = device_local_bytes * gpu_memory_utilization` (truncated to bytes); `used = ctx.allocated_bytes()`.
2. If `used > cap`: `Format("{what} takes {used:.2} GiB, more than the {cap:.2} GiB budget (--gpu-memory-utilization)")`.
3. `cap_room = cap - used`. Without a live budget, the room is `cap_room`.
4. With a live budget: if `available < reserve_bytes`, `Format("{what}: only {available:.2} GiB of device memory is free ({others:.2} GiB held by other processes, {usage:.2} GiB by bellows), less than the {reserve:.2} GiB reserve (--gpu-memory-reserve)")`, where `others = heap - budget`. Otherwise the room is `min(available - reserve_bytes, cap_room)`.

So the model never takes more than `gpu_memory_utilization` of the heap, and, on drivers with the extension (RADV has it), never leaves less than `reserve_bytes` free for other processes, counting what they hold at load time. Memory other processes take after loading is not watched.

## Before loading (`check_weights_fit`)

Right after the checkpoint headers are read and before any weight is uploaded: `need = Checkpoint::file_bytes()` (the total size of the checkpoint's files) against `device_room(..., "loading")`. When `need > room`: `Format("the checkpoint is {need:.2} GiB but only {room:.2} GiB of device memory may be used (--gpu-memory-utilization, --gpu-memory-reserve and other processes' use)")`. This refuses a model that cannot fit rather than letting allocations push other processes' memory out of VRAM. Both `DenseModel::load` and `EncoderModel::load` run it.

The file size is a good estimate, not an exact bound, of the weights' device size: f32 tensors shrink (uploaded as bf16), but GGUF blocks grow to their slots (`Q8_0` 34 -> 36 bytes, `Q6_K` 210 -> 212, `IQ3_XXS` 98 -> 100, `IQ2_XXS` 66 -> 68, `Q4_0`/`IQ4_NL` 18 -> 20, `Q5_0` 22 -> 24) and a quantized GGUF token embedding is expanded to bf16 (2.5 GB for the 27B in the project's notes). The later checks catch what this one misses.

## Load order and what is allocated

1. Weights, layer by layer, in their stored format (see [Formats](formats.md#on-the-device)); norms and embeddings bf16; `DeltaNet` small tensors f32; then the token embedding, `lm_head` (untied only), the final norm, and the rotary table (`max_model_len * rotary_dim` f32 values).
2. The vision tower's weights, when loaded.
3. The workspace (below).
4. The recurrent-state check and buffers (hybrid models only).
5. The KV pool, from what is left.

Each workspace buffer is checked against `device_room(..., "the weights and workspace")` before it is allocated, device buffers first; one that does not fit is refused with "the workspace for --max-num-batched-tokens {rows} and --max-num-seqs {seqs} does not fit after the weights (a {X} GiB buffer, {Y} GiB left); lower them". Without the check, RADV places an oversized buffer in system memory instead of failing: a test with 50,000,000 rows filled lorien's RAM until the kernel's OOM killer ended desktop programs. The rotary table, workspace and states are sized from `ModelOptions`, so lowering `max_batch_tokens`, `max_seqs` or `max_model_len` leaves more for the KV pool.

## Workspace

Activations and per-batch inputs, sized for the largest batch (`rows = max_batch_tokens`, `seqs = max_seqs`) and reused by every pass. Sizes in 4-byte values; `h` hidden, `qd = heads * head_dim`, `qkv_w = (heads + 2 * kv_heads + gate) * head_dim` (`gate = heads` with an output gate), `inter` the larger of the dense and the shared expert's intermediate sizes; buffers of features a model lacks get 1 value per row instead.

| Buffer | Memory | Size (values) |
|---|---|---|
| ids, positions, slots, out_rows, attention row map, rope row ids | upload | `rows` each |
| info | upload | `2 * rows` |
| conv_info | upload | `3 * rows` |
| attention blocks | upload | `4 * rows` |
| block tables | upload | `seqs * ceil(max_model_len / block_size)` |
| per-sequence runs | upload | `4 * seqs` |
| per-row rotary table | upload | `rows * rotary_dim` |
| injected embeddings | upload | `rows * h` |
| h, xn, gathered | device | `rows * h` each |
| q, attn | device | `rows * qd` each |
| qkv | device | `rows * qkv_w` |
| gate_up | device | `rows * 2 * inter` |
| act | device | `rows * inter` |
| `DeltaNet`: proj, conv, delta | device | `rows * (conv_dim + v_heads * v_dim + 2 * v_heads)`, `rows * conv_dim`, `rows * v_heads * v_dim` |
| MoE: router, top-k weights, lists, counts | device | `rows * experts`, `rows * top_k`, `rows * experts`, `experts` |
| shared expert gate logits | device | `rows` (the shared expert's activations use gate_up and act) |
| MoE: pair activations | device | `rows * top_k * 2 * moe_inter`, `rows * top_k * moe_inter`, `rows * top_k * h` |
| logits | device | `min(seqs, rows) * vocab` (one row per sequence, never more than the batch's rows) |
| attention scratch | device | `attention_scratch_bytes(heads, head_dim)` bytes (split-attention partial softmax states) |
| logits copy, hidden copy | readback | `min(seqs, rows) * vocab`, `rows * h` |
| MTP head (with [`mtp`](configuration.md#modeloptions) and a head): kept hidden states, stacked and interleaved inputs | device | `rows * h`, `2 * rows * h`, `2 * rows * h` |
| MTP head: kept-row and interleave indexes | upload | `rows`, `2 * rows` |
| MTP head: picks and their copy | device, readback | `2 * logits rows` each |

With `fp8_activations` on, a device with float8 matrices (`Kernels::has_fp8_act`) and at least one weight that can take the float8 GEMM (a single FP8 part with per-channel or per-tensor scales, `Weight::fp8_act_k`), two more device buffers hold the quantized activations: `fp8_act_rows(rows) * k_max` bytes and `fp8_act_rows(rows)` floats, `fp8_act_rows` rounding up to a multiple of 256 and `k_max` the largest such weight's input size. Qwen3.5-9B-FP8-dynamic with 8192 rows: 8192 * 12288 bytes = 96 MiB. They are allocated with the rest of the workspace, so they come out of the KV pool.

Example, Qwen3.5-0.8B with the defaults (2048 rows): `qkv_w = (8 + 4 + 8) * 256 = 5120`, so the qkv buffer alone is 2048 * 5120 * 4 bytes = 40 MiB; the `DeltaNet` projection buffer is 2048 * (6144 + 2048 + 32) * 4 bytes = 64.25 MiB. *Unverified:* computed from the code and the model's `config.json`, not measured.

## Recurrent state

Hybrid models keep, per linear-attention layer and per state slot, an f32 conv state `[kernel - 1, conv_dim]` and an f32 delta-rule state `[v_heads, k_dim, v_dim]`. There are `slots = max_seqs + draft_rows * min(draft_seqs, max_seqs)` slots: one per sequence, then the snapshots speculative passes keep for [`rewind`](api-dense.md#densemodelrewind) (`max_seqs + d * draft_rows + row` is draft area `d`'s state after row `row`):

```text
per_seq    = 4 * linear_layers * ((conv_kernel - 1) * conv_dim + v_heads * k_dim * v_dim)   bytes
one_seq_kv = ceil(max_model_len / block_size) * block_size * kv_heads * head_dim * kv_bytes * 2 * attention_layers
```

Before allocating them, `load` takes `room = device_room(..., "the weights and workspace")` and refuses when `slots * per_seq + one_seq_kv > room` (the states must leave room for at least one sequence's KV cache):

```text
the recurrent state of {max_seqs} sequences[ and {k} draft snapshots] takes {X} GiB ({per_seq} MiB each) but {room} GiB is left after the weights; use --max-num-seqs {n} or less
```

with `n = min((room - one_seq_kv) / per_seq - snapshots, max_seqs - 1)`; when not even one slot fits the advice is `lower --max-model-len or raise --gpu-memory-utilization`. Example, Qwen3.5-0.8B (18 linear layers, `conv_dim` 6144, 16 value heads of 128 x 128): `per_seq = 4 * 18 * (3 * 6144 + 16 * 128 * 128) = 20 201 472` bytes, 19.3 MiB, so the default 64 slots take 1.2 GiB. The project's notes give 9.4 GiB for 64 sequences of the 27B, which is why `--max-num-seqs` matters for these models. The engine hands a slot to a sequence on admission ([bellows-engine](../bellows-engine/index.md)). Speculative decoding on the 27B with the default 4 draft tokens for 1 sequence adds 4 snapshots, about 0.57 GiB, taken from the KV pool.

## KV cache

Per attention layer two buffers, K and V, each a pool of `num_blocks` blocks of `block_size` tokens:

```text
block_bytes_per_buffer = block_size * kv_heads * head_dim * kv_bytes      (kv_bytes: 2 for F16, 1 for Fp8)
block_bytes            = block_bytes_per_buffer * 2 * max(attention_layers, 1)      (attention_layers counts a loaded MTP head's layer)
num_blocks             = kv_blocks, or min(room / block_bytes, max_storage_buffer_range / block_bytes_per_buffer)
```

where `room = device_room(..., "the weights and workspace")` after the workspace and states are allocated. The second bound keeps each pool buffer within the device's `maxStorageBufferRange` (one descriptor binding). Then `num_blocks < ceil(max_model_len / block_size)` is refused: `{num_blocks} KV blocks cannot hold one sequence of max_model_len {len}; lower --max-model-len or raise --gpu-memory-utilization`. Every KV slot of token `p` of a sequence with table `t` is `t[p / block_size] * block_size + p % block_size`.

With `kv_blocks: Some(n)` the count is used as given but checked against the same two bounds: more blocks than one buffer holds is `{n} KV blocks exceed the device's largest buffer (...)`, more than the room is `{n} KV blocks need X GiB, more than the Y GiB left`. Example, Qwen3.5-0.8B with the f16 cache and blocks of 16: `16 * 2 * 256 * 2 = 16 KiB` per block per buffer, 192 KiB per block over its 6 attention layers, 48 MiB for one 4096-token sequence.

Encoders size their pool differently: one full batch (`ceil(max_batch_tokens / block_size) + max_seqs` blocks, or `kv_blocks`), f16 only. Before the layers are allocated, the pool must fit one buffer and `2 * pool * layers + file_bytes` must fit `device_room(..., "the encoder")`; after loading, `device_room` is called once more and fails the load if the budget is exceeded or the reserve is not free.

## Mixed-format fused weights

The loader fuses projections that read the same input into one weight: q|k|v (and Qwen3.5's gates), gate|up, `DeltaNet`'s qkv|z|b|a, and all experts of an MoE layer. For safetensors this is one buffer (`Linear::stack`: bf16 with bf16, float8 with float8 of compatible blocks, int4 with int4; mixing bf16 with a quantized part is refused). A GGUF file picks a type per tensor, so the parts of one fused projection may have different types (for example `attn_q` in Q4_K and `attn_v` in Q6_K). `Linear::stack_runs` stacks consecutive parts of one type and the loader uploads each run as a separate part of one internal `Weight`:

```text
Weight { data, scales, format, bias, rows, more: Vec<Weight> }   // first part, then the others in order
```

`Weight::matmul` runs one `Kernels::matmul` when there is one part, else one `Kernels::matmul_strided` per part, each writing its `rows` output columns at column offset `col` of the shared output (row stride `n`), and checks that the parts add up to `n` columns. Biases are split along the same rows. The extra cost is one kernel dispatch per extra run.

The MoE kernels take a single-part weight (`Weight::get`, which only `debug_assert!`s one part). A GGUF MoE layer whose expert gate and up tensors have different types gives a multi-part `gate_up` weight; in a release build only its first part is passed to the kernel (see the gap report).

## Submission splitting

A forward pass is recorded into a command buffer and submitted. A submission that runs for more than a few seconds is taken for a hang by the driver, which resets the GPU ring (amdgpu; the project hit it with a 27B prefill of 2048 rows, about 2 to 2.3 s on lorien). So `forward` ends the command buffer and starts a new one (`Recorder::resubmit`: submit, wait, record a barrier) every `group` layers:

```text
SUBMIT_ROWS = 4096
group = max(SUBMIT_ROWS / max(rows, 1), 1)      // layers per submission
```

A new submission starts before layer `i` when `i > 0` and `i % group == 0`. A 2048-row prefill submits every 2 layers; batches of more than 2048 rows submit every layer; batches of up to 4096 / layers rows (decode batches) run all layers in one submission. The embedding lookup and the output head go into the first and last submissions. The encoder and the vision tower do not split their passes.

Separately, bellows-vk marks the context lost when one submission exceeds its own timeout (`--gpu-timeout`, default 60 s) or the device is lost; `device_lost()` then returns `true`.

## Host memory

Loading reads each tensor into a host `Vec` before uploading it, and stacks the parts of a fused weight on the host first (for an MoE layer: every expert's gate and up together), so host memory during load holds at least one fused weight at a time. The CPU reference models hold the whole model in f32 (4 bytes per weight). *Unverified:* peak host memory was not measured.
