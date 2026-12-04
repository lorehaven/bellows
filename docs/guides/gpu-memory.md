---
title: GPU memory and resource guards
parent: Guides
nav_order: 4
---

How bellows decides how much device memory to take, how it shares the GPU with a desktop and other models, and what it does when the GPU fails. The flags are in [Commands](../cli/bellows/commands.md); the code is `device_room` and `DenseModel::load` in [bellows-model](../crates/bellows-model/index.md) and the guards in [bellows-vk](../crates/bellows-vk/index.md).

## The budget

All device memory is allocated at load, in this order: weights, the workspace (activations for `--max-num-batched-tokens` rows and `--max-num-seqs` sequences), the recurrent state of linear-attention layers, then the KV cache gets what is left. Nothing grows afterwards.

At each step the room left is the smaller of:

1. **The utilization cap**: `--gpu-memory-utilization` (default 0.9) of the device-local heap, minus what bellows has allocated. This is vLLM's meaning: the share of the whole card this process may use, not of what is free.
2. **The live budget**, where the driver reports one (`VK_EXT_memory_budget`; RADV does): what is free on the device now, minus `--gpu-memory-reserve` (default 1 GiB). Memory held by other processes (the desktop, another model) is not free.

If either is exhausted, loading stops with exit code 1 and a message naming the holders:

```text
the weights and workspace: only 0.80 GiB of device memory is free (21.10 GiB held by other processes, 1.20 GiB by bellows), less than the 1.00 GiB reserve (--gpu-memory-reserve)
```

```text
the weights and workspace takes 23.00 GiB, more than the 21.60 GiB budget (--gpu-memory-utilization)
```

## The KV cache

The KV cache gets the remaining room in blocks of `--block-size` tokens (16). One block costs `block_size × kv_heads × head_dim × element bytes × 2 (K and V) × attention layers`. The count is also capped so one layer's pool fits the device's largest storage buffer range. `--num-gpu-blocks-override` sets the count directly (no budget check).

If the blocks cannot hold one sequence of `--max-model-len`, loading stops: `<n> KV blocks cannot hold one sequence of max_model_len <len>; lower --max-model-len or raise --gpu-memory-utilization`. `--kv-cache-dtype fp8` halves the block size.

The load line reports what was allocated, e.g. `32620 KV blocks of 16 tokens, 7.20 GiB on the device`. `vllm:gpu_cache_usage_perc` in `/metrics` is the share of blocks in use.

## Recurrent state (Qwen3.5)

Linear-attention layers keep a fixed state per sequence slot instead of a KV cache: `4 × layers × ((conv_kernel − 1) × conv_dim + v_heads × k_dim × v_dim)` bytes. It is allocated for all `--max-num-seqs` slots at load and can be large: for the 27B it is about 150 MiB per sequence, 9.4 GiB for the default 64. Bellows checks it before allocating and, when it would leave no room for one sequence's KV cache, refuses with the number that fits:

```text
the recurrent state of 64 sequences takes 9.40 GiB (150.4 MiB each) but 3.10 GiB is left after the weights; use --max-num-seqs 18 or less
```

*Unverified:* the numbers in this example are worked out from the 27B measurement, not a captured run; the message format is the code's.

## Sharing the GPU

| Guard | Flag | Effect |
|---|---|---|
| Memory reserve | `--gpu-memory-reserve` (1 GiB) | Always leaves this much free for others, measured against the live budget. Only checked at load: bellows does not react when others allocate later, and does not shrink. |
| Queue priority | `--gpu-priority` (`low`) | The compute queue is created with a global priority (`VK_KHR/EXT_global_priority`), so the desktop compositor's work goes first. `high` usually needs privileges; when refused, the queue is created without a priority. |
| Submission size | none (built in) | A forward pass is split into several submissions of about 4096 rows × layers each (`SUBMIT_ROWS`), so no single submission runs for seconds. amdgpu resets a ring whose job runs too long; one 2.3 s submission (a 27B 2048-row prefill at batch 8) triggered such a reset before the split. |
| Hang timeout | `--gpu-timeout` (60 s) | A fence that does not signal in time counts as a hung GPU. |
| Pending cap | `--max-pending-requests` (1024) | Requests beyond it get `503` instead of queueing without bound. |

Bellows never kills or signals other processes.

## When the GPU fails

A hang (the timeout) or a lost device (`VK_ERROR_DEVICE_LOST`, e.g. after a driver ring reset) is not recovered in-process: the engine fails every running and waiting request, `/health` answers `503`, and the process exits with code `70`. The supervisor (Kubernetes, systemd) restarts it, which reloads the model on a fresh device. On amdgpu a ring timeout resets only the guilty context; other processes on the GPU keep running.

## Sizing on the estate's GPUs

| GPU | Heap | Notes |
|---|---|---|
| lorien, Radeon RX 7900 XTX | 24 GB | Shares with the desktop: keep the default reserve, lower utilization when other models run. |
| ossiriand, gfx1201 (RDNA4) | 31.86 GiB | Headless server. |

*Unverified:* bellows has not been run on ossiriand yet.
