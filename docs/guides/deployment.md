---
title: Deployment
parent: Guides
nav_order: 5
---

Running bellows as a container and as a service in the estate.

## The image

The `Dockerfile` at the workspace root builds a two-stage image:

* **Builder**: `rust:1.98-alpine3.22`, builds `bellows` with the `ennor` registry for the Quench crates (`CARGO_REGISTRIES_ENNOR_INDEX` build argument, default `sparse+https://ennor.ddns.net/warehouse/index/`). `RUSTFLAGS="-C target-feature=-crt-static"` links against musl dynamically, because `bellows-vk` opens `libvulkan.so.1` with `dlopen`, which a static binary cannot do. The SPIR-V is precompiled, so no Vulkan SDK is needed.
* **Runtime**: `alpine:edge` (build argument `RUNTIME`) with `mesa-vulkan-ati` (RADV for RDNA2-4), `vulkan-loader` and `libgcc`; user `bellows` (uid 10001); port 8000; entry point `bellows`.

The runtime follows Alpine edge for a current Mesa, because RADV's shader compiler sets the kernels' speed. Measured on lorien with the 9B GGUF: Mesa 25.1 (alpine:3.22) 86 tok/s decode and 1055 tok/s prefill; Mesa 26.3 (edge) 107 and 2500, the same as the native binary. Pin a stable Alpine once one carries Mesa 26.

```bash
docker build -t bellows:0.4.0 .
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  -v ~/.cache/huggingface:/models -e HF_HOME=/models -p 8000:8000 \
  bellows:0.4.0 serve Qwen/Qwen3-1.7B --port 8000
```

The image is about 283 MB.

**Released images**: `anvil release` publishes the `bellows` crate and then builds and pushes the image (`[docker]` in `.anvil.toml`, `publish_crate = true`), tagged `ossiriand.arda:8080/bellows/bellows/bellows:<version>` and `ennor.ddns.net/bellows/bellows/bellows:<version>`. For a version already released as a crate, `anvil docker release -p bellows` builds, tags and pushes only the image.

## GPU access

The container needs the host's render node and permission to open it:

* `/dev/dri` (at least `renderD128`) as a device: `--device /dev/dri` with Docker. In Kubernetes, a GPU device plugin that hands out `/dev/dri`, or a `hostPath` volume in a **privileged** pod: without either the device cgroup refuses to open the node ("Operation not permitted", and `bellows devices` fails with `vkEnumeratePhysicalDevices failed with VkResult -3`) even though its file mode allows it.
* A supplementary group with the render node's gid (`render` or `video` on the host). The uid 10001 has no access otherwise and `bellows devices` finds no GPU.
* Read access to the models: a hostPath cache written by root-only processes (as vLLM's on ossiriand) needs `runAsUser: 0` or readable permissions.
* Nothing else: no ROCm, no `/dev/kfd`.

Measured on ossiriand (2026-12-04, 0.1.0 image, AMD Radeon AI PRO R9700 / gfx1201, beside the running vLLM pods): Qwen3-Embedding-0.6B embeddings match vLLM's (cosine ≥ 0.99993, same token counts) and a 256-text batch ran 7.6x faster (43,600 vs 5,700 tokens/s); bge-reranker-v2-m3 scores match within 0.001 with the same order, at the same speed (0.60 vs 0.55 s for 256 documents); Qwen3.5-4B-FP8 loads in 39 s, decodes 76 tokens/s on one stream, 541 tokens/s over 16, and prefills 7,400 tokens in 1.6 s. The reranker needs a little more memory than vLLM at the same `--gpu-memory-utilization` (0.08 is refused, 0.10 loads).

`BELLOWS_DEVICE` (a device index from `bellows devices`) or `--device <index>` picks a GPU when there are several.

**On a desktop machine** (a GPU that also drives the screen, as lorien): bellows submits to a compute-only queue when the GPU has one, so the desktop's graphics queue does not wait behind it. On the graphics queue, desktop frames waited up to 80 ms during a prefill (dropped frames, and with large models GPU ring resets that crash browsers); `BELLOWS_QUEUE=graphics` brings that back and is only meant for drivers whose compute queues misbehave. Also leave VRAM for the desktop: `--gpu-memory-reserve` (1 GiB by default) is what bellows keeps free at load; browsers and the compositor need more, so on a desktop pass `--gpu-memory-utilization` well below 0.9 or a larger reserve.

**On RDNA4** (Radeon AI PRO R9700 and kin, Mesa 26.3): the driver offers float8 cooperative matrices (`bellows devices` shows `fp8 matrix shapes: [[16, 16, 16]]`), and FP8 checkpoints with per-channel or per-tensor scales (RedHatAI's FP8-dynamic, for example) quantize their activations to e4m3 and multiply on them, as vLLM does: Qwen3.5-9B-FP8-dynamic prefilled about 45% faster than through the f16 GEMM. It takes a scratch buffer of `max_num_batched_tokens` x the largest weight input bytes (96 MiB for the 9B at 8192 rows) out of the KV pool. `BELLOWS_FP8_ACT=0` turns it off. Numbers on [Performance](performance.md#ossiriand-radeon-ai-pro-r9700-rdna4).

## On the CPU

`--device cpu` runs the model on the CPU, for hosts without a usable GPU or to keep small models (embeddings, rerankers) off it. It takes the same commands and serves the same API.

* **Models:** dense decoders from safetensors (tested: Qwen3, Qwen2 with biases and tied embeddings, Qwen3-Embedding), and the RoBERTa-family rerankers (tested: bge-reranker-v2-m3). Refused at load: hybrid (DeltaNet) and MoE models, gated attention output, GGUF, and images (`--limit-mm-per-prompt` is forced to 0).
* **Weights** are held as bf16 in RAM; compute is f32. The KV cache is bf16, `--cpu-kv-cache-space` GiB (default 4, or `VLLM_CPU_KVCACHE_SPACE`); `--kv-cache-dtype` is ignored.
* **Threads:** `--cpu-threads`, else the count in `VLLM_CPU_OMP_THREADS_BIND`, else one per physical core. Hyperthreads do not help: on a 16-core Zen 5, 16 threads decoded faster than 32.
* **The container** needs no `/dev/dri`, render group or privileges; give it the cores and RAM (weights + KV cache) as resource limits.
* **The build** sets the speed: the image's `TARGET_CPU` build argument (see the Dockerfile). `x86-64-v4` (AVX-512) prefills about 2x faster than the default `x86-64-v3`, but only runs on AVX-512 CPUs.

* **The matrix kernels:** on CPUs with AVX-512 BF16 (Zen 4 and 5, Intel Sapphire Rapids and later) bellows multiplies with `vdpbf16ps`, picked at run time whatever the build target; elsewhere in f32. `bellows serve` prints nothing about it; `BELLOWS_CPU_BF16=0` forces f32.

Measured on lorien (2026-12-04, Ryzen 9 9950X, 16 threads, x86-64-v4 build, a desktop under load), served over HTTP:

| Model | Work | f32 kernels | AVX-512 BF16 |
|---|---|---|---|
| Qwen3-Embedding-0.6B | 256 texts, 14,360 tokens | 15.9 s (900 tokens/s) | 9.7 s (1,480 tokens/s) |
| bge-reranker-v2-m3 | 256 documents / 8 documents | 21.1 s / 0.35 s | 13.1 s / 0.23 s |
| Qwen3-1.7B | prefill of 512-token prompts, 1 / 32 at once | 317 / 438 tokens/s | 611 / 926 tokens/s |
| Qwen3-1.7B | decode, 1 / 32 streams | 11 / 242 tokens/s | 12 / 229 tokens/s |

Decode reads every weight once per step and is bound by memory, so the kernels do not change it. vLLM's CPU build embedded the same 256 texts at about 5,700 tokens/s on ossiriand (same CPU model, a server): oneDNN gets about 5 TFLOP/s from the same instruction where bellows gets about 2 on lorien, where one CCD of 8 threads already reaches 1.8. Matrix products are about two thirds of the time; `BELLOWS_CPU_PROFILE=1` shows the split.

## Kubernetes

The container serves on 8000 and exposes `/health` for probes; give the readiness probe enough initial delay for the model load (seconds for small models, about 30 s for a 27B GGUF on lorien). The process exits with code 70 after a GPU failure and should be restarted (the default `restartPolicy: Always`). Mount the models read-only and set `HF_HOME` or pass a path.

No homecloud overlay exists yet. Bellows becomes Switchboard's default engine in forge after the release; until then the estate's models run on vLLM.

## Use from forge

Bellows takes `vllm serve`'s flags and serves vLLM's API, routes, metric names and readiness lines, so Switchboard, Sage and Welder can launch and call it as they do vLLM. The forge changes (an engine choice per model, with bellows as the default and vLLM and llama.cpp still selectable) are planned for after the release.
