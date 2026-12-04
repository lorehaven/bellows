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
docker build -t bellows:0.1.0 .
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  -v ~/.cache/huggingface:/models -e HF_HOME=/models -p 8000:8000 \
  bellows:0.1.0 serve Qwen/Qwen3-1.7B --port 8000
```

The image is about 283 MB.

**Released images**: `anvil release` publishes the `bellows` crate and then builds and pushes the image (`[docker]` in `.anvil.toml`, `publish_crate = true`), tagged `ossiriand.arda:8080/bellows/bellows/bellows:<version>` and `ennor.ddns.net/bellows/bellows/bellows:<version>`. For a version already released as a crate, `anvil docker release -p bellows` builds, tags and pushes only the image.

## GPU access

The container needs the host's render node and permission to open it:

* `/dev/dri` (at least `renderD128`) as a device: `--device /dev/dri`, or in Kubernetes a `hostPath` volume or a device plugin.
* A supplementary group with the render node's gid (`render` or `video` on the host). The uid 10001 has no access otherwise and `bellows devices` finds no GPU.
* Nothing else: no ROCm, no `/dev/kfd`, no privileged mode.

`BELLOWS_DEVICE` (a device index from `bellows devices`) or `--device <index>` picks a GPU when there are several.

**On a desktop machine** (a GPU that also drives the screen, as lorien): bellows submits to a compute-only queue when the GPU has one, so the desktop's graphics queue does not wait behind it. On the graphics queue, desktop frames waited up to 80 ms during a prefill (dropped frames, and with large models GPU ring resets that crash browsers); `BELLOWS_QUEUE=graphics` brings that back and is only meant for drivers whose compute queues misbehave. Also leave VRAM for the desktop: `--gpu-memory-reserve` (1 GiB by default) is what bellows keeps free at load; browsers and the compositor need more, so on a desktop pass `--gpu-memory-utilization` well below 0.9 or a larger reserve.

## Kubernetes

The container serves on 8000 and exposes `/health` for probes; give the readiness probe enough initial delay for the model load (seconds for small models, about 30 s for a 27B GGUF on lorien). The process exits with code 70 after a GPU failure and should be restarted (the default `restartPolicy: Always`). Mount the models read-only and set `HF_HOME` or pass a path.

No homecloud overlay exists yet. Bellows becomes Switchboard's default engine in forge after the release; until then the estate's models run on vLLM.

## Use from forge

Bellows takes `vllm serve`'s flags and serves vLLM's API, routes, metric names and readiness lines, so Switchboard, Sage and Welder can launch and call it as they do vLLM. The forge changes (an engine choice per model, with bellows as the default and vLLM and llama.cpp still selectable) are planned for after the release.
