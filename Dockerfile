# syntax=docker/dockerfile:1.5
#
# Bellows on Vulkan: the `bellows` binary, Mesa's RADV driver and the Vulkan loader, nothing else
# (no ROCm, no Python). The GPU comes from the host's render node, so the pod or container needs
# /dev/dri (e.g. `docker run --device /dev/dri ...`, or a hostPath / device plugin in k3s) and a
# group that may open it (`render` / `video`, matched by gid). With `--device cpu` it needs
# neither: the model runs on the CPU threads.
#
#   docker build -t bellows:<version> .
#   docker run --rm --device /dev/dri -v /models:/models -p 8000:8000 bellows:<version> \
#       serve /models/<model> --host 0.0.0.0 --port 8000
#
# Built from this workspace (the crates resolve quench from the ennor registry). The binary is
# linked dynamically against musl: bellows-vk dlopens libvulkan, which a static binary cannot.
# Shaders are precompiled SPIR-V in bellows-kernels, so the build needs no Vulkan SDK.

ARG RUNTIME=alpine:edge

FROM rust:1.98-alpine3.22 AS builder

RUN apk add --no-cache musl-dev build-base ca-certificates

ARG CARGO_REGISTRIES_ENNOR_INDEX=sparse+https://ennor.ddns.net/warehouse/index/
RUN mkdir -p /usr/local/cargo && \
    printf "[registries.ennor]\nindex = \"%s\"\n" "${CARGO_REGISTRIES_ENNOR_INDEX}" > /usr/local/cargo/config.toml

WORKDIR /usr/src/bellows
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# The x86-64 level the binary is built for. It sets the CPU backend's speed (`--device cpu`):
# x86-64-v4 (AVX-512) prefills about 2x faster than v3 (AVX2), but a v4 binary stops with SIGILL
# on a CPU without AVX-512, even when it only drives a GPU. The default runs on any x86-64 CPU
# since about 2015; the estate's hosts (Zen 5) take --build-arg TARGET_CPU=x86-64-v4.
ARG TARGET_CPU=x86-64-v3
ENV RUSTFLAGS="-C target-feature=-crt-static -C target-cpu=${TARGET_CPU}"
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/src/bellows/target \
    cargo build --release --locked -p bellows --bin bellows && \
    cp target/release/bellows /usr/local/bin/bellows

# The runtime follows Alpine edge for a current Mesa: RADV's shader compiler sets the kernels'
# speed (Mesa 25.1 on alpine:3.22 ran the 9B GGUF at 86 tok/s decode and 1055 tok/s prefill on
# lorien, Mesa 26.3 at 107 and 2500), and RDNA4 (ossiriand) wants the newest. Pin a stable
# release with --build-arg RUNTIME=alpine:3.x once it carries Mesa 26.
FROM ${RUNTIME}

# mesa-vulkan-ati: RADV (RDNA2-4); vulkan-loader: libvulkan.so.1; libgcc: unwinding.
RUN apk add --no-cache mesa-vulkan-ati vulkan-loader libgcc ca-certificates && \
    adduser -D -u 10001 bellows
COPY --from=builder /usr/local/bin/bellows /usr/local/bin/bellows

USER bellows
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/bellows"]
CMD ["--help"]
