#!/usr/bin/env bash
# Compiles crates/bellows-kernels/glsl/*.comp into checked-in SPIR-V (crates/bellows-kernels/spv).
# Needs glslc (shaderc) and spirv-val (spirv-tools). Building bellows does not; this script and
# the `spv_matches_sources` test do.
set -euo pipefail
dir="$(cd "$(dirname "$0")/../crates/bellows-kernels" && pwd)"
mkdir -p "$dir/spv"
for src in "$dir"/glsl/*.comp; do
    name="$(basename "$src" .comp)"
    glslc --target-env=vulkan1.2 -O -I "$dir/glsl" -o "$dir/spv/$name.spv" "$src"
    spirv-val --target-env vulkan1.2 "$dir/spv/$name.spv"
    echo "spv/$name.spv"
done
