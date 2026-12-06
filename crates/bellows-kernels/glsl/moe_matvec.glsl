// Body of moe_matvec_*.comp: the experts' matmuls of a mixture-of-experts layer, the weights of
// all experts stacked as one [E * N, K] matrix (expert e's row n is row e * N + n; scales the
// same way). Expert e's work is the pair ids lists[e * cap ..][.. counts[e]] (a pair is one
// (row, chosen expert) of the batch, id = row * top_k + slot); for each, y[pair, :] (+)=
// W_e . x[pair / xdiv, :] (xdiv = top_k reads the layer input, 1 the pairs' own rows).
// m = pairs (y rows). As matvec.glsl otherwise: COLS columns of 64 threads, NR pairs per
// workgroup sharing each weight load. No bias.
// Work is cut into tiles: an expert's pairs NR at a time, the experts in order. Workgroup
// (x, t) is columns x * COLS.. of tile t, looked up in the table of moe_tiles; entries past the
// last tile are 0xffffffff and exit. So only tiles that can exist are launched, not E times the
// row count (a decode batch leaves most experts empty).
// Grid: x = ceil(N / COLS), t = y + z * (grid y) < an upper bound of the tile count.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require
#define MOE
#include "weights.glsl"
layout(constant_id = 0) const uint NR = 1;
const uint COLS = 4;
layout(local_size_x = 64, local_size_y = 4) in;
layout(std430, binding = 0) readonly buffer X { vec4 x[]; };
layout(std430, binding = 5) readonly buffer Lists { uint lists[]; };
layout(std430, binding = 6) readonly buffer Counts { uint counts[]; };
shared float part[COLS][8][NR];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint col = gl_LocalInvocationID.y;
    uint tile = gl_WorkGroupID.y + gl_WorkGroupID.z * gl_NumWorkGroups.y;
    // This workgroup's tile, from the table moe_tiles built after the routing (in `counts`,
    // behind the E counts): expert and the index of the tile's first pair in the expert's list.
    uint entry = counts[p.experts + tile];
    if (entry == 0xffffffffu) return;
    uint e = entry >> 20;
    uint count = counts[e];
    uint m0 = entry & 0xfffffu;
    uint n = gl_WorkGroupID.x * COLS + col;
    uint nn = e * p.n + n;
    float acc[NR];
    for (uint i = 0; i < NR; i++) acc[i] = 0.0;
    if (n < p.n) {
        uint k8 = p.k / 8;
        uint k4 = p.k / 4;
        // Blocks past the count re-read the last pair and are not written.
        uint rows[NR];
        for (uint i = 0; i < NR; i++) rows[i] = (lists[e * p.cap + min(m0 + i, count - 1)] / p.xdiv) * k4;
        const uint UNROLL = NR >= 8 ? 1 : (NR >= 4 ? 2 : 4);
        for (uint j0 = lane; j0 < k8; j0 += 64 * UNROLL) {
            W_RAW q[UNROLL];
            for (uint u = 0; u < UNROLL; u++) {
                uint j = j0 + u * 64;
                q[u] = j < k8 ? wload(nn, j) : W_ZERO;
            }
            for (uint u = 0; u < UNROLL; u++) {
                uint j = j0 + u * 64;
                if (j >= k8) break;
                vec4 lo;
                vec4 hi;
                wdecode(q[u], nn, j, lo, hi);
                for (uint i = 0; i < NR; i++) {
                    acc[i] += dot(x[rows[i] + 2 * j], lo) + dot(x[rows[i] + 2 * j + 1], hi);
                }
            }
        }
    }
    uint per_col = max(64 / gl_SubgroupSize, 1);
    uint sub = (lane / gl_SubgroupSize) % per_col;
    for (uint i = 0; i < NR; i++) {
        float s = subgroupAdd(acc[i]);
        if (subgroupElect()) part[col][sub][i] = s;
    }
    barrier();
    if (lane < NR && n < p.n && m0 + lane < count) {
        float v = 0.0;
        for (uint s = 0; s < per_col; s++) v += part[col][s][lane];
        uint yi = lists[e * p.cap + m0 + lane] * p.n + n;
        y[yi] = y_out(yi, n, v);
    }
}
