// Body of matvec_*.comp (include after defining the weight format, see weights.glsl).
// y[m, n] (+)= sum_k x[m, k] * W[n, k] for few rows of x (decode): every weight is read once for
// all NR rows. x f32 [M, K], W [N, K] (HF Linear layout), y f32 [M, N]. K % 8 == 0.
// Workgroup: COLS output columns, 64 threads each; a thread reads 8 weights per step.
// Grid: x*y covers ceil(N / COLS) column blocks, z covers ceil(M / NR) row blocks.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require
#include "weights.glsl"
layout(constant_id = 0) const uint NR = 1;
const uint COLS = 4;
layout(local_size_x = 64, local_size_y = 4) in;
layout(std430, binding = 0) readonly buffer X { vec4 x[]; };
// Partial sums per column, subgroup (at most 64 / 8 of them in a 64-thread column) and row.
shared float part[COLS][8][NR];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint col = gl_LocalInvocationID.y;
    uint block = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint n = block * COLS + col;
    uint m0 = gl_WorkGroupID.z * NR;
    float acc[NR];
    for (uint i = 0; i < NR; i++) acc[i] = 0.0;
    if (n < p.n) {
        uint k8 = p.k / 8;
        uint k4 = p.k / 4;
        // Rows past M re-read the last row (always valid) and are not written.
        uint rows[NR];
        for (uint i = 0; i < NR; i++) rows[i] = min(m0 + i, p.m - 1) * k4;
        // UNROLL independent weight loads in flight per thread hide the memory latency.
        const uint UNROLL = NR >= 8 ? 1 : (NR >= 4 ? 2 : 4);
#if defined(W_FP8)
        bool late = fp8_late_scale();
#endif
        for (uint j0 = lane; j0 < k8; j0 += 64 * UNROLL) {
            W_RAW q[UNROLL];
            for (uint u = 0; u < UNROLL; u++) {
                uint j = j0 + u * 64;
                q[u] = j < k8 ? wload(n, j) : W_ZERO;
            }
            for (uint u = 0; u < UNROLL; u++) {
                uint j = j0 + u * 64;
                if (j >= k8) break;
                vec4 lo;
                vec4 hi;
#if defined(W_FP8)
                if (late) {
                    lo = fp8x4_raw(q[u].x);
                    hi = fp8x4_raw(q[u].y);
                } else
#endif
                wdecode(q[u], n, j, lo, hi);
                for (uint i = 0; i < NR; i++) {
                    acc[i] += dot(x[rows[i] + 2 * j], lo) + dot(x[rows[i] + 2 * j + 1], hi);
                }
            }
        }
    }
    // A column's 64 threads are consecutive invocations, so subgroups never straddle columns.
    uint per_col = max(64 / gl_SubgroupSize, 1);
    uint sub = (lane / gl_SubgroupSize) % per_col;
    for (uint i = 0; i < NR; i++) {
        float s = subgroupAdd(acc[i]);
        if (subgroupElect()) part[col][sub][i] = s;
    }
    barrier();
    if (lane < NR && n < p.n) {
        uint m = m0 + lane;
        if (m < p.m) {
            float v = 0.0;
            for (uint s = 0; s < per_col; s++) v += part[col][s][lane];
#if defined(W_FP8)
            if (fp8_late_scale()) v *= fp8_column_scale(n);
#endif
            uint yi = m * p.ystride + n;
            y[yi] = y_out(yi, n, v);
        }
    }
}
