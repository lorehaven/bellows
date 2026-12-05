// Body of matvec_*.comp (include after defining the weight format, see weights.glsl).
// y[m, n] (+)= sum_k x[m, k] * W[n, k] for few rows of x (decode): every weight is read once for
// all NR rows. x f32 [M, K], W [N, K] (HF Linear layout), y f32 [M, N]. K % 8 == 0.
// Workgroup: COLS groups of 64 threads; a group owns CPT neighbouring output columns, and each
// thread reads 8 weights of every one of them per step. The rows of x it needs are loaded once
// per step for all CPT columns: x, not the weights, is most of what a thread loads (32 bytes per
// row for 8 weights of 2-9 bytes), so this is what lets several rows cost little more than one.
// Grid: x*y covers ceil(N / (COLS * CPT)) column blocks, z covers ceil(M / NR) row blocks.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require
#if defined(W_GGUF)
#define GGUF_SHARED_TABLES
#endif
#include "weights.glsl"
layout(constant_id = 0) const uint NR = 1;
layout(constant_id = 2) const uint CPT = 1;
const uint COLS = 4;
layout(local_size_x = 64, local_size_y = 4) in;
layout(std430, binding = 0) readonly buffer X { vec4 x[]; };
// Partial sums per column, subgroup (at most 64 / 8 of them in a 64-thread group) and row.
shared float part[COLS * CPT][8][NR];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint col = gl_LocalInvocationID.y;
    uint block = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint n0 = (block * COLS + col) * CPT;
    uint m0 = gl_WorkGroupID.z * NR;
#if defined(GGUF_SHARED_TABLES)
    // The type's lookup table into shared memory (IQ2_XXS grid, IQ3_XXS grid, IQ4 levels).
    {
        uint lo = GGML_TYPE == 16u ? 0u : GGML_TYPE == 18u ? 512u : 768u;
        uint hi = GGML_TYPE == 16u ? 512u : GGML_TYPE == 18u ? 768u
            : (GGML_TYPE == 20u || GGML_TYPE == 23u) ? 784u : 768u;
        for (uint i = lo + gl_LocalInvocationIndex; i < hi; i += 256u) stab[i] = gtab[i];
        barrier();
    }
#endif
    float acc[NR * CPT];
    for (uint i = 0; i < NR * CPT; i++) acc[i] = 0.0;
#if defined(W_GGUF)
    // IQ3_XXS with 1 or 2 rows: each lane takes whole sub-blocks of 32 weights, with 6 word
    // loads (where four 8-weight steps take 16) and up to 4 sub-blocks per column in flight.
    // At 0.38 bytes a weight the 8-weight steps had too little in flight to fill the bus. With
    // more rows the lanes' x reads (128 bytes apart) cost more than this saves.
    if (GGML_TYPE == 18u && NR <= 2u && n0 < p.n) {
        uint k32 = p.k / 32u;
        uint rows[NR];
        for (uint i = 0; i < NR; i++) rows[i] = min(m0 + i, p.m - 1) * (p.k / 4);
        uint cols[CPT];
        for (uint c = 0; c < CPT; c++) cols[c] = min(n0 + c, p.n - 1);
        const uint SU = CPT >= 4u ? 1u : (CPT >= 2u ? 2u : 4u);
        for (uint s0 = lane; s0 < k32; s0 += 64u * SU) {
            uvec4 ra[SU * CPT];
            uvec2 rb[SU * CPT];
            for (uint u = 0; u < SU; u++) {
                uint sb = min(s0 + 64u * u, k32 - 1u);
                uint ib = sb % 8u;
                for (uint c = 0; c < CPT; c++) {
                    uint base = (cols[c] * (p.k / 256u) + sb / 8u) * SLOT;
                    ra[u * CPT + c] = uvec4(w[base], w[base + 16u + ib], w[base + 17u + ib], w[base + 2u * ib]);
                    rb[u * CPT + c] = uvec2(w[base + 2u * ib + 1u], w[base + 2u * ib + 2u]);
                }
            }
            for (uint u = 0; u < SU; u++) {
                uint sb = s0 + 64u * u;
                if (sb >= k32) break;
                float db[CPT];
                uint aux[CPT];
                uvec2 qs[CPT];
                for (uint c = 0; c < CPT; c++) {
                    uvec4 r = ra[u * CPT + c];
                    uvec2 r2 = rb[u * CPT + c];
                    aux[c] = (r.y >> 16) | (r.z << 16);
                    db[c] = unpackHalf2x16(r.x).x * (0.5 + float(aux[c] >> 28)) * 0.5;
                    // The 8 grid indices: bytes 2 + 8 ib .. 9 + 8 ib of the block.
                    qs[c] = uvec2((r.w >> 16) | (r2.x << 16), (r2.x >> 16) | (r2.y << 16));
                }
                float part[NR * CPT];
                for (uint t = 0; t < NR * CPT; t++) part[t] = 0.0;
                for (uint l = 0; l < 4u; l++) {
                    vec4 lo[CPT];
                    vec4 hi[CPT];
                    for (uint c = 0; c < CPT; c++) {
                        uint pair = (l < 2u ? qs[c].x : qs[c].y) >> (16u * (l & 1u));
                        uint sg = ksign(aux[c] >> (7u * l));
                        lo[c] = signs4(bytes4(iq3xxs_grid(pair & 0xffu)), sg, 0u);
                        hi[c] = signs4(bytes4(iq3xxs_grid((pair >> 8) & 0xffu)), sg, 4u);
                    }
                    uint j = 4u * sb + l;
                    for (uint i = 0; i < NR; i++) {
                        vec4 xl = x[rows[i] + 2 * j];
                        vec4 xh = x[rows[i] + 2 * j + 1];
                        for (uint c = 0; c < CPT; c++) part[i * CPT + c] += dot(xl, lo[c]) + dot(xh, hi[c]);
                    }
                }
                for (uint i = 0; i < NR; i++)
                    for (uint c = 0; c < CPT; c++) acc[i * CPT + c] += db[c] * part[i * CPT + c];
            }
        }
    } else
#endif
    if (n0 < p.n) {
        uint k8 = p.k / 8;
        // Rows past M re-read the last row (always valid) and are not written.
        uint rows[NR];
        for (uint i = 0; i < NR; i++) rows[i] = min(m0 + i, p.m - 1) * (p.k / 4);
        // Columns past N re-read the last column and are not written.
        uint cols[CPT];
        for (uint c = 0; c < CPT; c++) cols[c] = min(n0 + c, p.n - 1);
        // Independent weight loads in flight per thread hide the memory latency.
        const uint LOADS = NR >= 8 ? 1u : (NR >= 4 ? 2u : 4u);
        const uint UNROLL = LOADS > CPT ? LOADS / CPT : 1u;
#if defined(W_FP8)
        bool late = fp8_late_scale();
#endif
        for (uint j0 = lane; j0 < k8; j0 += 64 * UNROLL) {
            W_RAW q[UNROLL * CPT];
            for (uint u = 0; u < UNROLL; u++) {
                uint j = j0 + u * 64;
                for (uint c = 0; c < CPT; c++) q[u * CPT + c] = j < k8 ? wload(cols[c], j) : W_ZERO;
            }
            for (uint u = 0; u < UNROLL; u++) {
                uint j = j0 + u * 64;
                if (j >= k8) break;
                vec4 lo[CPT];
                vec4 hi[CPT];
                float sc[CPT];
                for (uint c = 0; c < CPT; c++) {
#if defined(W_SCALED)
                    // Block-scaled formats: the scale goes on the dot product, not each weight.
                    wdecode_s(q[u * CPT + c], cols[c], j, lo[c], hi[c], sc[c]);
                    continue;
#else
                    sc[c] = 1.0;
#endif
#if defined(W_FP8)
                    if (late) {
                        lo[c] = fp8x4_raw(q[u * CPT + c].x);
                        hi[c] = fp8x4_raw(q[u * CPT + c].y);
                    } else
#endif
                    wdecode(q[u * CPT + c], cols[c], j, lo[c], hi[c]);
                }
                for (uint i = 0; i < NR; i++) {
                    vec4 xl = x[rows[i] + 2 * j];
                    vec4 xh = x[rows[i] + 2 * j + 1];
                    for (uint c = 0; c < CPT; c++) acc[i * CPT + c] += sc[c] * (dot(xl, lo[c]) + dot(xh, hi[c]));
                }
            }
        }
    }
    // A group's 64 threads are consecutive invocations, so subgroups never straddle groups.
    uint per_col = max(64 / gl_SubgroupSize, 1);
    uint sub = (lane / gl_SubgroupSize) % per_col;
    for (uint i = 0; i < NR; i++) {
        for (uint c = 0; c < CPT; c++) {
            float s = subgroupAdd(acc[i * CPT + c]);
            if (subgroupElect()) part[col * CPT + c][sub][i] = s;
        }
    }
    barrier();
    if (lane < NR * CPT) {
        uint i = lane / CPT;
        uint c = lane % CPT;
        uint m = m0 + i;
        uint n = n0 + c;
        if (m < p.m && n < p.n) {
            float v = 0.0;
            for (uint s = 0; s < per_col; s++) v += part[col * CPT + c][s][i];
#if defined(W_FP8)
            if (fp8_late_scale()) v *= fp8_column_scale(n);
#endif
            uint yi = m * p.ystride + n;
            y[yi] = y_out(yi, n, v);
        }
    }
}
