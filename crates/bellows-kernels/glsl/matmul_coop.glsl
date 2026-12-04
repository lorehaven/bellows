// Body of matmul_coop_*.comp (include after defining the weight format, see weights.glsl).
// y[m, n] (+)= sum_k x[m, k] * W[n, k] with cooperative matrices (WMMA): f16 inputs, f32
// accumulation. x f32 [M, K], W [N, K], y f32 [M, N]. K % BK == 0.
//
// A workgroup computes a BM x BN tile of y. The subgroups form an SGM x SGN grid and each owns
// WM x WN 16x16 accumulators (BM = SGM * WM * 16, BN = SGN * WN * 16), so every matrix
// fragment loaded from shared memory is used WN (or WM) times. x and W are staged in shared
// memory as f16, BK columns at a time; the next slice is fetched into registers while the
// current one is multiplied. The host sets the shape through specialization constants and makes
// SGM * SGN equal the device's subgroup count for 256 threads.
//
// FP8 weights whose scale is constant along K (per tensor or per output channel) skip the
// decode: the e4m3 bits are moved into f16 bits (exact, the value x 2^-8) and staged as they
// are, and the epilogue multiplies each output column by 256 * scale once. Converting every
// weight to f32, scaling it and back, with two integer divisions per 8 weights to find the
// scale, held the GEMM to about a third of the memory bandwidth at decode batch sizes.
//
// Grid: x*y covers the ceil(M / BM) * ceil(N / BN) tiles, in groups of GROUP row tiles: within
// a group the row tiles vary fastest, so the workgroups in flight together share their weight
// tiles and activation rows (column tiles first re-read the whole weight for every row tile
// once it outgrew the cache).
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#include "weights.glsl"
layout(constant_id = 0) const uint WM = 4;
layout(constant_id = 1) const uint WN = 4;
layout(constant_id = 2) const uint SGM = 2;
layout(constant_id = 3) const uint SGN = 2;
const uint T = 16;
const uint BM = SGM * WM * T;
const uint BN = SGN * WN * T;
layout(constant_id = 4) const uint BK = 32;
const uint THREADS = 256;
const uint GROUP = 8;
// Row pitch of the shared tiles in f16vec4 (BK / 4 plus padding against bank conflicts).
const uint LD = BK / 4 + 2;
// Global loads per thread for one K slice.
const uint XN = BM * BK / 4;              // vec4 of x per slice
const uint WN8 = BN * BK / 8;             // uvec4 of W (8 bf16) per slice
const uint XV = (XN + THREADS - 1) / THREADS;
const uint WV = (WN8 + THREADS - 1) / THREADS;
layout(local_size_x = THREADS) in;
layout(std430, binding = 0) readonly buffer X { vec4 x[]; };

shared f16vec4 as[BM * LD];           // x slice, row-major [BM][BK]
shared f16vec4 bs[BN * LD];           // W slice, [BN][BK] = column-major K x N
shared float cs[SGM * SGN][T * T];    // per-subgroup staging for edge tiles

vec4 xr[XV];
W_RAW wr[WV];

void fetch(uint kb, uint m0, uint n0) {
    uint tid = gl_LocalInvocationID.x;
    uint k4 = p.k / 4;
    for (uint i = 0; i < XV; i++) {
        uint e = tid + i * THREADS;
        uint r = e / (BK / 4);
        uint c = e % (BK / 4);
        uint gm = m0 + r;
        xr[i] = gm < p.m && e < XN ? x[gm * k4 + kb / 4 + c] : vec4(0.0);
    }
    for (uint i = 0; i < WV; i++) {
        uint e = tid + i * THREADS;
        uint r = e / (BK / 8);
        uint c = e % (BK / 8);
        uint gn = n0 + r;
        wr[i] = gn < p.n && e < WN8 ? wload(gn, kb / 8 + c) : W_ZERO;
    }
}

void stage(uint kb, uint n0) {
    uint tid = gl_LocalInvocationID.x;
    for (uint i = 0; i < XV; i++) {
        uint e = tid + i * THREADS;
        if (e < XN) as[(e / (BK / 4)) * LD + e % (BK / 4)] = f16vec4(xr[i]);
    }
#if defined(W_FP8)
    if (fp8_late_scale()) {
        for (uint i = 0; i < WV; i++) {
            uint e = tid + i * THREADS;
            if (e >= WN8) break;
            uint o = (e / (BK / 8)) * LD + (e % (BK / 8)) * 2;
            uvec2 lo = fp8x4_half(wr[i].x);
            uvec2 hi = fp8x4_half(wr[i].y);
            bs[o] = f16vec4(unpackFloat2x16(lo.x), unpackFloat2x16(lo.y));
            bs[o + 1] = f16vec4(unpackFloat2x16(hi.x), unpackFloat2x16(hi.y));
        }
        return;
    }
#endif
    for (uint i = 0; i < WV; i++) {
        uint e = tid + i * THREADS;
        if (e >= WN8) break;
        uint o = (e / (BK / 8)) * LD + (e % (BK / 8)) * 2;
        vec4 lo;
        vec4 hi;
        wdecode(wr[i], min(n0 + e / (BK / 8), p.n - 1), kb / 8 + e % (BK / 8), lo, hi);
        bs[o] = f16vec4(lo);
        bs[o + 1] = f16vec4(hi);
    }
}

void main() {
    uint tile = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint m_tiles = (p.m + BM - 1) / BM;
    uint n_tiles = (p.n + BN - 1) / BN;
    uint group = tile / (GROUP * n_tiles);
    uint in_group = tile % (GROUP * n_tiles);
    uint rows = min(GROUP, m_tiles - min(group * GROUP, m_tiles));
    if (rows == 0u) return;
    uint m0 = (group * GROUP + in_group % rows) * BM;
    uint n0 = (in_group / rows) * BN;
    if (n0 >= p.n) return;
    uint sg = gl_SubgroupID;
    uint sm = sg / SGN;
    uint sn = sg % SGN;

    coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> acc[WM * WN];
    for (uint i = 0; i < WM * WN; i++) acc[i] = coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator>(0.0);

    fetch(0, m0, n0);
    for (uint kb = 0; kb < p.k; kb += BK) {
        barrier();
        stage(kb, n0);
        barrier();
        if (kb + BK < p.k) fetch(kb + BK, m0, n0);
        for (uint kk = 0; kk < BK / 4; kk += T / 4) {
            coopmat<float16_t, gl_ScopeSubgroup, T, T, gl_MatrixUseA> a[WM];
            coopmat<float16_t, gl_ScopeSubgroup, T, T, gl_MatrixUseB> b[WN];
            for (uint i = 0; i < WM; i++) {
                coopMatLoad(a[i], as, ((sm * WM + i) * T) * LD + kk, LD, gl_CooperativeMatrixLayoutRowMajor);
            }
            for (uint j = 0; j < WN; j++) {
                coopMatLoad(b[j], bs, ((sn * WN + j) * T) * LD + kk, LD, gl_CooperativeMatrixLayoutColumnMajor);
            }
            for (uint i = 0; i < WM; i++) {
                for (uint j = 0; j < WN; j++) {
                    acc[i * WN + j] = coopMatMulAdd(a[i], b[j], acc[i * WN + j]);
                }
            }
        }
    }

    uint lane = gl_SubgroupInvocationID;
    for (uint i = 0; i < WM; i++) {
        for (uint j = 0; j < WN; j++) {
            uint gm0 = m0 + (sm * WM + i) * T;
            uint gn0 = n0 + (sn * WN + j) * T;
            if (gm0 >= p.m || gn0 >= p.n) continue;
            if (gm0 + T <= p.m && gn0 + T <= p.n) {
                // Whole tile inside y: straight to memory.
                coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> r = acc[i * WN + j];
#if defined(W_FP8)
                if (fp8_late_scale()) {
                    if (p.bn == 1u) {
                        // Stride 0: every row of the tile reads wscale[gn0 .. gn0 + T].
                        coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> st;
                        coopMatLoad(st, wscale, gn0, 0, gl_CooperativeMatrixLayoutRowMajor);
                        r = r * st * 256.0;
                    } else {
                        r = r * fp8_column_scale(0u);
                    }
                }
#endif
                if (p.has_bias != 0u) {
                    // Stride 0: every row of the tile reads bias[gn0 .. gn0 + T].
                    coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> bt;
                    coopMatLoad(bt, bias, gn0, 0, gl_CooperativeMatrixLayoutRowMajor);
                    r = r + bt;
                }
                if (p.accumulate != 0u) {
                    coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> old;
                    coopMatLoad(old, y, gm0 * p.ystride + gn0, p.ystride, gl_CooperativeMatrixLayoutRowMajor);
                    r = r + old;
                }
                coopMatStore(r, y, gm0 * p.ystride + gn0, p.ystride, gl_CooperativeMatrixLayoutRowMajor);
            } else {
                coopMatStore(acc[i * WN + j], cs[sg], 0, T, gl_CooperativeMatrixLayoutRowMajor);
                subgroupMemoryBarrierShared();
                for (uint e = lane; e < T * T; e += gl_SubgroupSize) {
                    uint gm = gm0 + e / T;
                    uint gn = gn0 + e % T;
                    if (gm < p.m && gn < p.n) {
                        uint yi = gm * p.ystride + gn;
                        float v = cs[sg][e];
#if defined(W_FP8)
                        if (fp8_late_scale()) v *= fp8_column_scale(gn);
#endif
                        y[yi] = y_out(yi, gn, v);
                    }
                }
                subgroupMemoryBarrierShared();
            }
        }
    }
}
