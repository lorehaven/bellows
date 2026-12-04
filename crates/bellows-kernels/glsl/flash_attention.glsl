// Body of flash_attention_*.comp (KV words: see KV_N in common.glsl).
// Causal attention for prefill: a block of up to BQ consecutive query rows of one sequence
// shares every K/V tile, and both products run on cooperative matrices (f16 in, f32 out).
// With CAUSAL = 0 (encoders) every row sees all keys of its sequence.
//
// blocks uint [n, 4] = (first row, rows, sequence, position of the first row): the rows hold
// consecutive positions. Not causal: the fourth value is the sequence's key count. Each subgroup owns 16 query rows and keeps their online softmax: S =
// Q K^T for a tile of BKV keys goes to shared memory, the subgroup turns it into P = exp2(S - m)
// (masked past each row's position) and the per-row rescale factor, then O = O * corr + P V.
// Scores are in base 2 (Q is pre-scaled by scale * log2(e)).
//
// q/out f32 [rows, hq, D]; pools uint [slots, hkv, D / KV_N]; tables uint [seqs, max_blocks].
// Grid: x = hq, y = blocks.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#include "common.glsl"
layout(constant_id = 0) const uint D = 128;
layout(constant_id = 1) const uint NSG = 4;
layout(constant_id = 2) const uint CAUSAL = 1;
const uint T = 16;
const uint BQ = NSG * T;
const uint BKV = 32;
const uint THREADS = 256;
const uint LD2 = D / 2 + 4;           // f16vec2 pitch of the Q / K / V rows in shared memory
const uint LDP = BKV + 8;             // f16 pitch of P
const uint QN = BQ * LD2;
const uint KVN = 2 * BKV * LD2;
const uint SN = QN > KVN ? QN : KVN;
layout(local_size_x = THREADS) in;
layout(std430, binding = 0) readonly buffer Q { float q[]; };
layout(std430, binding = 1) readonly buffer K { uint kpool[]; };
layout(std430, binding = 2) readonly buffer V { uint vpool[]; };
layout(std430, binding = 3) buffer O { float o[]; };
layout(std430, binding = 4) readonly buffer Tables { uint tables[]; };
layout(std430, binding = 5) readonly buffer Blocks { uint blocks[]; };
layout(push_constant) uniform P {
    uint rows; uint hq; uint hkv; uint block_size; uint max_blocks; float scale;
} p;

shared f16vec2 kv[SN];                // Q staging first; then the K tile, and the V tile after it
shared float ss[NSG][T * BKV];        // scores of each subgroup's rows
shared float16_t ps[NSG][T * LDP];    // probabilities
shared float cs[NSG][T * T];          // per-row factor matrix; output staging for partial strips
shared float rm[NSG][T];
shared float rl[NSG][T];

void main() {
    uint h = gl_WorkGroupID.x;
    uint blk = gl_WorkGroupID.y;
    uint first_row = blocks[4 * blk];
    uint nrows = blocks[4 * blk + 1];
    uint seq = blocks[4 * blk + 2];
    uint pos0 = blocks[4 * blk + 3];
    uint kvh = h / (p.hq / p.hkv);
    uint tid = gl_LocalInvocationID.x;
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint sgs = gl_SubgroupSize;
    const float LOG2E = 1.4426950408889634;
    float qscale = p.scale * LOG2E;

    for (uint i = tid; i < BQ * (D / 2); i += THREADS) {
        uint r = i / (D / 2);
        uint c = i % (D / 2);
        vec2 v = vec2(0.0);
        if (r < nrows) {
            uint qb = ((first_row + r) * p.hq + h) * D + 2 * c;
            v = vec2(q[qb], q[qb + 1]) * qscale;
        }
        kv[r * LD2 + c] = f16vec2(v);
    }
    barrier();
    coopmat<float16_t, gl_ScopeSubgroup, T, T, gl_MatrixUseA> qa[D / T];
    coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> acc[D / T];
    for (uint i = 0; i < D / T; i++) {
        coopMatLoad(qa[i], kv, sg * T * LD2 + i * (T / 2), LD2, gl_CooperativeMatrixLayoutRowMajor);
        acc[i] = coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator>(0.0);
    }
    if (lane < T) {
        rm[sg][lane] = -1.0e30;
        rl[sg][lane] = 0.0;
    }
    barrier();

    uint last = CAUSAL != 0u ? pos0 + nrows - 1 : pos0 - 1;
    // This subgroup's rows, and the last key any of them sees.
    bool has_rows = sg * T < nrows;
    uint row_hi = CAUSAL != 0u ? pos0 + min(sg * T + T, nrows) - 1 : last;
    const uint V0 = BKV * LD2;
    // `last + 1` is the key count; 0 (an empty bidirectional sequence) runs no tile.
    for (uint kb = 0; kb < last + 1u; kb += BKV) {
        const uint WORDS = D / KV_N;
        for (uint i = tid; i < BKV * WORDS; i += THREADS) {
            uint j = i / WORDS;
            uint c = i % WORDS;
            uint key = kb + j;
            uint kw = 0u;
            uint vw = 0u;
            if (key <= last) {
                uint slot = tables[seq * p.max_blocks + key / p.block_size] * p.block_size + key % p.block_size;
                uint idx = (slot * p.hkv + kvh) * WORDS + c;
                kw = kpool[idx];
                vw = vpool[idx];
            }
#if defined(KV_FP8)
            vec4 kf = fp8x4(kw);
            vec4 vf = fp8x4(vw);
            kv[j * LD2 + 2 * c] = f16vec2(kf.xy);
            kv[j * LD2 + 2 * c + 1] = f16vec2(kf.zw);
            kv[V0 + j * LD2 + 2 * c] = f16vec2(vf.xy);
            kv[V0 + j * LD2 + 2 * c + 1] = f16vec2(vf.zw);
#else
            kv[j * LD2 + c] = unpackFloat2x16(kw);
            kv[V0 + j * LD2 + c] = unpackFloat2x16(vw);
#endif
        }
        barrier();
        if (has_rows && kb <= row_hi) {
            for (uint n = 0; n < BKV / T; n++) {
                coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> s =
                    coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator>(0.0);
                for (uint i = 0; i < D / T; i++) {
                    coopmat<float16_t, gl_ScopeSubgroup, T, T, gl_MatrixUseB> kt;
                    coopMatLoad(kt, kv, n * T * LD2 + i * (T / 2), LD2, gl_CooperativeMatrixLayoutColumnMajor);
                    s = coopMatMulAdd(qa[i], kt, s);
                }
                coopMatStore(s, ss[sg], n * T, BKV, gl_CooperativeMatrixLayoutRowMajor);
            }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            // 4 lanes per row, BKV / 4 columns each.
            const uint PER = BKV / 4;
            for (uint r0 = 0; r0 < T; r0 += sgs / 4) {
                uint r = r0 + lane / 4;
                uint part = lane % 4;
                uint qpos = CAUSAL != 0u ? pos0 + sg * T + r : last;
                bool live = sg * T + r < nrows;
                float sv[PER];
                float mx = -1.0e30;
                for (uint c = 0; c < PER; c++) {
                    uint col = part * PER + c;
                    bool on = live && kb + col <= qpos;
                    sv[c] = on ? ss[sg][r * BKV + col] : -1.0e30;
                    mx = max(mx, sv[c]);
                }
                mx = max(mx, subgroupShuffleXor(mx, 1u));
                mx = max(mx, subgroupShuffleXor(mx, 2u));
                float mold = rm[sg][r];
                float mnew = max(mold, mx);
                float sum = 0.0;
                for (uint c = 0; c < PER; c++) {
                    float e = sv[c] > -1.0e29 ? exp2(sv[c] - mnew) : 0.0;
                    ps[sg][r * LDP + part * PER + c] = float16_t(e);
                    sum += e;
                }
                sum += subgroupShuffleXor(sum, 1u);
                sum += subgroupShuffleXor(sum, 2u);
                float corr = exp2(mold - mnew);
                for (uint c = 0; c < T / 4; c++) cs[sg][r * T + part * (T / 4) + c] = corr;
                subgroupBarrier();
                if (part == 0u) {
                    rm[sg][r] = mnew;
                    rl[sg][r] = rl[sg][r] * corr + sum;
                }
            }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> cm;
            coopMatLoad(cm, cs[sg], 0, T, gl_CooperativeMatrixLayoutRowMajor);
            for (uint i = 0; i < D / T; i++) acc[i] = acc[i] * cm;
            for (uint kk = 0; kk < BKV / T; kk++) {
                coopmat<float16_t, gl_ScopeSubgroup, T, T, gl_MatrixUseA> pa;
                coopMatLoad(pa, ps[sg], kk * T, LDP, gl_CooperativeMatrixLayoutRowMajor);
                for (uint i = 0; i < D / T; i++) {
                    coopmat<float16_t, gl_ScopeSubgroup, T, T, gl_MatrixUseB> vb;
                    coopMatLoad(vb, kv, V0 + kk * T * LD2 + i * (T / 2), LD2, gl_CooperativeMatrixLayoutRowMajor);
                    acc[i] = coopMatMulAdd(pa, vb, acc[i]);
                }
            }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
        }
        barrier();
    }

    if (!has_rows) return;
    for (uint e = lane; e < T * T; e += sgs) {
        float l = rl[sg][e / T];
        cs[sg][e] = l > 0.0 ? 1.0 / l : 0.0;
    }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> inv;
    coopMatLoad(inv, cs[sg], 0, T, gl_CooperativeMatrixLayoutRowMajor);
    subgroupBarrier();
    uint ob = ((first_row + sg * T) * p.hq + h) * D;
    bool full = sg * T + T <= nrows;
    for (uint i = 0; i < D / T; i++) {
        coopmat<float, gl_ScopeSubgroup, T, T, gl_MatrixUseAccumulator> r = acc[i] * inv;
        if (full) {
            coopMatStore(r, o, ob + i * T, p.hq * D, gl_CooperativeMatrixLayoutRowMajor);
        } else {
            coopMatStore(r, cs[sg], 0, T, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            for (uint e = lane; e < T * T; e += sgs) {
                uint rr = e / T;
                if (sg * T + rr < nrows) o[ob + rr * p.hq * D + i * T + e % T] = cs[sg][e];
            }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
        }
    }
}
