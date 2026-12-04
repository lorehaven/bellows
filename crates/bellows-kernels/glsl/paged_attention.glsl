// Body of paged_attention_*.comp (KV words: see KV_N in common.glsl).
// Causal GQA attention over a paged KV cache, for a batch mixing prefill chunks and decodes.
// Row r belongs to sequence info[2r] at position info[2r+1] and attends that sequence's keys
// 0 ..= position, found through its block table.
//
// A workgroup takes one row, one KV head and up to MAXG of the query heads that share it, so
// each K and V row is read once for the group. Its subgroups take keys in turn: the lanes of a
// subgroup hold the head's KV words, read the key's row in one coalesced load, and reduce the
// dot product with subgroupAdd. When a row has fewer words than the subgroup has lanes (fp8, or
// small heads), KPI (a specialization constant, subgroup size / words) lane groups take a key
// each and reduce with clustered adds (words of 8, 16 or 32). Each lane group keeps an online softmax, merged at the end.
// With `splits` > 1 the keys are cut into `chunk`-sized ranges along z (flash decoding) and the
// partial (max, sum, acc) go to `part` for attention_combine.comp.
//
// q/out f32 [rows, hq, dim]; pools uint [slots, hkv, dim / KV_N]; tables uint [seqs, max_blocks];
// part f32 [listed rows, hq, splits, dim + 2]. dim <= 256, a multiple of KV_N. With `mapped`,
// workgroup row y is row rowmap[y] (the rest go through flash_attention.comp).
// Grid: x = hkv * ceil(group / MAXG), y = rows (or listed rows), z = splits.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_clustered : require
#include "common.glsl"
const uint THREADS = 128;
const uint MAXG = 8;
const uint MAXE = 4;
const uint MAXSG = 4;
const uint MAXD = 256;
layout(constant_id = 0) const uint KPI = 1;  // keys per subgroup step; words == subgroup size / KPI
const uint MAXV = MAXSG * KPI;                // lane groups
layout(local_size_x = THREADS) in;
layout(std430, binding = 0) readonly buffer Q { float q[]; };
layout(std430, binding = 1) readonly buffer K { uint kpool[]; };
layout(std430, binding = 2) readonly buffer V { uint vpool[]; };
layout(std430, binding = 3) writeonly buffer O { float o[]; };
layout(std430, binding = 4) readonly buffer Info { uint info[]; };
layout(std430, binding = 5) readonly buffer Tables { uint tables[]; };
layout(std430, binding = 6) writeonly buffer Part { float part[]; };
layout(std430, binding = 7) readonly buffer RowMap { uint rowmap[]; };
layout(push_constant) uniform P {
    uint rows; uint hq; uint hkv; uint dim; uint block_size; uint max_blocks; float scale;
    uint splits; uint chunk; uint mapped;
} p;
shared float s_m[MAXV][MAXG];
shared float s_l[MAXV][MAXG];
// [lane group][head][DSTRIDE]: a compile-time stride (a runtime p.dim stride made this kernel
// 2.4x slower on RADV); dim <= MAXD / KPI whenever KPI > 1.
const uint DSTRIDE = MAXD / KPI;
shared float s_acc[MAXV * MAXG * DSTRIDE];
void main() {
    uint group = p.hq / p.hkv;
    uint gblocks = (group + MAXG - 1) / MAXG;
    uint kvh = gl_WorkGroupID.x / gblocks;
    uint g0 = (gl_WorkGroupID.x % gblocks) * MAXG;
    uint ng = min(MAXG, group - g0);
    uint h0 = kvh * group + g0;
    uint listed = gl_WorkGroupID.y;
    uint row = p.mapped != 0u ? rowmap[listed] : listed;
    uint split = gl_WorkGroupID.z;
    uint seq = info[2 * row];
    uint keys = info[2 * row + 1] + 1;
    uint start = split * p.chunk;
    uint end = min(keys, start + p.chunk);
    uint sg = gl_SubgroupID;
    uint nsg = gl_NumSubgroups;
    uint lane = gl_SubgroupInvocationID;
    uint sgs = gl_SubgroupSize;
    uint words = p.dim / KV_N;
    uint ne = (words + sgs - 1) / sgs;
    uint kg = KPI > 1u ? lane / words : 0u;   // lane group
    uint wl = KPI > 1u ? lane % words : lane; // first word of this lane
    uint vs = sg * KPI + kg;
    const float LOG2E = 1.4426950408889634;
    KVEC qv[MAXG][MAXE];
    float m[MAXG];
    float l[MAXG];
    KVEC acc[MAXG][MAXE];
    for (uint g = 0; g < MAXG; g++) {
        m[g] = -1.0e30;
        l[g] = 0.0;
        for (uint e = 0; e < MAXE; e++) {
            uint i = wl + e * sgs;
            bool on = g < ng && e < ne && i < words;
            uint qb = (row * p.hq + h0 + g) * p.dim + KV_N * i;
            // K comes unscaled (kv_unpack_raw): its factor goes here.
            qv[g][e] = on ? KV_GATHER(q, qb) * (p.scale * LOG2E * KV_RAW_SCALE) : KVEC(0.0);
            acc[g][e] = KVEC(0.0);
        }
    }
    // Two keys per lane group per step: their reductions overlap and the softmax state is
    // rescaled once for both. Keys past `end` load a valid row and are masked out.
    uint stride = nsg * KPI;
    for (uint jb = start + sg * KPI; jb < end; jb += 2u * stride) {
        uint ja = jb + kg;
        uint jc = ja + stride;
        bool la = ja < end;
        bool lc = jc < end;
        KVEC kk[2][MAXE];
        KVEC vv[2][MAXE];
        for (uint u = 0; u < 2u; u++) {
            uint j = min(u == 0u ? ja : jc, end - 1u);
            uint slot = tables[seq * p.max_blocks + j / p.block_size] * p.block_size + j % p.block_size;
            uint base = (slot * p.hkv + kvh) * words;
            for (uint e = 0; e < MAXE; e++) {
                uint i = wl + e * sgs;
                bool on = e < ne && i < words;
                kk[u][e] = on ? kv_unpack_raw(kpool[base + i]) : KVEC(0.0);
                vv[u][e] = on ? kv_unpack_raw(vpool[base + i]) : KVEC(0.0);
            }
        }
        for (uint g = 0; g < MAXG; g++) {
            if (g >= ng) break;
            vec2 d = vec2(0.0);
            for (uint e = 0; e < MAXE; e++) d += vec2(dot(qv[g][e], kk[0][e]), dot(qv[g][e], kk[1][e]));
            vec2 sc;
            if (KPI == 1u) {
                sc = subgroupAdd(d);
            } else if (words == 32u) {
                sc = subgroupClusteredAdd(d, 32);
            } else if (words == 16u) {
                sc = subgroupClusteredAdd(d, 16);
            } else {
                sc = subgroupClusteredAdd(d, 8);
            }
            float mn = max(m[g], max(la ? sc.x : -1.0e30, lc ? sc.y : -1.0e30));
            float corr = exp2(m[g] - mn);
            float pa = la ? exp2(sc.x - mn) : 0.0;
            float pc = lc ? exp2(sc.y - mn) : 0.0;
            l[g] = l[g] * corr + pa + pc;
            for (uint e = 0; e < MAXE; e++) acc[g][e] = acc[g][e] * corr + pa * vv[0][e] + pc * vv[1][e];
            m[g] = mn;
        }
    }
    for (uint g = 0; g < MAXG; g++) {
        if (g >= ng) break;
        if (wl == 0u) {
            s_m[vs][g] = m[g];
            s_l[vs][g] = l[g];
        }
        for (uint e = 0; e < MAXE; e++) {
            uint i = wl + e * sgs;
            if (e < ne && i < words) KV_SCATTER(s_acc, (vs * MAXG + g) * DSTRIDE + KV_N * i, acc[g][e])
        }
    }
    barrier();
    uint t = gl_LocalInvocationID.x;
    for (uint idx = t; idx < ng * p.dim; idx += THREADS) {
        uint g = idx / p.dim;
        uint dd = idx % p.dim;
        float mx = -1.0e30;
        uint nv = nsg * KPI;
        for (uint v = 0; v < nv; v++) mx = max(mx, s_m[v][g]);
        float sum = 0.0;
        float a = 0.0;
        for (uint v = 0; v < nv; v++) {
            float c = exp2(s_m[v][g] - mx);
            sum += s_l[v][g] * c;
            a += s_acc[(v * MAXG + g) * DSTRIDE + dd] * c;
        }
        a *= KV_RAW_SCALE; // V came unscaled
        uint h = h0 + g;
        if (p.splits == 1u) {
            o[(row * p.hq + h) * p.dim + dd] = a / sum;
        } else {
            uint pb = ((listed * p.hq + h) * p.splits + split) * (p.dim + 2);
            part[pb + 2 + dd] = a;
            if (dd == 0u) {
                part[pb] = mx;
                part[pb + 1] = sum;
            }
        }
    }
}
