// Body of qkv_rope_store_*.comp (KV words: see KV_N in common.glsl).
// After the fused QKV projection, one pass per (head slot, row): query heads get the optional
// per-head RMS norm and the rotary embedding and go to q; key heads the same, then into the
// paged K cache; value heads straight into the V cache.
// qkv f32 rows of `stride` floats starting with (hq + 2 hkv) * dim (q heads, then k, then v;
// more columns may follow, such as an output gate); q f32 [rows, hq, dim];
// pools uint [slots, hkv, dim / KV_N] (f16 pairs, or four e4m3 bytes); norm weights bf16 [dim]
// (plus `norm_offset`);
// rope as in rope.comp ("rotate half" within the first `rot` dims, cos/sin pairs per position,
// rot / 2 pairs per position; the other dims pass through). dim <= 256, a multiple of 4.
// Grid: x = hq + 2 hkv, y = rows.
#include "common.glsl"
layout(local_size_x = 128) in;
layout(std430, binding = 0) readonly buffer QKV { float qkv[]; };
layout(std430, binding = 1) readonly buffer Pos { uint positions[]; };
layout(std430, binding = 2) readonly buffer CS { float cs[]; };
layout(std430, binding = 3) readonly buffer Slots { uint slots[]; };
layout(std430, binding = 4) readonly buffer QN { uint qn[]; };
layout(std430, binding = 5) readonly buffer KN { uint kn[]; };
layout(std430, binding = 6) writeonly buffer Qo { float q[]; };
layout(std430, binding = 7) writeonly buffer KP { uint kpool[]; };
layout(std430, binding = 8) writeonly buffer VP { uint vpool[]; };
layout(push_constant) uniform P { uint rows; uint hq; uint hkv; uint dim; float eps; uint norm; uint rot; uint stride; float norm_offset; } p;
shared float red[128];
shared float head[256];

float weight(uint i, bool is_q) {
    uint packed = is_q ? qn[i >> 1] : kn[i >> 1];
    return ((i & 1u) == 0u ? bf16_lo(packed) : bf16_hi(packed)) + p.norm_offset;
}

void main() {
    uint slot_h = gl_WorkGroupID.x;
    uint row = gl_WorkGroupID.y;
    uint t = gl_LocalInvocationID.x;
    uint src = row * p.stride + slot_h * p.dim;
    if (slot_h >= p.hq + p.hkv) {
        // Value head: pairs (2t, 2t + 1) into the cache.
        uint vh = slot_h - p.hq - p.hkv;
        uint words = p.dim / KV_N;
        if (t < words) {
            uint at = (slots[row] * p.hkv + vh) * words + t;
#if defined(KV_FP8)
            uint s4 = src + 4 * t;
            vpool[at] = pack_fp8x4(vec4(qkv[s4], qkv[s4 + 1], qkv[s4 + 2], qkv[s4 + 3]));
#else
            vpool[at] = packHalf2x16(vec2(qkv[src + 2 * t], qkv[src + 2 * t + 1]));
#endif
        }
        return;
    }
    bool is_q = slot_h < p.hq;
    // Elements t and t + 128.
    bool lo = t < p.dim;
    bool hi = t + 128 < p.dim;
    float a = lo ? qkv[src + t] : 0.0;
    float b = hi ? qkv[src + t + 128] : 0.0;
    if (p.norm != 0u) {
        red[t] = a * a + b * b;
        barrier();
        for (uint k = 64; k > 0; k >>= 1) {
            if (t < k) red[t] += red[t + k];
            barrier();
        }
        float scale = inversesqrt(red[0] / float(p.dim) + p.eps);
        if (lo) a *= scale * weight(t, is_q);
        if (hi) b *= scale * weight(t + 128, is_q);
    }
    if (lo) head[t] = a;
    if (hi) head[t + 128] = b;
    barrier();
    // Rotate-half pairs (t, t + rot / 2).
    uint hr = p.rot / 2;
    if (t < hr) {
        float x0 = head[t];
        float x1 = head[t + hr];
        uint c = (positions[row] * hr + t) * 2;
        float cosv = cs[c];
        float sinv = cs[c + 1];
        head[t] = x0 * cosv - x1 * sinv;
        head[t + hr] = x1 * cosv + x0 * sinv;
    }
    barrier();
    if (is_q) {
        uint qb = (row * p.hq + slot_h) * p.dim;
        if (lo) q[qb + t] = head[t];
        if (hi) q[qb + t + 128] = head[t + 128];
        return;
    }
    uint words = p.dim / KV_N;
    if (t < words) {
        uint at = (slots[row] * p.hkv + slot_h - p.hq) * words + t;
#if defined(KV_FP8)
        kpool[at] = pack_fp8x4(vec4(head[4 * t], head[4 * t + 1], head[4 * t + 2], head[4 * t + 3]));
#else
        kpool[at] = packHalf2x16(vec2(head[2 * t], head[2 * t + 1]));
#endif
    }
}
