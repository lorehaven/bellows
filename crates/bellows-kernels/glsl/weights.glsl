// Weight formats of the matmul kernels, chosen by a define before this file is included:
//   W_BF16: bf16, W [N, K] as uvec4 (8 weights per load).
//   W_FP8:  float8 e4m3, W [N, K] as uvec2 (8 weights per load), f32 scales [ceil(N / bn),
//           kblocks] at binding 3: per tensor (bn = N, bk = K), per output channel (bn = 1,
//           bk = K) or per 128 x 128 block (bn = bk = 128). bk % 8 == 0.
//   W_INT4: unsigned 4-bit, W [N, K / 8] as uint (8 weights per load, k = 8j + i at bits 4i),
//           per group of bk along K a uint [N, kblocks] at binding 3 holding
//           packHalf2x16(scale, zero): w = (q - zero) * scale. bk % 8 == 0, bn = 1.
//   W_GGUF: llama.cpp GGUF blocks, the ggml type id in the specialization constant
//           GGML_TYPE_ID names; each row k / QK blocks in 4-byte aligned slots of SLOT words.
//           wload only carries j; wdecode reads the block (see gguf_decode).
// All: wload(n, j) loads the 8 weights k = 8j .. 8j + 7 of row n, wdecode scales them.
#include "common.glsl"

#if defined(W_BF16)
layout(std430, binding = 1) readonly buffer W { uvec4 w[]; };
#elif defined(W_FP8)
layout(std430, binding = 1) readonly buffer W { uvec2 w[]; };
layout(std430, binding = 3) readonly buffer WS { float wscale[]; };
#elif defined(W_INT4)
layout(std430, binding = 1) readonly buffer W { uint w[]; };
layout(std430, binding = 3) readonly buffer WS { uint wscale[]; };
#elif defined(W_GGUF)
layout(std430, binding = 1) readonly buffer W { uint w[]; };
layout(constant_id = GGML_TYPE_ID) const uint GGML_TYPE = 8;
// i-quant tables: iq2xxs_grid (512 words), iq3xxs_grid (256), the 16 IQ4 levels (f32 bits). A
// buffer rather than const arrays: dynamically indexed const arrays end up in scratch memory.
layout(std430, binding = 3) readonly buffer WT { uint gtab[]; };
// With GGUF_SHARED_TABLES (the matvec), the part of the tables the type uses is copied to
// shared memory first (gguf_tables_to_shared): faster lookups than the buffer's.
#if defined(GGUF_SHARED_TABLES)
shared uint stab[784];
uint gtab_at(uint i) { return stab[i]; }
#else
uint gtab_at(uint i) { return gtab[i]; }
#endif
uvec2 iq2xxs_grid(uint i) { return uvec2(gtab_at(2u * i), gtab_at(2u * i + 1u)); }
uint iq3xxs_grid(uint i) { return gtab_at(512u + i); }
float iq4nl_value(uint i) { return uintBitsToFloat(gtab_at(768u + i)); }
#else
#error "define W_BF16, W_FP8, W_INT4 or W_GGUF"
#endif

layout(std430, binding = 2) buffer Y { float y[]; };

// Push constants shared by the matmul kernels (MoE kernels add three); with `has_bias`, y[m, n] += bias[n]
// (binding 4). Rows of y are `ystride` floats apart (n, or wider when y is a column range of a
// larger output).
layout(push_constant) uniform P {
    uint m; uint n; uint k; uint accumulate;
    uint bn; uint bk; uint kblocks; uint has_bias;
    uint ystride;
#if defined(MOE)
    // Expert lists hold `cap` pair ids each; x row of a pair = pair / xdiv; `experts` lists.
    uint cap; uint xdiv; uint experts;
#endif
} p;
layout(std430, binding = 4) readonly buffer B { float bias[]; };

// The value stored at y[yi] (column n) for a dot product v.
float y_out(uint yi, uint n, float v) {
    if (p.has_bias != 0u) v += bias[n];
    return p.accumulate != 0u ? y[yi] + v : v;
}


// Raw load of the 8 weights k = 8j .. 8j + 7 of row n (j counts groups of 8).
#if defined(W_BF16)
#define W_RAW uvec4
W_RAW wload(uint n, uint j) { return w[n * (p.k / 8) + j]; }
void wdecode(W_RAW q, uint n, uint j, out vec4 lo, out vec4 hi) {
    lo = vec4(bf16_lo(q.x), bf16_hi(q.x), bf16_lo(q.y), bf16_hi(q.y));
    hi = vec4(bf16_lo(q.z), bf16_hi(q.z), bf16_lo(q.w), bf16_hi(q.w));
}
#define W_ZERO uvec4(0)
#elif defined(W_INT4)
#define W_RAW uint
W_RAW wload(uint n, uint j) { return w[n * (p.k / 8) + j]; }
void wdecode(W_RAW q, uint n, uint j, out vec4 lo, out vec4 hi) {
    vec2 sz = unpackHalf2x16(wscale[n * p.kblocks + (8 * j) / p.bk]);
    lo = (vec4((uvec4(q) >> uvec4(0, 4, 8, 12)) & 0xfu) - sz.y) * sz.x;
    hi = (vec4((uvec4(q) >> uvec4(16, 20, 24, 28)) & 0xfu) - sz.y) * sz.x;
}
#define W_ZERO 0u
#elif defined(W_GGUF)
// Weights per block and 4-byte words per block slot of each type.
const uint QK = (GGML_TYPE == 12u || GGML_TYPE == 13u || GGML_TYPE == 14u || GGML_TYPE == 16u || GGML_TYPE == 18u || GGML_TYPE == 23u) ? 256u : 32u;
const uint SLOT = GGML_TYPE == 2u ? 5u : GGML_TYPE == 3u ? 5u : GGML_TYPE == 6u ? 6u : GGML_TYPE == 7u ? 6u
    : GGML_TYPE == 8u ? 9u : GGML_TYPE == 20u ? 5u : GGML_TYPE == 12u ? 36u : GGML_TYPE == 13u ? 44u
    : GGML_TYPE == 14u ? 53u : GGML_TYPE == 23u ? 34u : GGML_TYPE == 18u ? 25u : 17u;

uint gbyte(uint base, uint off) { return (w[base + (off >> 2)] >> (8u * (off & 3u))) & 0xffu; }
uint gu32(uint base, uint off) {
    uint a = base + (off >> 2);
    uint sh = 8u * (off & 3u);
    return sh == 0u ? w[a] : (w[a] >> sh) | (w[a + 1u] << (32u - sh));
}
float ghalf(uint base, uint off) {
    uint word = w[base + (off >> 2)];
    return unpackHalf2x16((off & 2u) != 0u ? word >> 16 : word).x;
}
// ggml's ksigns_iq2xs: 7 sign bits and an eighth making the count of minus signs even.
uint ksign(uint i) { i &= 127u; return i | ((bitCount(i) & 1u) << 7); }
// Q4_K / Q5_K: 6-bit scale (x) and min (y) of sub-block j from the 12 packed bytes at off.
vec2 scale_min_k4(uint base, uint off, uint j) {
    if (j < 4u) return vec2(gbyte(base, off + j) & 63u, gbyte(base, off + j + 4u) & 63u);
    uint a = gbyte(base, off + j + 4u);
    return vec2((a & 0xfu) | ((gbyte(base, off + j - 4u) >> 6) << 4), (a >> 4) | ((gbyte(base, off + j) >> 6) << 4));
}

// The words holding the quants of weights e .. e + 7 (e % 8 == 0) of the block at word base,
// loaded ahead of gguf_decode so the matvec's unrolled loads overlap (types 2, 3, 6, 7 and 20
// load in gguf_decode). Block scales are read in gguf_decode: neighbouring threads share them.
uvec4 gguf_load(uint base, uint e) {
    if (GGML_TYPE == 8u) return uvec4(w[base + e / 4u], w[base + e / 4u + 1u], w[base + e / 4u + 2u], w[base]);
    if (GGML_TYPE == 12u || GGML_TYPE == 13u) {
        uint sub = e / 32u;
        uint l0 = e % 32u;
        uint qa = base + ((GGML_TYPE == 13u ? 48u : 16u) + 32u * (sub / 2u) + l0) / 4u;
        uint ha = base + (16u + l0) / 4u;
        return GGML_TYPE == 13u ? uvec4(w[qa], w[qa + 1u], w[ha], w[ha + 1u]) : uvec4(w[qa], w[qa + 1u], 0u, 0u);
    }
    if (GGML_TYPE == 14u) {
        uint half_ = e / 128u;
        uint quarter = (e % 128u) / 32u;
        uint l0 = e % 32u;
        uint la = base + (64u * half_ + l0 + ((quarter & 1u) != 0u ? 32u : 0u)) / 4u;
        uint ha = base + (128u + 32u * half_ + l0) / 4u;
        return uvec4(w[la], w[la + 1u], w[ha], w[ha + 1u]);
    }
    if (GGML_TYPE == 23u) {
        uint ib = e / 32u;
        uint qa = base + (8u + 16u * ib + (e & 15u)) / 4u;
        return uvec4(w[base], w[base + 1u], w[qa], w[qa + 1u]);
    }
    if (GGML_TYPE == 18u) {
        uint ib = e / 32u;
        uint l = (e % 32u) / 8u;
        return uvec4(w[base], w[base + 16u + ib], w[base + 17u + ib], w[base + (2u + 8u * ib + 2u * l) / 4u]);
    }
    if (GGML_TYPE == 16u) {
        uint ib = e / 32u;
        return uvec4(w[base], w[base + 2u * ib], w[base + 2u * ib + 1u], w[base + 2u * ib + 2u]);
    }
    return uvec4(0u);
}

// Bytes 0..3 of a word as floats (one v_cvt_f32_ubyte each on AMD).
vec4 bytes4(uint w) { return vec4((uvec4(w) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu); }
// x with its sign flipped where bit i of s (i = 0..3, from bit `at`) is set.
vec4 signs4(vec4 x, uint s, uint at) {
    uvec4 b = ((uvec4(s) >> (uvec4(0u, 1u, 2u, 3u) + at)) & 1u) << 31;
    return uintBitsToFloat(floatBitsToUint(x) ^ b);
}

// The 8 weights at e .. e + 7 (e % 8 == 0) of the block at word base, r from gguf_load, as
// sc * (lo, hi): the scale shared by the 8 is returned apart, so the matvec multiplies once per
// dot product instead of once per weight. Types with a per-block offset return sc = 1.
void gguf_decode(uint base, uint e, uvec4 r, out vec4 lo, out vec4 hi, out float sc) {
    float v[8];
    sc = 1.0;
    if (GGML_TYPE == 8u) { // Q8_0: the 8 bytes at 2 + e straddle three words.
        sc = unpackHalf2x16(r.w).x;
        uint a = (r.x >> 16) | (r.y << 16);
        uint b = (r.y >> 16) | (r.z << 16);
        lo = vec4(ivec4(uvec4(a) << uvec4(24u, 16u, 8u, 0u)) >> 24);
        hi = vec4(ivec4(uvec4(b) << uvec4(24u, 16u, 8u, 0u)) >> 24);
        return;
    } else if (GGML_TYPE == 2u || GGML_TYPE == 3u || GGML_TYPE == 20u) { // Q4_0, Q4_1, IQ4_NL
        float d = ghalf(base, 0u);
        float m = GGML_TYPE == 3u ? ghalf(base, 2u) : 0.0;
        uint qs = GGML_TYPE == 3u ? 4u : 2u;
        for (uint i = 0u; i < 8u; i++) {
            uint idx = e + i;
            uint q = idx < 16u ? gbyte(base, qs + idx) & 0xfu : gbyte(base, qs + idx - 16u) >> 4;
            v[i] = GGML_TYPE == 20u ? d * iq4nl_value(q) : GGML_TYPE == 2u ? (float(q) - 8.0) * d : float(q) * d + m;
        }
    } else if (GGML_TYPE == 6u || GGML_TYPE == 7u) { // Q5_0, Q5_1
        bool one = GGML_TYPE == 7u;
        float d = ghalf(base, 0u);
        float m = one ? ghalf(base, 2u) : 0.0;
        uint qh = gu32(base, one ? 4u : 2u);
        uint qs = one ? 8u : 6u;
        for (uint i = 0u; i < 8u; i++) {
            uint idx = e + i;
            uint lo4 = idx < 16u ? gbyte(base, qs + idx) & 0xfu : gbyte(base, qs + idx - 16u) >> 4;
            uint q = lo4 | (((qh >> idx) & 1u) << 4);
            v[i] = one ? float(q) * d + m : (float(q) - 16.0) * d;
        }
    } else if (GGML_TYPE == 12u || GGML_TYPE == 13u) { // Q4_K, Q5_K
        float d = ghalf(base, 0u);
        float dmin = ghalf(base, 2u);
        uint sub = e / 32u;
        vec2 sm = scale_min_k4(base, 4u, sub);
        float dl = d * sm.x;
        float ml = dmin * sm.y;
        uint shift = (sub & 1u) != 0u ? 4u : 0u;
        // The 8 quant bytes and (Q5_K) the 8 high-bit bytes are each two aligned words.
        uvec2 q2 = r.xy;
        uvec2 h2 = r.zw;
        for (uint i = 0u; i < 8u; i++) {
            uint word = i < 4u ? q2.x : q2.y;
            uint q = (word >> (8u * (i % 4u) + shift)) & 0xfu;
            if (GGML_TYPE == 13u) q |= (((i < 4u ? h2.x : h2.y) >> (8u * (i % 4u) + sub)) & 1u) << 4;
            v[i] = dl * float(q) - ml;
        }
    } else if (GGML_TYPE == 14u) { // Q6_K
        float d = ghalf(base, 208u);
        uint half_ = e / 128u;
        uint quarter = (e % 128u) / 32u;
        uint l0 = e % 32u;
        sc = d * float(int(gbyte(base, 192u + 8u * half_ + l0 / 16u + 2u * quarter) << 24) >> 24);
        uint lshift = quarter >= 2u ? 4u : 0u;
        uvec4 sh = uvec4(0u, 8u, 16u, 24u);
        uvec4 l1 = (uvec4(r.x) >> (sh + lshift)) & 0xfu;
        uvec4 l2 = (uvec4(r.y) >> (sh + lshift)) & 0xfu;
        uvec4 h1 = (uvec4(r.z) >> (sh + 2u * quarter)) & 3u;
        uvec4 h2 = (uvec4(r.w) >> (sh + 2u * quarter)) & 3u;
        lo = vec4(l1 | (h1 << 4)) - 32.0;
        hi = vec4(l2 | (h2 << 4)) - 32.0;
        return;
    } else if (GGML_TYPE == 23u) { // IQ4_XS
        uint w0 = r.x;
        float d = unpackHalf2x16(w0).x;
        uint ib = e / 32u;
        uint sl = (r.y >> (8u * (ib / 2u))) & 0xffu;
        uint ls = ((sl >> (4u * (ib % 2u))) & 0xfu) | (((w0 >> (16u + 2u * ib)) & 3u) << 4);
        sc = d * (float(ls) - 32.0);
        // Weights r0 .. r0 + 7 are nibbles of the 8 aligned bytes at 8 + 16 ib + (r0 % 16).
        uint shift = (e % 32u) >= 16u ? 4u : 0u;
        uvec4 sh = uvec4(0u, 8u, 16u, 24u) + shift;
        uvec4 a = (uvec4(r.z) >> sh) & 0xfu;
        uvec4 b = (uvec4(r.w) >> sh) & 0xfu;
        lo = vec4(iq4nl_value(a.x), iq4nl_value(a.y), iq4nl_value(a.z), iq4nl_value(a.w));
        hi = vec4(iq4nl_value(b.x), iq4nl_value(b.y), iq4nl_value(b.z), iq4nl_value(b.w));
        return;
    } else if (GGML_TYPE == 18u) { // IQ3_XXS
        uint l = (e % 32u) / 8u;
        // The scale/sign word at byte 66 + 4 ib straddles words 16 + ib and 17 + ib; the two
        // grid indices at byte 2 + 8 ib + 2 l share one word.
        uint aux = (r.y >> 16) | (r.z << 16);
        sc = unpackHalf2x16(r.x).x * (0.5 + float(aux >> 28)) * 0.5;
        uint s = ksign(aux >> (7u * l));
        uint pair = r.w >> ((l & 1u) == 0u ? 16u : 0u);
        // Scaled per weight, as written: the sign-bit and per-dot-product scale forms of the
        // sub-block path made this (3 rows and more) about 10% slower.
        float db = sc;
        sc = 1.0;
        uint g1 = iq3xxs_grid(pair & 0xffu);
        uint g2 = iq3xxs_grid((pair >> 8) & 0xffu);
        for (uint i = 0u; i < 4u; i++) {
            v[i] = db * float((g1 >> (8u * i)) & 0xffu) * (((s >> i) & 1u) != 0u ? -1.0 : 1.0);
            v[i + 4u] = db * float((g2 >> (8u * i)) & 0xffu) * (((s >> (i + 4u)) & 1u) != 0u ? -1.0 : 1.0);
        }
    } else { // IQ2_XXS (16)
        uint l = (e % 32u) / 8u;
        // a0 and a1 sit at bytes 2 + 8 ib and 6 + 8 ib: halves of three words.
        uint a0 = (r.y >> 16) | (r.z << 16);
        uint a1 = (r.z >> 16) | (r.w << 16);
        sc = unpackHalf2x16(r.x).x * (0.5 + float(a1 >> 28)) * 0.25;
        uvec2 g = iq2xxs_grid((a0 >> (8u * l)) & 0xffu);
        uint s = ksign(a1 >> (7u * l));
        lo = signs4(bytes4(g.x), s, 0u);
        hi = signs4(bytes4(g.y), s, 4u);
        return;
    }
    lo = vec4(v[0], v[1], v[2], v[3]);
    hi = vec4(v[4], v[5], v[6], v[7]);
}

#define W_RAW uvec4
W_RAW wload(uint n, uint j) {
    uint e = 8u * j;
    return gguf_load((n * (p.k / QK) + e / QK) * SLOT, e % QK);
}
// The 8 weights as s * (lo, hi).
void wdecode_s(W_RAW q, uint n, uint j, out vec4 lo, out vec4 hi, out float s) {
    uint e = 8u * j;
    gguf_decode((n * (p.k / QK) + e / QK) * SLOT, e % QK, q, lo, hi, s);
}
void wdecode(W_RAW q, uint n, uint j, out vec4 lo, out vec4 hi) {
    float s;
    wdecode_s(q, n, j, lo, hi, s);
    lo *= s;
    hi *= s;
}
#define W_SCALED
#define W_ZERO uvec4(0u)
#else
#define W_RAW uvec2
W_RAW wload(uint n, uint j) { return w[n * (p.k / 8) + j]; }
void wdecode(W_RAW q, uint n, uint j, out vec4 lo, out vec4 hi) {
    float s = wscale[(n / p.bn) * p.kblocks + (8 * j) / p.bk];
    lo = fp8x4(q.x) * s;
    hi = fp8x4(q.y) * s;
}
#define W_ZERO uvec2(0)

// Whether the scale is constant along K (per tensor or per output channel). The matvec and
// GEMM kernels then skip wdecode's per-weight scaling and the integer divisions that find the
// scale: they take fp8x4_raw (or the f16 bits), and scale each output once with
// fp8_column_scale.
bool fp8_late_scale() {
    return p.bk >= p.k && (p.bn == 1u || p.bn >= p.n);
}

// 256 * the scale of output column n (when fp8_late_scale).
float fp8_column_scale(uint n) {
    return 256.0 * wscale[p.bn == 1u ? n : 0u];
}
#endif
