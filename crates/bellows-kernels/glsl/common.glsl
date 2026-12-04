// Shared helpers. bf16 weights are stored two per uint, element 2i in the low half.
float bf16_lo(uint packed) { return uintBitsToFloat(packed << 16); }
float bf16_hi(uint packed) { return uintBitsToFloat(packed & 0xffff0000u); }

// float8 e4m3 ("fn"): four bytes to floats, exactly. The 7 magnitude bits placed at f16 bits
// 13..7 give the same mantissa and an exponent bias of 15 instead of 7 (subnormals included),
// fixed by 2^8.
// fp8x4_raw leaves out the 2^8 for callers that fold it into another factor.
// fp8x4_half gives those f16 values (x 2^-8) as two packHalf2x16 words, without converting.
uvec2 fp8x4_half(uint v) {
    uint a = v & 0x7f7f7f7fu;
    uint s = v & 0x80808080u;
    uint p01 = ((a & 0x7fu) << 7) | ((s & 0x80u) << 8) | ((a & 0x7f00u) << 15) | ((s & 0x8000u) << 16);
    uint p23 = ((a & 0x7f0000u) >> 9) | ((s & 0x800000u) >> 8) | ((a & 0x7f000000u) >> 1) | (s & 0x80000000u);
    return uvec2(p01, p23);
}

vec4 fp8x4_raw(uint v) {
    uvec2 h = fp8x4_half(v);
    return vec4(unpackHalf2x16(h.x), unpackHalf2x16(h.y));
}

vec4 fp8x4(uint v) { return fp8x4_raw(v) * 256.0; }

// A float to e4m3, saturating at +-448, rounding to nearest even (through f16, the inverse of
// fp8x4).
uint fp8_byte(float v) {
    uint h = packHalf2x16(vec2(clamp(v, -448.0, 448.0) * (1.0 / 256.0), 0.0)) & 0xffffu;
    uint mag = h & 0x7fffu;
    mag = (mag + 0x3fu + ((mag >> 7) & 1u)) >> 7;
    return ((h >> 8) & 0x80u) | min(mag, 0x7eu);
}

uint pack_fp8x4(vec4 v) {
    return fp8_byte(v.x) | (fp8_byte(v.y) << 8) | (fp8_byte(v.z) << 16) | (fp8_byte(v.w) << 24);
}

// KV-cache words: KV_FP8 stores four e4m3 values per uint, otherwise two f16.
// kv_unpack_raw(w) * KV_RAW_SCALE == kv_unpack(w).
// KV_GATHER(a, i) reads the KV_N floats a[i ..] as a KVEC; KV_SCATTER(a, i, v) writes them
// (whole-vector forms keep the per-lane arrays in registers).
#if defined(KV_FP8)
#define KV_N 4u
#define KVEC vec4
KVEC kv_unpack(uint w) { return fp8x4(w); }
KVEC kv_unpack_raw(uint w) { return fp8x4_raw(w); }
const float KV_RAW_SCALE = 256.0;
#define KV_GATHER(a, i) vec4(a[(i)], a[(i) + 1], a[(i) + 2], a[(i) + 3])
#define KV_SCATTER(a, i, v) { a[(i)] = (v).x; a[(i) + 1] = (v).y; a[(i) + 2] = (v).z; a[(i) + 3] = (v).w; }
#else
#define KV_N 2u
#define KVEC vec2
KVEC kv_unpack(uint w) { return unpackHalf2x16(w); }
KVEC kv_unpack_raw(uint w) { return unpackHalf2x16(w); }
const float KV_RAW_SCALE = 1.0;
#define KV_GATHER(a, i) vec2(a[(i)], a[(i) + 1])
#define KV_SCATTER(a, i, v) { a[(i)] = (v).x; a[(i) + 1] = (v).y; }
#endif
