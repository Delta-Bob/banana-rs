// Expert weight decoding shared by moe_up and moe_down. Codes become f16 by bit moves alone: E2M1 is an f16
// with an exponent 2^14 too small, E4M3 one 2^8 too small, so callers fold 16384 / 256 into the row factor.
float dot8(uint w, vec4 a, vec4 b) { // 8 E2M1 nibbles (value j at bits 4j), as pairs (j, j+4)
    vec2 h0 = unpackHalf2x16(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12));
    vec2 h1 = unpackHalf2x16(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8));
    vec2 h2 = unpackHalf2x16(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4));
    vec2 h3 = unpackHalf2x16(((w & 0x70007000u) >> 3) | (w & 0x80008000u));
    return h0.x * a.x + h1.x * a.y + h2.x * a.z + h3.x * a.w + h0.y * b.x + h1.y * b.y + h2.y * b.z + h3.y * b.w;
}
float dot4(uint w, vec4 a) { // 4 E4M3 bytes, as pairs (0, 2) and (1, 3)
    vec2 h0 = unpackHalf2x16(((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8));
    vec2 h1 = unpackHalf2x16(((w & 0x7F007F00u) >> 1) | (w & 0x80008000u));
    return h0.x * a.x + h1.x * a.y + h0.y * a.z + h1.y * a.w;
}
// Activations sit in shared memory padded by one vec4 per chunk (8 vec4 for NVFP4, 4 for MXFP8), so the lanes
// of a row, which read consecutive chunks, hit different banks (unpadded they conflicted ~4-way: 3x slower).
#define PAD(fmt, i) ((i) + ((i) >> ((fmt) == 0u ? 3u : 2u)))
// acc += one weight row (codes at byte address `codes`, scales at `scales`) · VEC[off ..], over uvec4 chunks
// q0, q0+stride, ... (n of them, a literal): lanes interleave so each load reads contiguous memory.
// NVFP4 (fmt 0): uvec4 = 32 values, two E4M3 scales. MXFP8 (fmt 1): uvec4 = 16 values, one UE8M0 per 32.
#define ROW_DOT(acc, fmt, codes, scales, q0, n, stride, VEC, off)                                         \
    {                                                                                                     \
        RoVec4 c_ = RoVec4(codes);                                                                        \
        RwU32 s_ = RwU32(scales);                                                                         \
        [[unroll]] for (uint k_ = 0u; k_ < n; k_++) {                                                     \
            uint q = q0 + k_ * stride;                                                                    \
            uvec4 w = c_.v[q];                                                                            \
            if (fmt == 0u) {                                                                              \
                uint sw = s_.v[q >> 1], sh = (q & 1u) * 16u, o = PAD(0u, off + 8u * q);                           \
                acc += e4m3((sw >> sh) & 255u) * (dot8(w.x, VEC[o], VEC[o + 1u]) + dot8(w.y, VEC[o + 2u], VEC[o + 3u])) \
                     + e4m3((sw >> (sh + 8u)) & 255u) * (dot8(w.z, VEC[o + 4u], VEC[o + 5u]) + dot8(w.w, VEC[o + 6u], VEC[o + 7u])); \
            } else {                                                                                      \
                uint o = PAD(1u, off + 4u * q);                                                           \
                acc += ue8m0((s_.v[q >> 3] >> (((q >> 1) & 3u) * 8u)) & 255u)                            \
                     * (dot4(w.x, VEC[o]) + dot4(w.y, VEC[o + 1u]) + dot4(w.z, VEC[o + 2u]) + dot4(w.w, VEC[o + 3u])); \
            }                                                                                             \
        }                                                                                                 \
    }
