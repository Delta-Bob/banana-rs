// Qwen4: GGUF weight formats on the GPU. Rows are GGUF blocks as llama.cpp stores them, except that Q8_0 blocks
// get 2 pad bytes after the scale (36 bytes) and Q6_K blocks 2 at the end (212), so that every block is
// u32-aligned. A lane "task" is 64 consecutive weights of a row (a quarter of a 256-block, two Q8_0 blocks),
// dotted with activations in shared memory: XS(i) is activation i, laid out with one pad float per 64 so the
// lanes of a subgroup, which read 64 apart, hit distinct banks.
// The type is a specialization constant: each pipeline decodes exactly one format.
#include "common.glsl"
layout(constant_id = 0) const uint TY = 0u;
const uint T_F32 = 0u, T_F16 = 1u, T_BF16 = 2u, T_Q8_0 = 3u, T_Q4K = 4u, T_Q5K = 5u, T_Q6K = 6u, T_IQ4XS = 7u;
const uint BLK_BYTES[8] = uint[](4u, 2u, 2u, 36u, 144u, 176u, 212u, 136u);
const uint BLK_LEN[8] = uint[](1u, 1u, 1u, 32u, 256u, 256u, 256u, 256u);
const float IQ4NL[16] = float[](-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.);

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RoU32 { uint v[]; };

#define XP(i) ((i) + ((i) >> 6u))
uint byte_of(uint w, uint i) { return (w >> (8u * i)) & 255u; }
float lo16(uint w) { return unpackHalf2x16(w).x; }
float hi16(uint w) { return unpackHalf2x16(w).y; }
// 4 signed bytes of w
vec4 i8x4(uint w) { return vec4(ivec4(int(w) << 24, int(w) << 16, int(w) << 8, int(w)) >> 24); }

#ifdef XS
#ifndef NTD
#define NTD 1u
#endif
// acc[u] += the dot of task `t` of the row at `row` with XS(x0 + u xst + 64 t ...) for the first nt (<= NTD)
// activation vectors: the weights are decoded once for all of them, and each vector's sum is formed in the same
// order whatever nt. XS must be defined by the includer.
void dotn(uint64_t row, uint t, uint x0, uint xst, uint nt, inout float acc[NTD]) {
    RoU32 r = RoU32(row);
    uint xb = x0 + 64u * t;
    if (TY == T_F32) {
        [[unroll]] for (uint i = 0u; i < 64u; i++) {
            float w = uintBitsToFloat(r.v[64u * t + i]);
            [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += w * XS(xb + u * xst + i);
        }
    } else if (TY == T_F16 || TY == T_BF16) {
        [[unroll]] for (uint i = 0u; i < 32u; i++) {
            uint w = r.v[32u * t + i];
            vec2 v = TY == T_F16 ? unpackHalf2x16(w) : vec2(bf_lo(w), bf_hi(w));
            [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += v.x * XS(xb + u * xst + 2u * i) + v.y * XS(xb + u * xst + 2u * i + 1u);
        }
    } else if (TY == T_Q8_0) {
        [[unroll]] for (uint b = 0u; b < 2u; b++) {
            uint o = (2u * t + b) * 9u;          // 36-byte blocks = 9 words
            float s[NTD];
            [[unroll]] for (uint u = 0u; u < NTD; u++) s[u] = 0.0;
            [[unroll]] for (uint i = 0u; i < 8u; i++) {
                vec4 q = i8x4(r.v[o + 1u + i]);
                [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) {
                    uint xi = xb + u * xst + 32u * b + 4u * i;
                    s[u] += q.x * XS(xi) + q.y * XS(xi + 1u) + q.z * XS(xi + 2u) + q.w * XS(xi + 3u);
                }
            }
            float d = lo16(r.v[o]);
            [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += d * s[u];
        }
    } else if (TY == T_Q4K || TY == T_Q5K) {
        uint o = (t >> 2u) * (TY == T_Q4K ? 36u : 44u), j = t & 3u;
        uint dw = r.v[o];
        uint sc[3] = uint[](r.v[o + 1u], r.v[o + 2u], r.v[o + 3u]);
        // scale_min_k4 for sub-blocks 2j, 2j+1
        uint js = 2u * j, s1, m1, s2, m2;
        if (j < 2u) {
            s1 = byte_of(sc[js >> 2], js & 3u) & 63u; m1 = byte_of(sc[(js + 4u) >> 2], js & 3u) & 63u;
            s2 = byte_of(sc[(js + 1u) >> 2], (js + 1u) & 3u) & 63u; m2 = byte_of(sc[(js + 5u) >> 2], (js + 1u) & 3u) & 63u;
        } else {
            uint a = byte_of(sc[2], js - 4u), b = byte_of(sc[2], js - 3u);
            s1 = (a & 15u) | ((byte_of(sc[0], js - 4u) >> 6) << 4); m1 = (a >> 4) | ((byte_of(sc[1], js - 4u) >> 6) << 4);
            s2 = (b & 15u) | ((byte_of(sc[0], js - 3u) >> 6) << 4); m2 = (b >> 4) | ((byte_of(sc[1], js - 3u) >> 6) << 4);
        }
        uint qo = o + (TY == T_Q4K ? 4u : 12u) + 8u * j;
        float lo[NTD], hi[NTD], xl[NTD], xh[NTD];
        [[unroll]] for (uint u = 0u; u < NTD; u++) { lo[u] = 0.0; hi[u] = 0.0; xl[u] = 0.0; xh[u] = 0.0; }
        [[unroll]] for (uint i = 0u; i < 8u; i++) {
            uint w = r.v[qo + i];
            uint h = TY == T_Q5K ? r.v[o + 4u + i] : 0u;    // qh bytes 4i..4i+3: bit 2j (low half), 2j+1 (high)
            [[unroll]] for (uint c = 0u; c < 4u; c++) {
                uint l = 4u * i + c, q = byte_of(w, c), hb = byte_of(h, c);
                float wl = float((q & 15u) | (((hb >> js) & 1u) << 4)), wh = float((q >> 4) | (((hb >> (js + 1u)) & 1u) << 4));
                [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) {
                    float a = XS(xb + u * xst + l), b = XS(xb + u * xst + 32u + l);
                    lo[u] += wl * a;
                    hi[u] += wh * b;
                    xl[u] += a; xh[u] += b;
                }
            }
        }
        float d = lo16(dw), dm = hi16(dw);
        [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt)
            acc[u] += d * float(s1) * lo[u] - dm * float(m1) * xl[u] + d * float(s2) * hi[u] - dm * float(m2) * xh[u];
    } else if (TY == T_Q6K) {
        uint o = (t >> 2u) * 53u, j = t & 3u, n = j >> 1u, hn = j & 1u;
        uint scw[4] = uint[](r.v[o + 48u], r.v[o + 49u], r.v[o + 50u], r.v[o + 51u]);
        float d = lo16(r.v[o + 52u]);
        float a6[NTD];
        [[unroll]] for (uint u = 0u; u < NTD; u++) a6[u] = 0.0;
        [[unroll]] for (uint wh = 0u; wh < 2u; wh++) {
            [[unroll]] for (uint hl = 0u; hl < 2u; hl++) {      // l in [16 hl, 16 hl + 16): one scale
                uint si = 8u * n + hl + 2u * wh + 4u * hn;
                float s = float(int(byte_of(scw[si >> 2], si & 3u) << 24) >> 24);
                float part[NTD];
                [[unroll]] for (uint u = 0u; u < NTD; u++) part[u] = 0.0;
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    uint l0 = 16u * hl + 4u * i;
                    uint w = r.v[o + (64u * n + 32u * wh + l0) / 4u];
                    uint h = r.v[o + 32u + (32u * n + l0) / 4u];
                    [[unroll]] for (uint c = 0u; c < 4u; c++) {
                        uint q = (byte_of(w, c) >> (4u * hn)) & 15u;
                        q |= ((byte_of(h, c) >> (2u * wh + 4u * hn)) & 3u) << 4;
                        float wq = float(int(q) - 32);
                        [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) part[u] += wq * XS(xb + u * xst + 32u * wh + l0 + c);
                    }
                }
                [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) a6[u] += s * part[u];
            }
        }
        [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += a6[u] * d;
    } else if (TY == T_IQ4XS) {
        uint o = (t >> 2u) * 34u, j = t & 3u;
        uint w0 = r.v[o], sl = byte_of(r.v[o + 1u], j);
        float d = lo16(w0);
        uint sh = w0 >> 16;
        [[unroll]] for (uint sb = 0u; sb < 2u; sb++) {       // sub-block ib = 2j + sb
            uint ib = 2u * j + sb;
            int ls = int(((sl >> (4u * sb)) & 15u) | (((sh >> (2u * ib)) & 3u) << 4)) - 32;
            float s[NTD];
            [[unroll]] for (uint u = 0u; u < NTD; u++) s[u] = 0.0;
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint w = r.v[o + 2u + 4u * ib + i];
                [[unroll]] for (uint c = 0u; c < 4u; c++) {
                    uint q = byte_of(w, c), l = 32u * sb + 4u * i + c;   // byte l: values l (low), l + 16 (high)
                    float lw = IQ4NL[q & 15u], hw = IQ4NL[q >> 4];
                    [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) s[u] += lw * XS(xb + u * xst + l) + hw * XS(xb + u * xst + l + 16u);
                }
            }
            [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += d * float(ls) * s[u];
        }
    }
}

// The dot of task `t` of the row at `row` with XS(x0 + 64 t ...).
float dot64(uint64_t row, uint t, uint x0) {
    float acc[NTD];
    [[unroll]] for (uint u = 0u; u < NTD; u++) acc[u] = 0.0;
    dotn(row, t, x0, 0u, 1u, acc);
    return acc[0];
}
#endif

// Row bytes of k values of type TY.
uint row_bytes(uint k) { return k / BLK_LEN[TY] * BLK_BYTES[TY]; }

// Weights k .. k + 7 (k a multiple of 8) of the row at `row`, decoded to floats (the prefill GEMM's tile loads).
void decode8(uint64_t row, uint k, out float v[8]) {
    RoU32 r = RoU32(row);
    if (TY == T_F32) {
        [[unroll]] for (uint i = 0u; i < 8u; i++) v[i] = uintBitsToFloat(r.v[k + i]);
    } else if (TY == T_F16 || TY == T_BF16) {
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            uint w = r.v[k / 2u + i];
            vec2 x = TY == T_F16 ? unpackHalf2x16(w) : vec2(bf_lo(w), bf_hi(w));
            v[2u * i] = x.x; v[2u * i + 1u] = x.y;
        }
    } else if (TY == T_Q8_0) {
        uint o = (k >> 5) * 9u;
        float d = lo16(r.v[o]);
        vec4 a = i8x4(r.v[o + 1u + ((k & 31u) >> 2)]) * d, b = i8x4(r.v[o + 2u + ((k & 31u) >> 2)]) * d;
        v = float[](a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    } else if (TY == T_Q4K || TY == T_Q5K) {
        uint o = (k >> 8) * (TY == T_Q4K ? 36u : 44u), w = k & 255u, j = w >> 6, hi = (w >> 5) & 1u, l0 = w & 31u;
        uint sb = 2u * j + hi, s, m;
        uint sc[3] = uint[](r.v[o + 1u], r.v[o + 2u], r.v[o + 3u]);
        if (sb < 4u) {
            s = byte_of(sc[0], sb) & 63u; m = byte_of(sc[1], sb) & 63u;
        } else {
            uint a = byte_of(sc[2], sb - 4u);
            s = (a & 15u) | ((byte_of(sc[0], sb - 4u) >> 6) << 4); m = (a >> 4) | ((byte_of(sc[1], sb - 4u) >> 6) << 4);
        }
        uint dw = r.v[o];
        float ds = lo16(dw) * float(s), dm = hi16(dw) * float(m);
        uint qo = o + (TY == T_Q4K ? 4u : 12u) + 8u * j + l0 / 4u;
        [[unroll]] for (uint i = 0u; i < 2u; i++) {
            uint q = r.v[qo + i], h = TY == T_Q5K ? r.v[o + 4u + l0 / 4u + i] : 0u;
            [[unroll]] for (uint c = 0u; c < 4u; c++) {
                uint x = (byte_of(q, c) >> (4u * hi)) & 15u;
                if (TY == T_Q5K) x |= ((byte_of(h, c) >> sb) & 1u) << 4;
                v[4u * i + c] = ds * float(x) - dm;
            }
        }
    } else if (TY == T_Q6K) {
        uint o = (k >> 8) * 53u, w = k & 255u, j = w >> 6, n = j >> 1, hn = j & 1u, wh = (w >> 5) & 1u, l0 = w & 31u;
        uint si = 8u * n + (l0 >> 4) + 2u * wh + 4u * hn;
        float d = lo16(r.v[o + 52u]) * float(int(byte_of(r.v[o + 48u + (si >> 2)], si & 3u) << 24) >> 24);
        [[unroll]] for (uint i = 0u; i < 2u; i++) {
            uint ql = r.v[o + (64u * n + 32u * wh + l0) / 4u + i], qh = r.v[o + 32u + (32u * n + l0) / 4u + i];
            [[unroll]] for (uint c = 0u; c < 4u; c++) {
                uint q = ((byte_of(ql, c) >> (4u * hn)) & 15u) | (((byte_of(qh, c) >> (2u * wh + 4u * hn)) & 3u) << 4);
                v[4u * i + c] = d * float(int(q) - 32);
            }
        }
    } else if (TY == T_IQ4XS) {
        uint o = (k >> 8) * 34u, w = k & 255u, ib = w >> 5, nib = (w >> 4) & 1u, l0 = w & 15u;
        uint w0 = r.v[o];
        int ls = int(((byte_of(r.v[o + 1u], ib >> 1) >> (4u * (ib & 1u))) & 15u) | (((w0 >> (16u + 2u * ib)) & 3u) << 4)) - 32;
        float d = lo16(w0) * float(ls);
        [[unroll]] for (uint i = 0u; i < 2u; i++) {
            uint q = r.v[o + 2u + 4u * ib + l0 / 4u + i];
            [[unroll]] for (uint c = 0u; c < 4u; c++) v[4u * i + c] = d * IQ4NL[(byte_of(q, c) >> (4u * nib)) & 15u];
        }
    }
}
