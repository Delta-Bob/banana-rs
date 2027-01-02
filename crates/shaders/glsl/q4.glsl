// Qwen4: GGUF weight formats on the GPU. Rows are GGUF blocks as llama.cpp stores them, except that Q6_K blocks
// get 6 pad bytes at the end (216) to be 8-byte aligned, and IQ3_S blocks are qs [64] | qh [8] | signs [32] | scales [4] |
// d | 2 pad bytes (112: the f16 scale moved from the front, so every field is aligned). Q8_0 blocks stay 34 bytes: a pair of them (a task) is
// u32-aligned, the second block's quants too. A lane "task" is 64 consecutive weights of a row (a quarter of a
// 256-block, two Q8_0 blocks),
// dotted with activations in shared memory: XS(i) is activation i, laid out with 4 pad floats per 64 (tasks start 16-byte aligned) so the
// lanes of a subgroup, which read 64 apart, hit distinct banks.
// The type is a specialization constant: each pipeline decodes exactly one format.
#include "common.glsl"
layout(constant_id = 0) const uint TY = 0u;
const uint T_F32 = 0u, T_F16 = 1u, T_BF16 = 2u, T_Q8_0 = 3u, T_Q4K = 4u, T_Q5K = 5u, T_Q6K = 6u, T_IQ4XS = 7u;
// codebook types (experts only): blocks of 256 as stored, only 2-byte aligned
const uint T_IQ2XXS = 8u, T_IQ2XS = 9u, T_IQ2S = 10u, T_IQ3XXS = 11u, T_IQ3S = 12u, T_IQ1M = 13u, T_Q4_1 = 14u;
const uint T_MXFP4 = 15u;   // laid out as IQ4_XS: 8 exponent bytes, then the codes (`lin.rs` mxfp4)
const uint BLK_BYTES[16] = uint[](4u, 2u, 2u, 34u, 144u, 176u, 216u, 136u, 66u, 74u, 82u, 98u, 112u, 56u, 20u, 136u);
const uint BLK_LEN[16] = uint[](1u, 1u, 1u, 32u, 256u, 256u, 256u, 256u, 256u, 256u, 256u, 256u, 256u, 256u, 32u, 256u);
// the IQ4_NL values -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113, as signed bytes 4 to a word (an
// array indexed at run time would live in slow scratch memory)
float iq4nl(uint q) {
    if (TY == T_MXFP4) { float v = float((0xC8643210u >> (4u * (q & 7u))) & 15u); return q > 7u ? -v : v; }
    uint w = q < 4u ? 0xBFAD9881u : q < 8u ? 0xF6EADDCFu : q < 12u ? 0x26190D01u : 0x71594535u;
    return float(int(w << (24u - 8u * (q & 3u))) >> 24);
}

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RoU32 { uint v[]; };
// Q4_K / Q5_K blocks (144, 176 bytes) are read 16 bytes at a time: rows and blobs start 16-byte aligned
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer RoV4 { uvec4 v[]; };
// a Q8_0 task (two 34-byte blocks, 17 words) is read 8 bytes at a time, from the 8-byte boundary at or before it
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer RoV2 { uvec2 v[]; };

#define XP(i) ((i) + 4u * ((i) >> 6u))
uint byte_of(uint w, uint i) { return (w >> (8u * i)) & 255u; }
float mx_scale(uint e) { return e < 2u ? 0.0 : uintBitsToFloat((e - 1u) << 23); }   // 2^(e - 128): the levels are doubled
float lo16(uint w) { return unpackHalf2x16(w).x; }
float hi16(uint w) { return unpackHalf2x16(w).y; }

// The IQ codebooks (model::ggml::IQ_GRIDS, a buffer the includer points q4_grid at), in words: entries of 8 bytes
// (IQ2, IQ1: two words) or 4 (IQ3: one word). The word offsets of each table:
uint64_t q4_grid = 0ul;
const uint G_IQ2XXS = 0u, G_IQ2XS = 512u, G_IQ2S = 1536u, G_IQ3XXS = 3584u, G_IQ3S = 3840u, G_IQ1S = 4352u;
#ifdef GRID_LDS
// the includer keeps this type's codebook in shared memory: grid_init before its first barrier
const uint GRID_0 = TY == T_IQ2XS ? G_IQ2XS : TY == T_IQ2S ? G_IQ2S : TY == T_IQ3XXS ? G_IQ3XXS : TY == T_IQ3S ? G_IQ3S : TY == T_IQ1M ? G_IQ1S : 0u;
const uint GRID_N = TY == T_IQ2XXS ? 512u : TY == T_IQ2XS ? 1024u : TY == T_IQ2S ? 2048u : TY == T_IQ3XXS ? 256u : TY == T_IQ3S ? 512u : TY == T_IQ1M ? 4096u : 1u;
shared uint gs[GRID_N];
void grid_init(uint tid) { if (TY >= T_IQ2XXS) for (uint i = tid; i < GRID_N; i += 256u) gs[i] = RoU32(q4_grid).v[GRID_0 + i]; }
uint gw(uint i) { return gs[i - GRID_0]; }
#else
uint gw(uint i) { return RoU32(q4_grid).v[i]; }
#endif
// the 4 bytes at an even address
uint w2(uint64_t a) {
    RoU32 r = RoU32(a & ~3ul);
    return (a & 2ul) == 0ul ? r.v[0] : (r.v[0] >> 16) | (r.v[1] << 16);
}
// ggml's ksigns_iq2xs[i & 127]: 7 sign bits and an 8th that makes their count even
uint ksg(uint i) { i &= 127u; return i | ((bitCount(i) & 1u) << 7); }
// byte c of w as a float, negated if bit c of s is set (signed bytes for the IQ1 grid)
float gv(uint w, uint s, uint c) { float v = float((w >> (8u * c)) & 255u); return ((s >> c) & 1u) != 0u ? -v : v; }
float g1v(uint w, uint c) { return float(int(w << (24u - 8u * c)) >> 24); }

// Codebook block `ba`, sub-block ib (32 values), group l of 8 values: the grid word pair (gl, gh: values 0-3, 4-7),
// sign bits s (bit c: value c), scale ds, and (IQ1_M) the delta added to every grid value.
void iq_group(uint64_t ba, uint ib, uint l, out uint gl, out uint gh, out uint s, out float ds, out float dt) {
    dt = 0.0;
    if (TY == T_IQ2XXS) {
        uint a0 = w2(ba + 2u + 8u * ib), a1 = w2(ba + 6u + 8u * ib), e = G_IQ2XXS + 2u * byte_of(a0, l);
        gl = gw(e); gh = gw(e + 1u); s = ksg(a1 >> (7u * l));
        ds = lo16(w2(ba)) * (0.5 + float(a1 >> 28)) * 0.25;
    } else if (TY == T_IQ2XS) {
        uint q = (w2(ba + 2u + 8u * ib + 4u * (l >> 1)) >> (16u * (l & 1u))) & 0xFFFFu, e = G_IQ2XS + 2u * (q & 511u);
        gl = gw(e); gh = gw(e + 1u); s = ksg(q >> 9);
        ds = lo16(w2(ba)) * (0.5 + float((byte_of(w2(ba + 66u + (ib & 6u)), ib & 1u) >> (4u * (l >> 1))) & 15u)) * 0.25;
    } else if (TY == T_IQ2S) {
        uint qh = byte_of(w2(ba + 66u + (ib & 6u)), ib & 1u);
        uint e = G_IQ2S + 2u * (byte_of(w2(ba + 2u + 4u * ib), l) | ((qh << (8u - 2u * l)) & 0x300u));
        gl = gw(e); gh = gw(e + 1u); s = byte_of(w2(ba + 34u + 4u * ib), l);
        ds = lo16(w2(ba)) * (0.5 + float((byte_of(w2(ba + 74u + (ib & 6u)), ib & 1u) >> (4u * (l >> 1))) & 15u)) * 0.25;
    } else if (TY == T_IQ3XXS) {
        uint a = w2(ba + 66u + 4u * ib), q = w2(ba + 2u + 8u * ib + 2u * l);
        gl = gw(G_IQ3XXS + (q & 255u)); gh = gw(G_IQ3XXS + ((q >> 8) & 255u)); s = ksg(a >> (7u * l));
        ds = lo16(w2(ba)) * (0.5 + float(a >> 28)) * 0.5;
    } else if (TY == T_IQ3S) {
        uint q = w2(ba + 8u * ib + 2u * l), qh = byte_of(w2(ba + 64u + (ib & 6u)), ib & 1u) >> (2u * l);
        gl = gw(G_IQ3S + ((q & 255u) | ((qh & 1u) << 8))); gh = gw(G_IQ3S + (((q >> 8) & 255u) | ((qh & 2u) << 7)));
        s = byte_of(w2(ba + 72u + 4u * ib), l);
        ds = lo16(w2(ba + 108u)) * float(1u + 2u * ((byte_of(w2(ba + 104u), ib >> 1) >> (4u * (ib & 1u))) & 15u));
    } else {    // IQ1_M: qs [32] | qh [16] | 4 u16 scales holding the f16 d in their top nibbles
        uint s0 = w2(ba + 48u), s1 = w2(ba + 52u);
        uint dh = ((s0 & 0xFFFFu) >> 12) | (((s0 >> 16) >> 8) & 0xF0u) | (((s1 & 0xFFFFu) >> 4) & 0xF00u) | ((s1 >> 16) & 0xF000u);
        uint sc = ((ib < 4u ? s0 : s1) >> (16u * ((ib >> 1) & 1u))) & 0xFFFFu;
        uint qh = byte_of(w2(ba + 32u + 2u * ib), l >> 1) >> (4u * (l & 1u));
        uint e = G_IQ1S + 2u * (byte_of(w2(ba + 4u * ib), l) | ((qh & 7u) << 8));
        gl = gw(e); gh = gw(e + 1u); s = 0u;
        ds = unpackHalf2x16(dh).x * float(2u * ((sc >> (6u * (ib & 1u) + 3u * (l >> 1))) & 7u) + 1u);
        dt = (qh & 8u) != 0u ? -0.125 : 0.125;
    }
}
// n (2 or 4) words at the even address a: aligned loads, shifted by 2 bytes when a is not 4-aligned
void ldn(uint64_t a, uint n, out uint w[4]) {
    RoU32 r = RoU32(a & ~3ul);
    bool odd = (a & 2ul) != 0ul;
    uint x[5];
    [[unroll]] for (uint i = 0u; i < 5u; i++) x[i] = i < n || (i == n && odd) ? r.v[i] : 0u;
    [[unroll]] for (uint i = 0u; i < 4u; i++) w[i] = odd ? (x[i] >> 16) | (x[i + 1u] << 16) : x[i];
}
// A task's (quarter j of block ba) bytes, read once: q the grid indices (and IQ2_S signs), e the rest, d the scale
void iq_load(uint64_t ba, uint j, out uint q[4], out uint e[4], out float d) {
    uint t[4];
    e = uint[4](0u, 0u, 0u, 0u);
    if (TY == T_IQ3S) {     // the aligned layout: one 16-byte, one 8-byte and three word loads
        RoU32 r = RoU32(ba);
        uvec4 a = RoV4(ba + 16u * j).v[0];
        uvec2 sg = RoV2(ba + 72u + 8u * j).v[0];
        q = uint[4](a.x, a.y, a.z, a.w);
        e = uint[4](r.v[16u + (j >> 1)] >> (16u * (j & 1u)), sg.x, sg.y, r.v[26u]);
        d = lo16(r.v[27u]);
        return;
    }
    if (TY == T_IQ2S || TY == T_IQ1M) {
        ldn(ba + (TY == T_IQ1M ? 8u * j : 2u + 8u * j), 2u, q);
        if (TY == T_IQ2S) { ldn(ba + 34u + 8u * j, 2u, t); q[2] = t[0]; q[3] = t[1]; }
    } else ldn(ba + 2u + 16u * j, 4u, q);
    if (TY == T_IQ2XS || TY == T_IQ2S) e[0] = w2(ba + 66u + 2u * j);
    if (TY == T_IQ2S) e[1] = w2(ba + 74u + 2u * j);
    if (TY == T_IQ3XXS) { ldn(ba + 66u + 8u * j, 2u, t); e[0] = t[0]; e[1] = t[1]; }
    if (TY == T_IQ1M) {
        e[0] = w2(ba + 32u + 4u * j);
        ldn(ba + 48u, 2u, t); e[1] = t[0]; e[2] = t[1];
        d = unpackHalf2x16(((t[0] & 0xFFFFu) >> 12) | ((t[0] >> 24) & 0xF0u) | (((t[1] & 0xFFFFu) >> 4) & 0xF00u) | ((t[1] >> 16) & 0xF000u)).x;
    } else d = lo16(w2(ba));
}
// group gi (< 8) of a task from iq_load's words: as iq_group
void iq_g(uint q[4], uint e[4], float d, uint j, uint gi, out uint gl, out uint gh, out uint s, out float ds, out float dt) {
    uint sb = gi >> 2, l = gi & 3u;
    dt = 0.0;
    if (TY == T_IQ2XXS) {
        uint a1 = q[2u * sb + 1u], g = G_IQ2XXS + 2u * byte_of(q[2u * sb], l);
        gl = gw(g); gh = gw(g + 1u); s = ksg(a1 >> (7u * l));
        ds = d * (0.5 + float(a1 >> 28)) * 0.25;
    } else if (TY == T_IQ2XS) {
        uint v = (q[2u * sb + (l >> 1)] >> (16u * (l & 1u))) & 0xFFFFu, g = G_IQ2XS + 2u * (v & 511u);
        gl = gw(g); gh = gw(g + 1u); s = ksg(v >> 9);
        ds = d * (0.5 + float((byte_of(e[0], sb) >> (4u * (l >> 1))) & 15u)) * 0.25;
    } else if (TY == T_IQ2S) {
        uint g = G_IQ2S + 2u * (byte_of(q[sb], l) | ((byte_of(e[0], sb) << (8u - 2u * l)) & 0x300u));
        gl = gw(g); gh = gw(g + 1u); s = byte_of(q[2u + sb], l);
        ds = d * (0.5 + float((byte_of(e[1], sb) >> (4u * (l >> 1))) & 15u)) * 0.25;
    } else if (TY == T_IQ3XXS) {
        uint a = e[sb], v = q[2u * sb + (l >> 1)] >> (16u * (l & 1u));
        gl = gw(G_IQ3XXS + (v & 255u)); gh = gw(G_IQ3XXS + ((v >> 8) & 255u)); s = ksg(a >> (7u * l));
        ds = d * (0.5 + float(a >> 28)) * 0.5;
    } else if (TY == T_IQ3S) {
        uint v = q[2u * sb + (l >> 1)] >> (16u * (l & 1u)), qh = byte_of(e[0], sb) >> (2u * l);
        gl = gw(G_IQ3S + ((v & 255u) | ((qh & 1u) << 8))); gh = gw(G_IQ3S + (((v >> 8) & 255u) | ((qh & 2u) << 7)));
        s = byte_of(e[1u + sb], l);
        ds = d * float(1u + 2u * ((byte_of(e[3], j) >> (4u * sb)) & 15u));
    } else {
        uint qh = byte_of(e[0], 2u * sb + (l >> 1)) >> (4u * (l & 1u));
        uint sc = ((j < 2u ? e[1] : e[2]) >> (16u * (j & 1u))) & 0xFFFFu, g = G_IQ1S + 2u * (byte_of(q[sb], l) | ((qh & 7u) << 8));
        gl = gw(g); gh = gw(g + 1u); s = 0u;
        ds = d * float(2u * ((sc >> (6u * sb + 3u * (l >> 1))) & 7u) + 1u);
        dt = (qh & 8u) != 0u ? -0.125 : 0.125;
    }
}
// value c (< 8) of a group
float iq_v(uint gl, uint gh, uint s, uint c) {
    uint w = c < 4u ? gl : gh;
    return TY == T_IQ1M ? g1v(w, c & 3u) : gv(w, s >> (c & 4u), c & 3u);
}
// 4 signed bytes of w
vec4 i8x4(uint w) { return vec4(ivec4(int(w) << 24, int(w) << 16, int(w) << 8, int(w)) >> 24); }


#ifdef XS
#ifndef NTD
#define NTD 1u
#endif
// IQ4_XS values as floats in shared memory (a lookup, no select chain or conversion per weight): the includer
// calls q4_init before its first barrier
shared float iq4s[16];
void q4_init(uint tid) { if ((TY == T_IQ4XS || TY == T_MXFP4) && tid < 16u) iq4s[tid] = iq4nl(tid); }
// acc[u] += the dot of task `t` of the row at `row` with XS(x0 + u xst + 64 t ...) for the first nt (<= NTD)
// activation vectors: the weights are decoded once for all of them, and each vector's sum is formed in the same
// order whatever nt. XS must be defined by the includer.
// XL(u, l): activation l (< 64) of the task for vector u; the includer may define it (e.g. registers)
#ifndef XL
#define XL(u, l) xs[xo[u] + (l)]
#endif
void dotn(uint64_t row, uint t, uint x0, uint xst, uint nt, inout float acc[NTD]) {
    RoU32 r = RoU32(row);
    uint xb = x0 + 64u * t;
    // the task's 64 activations of vector u start at xs[xo[u]] (xb, xst multiples of 64: no pad inside a task)
    uint xo[NTD];
    [[unroll]] for (uint u = 0u; u < NTD; u++) xo[u] = XP(xb + u * xst);
    if (TY == T_F32) {
        RoV4 r4 = RoV4(row + uint64_t(256u * t));   // 16 bytes at a time
        [[unroll]] for (uint g = 0u; g < 16u; g++) {
            uvec4 q = r4.v[g];
            [[unroll]] for (uint c = 0u; c < 4u; c++) {
                float w = uintBitsToFloat(q[c]);
                uint i = 4u * g + c;
                [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += w * XL(u, i);
            }
        }
    } else if (TY == T_F16 || TY == T_BF16) {
        RoV4 r4 = RoV4(row + uint64_t(128u * t));
        [[unroll]] for (uint g = 0u; g < 8u; g++) {
            uvec4 q = r4.v[g];
            [[unroll]] for (uint c = 0u; c < 4u; c++) {
                uint w = q[c], i = 4u * g + c;
                vec2 v = TY == T_F16 ? unpackHalf2x16(w) : vec2(bf_lo(w), bf_hi(w));
                [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += v.x * XL(u, 2u * i) + v.y * XL(u, 2u * i + 1u);
            }
        }
    } else if (TY == T_Q8_0) {
        uint odd = t & 1u;      // odd tasks start 4 bytes past an 8-byte boundary
        RoV2 r2 = RoV2(row + uint64_t(68u * t - 4u * odd));
        uint win[18], wd[17];
        [[unroll]] for (uint i = 0u; i < 9u; i++) { uvec2 v = r2.v[i]; win[2u * i] = v.x; win[2u * i + 1u] = v.y; }
        [[unroll]] for (uint i = 0u; i < 17u; i++) wd[i] = odd != 0u ? win[i + 1u] : win[i];
        // block 0: scale in bytes 0-1, quants in bytes 2..33; block 1: scale in bytes 34-35, quants in words 9..16
        [[unroll]] for (uint b = 0u; b < 2u; b++) {
            float s[NTD];
            [[unroll]] for (uint u = 0u; u < NTD; u++) s[u] = 0.0;
            [[unroll]] for (uint i = 0u; i < 8u; i++) {
                vec4 q = i8x4(b == 0u ? (wd[i] >> 16) | (wd[i + 1u] << 16) : wd[9u + i]);
                [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) {
                    uint xi = 32u * b + 4u * i;
                    s[u] += q.x * XL(u, xi) + q.y * XL(u, xi + 1u) + q.z * XL(u, xi + 2u) + q.w * XL(u, xi + 3u);
                }
            }
            float d = b == 0u ? lo16(wd[0]) : hi16(wd[8]);
            [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += d * s[u];
        }
    } else if (TY == T_Q4_1) {
        // A task is 64 values = two 20-byte blocks (32 values each), 4 words of packed nibbles after (d, m).
        [[unroll]] for (uint b = 0u; b < 2u; b++) {
            RoU32 r0 = RoU32(row + uint64_t(20u * (2u * t + b)));
            uint hd = r0.v[0];
            float d = lo16(hd), m = hi16(hd);
            float s[NTD], sx[NTD];
            [[unroll]] for (uint u = 0u; u < NTD; u++) { s[u] = 0.0; sx[u] = 0.0; }
            [[unroll]] for (uint w = 0u; w < 4u; w++) {
                uint q = r0.v[1u + w];
                [[unroll]] for (uint c = 0u; c < 4u; c++) {
                    uint by = byte_of(q, c), l = 4u * w + c;
                    float ql = float(by & 15u), qh = float(by >> 4u);
                    [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) {
                        float xa = XL(u, 32u * b + l), xb = XL(u, 32u * b + l + 16u);
                        s[u] += ql * xa + qh * xb;
                        sx[u] += xa + xb;
                    }
                }
            }
            [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += d * s[u] + m * sx[u];
        }
    } else if (TY == T_Q4K || TY == T_Q5K) {
        uint j = t & 3u;
        RoV4 b4 = RoV4(row + uint64_t((t >> 2u) * (TY == T_Q4K ? 144u : 176u)));
        uvec4 hd = b4.v[0];                                   // d, dmin | 12 bytes of scales
        uint qb = (TY == T_Q4K ? 1u : 3u) + 2u * j;           // this quarter's 32 quant bytes
        uvec4 qa = b4.v[qb], qc = b4.v[qb + 1u];
        uvec4 ha = TY == T_Q5K ? b4.v[1] : uvec4(0u), hc = TY == T_Q5K ? b4.v[2] : uvec4(0u);   // Q5_K high bits
        uint dw = hd.x;
        uint sc[3] = uint[](hd.y, hd.z, hd.w);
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
        float lo[NTD], hi[NTD], xl[NTD], xh[NTD];
        [[unroll]] for (uint u = 0u; u < NTD; u++) { lo[u] = 0.0; hi[u] = 0.0; xl[u] = 0.0; xh[u] = 0.0; }
        [[unroll]] for (uint i = 0u; i < 8u; i++) {
            uint w = i < 4u ? qa[i] : qc[i - 4u];
            uint h = i < 4u ? ha[i] : hc[i - 4u];    // qh bytes 4i..4i+3: bit 2j (low half), 2j+1 (high)
            // 4 weights' values at once, one per byte (then one byte-to-float conversion each)
            uint ql = w & 0x0F0F0F0Fu, qh = (w >> 4) & 0x0F0F0F0Fu;
            if (TY == T_Q5K) { ql |= ((h >> js) & 0x01010101u) << 4; qh |= ((h >> (js + 1u)) & 0x01010101u) << 4; }
            [[unroll]] for (uint c = 0u; c < 4u; c++) {
                uint l = 4u * i + c;
                float wl = float((ql >> (8u * c)) & 255u), wh = float((qh >> (8u * c)) & 255u);
                [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) {
                    float a = XL(u, l), b = XL(u, 32u + l);
                    lo[u] += wl * a;
                    hi[u] += wh * b;
#ifndef XSUM
                    xl[u] += a; xh[u] += b;
#endif
                }
            }
        }
#ifdef XSUM
        // the includer's sums of each 32 activations (formed in the same order as above)
        [[unroll]] for (uint u = 0u; u < NTD; u++) { xl[u] = XSUM((xb + u * xst) / 32u); xh[u] = XSUM((xb + u * xst) / 32u + 1u); }
#endif
        float d = lo16(dw), dm = hi16(dw);
        [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt)
            acc[u] += d * float(s1) * lo[u] - dm * float(m1) * xl[u] + d * float(s2) * hi[u] - dm * float(m2) * xh[u];
    } else if (TY == T_Q6K) {
        // 216-byte block: ql [128] | qh [64] | scales [16] | d | pad; task j uses ql 64n.., qh 128 + 32n.., scales 8n..
        uint j = t & 3u, n = j >> 1u, hn = j & 1u;
        RoV2 b2 = RoV2(row + uint64_t((t >> 2u) * 216u));
        uint ql[16], qh[8];
        [[unroll]] for (uint i = 0u; i < 8u; i++) { uvec2 v = b2.v[8u * n + i]; ql[2u * i] = v.x; ql[2u * i + 1u] = v.y; }
        [[unroll]] for (uint i = 0u; i < 4u; i++) { uvec2 v = b2.v[16u + 4u * n + i]; qh[2u * i] = v.x; qh[2u * i + 1u] = v.y; }
        uvec2 scw = b2.v[24u + n];
        float d = lo16(b2.v[26u].x);
        float a6[NTD];
        [[unroll]] for (uint u = 0u; u < NTD; u++) a6[u] = 0.0;
        [[unroll]] for (uint wh = 0u; wh < 2u; wh++) {
            [[unroll]] for (uint hl = 0u; hl < 2u; hl++) {      // l in [16 hl, 16 hl + 16): one scale
                uint si = hl + 2u * wh + 4u * hn;
                float s = float(int(byte_of(si < 4u ? scw.x : scw.y, si & 3u) << 24) >> 24);
                float part[NTD];
                [[unroll]] for (uint u = 0u; u < NTD; u++) part[u] = 0.0;
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    uint l0 = 16u * hl + 4u * i;
                    // 4 weights' 6-bit values at once, one per byte
                    uint q4 = ((ql[(32u * wh + l0) / 4u] >> (4u * hn)) & 0x0F0F0F0Fu) | (((qh[l0 / 4u] >> (2u * wh + 4u * hn)) & 0x03030303u) << 4);
                    [[unroll]] for (uint c = 0u; c < 4u; c++) {
                        float wq = float((q4 >> (8u * c)) & 255u) - 32.0;
                        [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) part[u] += wq * XL(u, 32u * wh + l0 + c);
                    }
                }
                [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) a6[u] += s * part[u];
            }
        }
        [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += a6[u] * d;
    } else if (TY == T_IQ4XS || TY == T_MXFP4) {
        // 136-byte block (8-byte aligned): d, scales_h | scales_l | qs; task j's 32 quant bytes at 8 + 32 j
        uint j = t & 3u;
        RoV2 b2 = RoV2(row + uint64_t((t >> 2u) * 136u));
        uvec2 hd = b2.v[0];
        uint qw[8];
        [[unroll]] for (uint i = 0u; i < 4u; i++) { uvec2 v = b2.v[1u + 4u * j + i]; qw[2u * i] = v.x; qw[2u * i + 1u] = v.y; }
        uint w0 = hd.x, sl = byte_of(hd.y, j);
        float d = lo16(w0);
        uint sh = w0 >> 16;
        [[unroll]] for (uint sb = 0u; sb < 2u; sb++) {       // sub-block ib = 2j + sb
            uint ib = 2u * j + sb;
            int ls = int(((sl >> (4u * sb)) & 15u) | (((sh >> (2u * ib)) & 3u) << 4)) - 32;
            float s[NTD];
            [[unroll]] for (uint u = 0u; u < NTD; u++) s[u] = 0.0;
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint w = qw[4u * sb + i];
                [[unroll]] for (uint c = 0u; c < 4u; c++) {
                    uint q = byte_of(w, c), l = 32u * sb + 4u * i + c;   // byte l: values l (low), l + 16 (high)
                    float lw = iq4s[q & 15u], hw = iq4s[q >> 4];
                    [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) s[u] += lw * XL(u, l) + hw * XL(u, l + 16u);
                }
            }
            [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += (TY == T_MXFP4 ? mx_scale(byte_of(hd[ib >> 2], ib & 3u)) : d * float(ls)) * s[u];
        }
    } else if (TY >= T_IQ2XXS) {
        // task t = sub-blocks 2j, 2j + 1 of block t / 4: 8 groups of 8 values, each with its own scale
        uint q[4], e[4], j = t & 3u; float d;
        iq_load(row + uint64_t((t >> 2u) * BLK_BYTES[TY]), j, q, e, d);
        [[unroll]] for (uint gi = 0u; gi < 8u; gi++) {
            uint gl, gh, s; float ds, dt;
            iq_g(q, e, d, j, gi, gl, gh, s, ds, dt);
            float part[NTD], xsum[NTD];
            [[unroll]] for (uint u = 0u; u < NTD; u++) { part[u] = 0.0; xsum[u] = 0.0; }
            [[unroll]] for (uint c = 0u; c < 8u; c++) {
                float w = iq_v(gl, gh, s, c);
                [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) {
                    float x = XL(u, 8u * gi + c);
                    part[u] += w * x;
                    if (TY == T_IQ1M) xsum[u] += x;
                }
            }
            [[unroll]] for (uint u = 0u; u < NTD; u++) if (u < nt) acc[u] += ds * (part[u] + dt * xsum[u]);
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
        uint sb = (k >> 5) * 34u, o = sb + 2u + (k & 31u);   // bytes of the block's scale, of weight k (2-aligned)
        uint ws = r.v[sb >> 2];
        float d = (sb & 2u) != 0u ? hi16(ws) : lo16(ws);
        uint x0 = r.v[o >> 2], x1 = r.v[(o >> 2) + 1u], w0 = x0, w1 = x1;
        if ((o & 2u) != 0u) {
            uint x2 = r.v[(o >> 2) + 2u];
            w0 = (x0 >> 16) | (x1 << 16); w1 = (x1 >> 16) | (x2 << 16);
        }
        vec4 a = i8x4(w0) * d, b = i8x4(w1) * d;
        v = float[](a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    } else if (TY == T_Q4_1) {
        // 20-byte blocks: (d, m), then 16 bytes qs: value i<16 = low nibble of qs[i], i>=16 = high nibble.
        uint blk = k >> 5, w = k & 31u;
        RoU32 r0 = RoU32(row + uint64_t(20u * blk));
        uint hd = r0.v[0];
        float d = lo16(hd), m = hi16(hd);
        // k is a multiple of 8, so w is 0, 8, 16 or 24: bytes (w & 15) .. +7, low nibble if w < 16
        uint o = (w & 15u) >> 2;
        uint q0 = r0.v[1u + o], q1 = r0.v[2u + o];
        bool lo = w < 16u;
        [[unroll]] for (uint i = 0u; i < 8u; i++) {
            uint by = i < 4u ? byte_of(q0, i) : byte_of(q1, i - 4u);
            v[i] = d * float(lo ? (by & 15u) : (by >> 4u)) + m;
        }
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
        uint o = (k >> 8) * 54u, w = k & 255u, j = w >> 6, n = j >> 1, hn = j & 1u, wh = (w >> 5) & 1u, l0 = w & 31u;
        uint si = 8u * n + (l0 >> 4) + 2u * wh + 4u * hn;
        float d = lo16(r.v[o + 52u]) * float(int(byte_of(r.v[o + 48u + (si >> 2)], si & 3u) << 24) >> 24);
        [[unroll]] for (uint i = 0u; i < 2u; i++) {
            uint ql = r.v[o + (64u * n + 32u * wh + l0) / 4u + i], qh = r.v[o + 32u + (32u * n + l0) / 4u + i];
            [[unroll]] for (uint c = 0u; c < 4u; c++) {
                uint q = ((byte_of(ql, c) >> (4u * hn)) & 15u) | (((byte_of(qh, c) >> (2u * wh + 4u * hn)) & 3u) << 4);
                v[4u * i + c] = d * float(int(q) - 32);
            }
        }
    } else if (TY == T_IQ4XS || TY == T_MXFP4) {
        uint o = (k >> 8) * 34u, w = k & 255u, ib = w >> 5, nib = (w >> 4) & 1u, l0 = w & 15u;
        uint w0 = r.v[o];
        int ls = int(((byte_of(r.v[o + 1u], ib >> 1) >> (4u * (ib & 1u))) & 15u) | (((w0 >> (16u + 2u * ib)) & 3u) << 4)) - 32;
        float d = TY == T_MXFP4 ? mx_scale(byte_of(r.v[o + (ib >> 2)], ib & 3u)) : lo16(w0) * float(ls);
        [[unroll]] for (uint i = 0u; i < 2u; i++) {
            uint q = r.v[o + 2u + 4u * ib + l0 / 4u + i];
            [[unroll]] for (uint c = 0u; c < 4u; c++) v[4u * i + c] = d * iq4nl((byte_of(q, c) >> (4u * nib)) & 15u);
        }
    } else if (TY >= T_IQ2XXS) {
        uint w = k & 255u, gl, gh, s; float ds, dt;
        iq_group(row + uint64_t((k >> 8) * BLK_BYTES[TY]), w >> 5, (w >> 3) & 3u, gl, gh, s, ds, dt);
        [[unroll]] for (uint c = 0u; c < 8u; c++) v[c] = ds * (iq_v(gl, gh, s, c) + dt);
    }
}
