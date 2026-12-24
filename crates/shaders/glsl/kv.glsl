// The KV cache formats of blocks.rs, and helpers of its attention kernels.
// Assumes common.glsl is included first.
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

// The up to 32 tokens of a decode step form a tree, 5 bits of `parents` each, 12 to a word: the path to token i, a bit per token. Its
// position is the step's first plus its depth, bitCount(path) - 1.
uint tree_path(uint64_t parents[3], uint i) {
    uint path = 1u << i;
    while (i > 0u) { i = uint(parents[i / 12u] >> (5u * (i % 12u))) & 31u; path |= 1u << i; }
    return path;
}

const uint MKV_F16 = 0u;
const uint MKV_Q8 = 1u;
const uint MKV_Q4 = 2u;

// Bytes of one K-or-V head vector (128 values) in the cache format: 4 blocks of 32 values, q8 = f32 scale + int8,
// q4 = the blocks' headers (16 bits: `q4_range`), then all their nibbles.
uint kv_head_bytes(uint fmt) {
    return fmt == MKV_F16 ? 256u : fmt == MKV_Q8 ? 144u : 72u;
}
// A q4 block's (scale, minimum) by its header: the scale's upper 9 bits as f16, and how many eighths of it the minimum is
// below zero.
vec2 q4_range(uint h) {
    float s = unpackHalf2x16((h >> 1) & 0x7FC0u).x;
    return vec2(s, s * -0.125 * float(h & 127u));
}

// Two values as int8 (scale 1 / inv) in the low 16 bits.
uint pack8(float a, float b, float inv) {
    ivec2 q = ivec2(round(vec2(a, b) * inv));
    return (uint(q.x) & 0xFFu) | ((uint(q.y) & 0xFFu) << 8u);
}

// Store 4 consecutive values (lane*4 .. lane*4+3 of a 128-dim head) into `base` in format `fmt`.
void kv_store4(uint64_t base, uint fmt, uint lane, vec4 v) {
    uint d0 = 4u * lane;
    if (fmt == MKV_F16) {
        uint w0 = pack16(v.x, v.y), w1 = pack16(v.z, v.w);
        uint64_t a = base + uint64_t(d0) * 2ul;
        RwU32(a).v[0] = w0;
        RwU32(a + 4ul).v[0] = w1;
        return;
    }
    uint block = lane >> 3u, sub = lane & 7u;
    float mx = max(max(v.x, v.y), max(v.z, v.w));
    float mn = min(min(v.x, v.y), min(v.z, v.w));
    [[unroll]] for (uint m = 1u; m < 8u; m <<= 1u) {
        mx = max(mx, subgroupShuffleXor(mx, m));
        mn = min(mn, subgroupShuffleXor(mn, m));
    }
    if (fmt == MKV_Q4) {
        // a value out of range by the rounding of these is off by a fraction of a step
        float lo = min(mn, 0.0);
        uint h = min(((packHalf2x16(vec2(max((mx - lo) / 15.0, 6.2e-5), 0.0)) + 32u) & 0x7FC0u) << 1, 0xF700u);
        h |= uint(clamp(round(lo * -8.0 / q4_range(h).x), 0.0, 127.0));
        vec2 u = q4_range(h);
        uvec4 q = uvec4(clamp(round((v - vec4(u.y)) / u.x), vec4(0.0), vec4(15.0)));
        uint packed = q.x | (q.y << 4u) | (q.z << 8u) | (q.w << 12u);
        uint hs = h | (subgroupShuffleXor(h, 8u) << 16);
        if (sub == 0u && (block & 1u) == 0u) RwU32(base + uint64_t(2u * block)).v[0] = hs;
        uint nb = subgroupShuffleXor(packed, 1u);
        if ((sub & 1u) == 0u) RwU32(base + 8ul + uint64_t(16u * block + 2u * sub)).v[0] = packed | (nb << 16u);
    } else {
        float amax = max(abs(mn), abs(mx));
        float scale = max(amax / 127.0, 5.9604644775390625e-8);
        float inv = 1.0 / scale;
        ivec4 q = ivec4(clamp(round(v * inv), vec4(-127.0), vec4(127.0)));
        uvec4 b = uvec4(q) & 0xFFu;
        uint packed = b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
        uint64_t hb = base + uint64_t(block) * 36ul;
        if (sub == 0u) F32(hb).v[0] = scale;
        RwU32(hb + 4ul + uint64_t(sub) * 4ul).v[0] = packed;
    }
}

// 32-value block `b` of the cached head at `at`: load_raw reads it (q4: the header and 4 words, q8: 9 words, f16: 16).
struct Raw { uvec4 a, b, c, d; };
Raw load_raw(uint64_t at, uint b, uint fmt) {
    Raw r;
    r.a = r.b = r.c = r.d = uvec4(0u);
    if (fmt == MKV_Q4) {
        RwU32 q = RwU32(at + uint64_t(8u + 16u * b));
        r.b.x = RwU32(at + uint64_t(4u * (b >> 1))).v[0] >> (16u * (b & 1u)) & 0xFFFFu;
        r.a = uvec4(q.v[0], q.v[1], q.v[2], q.v[3]);
        return r;
    }
    RwU32 q = RwU32(at + uint64_t(b * (kv_head_bytes(fmt) >> 2)));
    r.a = uvec4(q.v[0], q.v[1], q.v[2], q.v[3]); r.b = uvec4(q.v[4], q.v[5], q.v[6], q.v[7]); r.c.x = q.v[8];
    if (fmt == MKV_F16) { r.c.yzw = uvec3(q.v[9], q.v[10], q.v[11]); r.d = uvec4(q.v[12], q.v[13], q.v[14], q.v[15]); }
    return r;
}
// Its largest magnitude.
float raw_max(Raw r, uint fmt) {
    if (fmt == MKV_Q8) return uintBitsToFloat(r.a.x) * 127.0;
    if (fmt == MKV_Q4) {
        vec2 u = q4_range(r.b.x);
        return max(-u.y, u.y + 15.0 * u.x);
    }
    uvec4 q[4] = uvec4[](r.a, r.b, r.c, r.d);
    float m = 0.0;
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        vec2 v = abs(unpackHalf2x16(q[i >> 2][i & 3u]));
        m = max(m, max(v.x, v.y));
    }
    return m;
}
// 8 values as int8 (scale 1 / inv), those of even index first: the order the 4-bit codes unpack to.
uvec2 pack8_group(vec4 a, vec4 b, float inv) {
    return uvec2(pack8(a.x, a.z, inv) | (pack8(b.x, b.z, inv) << 16u), pack8(a.y, a.w, inv) | (pack8(b.y, b.w, inv) << 16u));
}
// The block as int8 (scale 1 / inv, which no value exceeds), a `pack8_group` per 8 values.
uint[8] unpack_raw8(Raw r, uint fmt, float inv) {
    uint o[8];
    if (fmt == MKV_Q4) {
        // code * step + minimum in 8.8 fixed point, offset by 128
        vec2 u = q4_range(r.b.x) * inv * 256.0;
        u16vec2 st = u16vec2(uint(round(u.x))), mn = u16vec2(uint(max(u.y + 128.5 * 256.0, 0.0)));
        [[unroll]] for (uint i = 0u; i < 8u; i++) {
            uint x = r.a[i >> 1] >> (4u * (i & 1u));
            uint lo = packUint2x16(unpackUint2x16(x & 0x000F000Fu) * st + mn), hi = packUint2x16(unpackUint2x16((x >> 8) & 0x000F000Fu) * st + mn);
            o[i] = (((lo >> 8) & 0x00FF00FFu) | (hi & 0xFF00FF00u)) ^ 0x80808080u;
        }
        return o;
    }
    uvec4 q[4] = uvec4[](r.a, r.b, r.c, r.d);
    [[unroll]] for (uint i = 0u; i < 8u; i += 2u) {
        vec4 a, b;
        if (fmt == MKV_Q8) {
            uint n = i + 1u;
            float s = uintBitsToFloat(r.a.x) * 127.0;
            a = unpackSnorm4x8(q[n >> 2][n & 3u]) * s;
            b = unpackSnorm4x8(q[(n + 1u) >> 2][(n + 1u) & 3u]) * s;
        } else {
            uvec4 v = q[i >> 1];
            a = vec4(unpackHalf2x16(v.x), unpackHalf2x16(v.y));
            b = vec4(unpackHalf2x16(v.z), unpackHalf2x16(v.w));
        }
        uvec2 x = pack8_group(a, b, inv);
        o[i] = x.x; o[i + 1u] = x.y;
    }
    return o;
}
// max / sum over the 16 lanes that hold a row of a 16 x 16 accumulator
float rowmax16(float x) {
    [[unroll]] for (uint s = 1u; s < 16u; s <<= 1u) x = max(x, subgroupShuffleXor(x, s));
    return x;
}
float rowsum16(float x) {
    [[unroll]] for (uint s = 1u; s < 16u; s <<= 1u) x += subgroupShuffleXor(x, s);
    return x;
}
void wave_sync() { subgroupMemoryBarrierShared(); subgroupBarrier(); }
