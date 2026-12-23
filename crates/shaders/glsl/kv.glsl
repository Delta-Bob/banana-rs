// The KV cache formats of blocks.rs, and helpers of its attention kernels.
// Assumes common.glsl is included first.


// The up to 16 tokens of a decode step form a tree, 4 bits of `parents` each: the path to token i, a bit per token. Its
// position is the step's first plus its depth, bitCount(path) - 1.
uint tree_path(uint64_t parents, uint i) {
    uint path = 1u << i;
    while (i > 0u) { i = uint(parents >> (4u * i)) & 15u; path |= 1u << i; }
    return path;
}

const uint MKV_F16 = 0u;
const uint MKV_Q8 = 1u;
const uint MKV_Q4 = 2u;

// Bytes of one K-or-V head vector (128 values) in the cache format: 4 blocks of 32 values, q8 = f32 scale + int8,
// q4 = f16 scale, f16 minimum + nibbles.
uint kv_head_bytes(uint fmt) {
    return fmt == MKV_F16 ? 256u : fmt == MKV_Q8 ? 144u : 80u;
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
        uint sm = pack16(max((mx - mn) / 15.0, 5.9604644775390625e-8), mn);
        vec2 u = unpackHalf2x16(sm);
        uvec4 q = uvec4(clamp(round((v - vec4(u.y)) / u.x), vec4(0.0), vec4(15.0)));
        uint packed = q.x | (q.y << 4u) | (q.z << 8u) | (q.w << 12u);
        uint64_t hb = base + uint64_t(block) * 20ul;
        if (sub == 0u) RwU32(hb).v[0] = sm;
        uint nb = subgroupShuffleXor(packed, 1u);
        if ((sub & 1u) == 0u) RwU32(hb + 4ul + uint64_t(sub >> 1u) * 4ul).v[0] = packed | (nb << 16u);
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

// A 32-value block of a cached head: load_raw reads it (q4: 5 words, q8: 9, f16: 16), unpack_raw writes it as 32
// halves to four uvec4 of shared memory (the includer defines KV_STAGE, its array).
#ifdef KV_STAGE
struct Raw { uvec4 a, b, c, d; };
Raw load_raw(uint64_t a, uint fmt) {
    Raw r;
    r.a = r.b = r.c = r.d = uvec4(0u);
    RwU32 q = RwU32(a);
    r.a = uvec4(q.v[0], q.v[1], q.v[2], q.v[3]); r.b.x = q.v[4];
    if (fmt != MKV_Q4) { r.b.yzw = uvec3(q.v[5], q.v[6], q.v[7]); r.c.x = q.v[8]; }
    if (fmt == MKV_F16) { r.c.yzw = uvec3(q.v[9], q.v[10], q.v[11]); r.d = uvec4(q.v[12], q.v[13], q.v[14], q.v[15]); }
    return r;
}
void unpack_raw(Raw r, uint fmt, uint at) {
    if (fmt == MKV_F16) {
        KV_STAGE[at] = r.a; KV_STAGE[at + 1u] = r.b; KV_STAGE[at + 2u] = r.c; KV_STAGE[at + 3u] = r.d;
    } else if (fmt == MKV_Q8) {
        float sc = uintBitsToFloat(r.a.x) * 127.0;
        uint w[8] = uint[](r.a.y, r.a.z, r.a.w, r.b.x, r.b.y, r.b.z, r.b.w, r.c.x);
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            vec4 x = unpackSnorm4x8(w[2u * j]) * sc, y = unpackSnorm4x8(w[2u * j + 1u]) * sc;
            KV_STAGE[at + j] = uvec4(packHalf2x16(x.xy), packHalf2x16(x.zw), packHalf2x16(y.xy), packHalf2x16(y.zw));
        }
    } else {
        vec2 u = unpackHalf2x16(r.a.x);
        vec4 sc = vec4(u.x * 255.0), mn = vec4(u.y);
        uint w[4] = uint[](r.a.y, r.a.z, r.a.w, r.b.x);
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            vec4 e = fma(unpackUnorm4x8(w[j] & 0x0F0F0F0Fu), sc, mn), o = fma(unpackUnorm4x8((w[j] >> 4u) & 0x0F0F0F0Fu), sc, mn);
            KV_STAGE[at + j] = uvec4(packHalf2x16(vec2(e.x, o.x)), packHalf2x16(vec2(e.y, o.y)), packHalf2x16(vec2(e.z, o.z)), packHalf2x16(vec2(e.w, o.w)));
        }
    }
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
#endif
