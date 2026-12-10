// Shared declarations. Buffers are reached through device addresses passed in push constants.
// All pipelines run wave32 (forced by the host), so subgroup = 32 lanes.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require

// Sliding-window KV ring slots: the window (prefill keeps a chunk's own keys in a chunk buffer).
const uint RING = 1024u;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer RoVec4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer RwU32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer U64 { uint64_t v[]; };

float bf_lo(uint u) { return uintBitsToFloat(u << 16); }
float bf_hi(uint u) { return uintBitsToFloat(u & 0xffff0000u); }

// x rounded to the nearest f16 value (ties to even) while still an f32, so that a following f32 -> f16
// conversion is exact whatever its rounding mode (AMD packs f16 rounding toward zero). Normal f16 range only.
float rne16(float x) {
    uint b = floatBitsToUint(x);
    return uintBitsToFloat((b + 0xfffu + ((b >> 13) & 1u)) & 0xffffe000u);
}
uint pack16(float a, float b) { return packHalf2x16(vec2(rne16(a), rne16(b))); }

// 4-bit KV (q4_attn_prep, q4_attn): the 16 Lloyd-Max reconstruction levels of a unit Gaussian, by code
const float KV_LEVELS[16] = float[16](-2.7326, -2.0690, -1.6181, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
                                      0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326);

// tanh without the overflow (inf/inf) of the exp-ratio form
float tanh_s(float x) { float e = exp(-2.0 * abs(x)); return sign(x) * (1.0 - e) / (1.0 + e); }
float softcap(float x, float c) { return tanh_s(x / c) * c; }
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }

// fp8 E4M3 byte -> float
float e4m3(uint b) {
    uint e = (b >> 3) & 15u, m = b & 7u;
    float v = e == 0u ? float(m) * (1.0 / 512.0) : uintBitsToFloat(((e + 120u) << 23) | (m << 20));
    return (b & 128u) != 0u ? -v : v;
}
// fp4 E2M1 nibble -> float
float e2m1(uint n) {
    uint m = n & 7u;
    uint bits = m >= 2u ? ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22)) : (m == 1u ? 0x3F000000u : 0u);
    return uintBitsToFloat(bits | ((n & 8u) << 28));
}
// UE8M0 scale byte -> 2^(s-127)
// fp8 KV cache: E4M3 bytes [slot][8 heads][128] of k * KV_K and v * KV_V (K is L2-clipped to 22.6 and V RMS-normed,
// so both stay under 448). An E4M3 byte b is the f16 with bits ((b & 127) << 7) | ((b & 128) << 8), times 256.
const float KV_K = 16.0, KV_V = 32.0;
uint kv_enc(float x) {                      // nearest E4M3 code (ties to even), saturating at 448
    float a = min(abs(x), 448.0);
    uint c;
    if (a < 0.015625) c = uint(roundEven(a * 512.0));          // subnormal (8 = smallest normal)
    else { uint u = floatBitsToUint(a); c = ((u + 0x7ffffu + ((u >> 20) & 1u)) >> 20) - (120u << 3); }
    return min(c, 126u) | (x < 0.0 ? 128u : 0u);
}
uint kv_pair(uint w) {                      // bytes 0, 1 of w -> two f16 (value / 256), packed
    uint s = (w & 0xffu) | ((w & 0xff00u) << 8);
    return ((s & 0x007f007fu) << 7) | ((s & 0x00800080u) << 8);
}
vec4 kv_dec4(uint w) {                      // 4 bytes -> values / 256
    return vec4(unpackHalf2x16(kv_pair(w)), unpackHalf2x16(kv_pair(w >> 16)));
}

float ue8m0(uint s) { return s == 0u ? uintBitsToFloat(0x00400000u) : uintBitsToFloat(s << 23); }

// Residual conv epilogue for channel c of a 2304-vector: 4-tap causal depthwise conv over [hist (3 x 2304,
// oldest first), x]: y = (w[c]·[h0 h1 h2 x] + x) / sqrt(5); shifts the history; out = addend + y (y if addend
// is 0), written to dst and, when nonzero, dst2 and dst3.
struct Conv { uint64_t hist; uint64_t w; uint64_t addend; uint64_t dst; uint64_t dst2; uint64_t dst3; };
void conv_out(Conv cv, uint c, float x) {
    const uint n = 2304u;
    F32 h = F32(cv.hist);
    vec4 w = V4(cv.w).v[c];
    float h0 = h.v[c], h1 = h.v[n + c], h2 = h.v[2u * n + c];
    float y = (w.x * h0 + w.y * h1 + w.z * h2 + w.w * x + x) / sqrt(5.0);
    h.v[c] = h1; h.v[n + c] = h2; h.v[2u * n + c] = x;
    float o = cv.addend != 0ul ? F32(cv.addend).v[c] + y : y;
    F32(cv.dst).v[c] = o;
    if (cv.dst2 != 0ul) F32(cv.dst2).v[c] = o;
    if (cv.dst3 != 0ul) F32(cv.dst3).v[c] = o;
}

#ifdef WG_REDUCE
shared float red_[64];
float wg_sum(float v) {
    v = subgroupAdd(v);
    barrier();
    if (subgroupElect()) red_[gl_SubgroupID] = v;
    barrier();
    float r = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; i++) r += red_[i];
    return r;
}
float wg_max(float v) {
    v = subgroupMax(v);
    barrier();
    if (subgroupElect()) red_[gl_SubgroupID] = v;
    barrier();
    float r = red_[0];
    for (uint i = 1u; i < gl_NumSubgroups; i++) r = max(r, red_[i]);
    return r;
}
#endif
