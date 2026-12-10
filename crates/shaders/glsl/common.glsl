// Shared declarations. Buffers are reached through device addresses passed in push constants.
// All pipelines run wave32 (forced by the host), so subgroup = 32 lanes.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require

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
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }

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
