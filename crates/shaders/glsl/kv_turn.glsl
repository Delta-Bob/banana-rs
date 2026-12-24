// Turns the 32 query heads of a token between x and the dimensions of the half-size cache (kv_half.glsl), in a workgroup
// of 8 waves, on the matrix units. Element i of a 16 x 16 matrix in lane l is row (l >> 4) * 8 + i, column l & 15.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer F16 { float16_t v[]; };
#define HA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define HB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define ACF coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
shared uint rows[NH * HD / 2u];   // f16 [head][dim]

// A wave's part: `rows` of 16 heads, all with KV head kh, times the matrix at `m`; dims 32 y to 32 y + 31 of that.
void turn(uint64_t m, uint kh, uint y, out ACF x[2]) {
    HB v[8];
    HA a[2][8];
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        coopMatLoad(v[i], rows, kh * 8u * HD + 8u * i, HD / 2u, gl_CooperativeMatrixLayoutColumnMajor);
        [[unroll]] for (uint j = 0u; j < 2u; j++) coopMatLoad(a[j][i], F16(m).v, (32u * y + 16u * j) * HD + 16u * i, HD, gl_CooperativeMatrixLayoutRowMajor);
    }
    [[unroll]] for (uint j = 0u; j < 2u; j++) {
        x[j] = ACF(0.0);
        [[unroll]] for (uint i = 0u; i < 8u; i++) x[j] = coopMatMulAdd(a[j][i], v[i], x[j]);
    }
}
