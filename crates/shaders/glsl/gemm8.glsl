// Shared by gemm8 (prefill) and vgemm8 (decode): y [m][ldy] = a [m][k] * W^T.
// a is int8 with a scale per row and 256 columns (as [k / 256][m] f32). W [n][k] is Meta's INT4 scheme (gemm8 also
// takes Q8_0): 4-bit codes c
// [n / 16][k / 64][16][64] (per 64 values 32 bytes, low nibbles first: the kernels' loads take whole cache lines) and a header h [n][k / 256] of two halves per 256 values:
// weight = c * h.x - h.y. The products are exact in integers; h.y only needs the sums of a.
layout(push_constant) uniform P { uint64_t a; uint64_t as; uint64_t w; uint64_t h; uint64_t y; uint n; uint k; uint ldy; uint m; uint flags; uint ka; } p;   // ka: columns of a whole row of a and W (gemm8: k may be a part of them)
const uint F_F16 = 1u, F_ADD = 2u;   // y is f16; add to y (f32)
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
const uint ST = 9u;   // 8-byte units per 64-byte row: odd, so the 16 rows of a fragment hit distinct LDS banks

#define ACC coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ACF coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define IA coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define IB coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

int bytesum(uvec4 v) {
    const int one = 0x01010101;
    return dotPacked4x8EXT(int(v.x), one) + dotPacked4x8EXT(int(v.y), one) + dotPacked4x8EXT(int(v.z), one) + dotPacked4x8EXT(int(v.w), one);
}
void put(ACF f, uint at) {
    if ((p.flags & F_F16) != 0u) coopMatStore(coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(f), F16(p.y).v, at, p.ldy, gl_CooperativeMatrixLayoutRowMajor);
    else coopMatStore(f, F32(p.y).v, at, p.ldy, gl_CooperativeMatrixLayoutRowMajor);
}
