// Row r of an int8 GEMM input [padrows][D] (shape.glsl): v holds columns 512 j + 2 tid + {0, 1} at 2 j + {0, 1}. A scale per
// 256 columns goes to as8 [D / 256][padrows].
const uint W = D / 512u, W2 = 2u * W;
shared float qmax[8][W];
void write_a8(uint r, uint tid, float v[W2], uint64_t out8, uint64_t as8, uint padrows) {
    float mx[W];
    [[unroll]] for (uint j = 0u; j < W; j++) {
        mx[j] = subgroupMax(max(abs(v[2u * j]), abs(v[2u * j + 1u])));
        if (gl_SubgroupInvocationID == 0u) qmax[gl_SubgroupID][j] = mx[j];
    }
    barrier();
    uint hf = tid >> 7, g = hf * 4u;
    [[unroll]] for (uint j = 0u; j < W; j++) {
        float s = max(max(max(qmax[g][j], qmax[g + 1u][j]), max(qmax[g + 2u][j], qmax[g + 3u][j])) / 127.0, 1e-20);
        if ((tid & 127u) == 0u) F32(as8).v[(2u * j + hf) * padrows + r] = s;
        uint q = pack8(v[2u * j], v[2u * j + 1u], 1.0 / s);
        q |= subgroupShuffleXor(q, 1u) << 16u;
        if ((tid & 1u) == 0u) RwU32(out8 + uint64_t(r * D + 512u * j + 2u * tid)).v[0] = q;
    }
}
