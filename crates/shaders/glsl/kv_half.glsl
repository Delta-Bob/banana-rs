// Half-size KV (blocks.rs, `KV_HALF`), for keys without RoPE: blocks of 4 positions, a record of 144 bytes per head,
// K's and V's apart. A record holds x of 4 positions as z = (x - mu) A: the matrix A makes an error of any dimension of z matter as
// much as any other. A Hadamard transform over the 4 positions (neighbours are alike, so band 0 has most of the energy)
// leaves 4 bands of 2 halves (dims 0-63 and 64-127), each with an f16 scale and KV_RATE bits a value: trellis codes of 32
// states (q4_kv.glsl), the window of a value its own bits and the 5 after them (0 past the end).
//   uvec4 scales (band 0's halves, band 1's, ...), then per 8 dims of each half a uvec4: bits 0-23 the low half's band
//   0, 24-31 the high half's band 3, then 16 each: low 1, low 2, low 3, high 0, high 1, high 2.
// Per layer and record the parameters HALF_*: matrices of f16, vectors of f32.
#include "q4_kv.glsl"
const uint HALF_BYTES = 144u;
const uint KV_RATE[8] = uint[8](3u, 2u, 2u, 2u, 2u, 2u, 2u, 1u);   // [band][half]
const uint HALF_TURN = 0u;        // K: A^-1, V: its transpose
const uint HALF_AT = 32768u;      // A^T
const uint HALF_G = 65536u;       // K: the gradient of a query's score by an error of z is about G z + g0
const uint HALF_MU = 98304u, HALF_G0 = 98816u, HALF_TAU = 99328u, HALF_PARAMS = 99584u;
const uint HALF_ROW = HQ + 128u;  // a token's Q in the records' dimensions, and what else rope_kv leaves

uint half_field(uvec4 w, uint band, uint hi) {
    uint i = 2u * band + hi;
    if (i == 0u) return w.x & 0xFFFFFFu;
    if (i == 7u) return w.x >> 24;
    i = i == 1u ? 3u : hi == 0u ? band - 1u : 3u + band;   // 16-bit fields after the first word
    return w[1u + (i >> 1)] >> (16u * (i & 1u)) & 0xFFFFu;
}
