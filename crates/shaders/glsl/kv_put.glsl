// Writes K and V rows of 256 values in the q8_0 and 4-bit formats (workgroups of 256 threads).
shared float xs[256];
shared float q8s[16], cerr[256], csc[256];

// xs = H xs / 16, H the 256-point Walsh-Hadamard matrix (orthonormal and symmetric): q8_0 KV stores rotated K
// and V, which spreads outlier channels over the 32-value scale blocks; q is rotated alike (q·k is unchanged) and
// the attention output rotated back. Call with xs written and a barrier behind; ends with one.
void fwht(uint t) {
    for (uint h = 1u; h < 256u; h <<= 1) {
        if (t < 128u) {
            uint i = ((t & ~(h - 1u)) << 1) | (t & (h - 1u));
            float a = xs[i], b = xs[i + h];
            xs[i] = a + b; xs[i + h] = a - b;
        }
        barrier();
    }
    xs[t] *= 0.0625;
    barrier();
}

// q8_0 KV record of the 256 values in xs at word o of r: 8 f16 scales (amax / 127 per 32, as words of 2), then
// 256 int8 (round to nearest even of x / scale, the scale rounded to f16 first)
void q8_put(RwU32 r, uint o, uint t) {
    if (t < 8u) {
        float m = 0.0;
        for (uint i = 0u; i < 32u; i++) m = max(m, abs(xs[32u * t + i]));
        q8s[t] = unpackHalf2x16(pack16(m / 127.0, 0.0)).x;
    }
    barrier();
    if (t < 4u) r.v[o + t] = pack16(q8s[2u * t], q8s[2u * t + 1u]);
    if (t < 64u) {
        float sc = q8s[t / 8u], inv = sc > 0.0 ? 1.0 / sc : 0.0;
        uint w = 0u;
        for (uint i = 0u; i < 4u; i++) w |= (uint(int(clamp(roundEven(xs[4u * t + i] * inv), -127.0, 127.0))) & 255u) << (8u * i);
        r.v[o + 4u + t] = w;
    }
}

// 4-bit KV record (a scale per 32 values, 144 bytes) of the 256 rotated values in
// xs at word o of r: the f16 scales (as words of 2), then 256 nibbles (value i in word i / 8, bits 4 (i % 8)), each
// a code into the 16 Lloyd-Max levels of a unit Gaussian (KV_LEVELS): after the rotation the values are close to
// Gaussian. A block's scale is the best of 16 candidates amax / c (one thread each) by squared error, refit by least squares to the
// codes it chose, rounded to f16; the codes are then chosen again for the rounded scale.
uint q4_code(float x, float inv) {
    float a = abs(x) * inv;
    uint m = uint(a > 0.25825) + uint(a > 0.52245) + uint(a > 0.79960) + uint(a > 1.09930) + uint(a > 1.43715) + uint(a > 1.84355) + uint(a > 2.40080);
    return x >= 0.0 ? 8u + m : 7u - m;
}
void q4_put(RwU32 r, uint o, uint t, uint bs) {
    // thread (block t / 16, candidate t % 16): the candidate scale amax / (1.5 + 0.1 c), refit, its squared error
    uint nb = 256u / bs, b0 = bs * (t / 16u);
    if (t < nb * 16u) {
        float m = 0.0;
        for (uint i = 0u; i < bs; i++) m = max(m, abs(xs[b0 + i]));
        float sc = m / (1.5 + 0.1 * float(t & 15u)), inv = sc > 0.0 ? 1.0 / sc : 0.0, xl = 0.0, ll = 0.0;
        for (uint i = 0u; i < bs; i++) { float l = KV_LEVELS[q4_code(xs[b0 + i], inv)]; xl += xs[b0 + i] * l; ll += l * l; }
        sc = ll > 0.0 ? xl / ll : 0.0;   // least squares for these codes
        float e = 0.0;
        for (uint i = 0u; i < bs; i++) { float d = xs[b0 + i] - sc * KV_LEVELS[q4_code(xs[b0 + i], inv)]; e += d * d; }
        cerr[t] = e;
        csc[t] = sc;
    }
    barrier();
    if (t < nb) {
        uint k = 16u * t;
        for (uint c = 1u; c < 16u; c++) if (cerr[16u * t + c] < cerr[k]) k = 16u * t + c;
        q8s[t] = unpackHalf2x16(pack16(csc[k], 0.0)).x;
    }
    barrier();
    uint nsw = nb / 2u;
    if (t < nsw) r.v[o + t] = pack16(q8s[2u * t], q8s[2u * t + 1u]);
    if (t < 32u) {
        float sc = q8s[8u * t / bs], inv = sc > 0.0 ? 1.0 / sc : 0.0;
        uint w = 0u;
        for (uint i = 0u; i < 8u; i++) w |= q4_code(xs[8u * t + i], inv) << (4u * i);
        r.v[o + nsw + t] = w;
    }
}
