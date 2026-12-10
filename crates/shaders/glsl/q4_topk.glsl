// Qwen4 router top-k for one token (the includer defines WG_REDUCE and runs it with all 256 threads of a
// workgroup): p = softmax(logits[0..256]); the 8 largest (ties: lower index), weights p / sum of the 8 (at least
// 2^-14), and the shared expert's gate sigmoid(logits[256]) as wts[8]. ids are copied to `routes` (decode
// only: the expert cache reads them) at routes[tok rs ..]. Logits are read coherently: other workgroups of the
// same dispatch may have written them (q4_mv's router mode).
layout(buffer_reference, std430, buffer_reference_align = 4) coherent readonly buffer CF32 { float v[]; };
shared float tk_bv[32];
shared uint tk_bi[32], tk_sel[8];
shared float tk_selp[8];

void topk(uint64_t logits, uint tok, uint64_t ids, uint64_t wts, uint64_t routes, uint rs) {
    uint t = gl_LocalInvocationID.x;
    CF32 lg = CF32(logits + uint64_t(tok * 257u) * 4ul);
    // a NaN or inf logit must still give 8 valid expert ids: an out-of-range id reads a wild expert address,
    // which stalls the GPU past amdgpu's 2 s job timeout (device lost) instead of just a bad token
    float l = lg.v[t];
    l = isnan(l) ? -1e30 : clamp(l, -1e30, 1e30);
    float m = wg_max(l);
    float e = exp(l - m);
    float pr = e / wg_sum(e);
    float key = pr;
    for (uint r = 0u; r < 8u; r++) {
        float sm = subgroupMax(key);
        uint si = subgroupMin(key == sm ? t : 1000u);
        if (subgroupElect()) { tk_bv[gl_SubgroupID] = sm; tk_bi[gl_SubgroupID] = si; }
        barrier();
        if (t == 0u) {
            float b = tk_bv[0]; uint w = tk_bi[0];
            for (uint s = 1u; s < gl_NumSubgroups; s++) if (tk_bv[s] > b) { b = tk_bv[s]; w = tk_bi[s]; }
            tk_sel[r] = min(w, 255u); tk_selp[r] = b;
        }
        barrier();
        if (t == tk_sel[r]) key = -1.0;
        barrier();
    }
    if (t == 0u) {
        float sum = 0.0;
        for (uint r = 0u; r < 8u; r++) sum += tk_selp[r];
        sum = max(sum, 6.103515625e-5);
        for (uint r = 0u; r < 8u; r++) {
            RwU32(ids).v[tok * 8u + r] = tk_sel[r];
            F32(wts).v[tok * 9u + r] = tk_selp[r] / sum;
            if (routes != 0ul) RwU32(routes).v[tok * rs + r] = tk_sel[r];
        }
        F32(wts).v[tok * 9u + 8u] = sigmoid(lg.v[256]);
    }
    barrier();
}
