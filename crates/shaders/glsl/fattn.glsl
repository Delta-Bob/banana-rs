// Causal attention on the int8 matrix units (flash attention), split-K: workgroup = (KV head kh, block of 16 TW
// tokens, split of the key range). A wave has 16 query rows, those of the G query heads of kh for TW = 16 / G tokens
// (row r: token r / G, head r % G), so the K/V tiles a workgroup loads serve 256 rows. Per 64-key tile: S = K Q^T, the
// online softmax (log2 domain), O += V^T P^T, all in registers. Q has a scale per row, K one per tile, V one per tile and
// 32 dims, P one per row and tile. Causal; local layers see the last `window` positions, old ones in the ring, the
// chunk's own in kv_new; a decode step's tokens see their path in its tree. fattn_merge combines the splits.
// HALF: over a half-size cache (kv_half.glsl) of the first pos0 positions, whole tiles that all precede the tokens. Q comes in
// the dimensions of the records, from rope_kv, and O stays in those of V, for fattn_merge.
// RDNA4 only: element i of a 16 x 16 accumulator, or of an int8 B matrix, in lane l is row (l >> 4) * 8 + i, column l & 15.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#include "common.glsl"
#include "shape.glsl"
#include "kv.glsl"
#ifdef HALF
#include "kv_half.glsl"
#endif
layout(local_size_x = 512) in;
layout(push_constant) uniform P {
    uint64_t qkv;       // f32 [T][QKV], q columns only; HALF: f32 [T][HALF_ROW], Q and what to add to its scores
    uint64_t kv_new;
    uint64_t kv_ring;
    uint64_t kv_rest;
    uint64_t part;      // f32 [splits][T][HQ] unnormalized split outputs
    uint64_t part_ml;   // f32 [splits][T][NH][2] split (max, sum)
    uint pos0;
    uint local;         // 1: a window; 2: all positions from `window` on, in a ring of `mid` slots at kv_new
    uint fmt; uint window; uint t; uint splits;
    uint64_t parents[3];   // of up to 32 tokens (`tree_path`)
    uint mid;           // without a window: keys `window` to `mid` are at kv_ring, from there to `staged` at kv_rest
    uint staged;
    uint mode;
    uint64_t mass;      // vec2 [splits][SCANNED][NH]: each row's (max, sum); then f32 [tiles][SCANNED][NH]: log2 of the tiles' part of the sum
    uint64_t values;    // without a window: all V, K is on its own in the above
    uint64_t reps;      // PICK: the scanned token that stands for each token, 2 bits each
    uint seen;          // PICK: the scan's first position; what came since matters to all
} p;

layout(buffer_reference, std430, buffer_reference_align = 8) buffer Pairs { vec2 v[]; };
const uint TW = 16u / G, WT = 16u * TW, BC = 64u;
// Words of a staged row, with padding that spreads a fragment's rows over the LDS banks: K [64 keys][128 dims], then V^T
// [128 dims][64 keys]. The Q rows, half of the dims at a time, use both tiles before the loop.
const uint KS = 34u, VS = 18u, V0 = 2u * BC * KS;
shared uint sh[V0 + HD * VS];
shared float kmax[2][8], vmax[8][4];
shared uint wanted;   // the last tile, + 1, whose values some wave needs
// A long context takes a decode step two dispatches: SCAN reads only the keys and finds `mass` and its sums, then PICK works on
// the tiles that matter, for steps to come as well: tokens near each other look at about the same ones. Longer chunks go by the sums so far, from the newest tile on (ALL).
// EXACT: ALL that leaves nothing out.
// MOST: tiles a split can have, as many as 1024 * splits * 64 positions take (muse.rs MOST_KEYS)
const uint ALL = 0u, SCAN = 1u, PICK = 2u, EXACT = 3u, MOST = 1024u;
shared uint list[MOST], listed;   // a tile, and a bit from the 16th on for each wave it matters to
// A wave leaves out a tile to which none of its rows gives this share of its attention. PICK needs a finer one: ALL overrates
// the tiles, and in a long context many small ones add up.
#define SHARE (p.mode == ALL ? 1.0 / 64.0 : p.mode == EXACT ? 0.0 : 1.0 / 256.0)
const uint SCANNED = 4u;   // tokens that a scan has room for

// Where the K heads of a position are, its V heads right behind them if there is a window.
uint64_t kv_addr(uint kp, uint stride) {
    if (p.local == 0u) {
        if (kp < p.window || kp >= p.staged) return p.kv_new + uint64_t(kp * stride);
        return kp < p.mid ? p.kv_ring + uint64_t((kp - p.window) * stride) : p.kv_rest + uint64_t((kp - p.mid) * stride);
    }
    if (p.local == 2u) return p.kv_new + uint64_t((kp % p.mid) * stride);
    if (kp < p.pos0) return p.kv_ring + uint64_t((kp % RING) * stride);
    return p.kv_new + uint64_t((kp - p.pos0) * stride);
}

#define ACC coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ACF coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define IA coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define IB coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// An integer sum that starts with these bits is, read as a float, MAGIC more than it: no conversion. (|sum| < 2^22)
const float MAGIC = 12582912.0;
ACC sum0() { return ACC(floatBitsToInt(MAGIC)); }

#ifdef HALF
#define RAW Piece
// The levels of 3 bits by window, those of 2 and 1 bits two at a time (f16), by the bits of both windows.
shared float level3[256];
shared uint level2[512], level1[128];

// What a thread decodes: 8 dims of a half of a record's 4 positions.
struct Piece { uvec4 w, after; vec4 scale; };
Piece load_half(uint64_t at, uint unit, uint hi) {
    RoVec4 r = RoVec4(at);
    Piece a;
    uvec4 s = r.v[0];
    [[unroll]] for (uint b = 0u; b < 4u; b++) a.scale[b] = unpackHalf2x16(s[b])[hi];
    a.w = r.v[1u + unit];
    a.after = unit == 7u ? uvec4(0u) : r.v[2u + unit];
    return a;
}
// At least its largest magnitude: half the sum of the bands' scales times their largest levels.
float half_max(Piece a, uint hi) {
    return dot(abs(a.scale), hi == 0u ? vec4(1.54, 1.301, 1.301, 1.301) : vec4(1.301, 1.301, 1.301, 0.74));
}
// The levels of values i and i + 1 of 8, of R bits each: `x` has their bits and the 5 after.
#define PAIR(table, x, R, i) unpackHalf2x16(table[(x) >> ((R) * (i)) & ((32u << 2u * (R)) - 1u)])
#define BITS(b, hi, R) (half_field(a.w, b, hi) | (half_field(a.after, b, hi) & 31u) << (8u * (R)))
// Its 4 x 8 values as int8 (scale 1 / inv) in floats, a vec4 of positions per dim.
void decode(Piece a, uint hi, float inv, out vec4 x[8]) {
    a.scale *= 0.5 * inv;
    vec2 y[4][4];   // [two values][band]
    if (hi == 0u) {
        uint b0 = BITS(0u, 0u, 3u), b1 = BITS(1u, 0u, 2u), b2 = BITS(2u, 0u, 2u), b3 = BITS(3u, 0u, 2u);
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            y[i][0] = vec2(level3[b0 >> 6u * i & 255u], level3[b0 >> (6u * i + 3u) & 255u]);
            y[i][1] = PAIR(level2, b1, 2u, 2u * i); y[i][2] = PAIR(level2, b2, 2u, 2u * i); y[i][3] = PAIR(level2, b3, 2u, 2u * i);
        }
    } else {
        uint b0 = BITS(0u, 1u, 2u), b1 = BITS(1u, 1u, 2u), b2 = BITS(2u, 1u, 2u), b3 = BITS(3u, 1u, 1u);
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            y[i][0] = PAIR(level2, b0, 2u, 2u * i); y[i][1] = PAIR(level2, b1, 2u, 2u * i); y[i][2] = PAIR(level2, b2, 2u, 2u * i); y[i][3] = PAIR(level1, b3, 1u, 2u * i);
        }
    }
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        vec4 z = vec4(y[i >> 1][0][i & 1u], y[i >> 1][1][i & 1u], y[i >> 1][2][i & 1u], y[i >> 1][3][i & 1u]) * a.scale;
        vec2 p = vec2(z.x + z.y, z.x - z.y), q = vec2(z.w + z.z, z.w - z.z);
        x[i] = vec4(p.x + q.x, p.x - q.x, p.y + q.y, p.y - q.y);
    }
}
void stage_k(uint at, uint block, uint side, uint unit, Piece r, float inv) {
    vec4 x[8];
    decode(r, side, inv, x);
    [[unroll]] for (uint j = 0u; j < 4u; j++) [[unroll]] for (uint i = 0u; i < 8u; i += 4u)
        sh[at + (4u * block + j) * KS + 16u * side + 2u * unit + i / 4u] = pack8(x[i][j], x[i + 1u][j], 1.0) | pack8(x[i + 2u][j], x[i + 3u][j], 1.0) << 16u;
}
void stage_v(uint at, uint block, uint side, uint unit, Piece r, float inv) {
    vec4 x[8];
    decode(r, side, inv, x);
    [[unroll]] for (uint i = 0u; i < 8u; i++) sh[at + (64u * side + 8u * unit + i) * VS + block] = pack8(x[i].x, x[i].y, 1.0) | pack8(x[i].z, x[i].w, 1.0) << 16u;
}
#else
#define RAW Raw
void stage_k(uint at, uint key, uint bq, Raw r, float inv) {
    uint b[8] = unpack_raw8(r, p.fmt, inv);
    [[unroll]] for (uint i = 0u; i < 8u; i++) sh[at + key * KS + 8u * bq + i] = b[i];
}
// Transposed, 4 keys x 4 values at a time.
void stage_v(uint at, uint key, uint bq, Raw r, float inv) {
    uint b[8] = unpack_raw8(r, p.fmt, inv);
    // the halves, then the bytes a lane keeps; the others are its neighbour's, rotated
    uint m2 = (key & 2u) == 0u ? 0xFFFFu : 0xFFFF0000u, m1 = (key & 1u) == 0u ? 0x00FF00FFu : 0xFF00FF00u, ror = (key & 1u) == 0u ? 24u : 8u;
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        uint x = b[i], y = subgroupShuffleXor(x, 8u);
        x = (x & m2) | (((y >> 16) | (y << 16)) & ~m2);
        y = subgroupShuffleXor(x, 4u);
        x = (x & m1) | (((y >> ror) | (y << (32u - ror))) & ~m1);
        sh[at + (32u * bq + 4u * i + (key & 3u)) * VS + (key >> 2)] = x;
    }
}
#endif

void main() {
    uint kh = gl_WorkGroupID.x, first = gl_WorkGroupID.y * WT, sp = gl_WorkGroupID.z;
    uint tid = gl_LocalInvocationID.x, w = gl_SubgroupID, lane = gl_SubgroupInvocationID, r = lane & 15u, half8 = (lane >> 4) * 8u;
#ifdef HALF
    if (tid < 256u) level3[tid] = KV_TCQ[KV_TAB(3u) + tid];
    level2[tid] = packHalf2x16(vec2(KV_TCQ[KV_TAB(2u) + (tid & 127u)], KV_TCQ[KV_TAB(2u) + (tid >> 2)]));
    if (tid < 128u) level1[tid] = packHalf2x16(vec2(KV_TCQ[KV_TAB(1u) + (tid & 63u)], KV_TCQ[KV_TAB(1u) + (tid >> 1)]));
    uint tw = first + w * TW, ti = min(tw + r / G, p.t - 1u);   // the lane's token
    uint kstart = 0u, ntiles = p.pos0 / BC;
#else
    uint hb = kv_head_bytes(p.fmt), stride = (p.local == 0u ? 1u : 2u) * NKV * hb;
    bool tree = p.t <= 32u;
    uint tw = first + w * TW, ti = min(tw + r / G, p.t - 1u), path = tree ? tree_path(p.parents, ti) : 0u;   // the lane's token
    // its position, and the keys it sees: lo to hi, and those on its path
    uint ppos = p.pos0 + (tree ? uint(bitCount(path)) - 1u : ti), hi = tree ? p.pos0 : ppos + 1u;
    uint lo = p.local == 2u ? p.window : p.local != 0u && ppos + 1u > p.window ? ppos + 1u - p.window : 0u;
    uint pfirst = p.pos0 + (tree ? 0u : first), kend = p.pos0 + min(first + WT, p.t);
    uint kstart = p.local == 2u ? p.window : p.local != 0u && pfirst + 1u > p.window ? pfirst + 1u - p.window : 0u;
    uint ntiles = (kend - kstart + BC - 1u) / BC;
#endif
    // splits take turns: tiles that matter are often neighbours
    uint t1 = (ntiles + p.splits - 1u - sp) / p.splits;
#define TILE(x) (p.mode == PICK ? list[x] & 0xFFFFu : ntiles - 1u - sp - (x) * p.splits)
    uint row = ti * NH + kh * G + r % G;
    uint mrow = (p.mode == PICK ? uint(p.reps >> (2u * ti)) & 3u : ti) * NH + kh * G + r % G;
#define SUMS(s) Pairs(p.mass).v[(s) * SCANNED * NH + mrow]
#define MASS(tile) F32(p.mass).v[(2u * p.splits + (tile)) * SCANNED * NH + mrow]
    float m = -1e30, l = 0.0, e = 0.0;   // the row's maximum, the sum over this lane's keys, and about that over all of the row's
    if (p.mode == PICK) {
        for (uint x = 0u; x < p.splits; x += 8u) {
            vec2 v[8];
            [[unroll]] for (uint i = 0u; i < 8u; i++) v[i] = x + i < p.splits ? SUMS(x + i) : vec2(-1e30, 0.0);
            [[unroll]] for (uint i = 0u; i < 8u; i++) {
                float mn = max(m, v[i].x);
                e = e * exp2(m - mn) + v[i].y * exp2(v[i].x - mn);
                m = mn;
            }
        }
        for (uint i = tid; i < MOST; i += gl_WorkGroupSize.x) list[i] = 0u;
        barrier();
        // a wave's 32 lanes look at two tiles at a time, 8 pairs at once
        float least = m + log2(e * SHARE);
        uint fresh = p.seen / BC;
        if (tw < p.t) for (uint x = lane >> 4; x < t1; x += 16u) {
            float v[8];
            [[unroll]] for (uint i = 0u; i < 8u; i++) {
                uint tile = ntiles - 1u - sp - min(x + 2u * i, t1 - 1u) * p.splits;
                v[i] = tile < fresh ? MASS(tile) : 1e30;
            }
            [[unroll]] for (uint i = 0u; i < 8u; i++) if (v[i] > least) atomicOr(list[min(x + 2u * i, t1 - 1u)], 0x10000u << w);
        }
        barrier();
        if (tid == 0u) {
            uint n = 0u;
            for (uint x = 0u; x < t1; x++) if (list[x] != 0u) list[n++] = list[x] | (ntiles - 1u - sp - x * p.splits);
            listed = n;
        }
        barrier();
        t1 = listed;
        barrier();
    }

    // Q: this wave's 16 rows, a lane half a row
    IB qb[8];
#ifdef HALF
    float qm = 0.0;
    float z[8][8];   // 16 dims each, a lane 8 of them
    [[unroll]] for (uint j = 0u; j < 8u; j++) {
        F32 row = F32(p.qkv + uint64_t((ti * HALF_ROW + (kh * G + r % G) * HD + 16u * j + half8) * 4u));
        [[unroll]] for (uint i = 0u; i < 8u; i++) { z[j][i] = row.v[i]; qm = max(qm, abs(z[j][i])); }
    }
    qm = max(max(qm, subgroupShuffleXor(qm, 16u)), 1e-20);
    [[unroll]] for (uint g = 0u; g < 2u; g++) {
        if (g == 1u) wave_sync();
        uint o = (w * 16u + r) * VS;
        [[unroll]] for (uint j = 0u; j < 4u; j++) [[unroll]] for (uint i = 0u; i < 8u; i += 4u)
            sh[o + 4u * j + (half8 + i) / 4u] = pack8(z[4u * g + j][i], z[4u * g + j][i + 1u], 127.0 / qm) | pack8(z[4u * g + j][i + 2u], z[4u * g + j][i + 3u], 127.0 / qm) << 16u;
        wave_sync();
        [[unroll]] for (uint d = 0u; d < 4u; d++) coopMatLoad(qb[4u * g + d], sh, w * 16u * VS + 4u * d, VS, gl_CooperativeMatrixLayoutColumnMajor);
    }
#else
    uint64_t qa = p.qkv + uint64_t((ti * QKV + (kh * G + r % G) * HD + 8u * half8) * 4u);
    vec4 q[16];
    float qm = 0.0;
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        q[i] = V4(qa).v[i];
        vec4 a = abs(q[i]);
        qm = max(qm, max(max(a.x, a.y), max(a.z, a.w)));
    }
    qm = max(max(qm, subgroupShuffleXor(qm, 16u)), 1e-20);
    uint qw[16];
    [[unroll]] for (uint i = 0u; i < 16u; i += 2u) {
        uvec2 x = pack8_group(q[i], q[i + 1u], 127.0 / qm);
        qw[i] = x.x; qw[i + 1u] = x.y;
    }
    [[unroll]] for (uint g = 0u; g < 2u; g++) {
        if (g == 1u) wave_sync();
        uint o = (w * 16u + r) * VS;
        if (half8 == 8u * g) [[unroll]] for (uint i = 0u; i < 16u; i++) sh[o + i] = qw[i];
        wave_sync();
        [[unroll]] for (uint d = 0u; d < 4u; d++) coopMatLoad(qb[4u * g + d], sh, w * 16u * VS + 4u * d, VS, gl_CooperativeMatrixLayoutColumnMajor);
    }
#endif
    qm *= inversesqrt(128.0) * 1.4426950408889634 / 127.0;   // to log2 scores

    ACF o[8];
    [[unroll]] for (uint j = 0u; j < 8u; j++) o[j] = ACF(0.0);

    bool kw = w < 8u;   // half of the waves stage K, the others V
#ifdef HALF
    // a wave one half of the dims of 16 keys, a thread 8 dims of 4 keys
    const uint stride = NKV * HALF_BYTES / 4u, hb = HALF_BYTES;
    uint block = (w & 6u) * 2u + (lane >> 3), side = w & 1u, unit = lane & 7u;
#define KEY(t) (TILE(t) * BC + 4u * block)
#define LOAD(at) load_half(at, unit, side)
#define LARGEST(raw) half_max(raw, side)
#define SPOT block, side, unit
#else
    // a thread one 32-value block of the tile
    uint key = (tid >> 2) & 63u, bq = tid & 3u;
#define KEY(t) min(kstart + TILE(t) * BC + key, kend - 1u)
#define LOAD(at) load_raw(at, bq, p.fmt)
#define LARGEST(raw) raw_max(raw, p.fmt)
#define SPOT key, bq
#endif
#define FETCH(t) LOAD(kv_addr(KEY(t), stride) + uint64_t(kh * hb))
    RAW raw;
    float sk, next;
    // the largest value of K's tile in `raw`
#define REDUCE(b) if (kw) { float a = subgroupMax(LARGEST(raw)); if (lane == 0u) kmax[b][w] = a; }
    // ... and the tile to buffer `b` as int8, after a barrier
#define STAGE(b) { next = max(subgroupMax(kmax[b][lane & 7u]), 1e-20) / 127.0; if (kw) stage_k((b) * BC * KS, SPOT, raw, 1.0 / next); }
    if (0u < t1) {
        if (kw) raw = FETCH(0u);
        REDUCE(0)
        barrier();
        STAGE(0)
        if (kw && 1u < t1) raw = FETCH(1u);
    }
    for (uint tx = 0u; tx < t1; tx++) {
        // tile tx is staged; the next one is while this one is computed, and the one after that is loaded
        uint buf = tx & 1u, sb = buf * BC * KS;
        if (tx + 1u < t1) REDUCE(buf ^ 1u)
        barrier();
        sk = next;
        if (tx + 1u < t1) {
            STAGE(buf ^ 1u)
            if (kw && tx + 2u < t1) raw = FETCH(tx + 2u);
        }
        IB pb[4];
        float wt = 0.0;
        bool use = false;
        if (tw < p.t && (p.mode != PICK || (list[tx] >> (16u + w) & 1u) != 0u)) {   // else the wave only loads
            // S^T = K Q^T: 16 keys x 16 rows each
            float s[32], best[4], mt = -1e30;
            uint k0 = kstart + TILE(tx) * BC;
#ifndef HALF
            bool edge = subgroupAny(k0 < lo || k0 + BC > hi);
#endif
            [[unroll]] for (uint f = 0u; f < 4u; f++) {
                ACC c = sum0();
                [[unroll]] for (uint d = 0u; d < 8u; d++) {
                    IA ka;
                    coopMatLoad(ka, sh, sb + 16u * f * KS + 4u * d, KS, gl_CooperativeMatrixLayoutRowMajor);
                    c = coopMatMulAdd(ka, qb[d], c);
                }
                [[unroll]] for (uint i = 0u; i < 8u; i++) s[8u * f + i] = intBitsToFloat(c[i]);
#ifndef HALF
                if (edge) [[unroll]] for (uint i = 0u; i < 8u; i++) {
                    uint kp = k0 + 16u * f + half8 + i;
                    bool seen = kp < hi || (kp < p.pos0 + p.t && (path >> (kp - p.pos0) & 1u) != 0u);
                    if (!seen || kp < lo) s[8u * f + i] = -1e30;
                }
#endif
                best[f] = s[8u * f];
                [[unroll]] for (uint i = 1u; i < 8u; i++) best[f] = max(best[f], s[8u * f + i]);
                mt = max(mt, best[f]);
            }
            mt = max(mt, subgroupShuffleXor(mt, 16u));
            float qs = qm * sk, top = (mt - MAGIC) * qs;
            if (subgroupAny(top > m)) {   // a new maximum
                float mn = max(m, top), cr = exp2(m - mn);
                l *= cr;
                e *= cr;
                m = mn;
                [[unroll]] for (uint j = 0u; j < 8u; j++) [[unroll]] for (uint i = 0u; i < 8u; i++) o[j][i] *= cr;
            }
            // the tile's sum at most: as if every 8 keys scored like their best
            float te = 0.0;
            [[unroll]] for (uint f = 0u; f < 4u; f++) te += 8.0 * exp2((best[f] - mt) * qs);
            te += subgroupShuffleXor(te, 16u);
            wt = exp2(top - m);
            bool much = p.mode == PICK || subgroupAny(te * wt > e * SHARE);
            if (p.mode == SCAN && much) {   // what it is
                te = 0.0;
                [[unroll]] for (uint i = 0u; i < 32u; i++) te += exp2((s[i] - mt) * qs);
                te += subgroupShuffleXor(te, 16u);
            }
            if (p.mode != PICK) e += te * wt;
            if (p.mode == SCAN) {
                if (half8 == 0u) MASS(TILE(tx)) = top + log2(te);
            } else if (much) {
                use = true;
                wanted = tx + 1u;
                float up = 6.9886846867721655 - mt * qs;   // P is relative to the tile's maximum: 127 at most
                int ls = 0;
                [[unroll]] for (uint f = 0u; f < 4u; f++) {
                    // rounded in the low byte of a float, whose other bits go when four are packed
                    uint b[8];
                    [[unroll]] for (uint i = 0u; i < 8u; i++) b[i] = floatBitsToUint(exp2(fma(s[8u * f + i], qs, up)) + 8388608.0);
                    uint x = b[0] + (b[1] << 8) + (b[2] << 16) + (b[3] << 24) - 0x4B000000u, y = b[4] + (b[5] << 8) + (b[6] << 16) + (b[7] << 24) - 0x4B000000u;
                    ls += dotPacked4x8EXT(int(x), 0x01010101) + dotPacked4x8EXT(int(y), 0x01010101);
                    i8vec4 lo = unpack8(int(x)), hi = unpack8(int(y));
                    [[unroll]] for (uint i = 0u; i < 4u; i++) { pb[f][i] = lo[i]; pb[f][i + 4u] = hi[i]; }
                }
                l += float(ls) * wt;
            }
        }
        if (p.mode == SCAN) continue;
        barrier();
        if (wanted == tx + 1u) {
            RAW v;
            if (!kw) {
                v = LOAD((p.local == 0u ? p.values + uint64_t(KEY(tx) * stride) : kv_addr(KEY(tx), stride) + uint64_t(NKV * hb)) + uint64_t(kh * hb));
                float a = LARGEST(v);
#ifdef HALF
                a = subgroupMax(a);
                if (lane < 4u) vmax[w & 7u][lane] = lane >> 1 == side ? a : 0.0;
#else
                [[unroll]] for (uint x = 4u; x < 32u; x <<= 1u) a = max(a, subgroupShuffleXor(a, x));
                if (lane < 4u) vmax[w & 7u][lane] = a;
#endif
            }
            barrier();
            float sv[4];
            [[unroll]] for (uint i = 0u; i < 4u; i++) sv[i] = max(subgroupMax(vmax[lane & 7u][i]), 1e-20) / 127.0;
#ifdef HALF
            uint bq = 2u * side;
#endif
            if (!kw) stage_v(V0, SPOT, v, 1.0 / (bq < 2u ? (bq == 0u ? sv[0] : sv[1]) : (bq == 2u ? sv[2] : sv[3])));
            barrier();
            if (use) {
                // O^T += V^T P^T: 16 dims x 16 rows each
                [[unroll]] for (uint j = 0u; j < 8u; j++) {
                    ACC c = sum0();
                    [[unroll]] for (uint f = 0u; f < 4u; f++) {
                        IA va;
                        coopMatLoad(va, sh, V0 + 16u * j * VS + 4u * f, VS, gl_CooperativeMatrixLayoutRowMajor);
                        c = coopMatMulAdd(va, pb[f], c);
                    }
                    float sc = wt * sv[j >> 1];
                    [[unroll]] for (uint i = 0u; i < 8u; i++) o[j][i] = fma(intBitsToFloat(c[i]) - MAGIC, sc, o[j][i]);
                }
            }
        }
    }
    if (tw + r / G >= p.t) return;
    uint h = sp * p.t * NH + row;
    if (p.mode == SCAN) {
        if (half8 == 0u) SUMS(sp) = vec2(m, e);
        return;
    }
    l += subgroupShuffleXor(l, 16u);
    if (half8 == 0u) {
#ifdef HALF
        m += F32(p.qkv).v[ti * HALF_ROW + HQ + kh * G + r % G] * 1.4426950408889634;
#endif
        F32(p.part_ml).v[2u * h] = m;
        F32(p.part_ml).v[2u * h + 1u] = l;
    }
    [[unroll]] for (uint j = 0u; j < 8u; j++) {
        V4 v = V4(p.part + uint64_t((h * HD + 16u * j + half8) * 4u));
#ifdef HALF
        v.v[0] = vec4(o[j][0], o[j][1], o[j][2], o[j][3]);
        v.v[1] = vec4(o[j][4], o[j][5], o[j][6], o[j][7]);
#else
        // back from `pack8_group`'s order
        v.v[0] = vec4(o[j][0], o[j][4], o[j][1], o[j][5]);
        v.v[1] = vec4(o[j][2], o[j][6], o[j][3], o[j][7]);
#endif
    }
}
