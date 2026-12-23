// The shape of a text model, compiled into every kernel of `blocks.rs` (its `Shape`): a kernel tuned here is tuned for
// every model. Heads have 128 dimensions.
layout(constant_id = 0) const uint D = 6656u;        // residual width, a multiple of 512
layout(constant_id = 1) const uint NH = 32u;         // query heads, a multiple of 8
layout(constant_id = 2) const uint NKV = 2u;         // KV heads
layout(constant_id = 3) const uint FF = 19968u;      // FFN width, a multiple of 512
layout(constant_id = 4) const uint QKV = 8704u;      // columns of a qkv row: q | k | v | (gate)
layout(constant_id = 5) const uint GATED = 1u;       // the row ends in a sigmoid gate of the attention output
layout(constant_id = 6) const uint RING = 2112u;     // KV slots of a sliding-window layer
layout(constant_id = 7) const uint QKN = 1u;         // Q and K heads are RMS-normed
const uint HD = 128u, HQ = NH * HD, G = NH / NKV;    // query heads per KV head: 1, 2, 4, 8 or 16
