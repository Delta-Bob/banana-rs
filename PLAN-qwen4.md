# Qwen4 (qwen4exp) in banana-rs

Qwen4-35B-A3B from unsloth's `UD-Q4_K_M` GGUF, next to Inkling 2 Mini on the same RX 9070 (RDNA4, gfx1201).
Everything shared with Inkling stays shared: the `vk` crate, the expert cache, the recording helpers, the
tokenizer and template code, the CPU ops, the CLI.

## Status

- **Q1 done:** `model::gguf` (split GGUF reader) and `model::ggml` (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K,
  IQ4_NL, IQ4_XS). Dequantization is bit-identical to gguf-py's numpy code on every type in the file
  (`crates/model/tests/ggml.rs`, references from `ref/gguf_dequant_dump.py`).
- **Q2 done:** `text::Tokenizer::from_gguf` matches llama.cpp's tokenizer on 29 cases / 21k tokens (prose, code,
  CJK, Arabic, emoji, digits, whitespace, specials; `ref/qwen4_tok_cases.py`). The GGUF chat template renders
  byte-identically to llama-server's `/apply-template` (7 conversations incl. tools, tool calls, reasoning;
  `ref/qwen4_template_cases.py`); minijinja got a `dict.get` method.
- **Q3 done (to 2k tokens):** `cpu_ref::qwen4`, the f32 reference. Against llama.cpp (CPU, same GGUF, 3 x 512
  tokens, `qwen4-kl`, since removed): perplexity 2.609/2.921/2.929 vs llama.cpp 2.632/2.915/2.939; mean KL 0.043-0.052,
  top-1 94-96%. That is the noise floor: our own f32 run vs our run with llama.cpp's activation rounding
  emulated (`QWEN4_GGML_ACT=1`) differs by KL 0.026-0.047, top-1 94-95%. This Q4 model is that sensitive to
  rounding. Ablations (GQA mapping, RoPE pairing, delta-net head mapping, PLE off) are all far worse (KL 0.25-6).
  - **Not yet checked:** contexts past 2051 tokens, where QSA really selects (below that it is dense
    attention). A 4k llama.cpp CPU reference run was OOM-killed (perplexity keeps all 4k x 248k logits) while
    llama-server held RAM; rerun it with the server stopped.
  - Now only the GPU tests' oracle (`crates/cpu-ref`): `banana run --cpu`, the Inkling CPU reference and its tools
    were removed once the GPU paths had passed them.
- **Q4 done:** GPU decode (`engine::qwen4` + `q4*.glsl`). On the RX 9070 every layer's residual matches
  `cpu_ref::qwen4` to 1e-6 before the first attention layer and ~1e-4 after (f16 KV); `crates/engine/tests/
  qwen4_gpu.rs` also checks every weight format through the matvec kernel (rel 1e-7). 90-94 tok/s with a warm expert cache (85 at 11k context).
  - The 16 PLE rows per token are read in parallel: each is a random read of the mmapped 11 GB table, mostly a
    page fault to disk, and serially they cost ~1.5 ms per token (was 67-82 tok/s).
  - hc down applies the 1/rms of each stream to its dot products instead of to the inputs, so the reduction
    overlaps the weight loads (1.38 -> 1.10 ms per token).
  - f32 -> f16 conversions round to nearest even explicitly (`rne16` in common.glsl): AMD's packHalf2x16
    rounds toward zero, which biased the KV cache and the GEMM inputs.
- **Q5 done:** batched prefill, chunks of 4096 (`QWEN4_CHUNK`; each chunk streams the host-memory experts over PCIe
  once: 2048 gave ~2200 tok/s, 4096 ~2430, 8192 ~2470): f16 cooperative-matrix GEMMs (`q4_gemm`) that
  decode the GGUF formats while staging weight tiles; experts grouped by expert (`group.comp`, now n-expert
  generic); the delta net as a parallel conv/norm pass plus a sequential scan per value head with S in
  registers; the attention/QSA/PLE/topk kernels take a token dimension. ~2400 tok/s on an 11k prompt (was ~40).
  - Checked against the CPU reference with its matmul inputs and weights rounded to f16 like the GEMMs
    (`QWEN4_F16_MM`): rel 1e-4 to 1e-3 per layer, including chunk boundaries (`QWEN4_CHUNK=7`), QSA selection
    (`QWEN4_IDX_TOP_K=8`) and the decode steps after prefill. This router has frequent near-exact ties between
    its 8th and 9th expert (e.g. p 0.009037 vs 0.009036); either side may break one differently and the runs
    then diverge, so the test compares up to the first routing difference and requires it to be such a tie.
- **QSA past 2k checked:** GPU vs llama.cpp (CPU, `qwen4-kl-gpu`, 4096-token chunk of PLAN.md text): over the
  2044 scored positions >= 2051, mean KL 0.040, top-1 92.5%, ppl 7.67 vs 7.64 (prefill 2048 then decode);
  prefilling 3072 then decoding: KL 0.038, top-1 93.6%. At the noise floor measured at 512 tokens.
- **Expert placement:** whole layers in VRAM, keeping QWEN4_CACHE_GB (default 5) for the expert cache; the
  rest in host memory, capped at the GTT budget less 1 GiB (layers move into VRAM, eating the cache, when
  needed). 5 GiB: ~73 tok/s vs ~68 with 1 GiB, at 4 GiB more pinned RAM. Usage profiles are now kept per layer
  run, so they survive changes of the split.

## The model (from llama.cpp `src/models/qwen4exp.cpp`, `conversion/qwen4exp.py`, ggml CPU kernels)

- 40 layers, n_embd 2048, vocab 248,320. Layers 3, 7, ..., 39 are full attention, the other 30 gated delta nets.
- **Hyper-connections** replace the residual and every norm: 4 streams `res [4][2048]`, all starting as the token
  embedding. Each sublayer (mixer, MoE) reads `mix(res)`, then `res_s += 2 sigmoid(inject_s) * out`.
  `mix`: `xn_s = rms(res_s) * g_s`; `[lo | inject] = W_down xn / 4` (rows 256 + 4); `gate = W_up silu(lo)`
  (8192); `mixed = mean_s(xn_s * sigmoid(gate_s))`. The output head is the same mixer without inject, then
  `output` (no other norm, no softcap).
- **Gated delta net:** `[q k v | z] = W x` (2048, 2048, 4096 | 4096); 4-tap causal conv (tap 3 = current) +
  SiLU over q,k,v; q, k L2-normalized per head (`x / sqrt(sum x^2 + eps)`); `beta = sigmoid(b)`,
  `decay = exp(softplus(a + dt_bias) * A)` (A = -exp(A_log), stored). 16 q/k heads, 32 v heads of 128: v head h
  uses q/k head `h % 16` (the converter tiles the v heads). Per token: `S *= decay`;
  `delta = (v - S^T k) * beta`; `S += k delta^T`; `o = S^T q / sqrt(128)`. Then `rms(o_h) * w * sigmoid(z_h)`
  per head, then `W_out`.
- **Attention:** `W_q` gives per head 256 query rows then 256 gate rows. Q, K RMS-normed per head (256), NeoX
  RoPE on the first 64 dims (base 1e7; IMRoPE reduces to this for text), 16 q heads on 2 KV heads (q head h
  uses KV head h / 8), scale 1/16, softmax, times `sigmoid(gate)`, `W_o`.
- **QSA (sparse attention):** an indexer key `k_raw = W_ik x` (128) per token; each complete block of 4
  consecutive tokens gets a pooled key `rope(rms(mean of 4 raw keys) * g, pos of its first token)`. Indexer
  queries: 4 heads of 128, RMS-normed, RoPE'd. Token at position p sees the `(p+1)/4` complete blocks;
  score_b = sum_h relu(q_h . pk_b) / sqrt(128); it attends to the 512 best blocks plus the incomplete tail
  (positions 4*nv .. p). Up to 2051 tokens that is everything.
- **MoE:** router softmax over 256, top 8, weights renormalized to sum 1; experts `W_d(silu(W_g x) * W_u x)`
  (512 wide); plus a shared expert (512 wide) times `sigmoid(w_sg . x)`.
- **PLE n-gram embeddings (layer 1 only, before its mixer):** 16 rows of a 160M x 128 table (IQ4_NL, 11 GB,
  stays in RAM: the CPU gathers 16 rows per token) found by hashing the token with its 1 and 2 predecessors
  (`Ple::rows`, EOS 248044 cuts the n-gram). `key = W_k e` (8192), `value = W_v e` (2048); per stream
  `s = rms(key_s) g_k . rms(res_s) g_q / sqrt(2048)`, `gate = sigmoid(sign(s) sqrt(|s|))`,
  `gated = value * gate`; a depthwise conv with dilation 3 (4 taps) over `rms(gated) g_c`, SiLU;
  `res += gated + conv`.
- **MTP head** (one extra QSA layer, `blk.40`): for speculative decoding later.
- **Q7 done: MTP speculative decoding (greedy, 1 draft).** `banana run` drafts with the MTP block and checks
  token + draft in one 2-token `verify` (the decode graph on nt = 2: weights read once, per-token arithmetic as
  for 1, so logits are bit-identical to steps; a wrong draft is rewound: the delta nets resume from a state
  checkpoint written after token 0, conv rings are 8 rows). `--no-spec` turns it off. Same output byte for byte.
  - MTP row p = token p + the trunk's final streams at p - 1 (zeros at 0), its own head mixer, the shared output.
    Prefill also runs it over the prompt (fills its KV). GPU vs `cpu_ref::qwen4::mtp_forward`: 2e-4 rel via decode;
    prefill-built rows drift like the trunk's own prefill-vs-decode logits (KL ~1e-3–1e-2, f16 GEMMs + routing ties).
  - step 10.2 ms, verify of 2 14.2 ms. Warm cache, 400 tokens, effort off: code 92.5 -> 113.5 tok/s (92% drafts
    held), explanation 96.3 -> 113.6 (85%), story 97.6 -> 99.4 (58%).
  - Specializing q4_mv on nt and its LDS size (occupancy) also took plain decode from 90–92 to 96–99 tok/s.
- **Decode kernels, 2026-12-05 (exact: same outputs, tests unchanged):** warm, 400 tokens, effort off: plain
  ~94 -> 113-121 tok/s, speculative 113 -> 134-153 (code 151, explanation 153, story 134, German 146).
  - Barriers are compute-only (~0.6 us each less; ~480 per step). x staged with vec4 loads, a pass at a time
    (half the LDS at k = 4096: 2-token verify at higher occupancy); one row per subgroup.
  - Weights read wide: Q4_K/Q5_K/F32/BF16 16 bytes, Q8_0 8 bytes per load (Q5_K experts -15%, Q8_0 -5%, router
    -40%). IQ4_XS values come from a 16-float table in LDS (a run-time-indexed constant array lands in scratch:
    IQ4_XS experts were 4x slower than Q4_K).
  - The draft overlaps the cache bookkeeping and the next verify's first-token upload.
  - Measured on a synthetic expert benchmark (since removed): time tracks workgroup lifetime, not bytes; x staging
    costs ~5 us per expert dispatch; Q4_K weights stream at ~470 GB/s marginal. Tried and dropped: more rows per
    subgroup, fetching weights before the staging barrier, a fused 3-step MoE (no gain), a vocabulary-prefix draft
    head (+5% English/Chinese, 0 German: depends on the language).
  - Left: MoE x staging, Q6_K (212-byte blocks, 4-byte loads), ~3% expert-cache misses over PCIe (~0.3 ms/token),
    long prefill ~2% slower since the IQ4_XS change.
- **Decode, 2026-12-06 (exact; 262k context, q8_0 KV, 4-prompt bench, 400 tokens):** plain 112.8 -> 127-129 tok/s
  (~136 when the expert cache hits ~100%). Activations come straight from memory into registers (no LDS, no
  barrier) in the plain/combine matvecs and the experts; the PLE rows are read while the GPU runs layer 0 (a host
  event); cache swaps are a shader copy (~5x the copy engine from host memory) on a second queue, started only
  while the GPU is idle and never waited for (taken up when done); swap margin 0.5.
  - Where the time goes (100% hits, ~7.3 ms GPU): bytes / ~620 GB/s (~5.0 ms) plus ~2.5-4 us per dependent phase
    (~440 per token). Measured on a matvec benchmark: one 8.9 MB Q8_0 matvec takes 18.2 us after a barrier, 14.3 us
    when independent of the one before, and the pure read 14.8 us; 2.2 MB takes 5.4-6.7 us.
  - Tried and dropped (no gain or slower): non-temporal weight loads; wave64 for k = 4096; epilogue loads hoisted;
    dependent kernels chained by a counter instead of barriers (with or without prefetch, into L2 or registers);
    a persistent kernel with a grid barrier and next-phase weights prefetched (17.8 vs 18.2 us); each kernel
    prefetching the next one's weights into the Infinity Cache (which does keep plain reads: 1.7 TB/s re-read);
    staging expert-cache misses to VRAM before the expert kernels; reading the PLE table into the page cache
    (14 GB of host experts + 10.7 GB table do not both stay in 30 GB of RAM; competing reads made it slower).
  - moe_down with the token's 8 x 512 activations in LDS and both experts at once: 23 -> 16 us on the benchmark,
    0.85 -> 0.75 ms per token, but a different rounding (fma contraction): not taken.
  - Left: ~3% cache misses (~6%), the PLE fetch (~0.4 ms, mostly page-cache misses) exceeding layer 0 (~0.2 ms).
- **Decode, 2026-12-06 (2) (262k, q8_0 KV):** 4-prompt bench 126.7 -> 131-134 tok/s (spread = the first prompt's
  hit rate, 94.7-98%); best at 100% hits 139.4 -> 142; MTP 153 -> 167 (same output as plain). Rounding-level changes
  are now allowed if the model is no worse: `qwen4-kv-gate dump|cmp` (2048 teacher-forced tokens, paired per-token
  NLL difference with its standard error, top-32 KL). Only moe_down below changes rounding: NLL diff -0.0002 +- 0.0012,
  KL 7.6e-4, top-1 2036/2048.
  - Greedy argmax on the GPU (q4_mv mode 5: per-workgroup best, the last workgroup reduces; ties to the last index
    like the CLI): no 1 MB logits read or CPU argmax per token (~0.2 ms host time). `verify_top`; drafts too.
  - The router's last workgroup does the top-k (q4_mv mode 4, a counter): one dispatch and barrier less per layer.
  - moe_down stages the token's 8 x 512 activations in LDS and does a lane's two experts together (Q5_K 20.6 ->
    16.8 us, Q6_K 26 -> 19.7 us on a 40-layer benchmark). Q6_K blocks padded to 216 bytes, read 8 bytes at a time,
    4 values per word (41 -> 26 us before that); IQ4_XS read 8 bytes at a time; activation loads from one base
    address (the indexed form cost 2-3 address instructions per load).
  - Measured: a missed expert costs ~42 us (gate/up 22, down 13: PCIe bandwidth, ~45 GB/s), linear in misses. Next-
    layer expert prediction (the next router on this layer's MoE input) catches only 35-49% of the misses, this layer's
    router on its mixer input 39-47% (the hyper-connections mix differently per sublayer): not worth a router pass
    (~0.1 ms). Cache policy (decay 0.99-0.998, 32 swaps, margin 0.2) changes nothing.
  - Dropped: f16 activations (ACO emits v_fma_mix, one op per weight like now, not v_dot2); dependent matvecs chained
    by a counter, with or without weights prefetched into registers (17.6 -> 18.1 / 20 us: worse, as before).
  - Step cost: a full barrier 17.6 us, execution-only 17.2, none 14.3 for an 8.9 MB matvec: the drain, not cache
    maintenance. The dense matvecs' arithmetic is ~0.5 us; in the experts ~4.5 us per kernel (int8 activations
    with dot4 would cut it, at a quality cost). Streams of ~21-35 MB per kernel lose ~10 us in sequences (12352-row
    delta_proj 488 GB/s, alone 601): not the address layout, split, order or workgroup mapping.
  - Tried and dropped after measuring: int8 (q8_1) activations for the K-quant experts with dot4 (the router's
    last workgroup quantizing x, moe_down quantizing while staging): moe_gate_up 0.87 -> 0.89 ms, moe_down 0.77 ->
    0.77 per token, peak 142.3 both: the expert kernels wait on memory, not ALU (and KL rose 0.76e-3 -> 3.8e-3,
    ppl within noise). attn_merge folded into attn's last split per head (bit-exact): 141.5 vs 141.6, small
    kernels drain fast, so their barrier costs little. delta into delta_proj's tail: not tried, each head needs
    rows from six places in the matrix and ~6 us of recurrence, more than the barrier it saves.
  - GPU time ~6.9 ms at 100% hits: weights / 620 GB/s ~5.0 ms + ~400 dependent steps x ~3.3 us ~1.3 ms + expert
    arithmetic ~0.35 ms. The host adds ~0.1 ms.

## GPU design (RX 9070: wave32, 64 KiB LDS, 64 MiB Infinity Cache, ~640 GB/s, 16 GiB)

**Memory.** Dense weights ~2.5 GB (Q8_0 everywhere in the trunk, output head Q8_0 540 MB), experts ~10 GB
(gate/up IQ4_XS, Q4_K or Q5_K by layer; down Q5_K or Q6_K), KV 20 KB/token in f16 for 10 layers (fp8 later), the
indexer cache 2.5 KB/token, delta-net states 2 MB per layer. At short context the whole model fits in VRAM.
Experts (18.8 GiB, more than the card) live in pinned host memory with the shared VRAM expert cache (`cache.rs`,
now generic over expert count and blob sizes) taking whatever VRAM is left, so long contexts trade cache for
KV exactly as for Inkling. This needs ~19 GiB of free RAM at load.

**Weight layout.** GGUF blocks as they are, padded to u32 alignment: Q8_0 34 -> 36 B (after the scale), Q6_K
210 -> 212 B. (Planes split for 16-byte loads come with tuning.) An expert blob is `[gate rows | up rows |
down rows]`; each layer has an address table of its 256 blobs, as for Inkling; the shared expert goes through
the same kernel with a 1-entry table.

**Decode, bandwidth first.** ~3.1 GB is read per token (2.5 GB dense, 0.6 GB experts): ~5 ms at 600 GB/s, so
the kernels read every weight byte once, coalesced, and keep the ALU work per weight to a few ops:
- one decode routine per format (`dot64`, the format a specialization constant) turns 64 consecutive weights into
  a dot product with LDS activations (all formats split a 256-block into 4 such lane tasks, so a 2048-wide row
  is exactly one wave32 pass);
- LDS activations are padded one float per 64, so lanes reading 64 apart hit distinct banks;
- prologues and epilogues fuse the hyper-connections: the HC down projection norms the 4 streams itself, the
  HC up projection does the sigmoid-gated mean, every sublayer's output projection adds itself into all 4
  streams (no separate residual pass); gate/up -> SiLU product; the shared expert's down projection adds the
  routed sum and its sigmoid gate; the 8-expert sum is one subgroup reduction in fixed order (deterministic);
- delta net: one 512-thread workgroup per value head does the conv (a 4-row ring, no shifting), L2 norms, decay,
  delta rule, readout and gated norm; the state is `[k][v]`, each thread keeps 32 of its column in registers;
- QSA makes decode attention O(budget) at any depth: when more than 512 blocks are visible, an indexer pass
  scores the blocks and a one-workgroup radix select keeps the top 512; attention then reads at most 2051 cells.

**Prefill:** f16 WMMA GEMMs, weights decoded per tile (each decoded tile serves up to 256 tokens); split-K for
hc_down (k 8192, 260 columns). Per 2048-token chunk the time goes to the expert GEMMs (~40%; host-memory
layers are PCIe bound, ~9 ms per layer), attention (~17%, scalar, one workgroup per head and token), the
delta-net projections and scan. Next: expert GEMM tiles for few rows per expert (64 x 128), int8 WMMA,
flash attention for the dense region, fewer dispatches in decode (hc mix ~2 ms per token is mostly dispatch
latency).
- **Q8 done: images (2026-12-07).** Image parts in requests to `banana serve` (`--mmproj`, else an `mmproj*.gguf`
  next to the model or one folder up). As llama.cpp's mtmd does it for `qwen3vl_merger`:
  - The initial vision encoder (`engine::qwen4::vision`) ran on the CPU (f32, `matrixmultiply`; weights stay mmapped). It's a
    27-layer ViT plus the 2 x 2 merger, with the two temporal patch filters summed. Images are sized by llama.cpp's rule
    (sides of 32, 8 to 2116 tokens) and resized CatmullRom (Pillow's bicubic, without its fixed-point rounding).
    512x384 (192 tokens) takes 1.1 s; 992x704 (682 tokens) takes 4.8 s.
  - The prompt carries `<|vision_start|>`, nx ny image-pad tokens (id 248056, also their PLE token) and `<|vision_end|>`.
    The pads' input rows are the encoder's output (`Engine::add_image`).
  - Interleaved M-RoPE: q4_attn_prep reads each slot's (time, height, width) from `rpos` and takes component
    i % 3 for rotary pair i (that covers q, k, the indexer q and the pooled key at its first member). Image token
    (y, x) is at (p, p + y, p + x), and the text after it moves on by max(nx, ny). Text is unchanged: same results
    with the table as with the plain position, and the GPU vs CPU layer tests pass.
  - Checks: the encoder matches an f64 numpy port of llama.cpp's graph (ggml reshapes, vision RoPE, interpolation)
    to 9e-6 relative rms. End to end on a 512x384 test image, the prompt is the same 224 tokens as llama-server's, and
    it answers the same sentence except the first word ("This" -0.40 / "The" -1.43; llama.cpp "The" -0.42 / "This"
    -1.36). That margin is within rounding: rounding only the encoder's GEMM inputs to bf16, as llama.cpp's CPU
    backend does, already moves it by ~0.8 nats.
  - `qwen4_mtp_matches_cpu` fails (rel 9e-2) with or without these changes: it was already failing.
- **Q9 done: `banana serve` (2026-12-07); `run` removed.** The CLI is only the server, and the model is found in the
  Hugging Face cache when `-m` is not given. It speaks OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`
  (plus `count_tokens`, `/v1/models`, `/health`, `/props`), streaming (SSE, chunked) or not, one request at a time:
  - Reasoning goes to `reasoning_content` (OpenAI) or thinking blocks (Anthropic). Effort comes from `reasoning_effort`,
    `chat_template_kwargs` or Anthropic `thinking.budget_tokens` (up to 4096 is low, up to 16384 high, more xhigh),
    defaulting to xhigh.
  - Tool calls are parsed from the `<tool_call>` XML. Parameter values are JSON unless the schema says string.
  - Images come as data URLs, Anthropic base64 blocks or file paths.
  - Sampling is top-k, top-p, min-p, then temperature, with GGUF `general.sampling.*` as the defaults. Stop strings
    are held back, so they are never sent.
  - With MTP, a draft is kept only when the sample equals it, so the output distribution is unchanged.
  - Prompt cache: generation continues from the engine's tokens when the new prompt extends them. Otherwise the
    recurrent state is restored from a snapshot taken one token before the last prompt's end (`Engine::save` and
    `restore`), so a regenerated or edited last turn reuses the rest.
  - A client that hangs up stops generation.
  - Tested with opencode 2.4.5 (read, edit and bash tools; about 7.5k-token prompts reused at 130 to 150 tok/s).
    Hazard found there: `step` does not write the MTP row of the token it runs. A draft reading that stale row
    (NaN) hung the GPU, and amdgpu's default `lockup_timeout` on this kernel is 2 s, so every GPU job must finish
    within it. The server now drafts the last prompt token's row before stepping it.
- **GSQ-RCO IQ3_XXS (2026-12-09).** ISTA-DASLab's GGUF (15.5 GB, experts IQ1_M..IQ3_S per layer, dense IQ4_XS..Q6_K,
  token embedding and n-gram table BF16; the table is split 2, symlinked from `ngram/`) runs: `model::ggml`
  decodes IQ1_M, IQ2_XXS/XS/S, IQ3_XXS/S bit-identically to gguf-py (codebooks in `iq_grids.bin` from
  `ref/iq_grids.py`); `q4.glsl` decodes them in q4_moe (a task's block bytes read once, the type's codebook in
  LDS) and q4_gemm (codebook from VRAM: in LDS it was slower). All experts fit the VRAM cache.
  - vs UD-Q4_K_M, q8 KV, 2048 teacher-forced tokens: code at 262k ppl 2.1225 -> 2.1683 (nll +0.021 +- 0.018),
    prose at 131k 5.4621 -> 5.5581 (+0.017 +- 0.010); KL between them 0.16 / 0.068, top-1 90% / 89%.
  - Speed, cold n-gram table (prefill / decode tok/s): 8k 1935 / 147.0 vs 2046 / 120.1; 131k 1931 / 125.1 vs
    1948 / 106.1; 262k 1606 / 103.3 vs 1614 / 86.9. Per token moe_gate_up 0.93 ms, moe_down 0.68 (Q4_K: 1.14, 0.92).
  - Prefill now faults in the next chunk's PLE rows while the GPU runs a chunk (cold tables were random SSD
    reads between chunks): unsloth 262k prefill 1228 -> 1614 tok/s.

## Milestones

| # | | Done when |
|---|---|---|
| Q1 | GGUF + ggml formats | bit-identical to gguf-py — **done** |
| Q2 | tokenizer + template from GGUF | identical to llama.cpp — **done** |
| Q3 | f32 CPU reference | at llama.cpp's noise floor (KL, ppl) — **done**; >2k QSA checked on the GPU |
| Q4 | GPU decode v1 | every layer's residual matches `cpu_ref::qwen4` (rel < 1e-4) — **done** |
| Q5 | GPU prefill (f16 WMMA; int8 later) | matches the f16-rounded CPU reference; chunking-invariant — **done** |
| Q6 | long context: fp8 KV, QSA select kernels at 262k, expert-cache tuning | needle tests |
| Q7 | MTP speculative decoding | same greedy output; speedup measured — **done** |
| Q8 | images (vision encoder on the CPU) | encoder matches llama.cpp's graph; same prompt and answer as llama-server — **done** |
| Q9 | `banana serve`: OpenAI + Anthropic APIs, tools, reasoning, images, prompt cache | works with curl on both APIs — **done** |

## Vision encoder on the GPU (2026-12-09)
- `Engine::encode_image` (qwen4/vision.rs): the ViT on `q4_gemm` (BF16 weights, f16 inputs) + `vit.comp` (norm,
  RoPE, GELU, bias) + `vit_attn.comp` (coopmat flash attention, 72-dim heads padded to 80). Weights staged to VRAM a
  layer at a time; activations in VRAM lent by the expert cache.
- Full-size image (46 x 46 merged, 8464 patches): CPU 30.2 s -> GPU 0.89 s (attention ~0.6 s of it), rel 2.8e-3
  vs the original CPU encoder. The current GPU test checks repeatability and output shape (`qwen4_vision_gpu`, QWEN4_MMPROJ, QWEN4_VISION_SIZE=1472x1472).
- Server replay (26k prompt + 2 full-size images, q4r KV, 1M ctx): prefill 61 s -> 11.8 s; decode after images
  normal either way (136-149 tok/s). The 49-62 tok/s decode seen once in a long agent session did not reproduce.

## Concurrent serving

Use `banana serve -np 4 -c 262144 --kv q4r` for four slots of 262144 tokens (`-c` is per slot).
Requests share model weights and decode passes. Each slot keeps its own KV,
recurrent state, and reusable prompt history. The server interleaves one
prefill chunk with ready decode requests. Parallel serving uses plain decode.
- Decode with several lanes (2026-12-09): the k = 2048/4096 projections (delta_proj, attn_proj, delta_out, output)
  use q4_mv's BAT layout: x staged in LDS a pass at a time, 8 lanes a row doing 4 of the one-token kernel's tasks
  each (the register path held nt x 64 floats a lane and spilled at nt = 4). Bit-exact with serial decode (partials
  start at a zero the compiler cannot fold, else Q4_K/Q5_K round differently). 4 lanes, q4r: 65k 180 -> 232 tok/s,
  261k 157.8 -> 192-199. Left at 261k: moe_gate_up 3.1 ms, qsa_score 2.5, hc_down 1.8, moe_down 1.7 per round.
