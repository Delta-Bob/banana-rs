# banana-rs: plan

An Inkling 2 Mini inference engine in Rust and Vulkan, built for one machine: an RX 9070 (RDNA4, gfx1201) and a Ryzen 5 9600X.
Single user, contexts up to 262,144 tokens, text and images. It has a CLI and a server that speaks llama.cpp's HTTP API.

Estimates are marked **(est.)**. Everything else was read from the model config or the reference code, or measured on this machine.

---

## Status

- **M0 done (text):** 4 text dumps in `ref/dumps/` (`ref/dump.py`), plus `dequant.safetensors` (`ref/dequant_dump.py`) and `text_cases.json` (`ref/text_dump.py`). Picture dumps are written but not yet run; DSpark has no HF reference.
- **M1 done:** `crates/model` reads the checkpoint in place. NVFP4 and MXFP8 dequantization is bit-identical to the reference dequantizer.
- **fp8 KV + 64-token attention tiles done; a 256k prompt now runs: 256,258 tokens prefilled at 964 tok/s (4.4 min), then 28.9 tok/s generation at that depth.** 8k prompt 2,270 → ~2,370 tok/s; 20k 2,110 → 2,230; 59k 1,844 tok/s with 53.6 tok/s generation.
  - **KV is E4M3, no scales:** K is L2-clipped (norm ≤ 22.6) and V RMS-normed (elements ≤ 11.3), so k·16 and v·32 always fit E4M3's 448. An E4M3 byte is an f16 bit pattern (times 256), so `flash` loads K/V with bit moves only, and the power-of-two factors fold exactly into the Q pre-scale and the output. 1 KB per position per run per K or V (was 4 KB): at 262k, 4 GiB for the 8 full-attention runs; each run gets its own buffer.
  - **Quality cost (inherent, 3-bit mantissas):** decode is no longer exact vs f32: KL 1e-3–2e-3 on short prompts (was ~1e-12); prefill KL 5e-4–7e-4 (was 3e-4–4e-4). Greedy continuations flip earlier, always at near-ties (our top-2 gap 0.007–0.22 logits there; gpu-golden now prints it). Fallback if needed: K in f16, V in fp8 (score error comes through K).
  - `flash` workgroups take 64 tokens (192 query rows, 12 waves): half the KV rereads. The score tile's shared space is reused for P and the row factors once read, to fit 64 KB. Waves skip tiles they can't see; rows are rescaled only when some max moved.
  - **GPU job watchdog:** amdgpu kills a submission after ~2 s (ring timeout → device lost). A 2048-token chunk near 120k positions takes that long, so prefill splits a chunk over up to 16 command buffers, cut where the estimated time (fitted: 0.85 s per chunk + 6.3e-10 s per query-key pair on full layers) passes 0.5 s.
  - CLI: `-f/--file` reads the prompt from a file (as llama.cpp; long prompts exceed the argument limit).
  - **262k is still ~2.2x off the 2-minute target.** At depth, attention is ~75% of a chunk: ~0.32 s per full layer per 2048-token chunk at 256k, ~20 TFLOPS, well short of the f16 matrix peak. Next: profile `flash` at depth (the scalar softmax between the two products is the likely limit), and more expert cache at long context (1.46 GiB at 262k).
- **Prefill attention on matrix cores done: 8k prompt 1,800 → ~2,270 tok/s, 19.7k prompt 1,495 → 2,110 tok/s.** `flash` is now f16 x f16 -> f32 cooperative matrices: a workgroup takes a KV head and 32 tokens (96 query rows, a 16-row block per wave), key tiles of 32. The rel bias is Toeplitz in dist, so per tile it is one small product R · proj16[:, base..] read along diagonals (`proj16` writes a padded f16 copy of the projection per layer). Online softmax runs on the score tile in shared memory; output rows are rescaled by a component-wise product with a matrix of row factors (no dependence on the accumulator's register layout). 3.2–3.5x the old f32 kernel; matches it to f16 rounding; goldens unchanged (KL 3e-4–4e-4), chunking still bit-identical.
  - Still memory-bound at depth: each 32-token workgroup rereads the whole KV of its head (f32), ~13 TFLOPS at 260k. One full-attention layer over a 2048-token chunk at position 260k takes 0.51 s, so a full 262k prompt is still ~6 minutes. Next: bigger query tiles (fewer KV rereads) and fp8/f16 KV (M12).
- **Decode attention split-K done: 8k context 30 → 60 tok/s, 20k context 20 → 56 tok/s** (short context unchanged, ~66–70). `attention` was one workgroup per query head (24 on 64 CUs) walking every key; now a workgroup per (KV head, split), 8 x 32 = 256: split z takes 32-key tiles z, z+32, ... for all 3 query heads of its KV head (each key/value read once, not three times) and writes a partial (acc, max, sum); `attn_merge` combines the 32 partials and applies the gate. The split count is fixed at record time; tiles are dealt round-robin so short contexts still spread. Decode still matches f32 (rel < 1e-6, greedy identical). Extrapolated: ~20 tok/s at 262k before fp8 KV.
- **M6 (prefill) v1 done: ~1,800 tok/s on an 8k prompt** (wall clock, was ~60 tok/s token-by-token; ~2,270 with matrix-core attention, below), 1,500 tok/s over 19.7k (full-attention layers grow). One recording loop serves decode (T=1, fused matvecs) and prefill chunks (T ≤ 2048, re-recorded per chunk): small kernels got a token dimension; new `gemm` (bf16 cooperative matrices 16x16x16, f32 accumulate; dense, expert gate/up with the activation fused, expert down with the routing weight fused; up to 256 rows x 64 columns per workgroup, software pipelined), `group` (expert sort + tile list), `flash` (tiled attention, f32), `norm16`, `seqconv`, `hist`.
  - **Precision: bf16 activations into the GEMMs** (all weight formats convert to bf16 exactly; f16 can't hold MXFP8 block exponents). Vs the f32 reference: same top-1 everywhere; KL 2e-4–4e-4 on normal prompts, 1e-2 on the chaotic 1.3k prompt (decode f32: 3e-4); a greedy continuation flips only at a 0.037-logit near-tie. Verified the rest is rounding: prefill results are bit-identical under any chunking, and the error is the same whether 300 or 1362 tokens are prefilled.
  - Loop messages are computed per layer from two saved vectors (48 per token would be gigabytes).
  - **Prefill memory is borrowed from the expert cache.** The chunk scratch (~750 MB at 2048 tokens, sized to the actual prompt) is the tail of the largest cache pool: its experts are pointed back at host memory for the prompt, then the slots are refilled with the hottest uncached experts (~80 ms). Sliding KV rings stay at 1024 slots: a chunk's own keys go to a chunk buffer in that scratch, `flash` reads in-chunk keys from there and older ones from the ring, and the last 1024 are copied into the ring afterwards. Expert cache 4.74 GiB (was 2.90 with permanent scratch and 3072-slot rings); decode back to 67–70 tok/s; prefill ~2% slower (the refill).
  - Chunk 2048 vs 1024: +17% prefill (twice the rows per expert per decoded weight tile).
  - Results are bit-identical under any chunking (sliding-layer key tiles start at multiples of 32, so the softmax summation order doesn't depend on where a chunk starts).
  - Profile of a 1024-token chunk (514 ms): expert GEMMs 52% (~26 TFLOPS: weight decode, not tensor math, is the limit), attention 19%, dense GEMMs 13% (~45 TFLOPS), per-token gate kernels 7%.
  - Left for M6/M12: tensor-core attention (the 262k target needs ~3.4 PFLOP of it), gates as GEMMs, cheaper NVFP4 decode, cache warm-up from prefill routing.
- **Decode tuning round 1 done: ~70–75 tok/s** at short context (was 25), ~57 tok/s through a 1.3k prompt. GPU time 13.1 ms/token vs a ~9 ms bandwidth floor; wall ≈ GPU + 0.5 ms, so event-parked submission isn't worth its code yet. Findings:
  - **Imported host memory (VK_EXT_external_memory_host) is a trap:** the kernel re-validates/re-pins userptr BOs at submit whenever the OS migrates a page (compaction, zram, page cache churn) → multi-second `vkQueueSubmit` stalls and slow submits in general. Outer experts now live in driver-allocated host memory (`Mem::Upload`); same PCIe read speed. This alone took 34 → 74 tok/s.
  - **LDS bank conflicts** made the expert kernels 3× slower than their loads: lanes read activation vec4s 128 B apart. Padding shared memory by one vec4 per chunk fixed it (26 → 17 ms GPU/token).
  - Expert codes → f16 by bit moves only (E2M1/E4M3 are f16 with a 2^14 / 2^8 smaller exponent; the factor folds into the row scale): exact, ~4 ALU ops per value.
  - Fusion: RMS norms live in the consuming matvec/expert prologue; residual convs in the wo matvec / expert-down epilogue (which also sums the 8 experts in a fixed order); gate is 2 kernels; mix does all states in one pass and the final norm; no copies (state written in place). ~1100 → ~640 dispatches/token; Q/K/V and the 3 gates run without barriers between them.
  - Bandwidth now: unembed 640 GB/s, Q/K/V 560, wo 525, loop experts 550 (up) / 390 (down; 1 channel per subgroup was slower). Left: ~1.1 ms of mix (latency-bound), attention (grows with context: M12).
- **M5 done (cache part):** `crates/engine/src/cache.rs` (~180 lines). Outer-layer experts stay in host memory; the VRAM left after loading (minus 1 GiB headroom, `BANANA_VRAM_HEADROOM_GB`) becomes two slot pools (NVFP4, MXFP8, ~5 GiB ≈ 56% of outer experts). Caching = copy blob + repoint the layer's address-table entry, so results are bit-identical wherever an expert lives. Usage scores decay 0.995/token; every 16 tokens up to 4 swaps per pool if the newcomer wins by ≥1.0; scores persist in `~/.cache/banana/expert-usage.bin`, so the next start pre-fills the right experts. Hit rate 69% cold → 93–97% warm; outer-expert time 11.6 → ~2.9 ms/token. **~25–26 tok/s** (was 21). Remaining gap is GPU clocks (25.8–32 ms GPU time for the same token), ~5 ms submit/idle per token, and a ~15 ms stall per rebalance (move copies to the copy queue later). CPU expert compute: not needed for now.
- **M4 done (v1):** `crates/engine` + 12 GLSL kernels. Every layer run matches HF to ~1e-6 on the short prompts; greedy output identical (24/24, 24/24, 48/48); `banana run` uses it. **~21 tok/s** at short context. GPU time per token ≈ 35–44 ms (clocks vary: the core idles at ~1.4 GHz on this bursty load):
  - RAM experts over PCIe ≈ 11.6 ms (at the 51 GB/s limit) → fixed by caching outer experts in the ~5 GiB of free VRAM (M5).
  - bf16 matvecs ≈ 8 ms for ~3.5 GB (≈450 GB/s), VRAM experts ≈ 7.7 ms for 1.3 GB (≈170 GB/s; was 16 ms before splitting rows across lanes) → M13 tuning.
  - ~6 ms of small latency-bound kernels (mix, rmsnorm, attention, conv, gate, copy) → fusion.
  - ~1.5 ms submit latency per token → park the next token on an event.
  - Expert kernels: per-expert partial sums are added in order by the next conv kernel, so output never depends on timing. Over PCIe, lanes must read interleaved (coalesced) chunks; in VRAM, contiguous per-lane chunks were faster — pick per location later.
- **M3 done:** `crates/vk` (device, memory incl. imported host memory and sparse KV, pipelines with a disk cache, timestamps, events) and `crates/shaders` (GLSL → SPIR-V at build time). Numbers and decisions in §2.
- **M2 done (text):** `crates/cpu-ref` matches HF on every layer run to ~2e-6 relative on the 5–79 token prompts, with identical routing and identical greedy tokens (24, 24, 48). `crates/text` matches the HF tokenizer and chat template exactly (tools, tool calls, images, reasoning effort, Unicode). `banana run` works on it at ~1.3 tok/s.
  - **Finding:** on the 1,363-token repetitive prompt, f32 results diverge from HF by ~3e-2 relative at the output — but nudging our own inputs by 1e-6 moves them by the same 3.8e-2. That prompt is chaotic in f32 (attention copying through 48 runs), not wrong; top-1 still agrees at all 72 checked positions. **So GPU tests compare elementwise only on short prompts, and use teacher-forced KL and top-k agreement on long ones.**

## 1. Scope

| Decision | Choice |
|---|---|
| Model | Inkling 2 Mini, official checkpoint: NVFP4 experts, with MXFP8 experts in layers 20–23 |
| Context | 262,144 tokens |
| Users | One. There is one slot, and no batching across requests |
| Interfaces | A CLI, and an HTTP server compatible with llama.cpp's `llama-server` |
| Vision | Yes. Pictures go through the model's ViT |
| GPU API | Vulkan 1.4 through `ash`, on the RADV driver. Compute queue and transfer queue only |
| Written from scratch | Kernels, Vulkan runtime, model, quant formats, KV cache, scheduler, sampler, grammar engine |
| Crates allowed (assumption, revisit) | `ash`, `memmap2`, `half`, `serde`/`serde_json`, an HTTP stack (`hyper` or `axum` + `tokio`), `minijinja` for the chat template, an image decoder, `shaderc` at build time |
| Not in scope | Batching, multi-GPU, LoRA, embeddings, reranking, TTS, model download or management |
| Strata comparison | Not a goal. Its code is used only as a second reference for the model math |

## 2. Hardware (measured on this machine)

| | |
|---|---|
| GPU | RX 9070, 16 GiB GDDR6 (~640 GB/s), 56 CUs, 64 MiB Infinity Cache |
| GPU features (RADV, Mesa 26.2.3) | `VK_KHR_cooperative_matrix`, `VK_EXT_shader_float8` (fp8 cooperative matrices), `VK_KHR_shader_bfloat16`, `VK_KHR_shader_integer_dot_product`, 64 KiB shared memory per workgroup, subgroup size 32 or 64 |
| PCIe | 5.0 x16, Resizable BAR on (the 16 GiB BAR is mapped) |
| CPU | Ryzen 5 9600X: 6 Zen 5 cores, one CCD; AVX-512 with BF16 and VNNI |
| RAM | 30 GiB, DDR5-6400 dual channel (102 GB/s on paper). A single CCD can read about 60–65 GB/s **(est.)** |
| Display | Runs on the 9070, so about 0.75 GiB of VRAM is reserved for the desktop |

**Measured in M3 (`vkprobe`):**

| | |
|---|---|
| VRAM read (shader) | 634 GB/s |
| GPU reading system RAM over PCIe (shader, zero-copy imported memory) | **51.5 GB/s** |
| Copy queue, RAM → VRAM (`vkCmdCopyBuffer`) | 10.8 GB/s: use shader loads, not copies |
| Dependent tiny dispatches, with barriers | 0.36 µs each |
| Sparse binding | 1 GiB in 2.3 ms, one 64 MiB page in 0.18 ms |
| Submit → fence, or timeline-semaphore round trip | **~1.46 ms** on every queue (kernel path), so never per layer |
| CPU ↔ GPU round trip through `VkEvent`s inside one submission | **33 µs** (p99 35 µs) |
| Shader polling host memory | **does not work on RADV**: the GPU's L2 caches host memory (atomics and `volatile` included) and RADV has no `VK_AMD_device_coherent_memory`. A spinning shader never sees the CPU and trips the queue timeout |
| GPU-visible system memory (GTT heap) | 15.4 GiB |

PCIe at 51.5 GB/s is close to what the CPU can pull from DDR5, and both share the same DRAM. So the GPU streams RAM experts itself; CPU expert compute is an optional later addition (M5) only if it measurably helps.

## 3. The model

Config facts (HF `config.json`):

- **Size:** hidden size 2304. 24 stored layers with a 4-block structure of 6 layers each.
- **Layer runs:** layers 0–5 run once, layers 6–17 run 3 times with shared weights, layers 18–23 run once.
  That's **48 layer runs per token**, and each run keeps its own KV and conv state.
  Strata numbers them 0–5, 6–17, 18–29, 30–41 and 42–47.
- **Attention:** 24 query heads, 8 KV heads, head size 128.
  Layers 5, 11, 17 and 23 attend over the whole context. The rest only see the last 1024 tokens.
- **Experts:** every layer has 128 experts. Each token uses 8, with expert width 1152. There is no shared expert, and the routing scale is 8.
- **Output:** vocab 201,024 (200,058 real tokens), final logit soft cap of 30. `eos` = 200006.
- **Vision:** ViT with 23 layers, width 1024, 16 heads, patch 20, merge 2, temporal patch 2. The projector maps to 2304.
- **Draft model:** "DSpark", 3 layers, dense FFN of 9216.
  It reads the inputs to layer runs 5, 23 and 41, plus the final state (48). Block size 8, Markov rank 256.

### Forward pass

Taken from Strata's `ink_cpu_backend.cpp` and `inkling2_loop.cpp` (MIT). **Check it against HF Transformers in M0.**

**Embedding:**
- `cur = rmsnorm(embed[tok]) · w_embnorm`.
- Image tokens are replaced by ViT output.
- `τ = 1 + 0.1·ln(max(1, (pos+1)/8192))`.

**Each layer run `ip` (with pass index `p`):**

1. **Attention residuals.** `blocks` holds the residual-stream states saved at 6-layer block boundaries.
   - `mix(queries) = Σ_s softmax_s(⟨rmsnorm(state_s), q⟩/√D) · rmsnorm(state_s)`, where the states are `blocks ∪ {cur}`.
   - Window layers use 1 query. Full-context layers use 3, giving separate Q, K and V inputs.
2. **Loop controller.** Only on passes 2 and 3, for each of Q, K, V and MLP:
   - `g = W_down·[rmsnorm(x); rmsnorm(msg)]` (rank 64)
   - `x' = (1 − tanh(W_forget·g))·x + tanh(W_gain·g)·msg`
   - The 4 messages are `mix(4 message queries)` taken over the previous pass's blocks.
3. **Input norms.** Window layers use `attn_norm`. Full-context layers use `q/k/v_input_norm`, one for each input.
4. **Projections:**
   - From the Q input: Q (3072), the relative vector r (24×16), sink logits (24), and the output gate (3072).
   - From the K input: K (1024). From the V input: V (1024).
   - Full-context layers also produce dynamic conv taps for K and V (8 heads × 4).
5. **Short convolution on K and V.** A 4-tap causal conv with static weights. Full-context layers add the per-head dynamic taps.
   - Output: `(x + conv)·scale`, where scale is 1/√5 with static taps only and 1/3 with dynamic taps.
6. **Clipping and scaling:**
   - L2-clip Q (per head, learned scale) to 22.627.
   - L2-clip r to 8.0.
   - L2-clip K per head to 22.627.
   - RMS-normalize V per head (no gain).
   - Full-context layers only: multiply Q and r by τ.
7. **Write K and V to the cache. These are the values after the conv.**
8. **Attention:**
   - `score = q·k/√128 + relbias[h, min(Δpos, 1024)]`, where `relbias[h, d] = r_h · P[:, d]` (P is 16×1024; the d = 1024 entry is 0).
   - The softmax starts from the sink logit with weight 1.
   - The output is multiplied by `σ(gate)`.
9. **Output projection** (3072 → 2304), then another 4-tap short convolution.
10. **Block boundary.** If `ip % 6 == 0`: push the residual onto `blocks` and set `cur = attn_out`. Otherwise `cur = residual + attn_out`.
11. **MoE:**
    - Input: `mix(mlp query)`, then the loop controller (on passes 2 and 3), then `mlp_norm`.
    - Router: `p = σ(W_r·x)`, pick the top 8 by `p + bias`, weights `= 8·p / Σp_top8`.
    - Each expert: `y = s_down·D(act)`, where `act = β·tanh(gu_g/β)·σ(gu_g) × λ·tanh(gu_u/λ)` with β=4, λ=25, `gu_g = s_gate·(G·x)` and `gu_u = s_up·(U·x)`.

12. **After the MoE** (checked against HF `modeling_inkling2_loop.py` in M0): a third 4-tap short convolution (`mlp_sconv`, its own state per layer run) on the expert output, then `out = residual + conv(moe)`. At a block boundary the stream saved into `blocks` is the layer's *input*, and `residual` is the attention output alone.

**Output:** `final_input` mix (one learned query, `attn_res.output_query`) over `blocks ∪ {cur}`, then the final RMSNorm, then unembed (bf16 weights, fp32 output), then `30·tanh(logits/30)`, then cut to 200,058 tokens.

**Messages for passes 2 and 3:** for each looped layer, a 4-query mix (Q, K, V, MLP) over the previous pass's block states (those it appended, skipping the first) plus that pass's final hidden state.

**Each layer run therefore keeps 3–4 short-conv states:** K, V, post-attention and post-MoE.

**Checkpoint layout** (read in M0):
- Expert `w13` rows alternate gate/up (row 2i = gate i, row 2i+1 = up i).
- NVFP4: even element in the low nibble, one E4M3 scale per 16, per-expert factor `amax / 2688`.
- MXFP8 (layers 20–23): E4M3 values with a UE8M0 scale per 32 along the row.
- Each tensor's compute dtype is in `hf_quant_config.json`: f32 for the attention-residual queries and router bias, bf16 for the other non-expert weights.
- **`hf_quant_config.json` says the expert layers quantize their *activations* too:** NVFP4 per 16 values, E4M3 scales, "four-over-six" MAE scale choice for layers 0–19; MXFP8 per 32 for layers 20–23. The HF reference ignores this and computes with float activations. Which one counts as "exact" is an open decision (§12).

Still not covered: the ViT math (HF `Inkling2` vision tower, dumped in M0) and DSpark's Markov head. HF has no DSpark code. The references for it are Strata's `inkling2_loop.cpp::dspark_markov_step_f32` and the vLLM/SGLang implementations.

## 4. Memory plan

### VRAM (16 GiB card, ~15.2 GiB usable)

| Item | fp8 KV (v1) | INT4 KV (v2) |
|---|---|---|
| Looped-layer experts (layers 6–17, NVFP4, 1,536 × 4.48 MB), always on the GPU | 6.43 GiB | 6.43 GiB |
| Attention, routers, loop controllers, norms, conv, rel-pos (bf16) | ~0.85 | ~0.85 |
| Output head (bf16; fp8 later saves 0.43) | 0.86 | 0.86 |
| Full-context KV, 8 runs × 262k | 4.0 (fp8) | 2.25 (INT4) |
| Window KV, 40 runs × 1024 | 0.16 | 0.16 |
| Draft model weights (bf16) + its full-context KV (fp8, 262k) | ~0.47 + 0.5 | ~0.47 + 0.28 |
| Activations and scratch | ~0.5 | ~0.5 |
| **Outer-layer expert cache** | **~1.4 GiB (~330 experts)** | **~3.4 GiB (~800 experts)** |

- **KV is allocated as it grows.** Back it with a sparse buffer (`sparseBinding` + `sparseResidencyBuffer`) and bind 64 MiB pages as the context grows. Short contexts leave the rest to the expert cache.
- **Prefill borrows the outer-expert cache** to stage experts, then refills it afterwards.
- **Vision weights** (~0.6 GiB bf16) live in RAM. They're copied into the borrowed region for each image, taking about 25 ms over PCIe **(est.)**.
- **If the desktop takes VRAM** while the engine is running: shrink the expert cache first, never the KV.

### RAM

- **Outer-layer experts only** (≈8.8 GB: 1,024 NVFP4 at 4.48 MB and 512 MXFP8 at 8.2 MB), in a 2 MiB-aligned allocation imported into Vulkan so the GPU reads it in place over PCIe. Looped-layer experts go straight from the checkpoint to VRAM and are not kept in RAM.
  Each expert's gate, up and down weights sit together, 256-byte aligned.
- The token embedding (bf16, 0.9 GiB) is read by the CPU per token.
- Vision weights, and saved prompt-cache snapshots.

## 5. How it runs

### Decode, one token

- **One pre-recorded command buffer per token.** The position, slot and other per-token values go in push constants or a small parameter buffer.
- **Routing never goes back to the host.**
- **The 36 looped-layer runs are entirely on the GPU.**
- **The 12 outer-layer runs are on the GPU too.** Experts cached in VRAM are read from VRAM; the rest are read in place from RAM over PCIe (51.5 GB/s), with no copies and no host round trip.
- **Token to token:** submissions cost ~1.46 ms each, so the next token's work is always already submitted and parked on a host-set `VkEvent`. The CPU writes the sampled token and sets the event; the GPU resumes ~33 µs later. Logits come back the same way (the GPU sets an event; the CPU polls it with no syscall).
- **CPU expert compute (optional, M5):** if measured worthwhile, the same event handshake lets the CPU take some RAM experts per outer layer (12 × 33 µs ≈ 0.4 ms per token of handshakes). Kernels if needed:
  - NVFP4: `vpdpbusd` on the unsigned E2M1 codes, with the sign moved onto the int8 activation (Strata's method).
  - MXFP8: convert fp8 → bf16, then `vdpbf16ps`.
  - The NVFP4 global scale multiplies each projection's fp32 output. **Never fold it into the weights** (fp16 subnormal trap).
- **Which outer experts stay on the GPU:**
  - Start with a static frequency profile from M2.
  - Then adapt: usage counts decay by 0.97 per token, and a few promotions per token run on the transfer queue.
  - Wait for each copy to finish before using the new placement, so placement depends only on routing history, never on timing.
- **Infinity Cache:** read streamed expert weights with non-temporal loads (SPIR-V `Nontemporal`), so KV and other hot weights stay in the 64 MiB cache.

### Prefill

- **Chunks of up to 8192 tokens.** Use smaller chunks for short appends.
- **Per layer:**
  1. Sort tokens by expert.
  2. Run a grouped matrix multiply on fp8 WMMA cooperative matrices: unpack E2M1 to E4M3 with a byte lookup table; activations quantized per 16 (NVFP4) or per 32 (MXFP8).
  3. Fall back to int8 WMMA (w4a8) if fp8 quality fails.
- **Outer-layer experts stream from RAM** on the transfer queue into two alternating staging buffers in the borrowed cache region, overlapped with the previous layer's compute.
- **Attention:** FlashAttention-style on WMMA. Full-context and window variants, with the relative bias and sink built in.

### Speculative decoding

- **DSpark drafts up to 7 tokens.** One full 48-run pass checks them, so experts in RAM are read once for the whole window.
- **Rollback on rejected drafts:**
  - Snapshot the 3-step conv history of every layer run before verifying, and restore it for rejected tokens.
  - The window KV is a ring buffer indexed by position, so stale entries are simply overwritten.
- **Prompt lookup** drafting (reusing text from the context) is an optional extra.

### Prompt cache (single slot)

- **Keep the slot's KV and conv state between requests.** A new request reuses the longest matching token prefix (`cache_prompt`).
- **Snapshot conv state at message boundaries** so a conversation can resume from any earlier boundary.
- **`/slots/0?action=save|restore`** writes KV, conv state and token history to disk.

### Vision

1. **Preprocess on the CPU.** Resize to a multiple of 40 px, from 40 to 4096 px. Each 20 px patch becomes a token, and merging 2×2 patches gives one LLM token per 40×40 px area. Pictures are treated as one repeated frame.
2. **Run the ViT on the GPU** with streamed weights.
3. **Project to 2304** and place the result at the `<|content_image|>` positions.

## 6. KV cache formats

| Phase | Format | Notes |
|---|---|---|
| v1 | fp8 E4M3, one scale per position and head | Strata measured KL ≈ 0.005 against fp16. Its AMD kernel was slower than fp16, so fp8 decoding cost must be designed out |
| v2 | **Hadamard-rotated INT4** for K and V, an fp16 scale per 32 values, recent tokens in fp8 until each 32-token group is complete | Halves KV again. Q and K get the same rotation; V's is undone with one 128-point fast Hadamard transform per head, before the output gate |
| experiment | INT4 K + 3-bit V | Only if v2 measures well |
| window layers | bf16 or fp8 | 160 MiB in total, not worth compressing |

- **Why Inkling compresses well:** no RoPE, L2-clipped K, RMS-normalized V, and a learned sink rather than a sink token.
- **INT4 decode attention:** quantize Q to int8 per head, unpack 4-bit to int8 with byte permutes, compute scores with `dot4`, and apply group scales once per 32 values.
- **Accept a format only after:** teacher-forced KL against bf16 KV at 4K/32K/128K, and needle retrieval at 128K and 262K. Target: within 2–3× of fp8's KL.

## 7. Numerics rules

- Accumulate in fp32 everywhere. Do norms and softmax in fp32.
- Apply NVFP4 per-tensor global scales to fp32 outputs.
- Sum CPU expert results in a fixed order. Placement must not depend on timing.
- Every GPU kernel gets a test against the CPU reference within a stated tolerance. End-to-end, check teacher-forced KL against the HF dump.

## 8. CLI and server

- **CLI:** `banana run` (interactive or one prompt), `banana serve`, `banana bench`.
  Flags follow llama.cpp naming where it makes sense: `-c`, `-n`, `--temp`, `--port`, and so on.
- **Server endpoints** (llama-server compatible):
  - `GET /health`, `/v1/health`: 503 `Loading model` while loading, then 200 `{"status":"ok"}`.
  - `GET /props`, `/v1/models`, `/models`, `/slots`, `/metrics`.
  - `POST /completion`, `/v1/completions`, `/v1/chat/completions`, `/v1/messages` (Anthropic), `/v1/responses`.
  - `POST /tokenize`, `/detokenize`, `/apply-template`, `/slots/0?action=save|restore|erase`.
  - Out of scope, returning 501: embeddings, reranking, infill, TTS, LoRA, model management.
- **Request features:**
  - SSE streaming.
  - `tools`/`tool_choice` and parallel tool calls, with the tool-call parser for Inkling's chat template.
  - `response_format`/`json_schema`/`grammar`, enforced by a GBNF grammar engine in the sampler.
  - `reasoning_format` (`none`/`deepseek`/`auto`), returning `reasoning_content`.
  - `image_url` (base64 data URLs and file paths).
  - `n_probs`/`logprobs`, `cache_prompt`, `id_slot`.
  - The full sampler set: temperature, dynatemp, top_k, top_p, min_p, typical, penalties, DRY, XTC, Mirostat, top_n_sigma, seed, logit_bias, stop, n_predict, ignore_eos, in llama.cpp's default order.
  - A `timings` object in every response.
- **Reasoning effort:** a number from 0 to 0.99 (or a named level), injected through the chat template as Inkling expects.
- **Conformance:** llama.cpp runs Inkling as GGUF. Send the same requests to `llama-server` and `banana serve`, then compare response shapes, SSE events and tool-call parsing. The exact JSON shapes come from llama.cpp's `tools/server/tests`, not its README.

## 9. Workspace layout

```
crates/
  model/       config, weight file format, forward-pass definition shared by CPU and GPU paths
  cpu-ref/     slow f32 Qwen4 reference (test oracle); the Inkling one was removed, `gpu-golden` checks Inkling against the HF dumps
  cpu-experts/ AVX-512 NVFP4/MXFP8 expert kernels and the spinning worker pool
  vk/          device, memory (sparse buffers, host-visible regions), pipelines, command recording
  shaders/     GLSL compute shaders, built to SPIR-V by build.rs
  engine/      scheduler, KV cache, expert placement, speculative decoding, prompt cache, vision
  text/        tokenizer, chat template, sampler, GBNF grammar, tool-call parser
  server/      llama-server-compatible HTTP API
  cli/         banana binary
tests/golden/  reference dumps from M0
```

## 10. Milestones

Each has a pass condition.

| # | Milestone | Done when |
|---|---|---|
| M0 | **Reference dumps.** Run the HF model in PyTorch (CPU, or ROCm on gfx1201): every layer run's input and output, routing, logits, ViT output, DSpark drafts | Repeatable dumps for 4 text prompts and 2 pictures; formulas in §3 checked |
| M1 | **Checkpoint loader.** Read the HF safetensors directly through a memory map; repack into RAM/VRAM layouts at startup (no converted copy on disk: saves ~20 GB). Only a small placement profile is written | Dequantized weights match the checkpoint bit for bit — **done** (`crates/model/tests/dequant.rs`) |
| M2 | **CPU reference engine**, plus the tokenizer and chat template | Every layer run matches M0 within tolerance; greedy output identical for 256 tokens; routing statistics written (placement profile, cache hit-rate curve) |
| M3 | **Vulkan foundation.** Memory manager, sparse KV, pipeline cache, timestamp queries, and **both doorbell prototypes** | **Done:** polling impossible on RADV, semaphores 1.46 ms, events 33 µs → events (§2) |
| M4 | **GPU decode, v1.** All kernels; experts in RAM read only over PCIe | **Done:** greedy matches; ~21 tok/s |
| M5 | **Adaptive expert cache**, then optionally CPU expert compute through the event handshake | Measurably faster than M4; output independent of timing |
| M6 | **Prefill.** bf16 WMMA grouped expert multiply, tiled attention, experts read in place | **v1 done:** ~2,270 tok/s at 8K; KL ≤ 4e-4 on normal prompts |
| M7 | **CLI and sampler.** Full sampler chain, grammar engine | `banana run` usable day to day |
| M8 | **Server.** All endpoints in §8, tool calls, reasoning, streaming | Conformance diff against llama-server passes; works from a real agent harness |
| M9 | **Speculative decoding.** DSpark drafting, verify window, conv-state rollback | Same greedy output as without it; speedup measured |
| M10 | **Prompt cache and slot save/restore** | Follow-up turns re-read only the new tokens |
| M11 | **Vision.** Preprocessing, ViT, projector, image tokens | Matches the M0 ViT dump; picture questions answered correctly |
| M12 | **Long context.** fp8 KV to 262k, then rotated INT4 KV | Needle tests at 128K/262K pass; INT4 passes the KL gate |
| M13 | **Tuning.** RGP traces, kernel fusion, tile autotuning, non-temporal loads, fp8 output head | Targets in §11 |

## 11. Speed ceilings and targets (est.)

What decode reads per token:

- **From VRAM:** looped-layer experts (36 runs × 8 × 4.48 MB ≈ 1.3 GB), cached outer experts, attention and output head (~1 GB), plus KV.
- **From RAM:** outer-layer experts not on the GPU, up to ~550 MB with no cache. At ~85 GB/s that's up to about 6.5 ms.

| | Ceiling | Target |
|---|---|---|
| Decode, short context | ~100 tok/s | 65 tok/s |
| Decode, 262k (INT4 KV) | ~70 tok/s | 45 tok/s |
| With DSpark | — | +40% or more, to be measured |
| Prefill, 8K prompt | compute-bound, ~145 TFLOPS fp16 / ~290 fp8 dense | 2,000 tok/s or more |
| Prefill, full 262k | ~3.4 PFLOP of attention + ~2.8 PFLOP of experts | under 2 minutes |

## 12. Risks and measurements still to take

1. ~~GPU polling host memory~~ — resolved in M3: it cannot work on RADV; events are used instead.
2. **RADV's cooperative-matrix code** may fall well short of peak. Mitigation: hand-tuned tile shapes, specialization constants, and checking the generated ISA with RGP.
3. **Expert routing locality** is unknown. It decides how much the outer cache helps (M2).
4. **PCIe/CPU split** for experts in RAM, tuned on this machine (M5).
5. **INT4 KV quality** on Inkling (M12).
6. **The model math is still partly unverified:** the ViT and the DSpark head (no HF reference for DSpark).
8. **Expert activation precision.** The checkpoint's config says expert inputs are quantized (NVFP4 / MXFP8) at inference. HF computes with float activations. Measure KL between the two in the CPU reference, then pick the engine's default.
7. **VRAM pressure from the desktop.** The engine must shrink its cache gracefully.

## 13. References

- [Model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [config.json](https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json), [HF blog](https://huggingface.co/blog/inkling2mini), [architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-mini/)
- [Strata](https://github.com/niko1221/strata) (MIT):
  - forward pass: `engine/src/inkling2/ink_cpu_backend.cpp`, `inkling2_loop.cpp`
  - hybrid CPU/GPU decode: `hip/ink_hip_hybrid.hpp`, `hybrid_doorbell.h`
  - RDNA4 fp8 kernels: `hip/ink_hip_r9700_fp8.hip.h`
  - docs: `docs/INKLING_KV.md`, `docs/NVFP4.md`
- KV quantization: [WUSH-KV](https://arxiv.org/pdf/2609.38121), [SAW-INT4](https://arxiv.org/pdf/2604.19157.pdf), [AMD TurboQuant on ROCm](https://rocm.blogs.amd.com/artificial-intelligence/turboquant-vllm-agentic/README.html)
- [llama-server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) and `tools/server/tests`
