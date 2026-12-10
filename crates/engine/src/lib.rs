//! Inkling 2 Mini on the GPU: decode and chunked prefill.
//!
//! Every address is fixed at load time. `record(T)` emits the whole model for T tokens at positions pos0..: one
//! token (decode, recorded once, fused matrix-vector kernels) or a prefill chunk (re-recorded per chunk,
//! bf16 cooperative-matrix GEMMs). Dense weights are bf16 in VRAM, looped-layer experts sit in VRAM, and
//! outer-layer experts live in host memory with a VRAM cache (cache.rs). KV is f32 (fp8 comes with long context).

mod cache;
pub mod qwen4;

use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, ensure};
use model::{ExpertFormat, KvConv, Weights};
use vk::{Buffer, Cmd, Context, Mem, Pipeline, PipelineOptions, Push, Timestamps};

const D: usize = 2304;
const NQ: usize = 6552; // q 3072 | r 384 | sink 24 | gate 3072
const NKV: usize = 1056; // k (or v) 1024 | dynamic conv taps 32
/// Prefill chunk. Its scratch is borrowed from the expert cache while a prompt runs.
pub const CHUNK: usize = 2048;
/// Prefill command buffers per chunk, and the GPU time budget of each.
const PARTS: usize = 16;
const PART_SECONDS: f64 = 0.5;
/// Decode attention workgroups per KV head (split-K).
const SPLITS: usize = 32;
/// Sliding-window KV ring slots (RING in common.glsl).
const RING: usize = 1024;

struct Pipes {
    matvec: Pipeline,
    mix: Pipeline,
    gate: Pipeline,
    gate_out: Pipeline,
    attn_prep: Pipeline,
    attention: Pipeline,
    attn_merge: Pipeline,
    proj16: Pipeline,
    topk: Pipeline,
    moe_up: Pipeline,
    moe_down: Pipeline,
    copy: Pipeline,
    gemm: Pipeline,
    norm16: Pipeline,
    group: Pipeline,
    seqconv: Pipeline,
    hist: Pipeline,
    flash: Pipeline,
}

/// Device addresses of one layer's weights.
struct LayerAddr {
    is_loop: bool,
    sliding: bool,
    boundary: bool,
    attn_q: Option<u64>,
    n_attn_q: u32,
    mlp_q: u64,
    in_norms: [u64; 3],
    mlp_norm: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    kv_rows: u32,
    wo: u64,
    router: u64,
    router_bias: u64,
    qscale: u64,
    rscale: u64,
    relproj: u64,
    kconv: u64,
    vconv: u64,
    attn_sconv: u64,
    mlp_sconv: u64,
    gates: Option<[(u64, u64); 4]>, // (down [64, 2D], forget|gain [2D, 64])
    table: u64,
    factors: u64,
    fmt: u32,
}

/// Bump allocator over one byte buffer, 256-byte aligned.
#[derive(Default)]
struct Pack(Vec<u8>);

impl Pack {
    fn put(&mut self, bytes: &[u8]) -> u64 {
        let off = self.0.len().next_multiple_of(256);
        self.0.resize(off, 0);
        self.0.extend_from_slice(bytes);
        off as u64
    }
    fn f32(&mut self, v: &[f32]) -> u64 {
        self.put(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
    }
    /// f32 values that are exactly bf16 (they came from the bf16 checkpoint) -> bf16.
    fn bf16(&mut self, parts: &[&[f32]]) -> u64 {
        let b: Vec<u8> = parts.iter().flat_map(|p| p.iter()).flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
        self.put(&b)
    }
}

/// Bump allocator of device addresses in a scratch buffer.
struct Arena {
    base: u64,
    off: u64,
}

impl Arena {
    fn f32s(&mut self, n: usize) -> u64 {
        let a = self.base + self.off;
        self.off = (self.off + 4 * n as u64).next_multiple_of(256);
        a
    }
}

pub struct Engine {
    ctx: Arc<Context>,
    _keep: Vec<Buffer>,
    p: Pipes,
    cache: cache::ExpertCache,
    offs: Vec<LayerAddr>,
    sched: Vec<(usize, usize)>,
    core_start: usize,
    /// dense pack, and the addresses in it of the message queries, output query and final norm
    base: u64,
    glob: [u64; 3],
    unembed: u64,
    softcap: f32,
    /// decode scratch (one token)
    ds: Scratch,
    dscratch: Buffer,
    /// per run: conv histories [k 3x1024 | v 3x1024 | attn 3xD | mlp 3xD] and KV caches (k, v)
    hist: Vec<u64>,
    kv: Vec<(u64, u64)>,
    state: Buffer,
    /// host memory the GPU reads: [pos0 u32 | ... | T embeddings, f32 x D each, at 256]
    io: Buffer,
    logits: Buffer,
    debug: Buffer,
    routes: Buffer,
    cmd: Cmd,
    /// prefill: a chunk is split over these so no submission nears the kernel's GPU job timeout (~2 s)
    pcmd: Vec<Cmd>,
    prof: Option<Timestamps>,
    labels: [Vec<String>; 2],
    embed: &'static [u8],
    embed_norm: Vec<f32>,
    pub vocab: usize,
    pub n_runs: usize,
    pub max_ctx: usize,
    pub pos: usize,
    /// simulated low-bit KV on full layers (quality experiment, attn_prep's fakeq): K qmax | V qmax << 8 | no
    /// rotation << 16; 0 = plain fp8. From BANANA_KVQ="kbits,vbits[,norot]", or set_kvq.
    kvq: u32,
}

impl Engine {
    pub fn load(model_dir: impl AsRef<Path>, max_ctx: usize) -> Result<Self> {
        let w = Weights::load(model_dir)?;
        let cfg = &w.cfg;
        ensure!(cfg.hidden_size == D && cfg.n_routed_experts == 128 && cfg.intermediate_size == 1152, "unexpected model shape");
        let ctx = Arc::new(Context::new(false)?);
        let opts = PipelineOptions { subgroup_size: Some(32), ..Default::default() };
        let p = |name: &str, spv: &[u8]| Pipeline::new(&ctx, name, spv, &opts);
        let pipes = Pipes {
            matvec: p("matvec", shaders::MATVEC)?,
            mix: p("mix", shaders::MIX)?,
            gate: p("gate", shaders::GATE)?,
            gate_out: p("gate_out", shaders::GATE_OUT)?,
            attn_prep: p("attn_prep", shaders::ATTN_PREP)?,
            attention: p("attention", shaders::ATTENTION)?,
            attn_merge: p("attn_merge", shaders::ATTN_MERGE)?,
            proj16: p("proj16", shaders::PROJ16)?,
            topk: p("topk", shaders::TOPK)?,
            moe_up: p("moe_up", shaders::MOE_UP)?,
            moe_down: p("moe_down", shaders::MOE_DOWN)?,
            copy: p("copy", shaders::COPY)?,
            gemm: p("gemm", shaders::GEMM)?,
            norm16: p("norm16", shaders::NORM16)?,
            group: p("group", shaders::GROUP)?,
            seqconv: p("seqconv", shaders::SEQCONV)?,
            hist: p("hist", shaders::HIST)?,
            flash: p("flash", shaders::FLASH)?,
        };
        let mut bufs = Vec::new();
        // experts: one blob per expert [w13 | w13 scales | w2 | w2 scales]; VRAM for loop layers, RAM otherwise
        let mut expert_base = Vec::new();
        let mut outer = Vec::new(); // (run, fmt, host buffer, blob size)
        for l in &w.layers {
            let ex = &l.experts;
            let n = ex.n_experts;
            let parts = [(ex.w13, n), (ex.w13_scale, n), (ex.w2, n), (ex.w2_scale, n)];
            let blob: usize = parts.iter().map(|(b, n)| b.len() / n).sum();
            let size = blob * n;
            let fill = |dst: &mut [u8]| {
                for e in 0..n {
                    let mut o = e * blob;
                    for (src, n) in parts {
                        let s = src.len() / n;
                        dst[o..o + s].copy_from_slice(&src[e * s..(e + 1) * s]);
                        o += s;
                    }
                }
            };
            let addr = if l.is_loop {
                let b = Buffer::with_priority(&ctx, size as u64, Mem::Rebar, 1.0)?;
                fill(b.bytes_mut());
                let a = b.addr;
                bufs.push(b);
                a
            } else {
                // driver-allocated host memory: imported user memory gets re-pinned (seconds) whenever the OS
                // migrates one of its pages
                let b = Buffer::new(&ctx, size as u64, Mem::Upload)?;
                fill(b.bytes_mut());
                let a = b.addr;
                let run = cfg.run_schedule().iter().position(|&(x, _)| x == expert_base.len()).unwrap();
                outer.push((run, (l.experts.format == ExpertFormat::Mxfp8) as usize, b, blob as u64));
                a
            };
            expert_base.push((addr, blob as u64));
        }

        // dense weights and small tensors, all in one VRAM buffer
        let mut pk = Pack::default();
        let mut offs = Vec::new();
        for (l, &(eaddr, blob)) in w.layers.iter().zip(&expert_base) {
            let (wk, kconv, kv_rows) = match &l.k_conv {
                KvConv::Static(cw) => (pk.bf16(&[&l.wk]), pk.f32(cw), 1024),
                KvConv::Dynamic { static_w, proj } => (pk.bf16(&[&l.wk, proj]), pk.f32(static_w), 1056),
            };
            let (wv, vconv) = match &l.v_conv {
                KvConv::Static(cw) => (pk.bf16(&[&l.wv]), pk.f32(cw)),
                KvConv::Dynamic { static_w, proj } => (pk.bf16(&[&l.wv, proj]), pk.f32(static_w)),
            };
            let norms: Vec<u64> = l.input_norms.iter().map(|n| pk.f32(n)).collect();
            let gates = l.gates.as_ref().map(|g| {
                std::array::from_fn(|i| (pk.bf16(&[&g[i].down]), pk.bf16(&[&g[i].forget, &g[i].gain])))
            });
            let table: Vec<u8> = (0..128u64).flat_map(|e| (eaddr + e * blob).to_le_bytes()).collect();
            let fmt = match l.experts.format {
                ExpertFormat::Nvfp4 => 0,
                ExpertFormat::Mxfp8 => 1,
            };
            let mut factors = l.experts.w13_factor.clone();
            factors.extend_from_slice(&l.experts.w2_factor);
            factors.resize(256, 1.0);
            offs.push(LayerAddr {
                is_loop: l.is_loop,
                sliding: l.sliding,
                boundary: l.boundary,
                attn_q: (!l.attn_queries.is_empty()).then(|| pk.f32(&l.attn_queries)),
                n_attn_q: (l.attn_queries.len() / D) as u32,
                mlp_q: pk.f32(&l.mlp_query),
                in_norms: [norms[0], norms[norms.len().min(2) - 1], norms[norms.len() - 1]],
                mlp_norm: pk.f32(&l.mlp_norm),
                wq: pk.bf16(&[&l.wq, &l.wr, &l.w_sink, &l.w_gate]),
                wk,
                wv,
                kv_rows,
                wo: pk.bf16(&[&l.wo]),
                router: pk.bf16(&[&l.router]),
                router_bias: pk.f32(&l.router_bias),
                qscale: pk.f32(&l.q_clip_scale),
                rscale: pk.f32(&l.rel_clip_scale),
                relproj: pk.f32(&l.rel_proj),
                kconv,
                vconv,
                attn_sconv: pk.f32(&l.attn_sconv),
                mlp_sconv: pk.f32(&l.mlp_sconv),
                gates,
                table: pk.put(&table),
                factors: pk.f32(&factors),
                fmt,
            });
        }
        let msg_q = pk.f32(&w.message_queries);
        let out_q = pk.f32(&w.output_query);
        let final_norm = pk.f32(&w.norm);
        let dense = Buffer::with_priority(&ctx, pk.0.len() as u64, Mem::Rebar, 1.0)?;
        dense.write(0, &pk.0);
        let base = dense.addr;
        drop(pk);
        let outer: Vec<cache::OuterLayer> = outer
            .into_iter()
            .map(|(run, fmt, ram, blob)| cache::OuterLayer {
                table: unsafe { dense.ptr().add(offs[cfg.run_schedule()[run].0].table as usize) } as *mut u64,
                home: (0..128).map(|e| Some(ram.addr + e * blob)).collect(),
                run,
                fmt,
                ram,
                blob,
            })
            .collect();
        let vocab = cfg.unpadded_vocab_size;
        let unembed = Buffer::with_priority(&ctx, (vocab * D * 2) as u64, Mem::Rebar, 1.0)?;
        unembed.write(0, &w.unembed[..vocab * D * 2]);

        // per-run state (conv histories) and KV, scratch, host io
        let n_runs = cfg.num_runs();
        let sched = cfg.run_schedule();
        let hist_floats = 3 * 1024 * 2 + 3 * D * 2;
        let state = Buffer::new(&ctx, (n_runs * hist_floats * 4) as u64, Mem::Device)?;
        let hist = (0..n_runs).map(|r| state.addr + (r * hist_floats * 4) as u64).collect();
        let slots: Vec<u64> = sched.iter().map(|&(li, _)| if w.layers[li].sliding { RING } else { max_ctx } as u64).collect();
        // fp8 KV: K and V [slot][8 heads][128] bytes each (see common.glsl); a buffer per run (at 262k the total
        // passes 4 GiB, more than one allocation can address)
        let kvbufs = slots.iter().map(|s| Buffer::new(&ctx, s * 1024 * 2, Mem::Device)).collect::<Result<Vec<_>>>()?;
        let kv = kvbufs.iter().zip(&slots).map(|(b, s)| (b.addr, b.addr + s * 1024)).collect();
        let dscratch = Buffer::new(&ctx, Scratch::new(0, 1, n_runs).1, Mem::Device)?;
        let ds = Scratch::new(dscratch.addr, 1, n_runs).0;
        let io = Buffer::new(&ctx, (256 + 4 * D * CHUNK) as u64, Mem::Upload)?;
        let logits = Buffer::new(&ctx, 4 * vocab as u64, Mem::Readback)?;
        let debug = Buffer::new(&ctx, (4 * D * n_runs) as u64, Mem::Readback)?;
        let routes = Buffer::new(&ctx, (32 * n_runs) as u64, Mem::Readback)?;

        // the expert cache takes the VRAM left over (minus headroom for the desktop and other apps)
        let (budget, used, _) = ctx.memory_budget().into_iter().find(|h| h.2).unwrap();
        let headroom = std::env::var("BANANA_VRAM_HEADROOM_GB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0);
        let free = budget.saturating_sub(used).saturating_sub((headroom * (1u64 << 30) as f64) as u64);
        let cache = cache::ExpertCache::new(&ctx, outer, n_runs, free, None, 128, "expert-usage.bin")?;
        eprintln!("  cache     {:.2} GiB of outer experts in VRAM", cache.cached_bytes() as f64 / (1u64 << 30) as f64);

        // BANANA_PROFILE=1: a timestamp after every dispatch, summed per kernel by `profile()`
        let prof = std::env::var_os("BANANA_PROFILE").map(|_| Timestamps::new(&ctx, 4096)).transpose()?;
        let cmd = Cmd::new(&ctx)?;
        let pcmd = (0..PARTS).map(|_| Cmd::new(&ctx)).collect::<Result<Vec<_>>>()?;
        let mut e = Self {
            p: pipes,
            cache,
            offs,
            sched,
            core_start: cfg.loop_config.core_start,
            base,
            glob: [msg_q, out_q, final_norm],
            unembed: unembed.addr,
            softcap: cfg.final_logit_softcapping,
            ds,
            dscratch,
            hist,
            kv,
            state,
            io,
            logits,
            debug,
            routes,
            cmd,
            pcmd,
            prof,
            labels: Default::default(),
            embed: w.embed,
            embed_norm: w.embed_norm.clone(),
            vocab,
            n_runs,
            max_ctx,
            pos: 0,
            kvq: std::env::var("BANANA_KVQ").ok().map_or(Ok(0), |v| parse_kvq(&v))?,
            _keep: {
                bufs.extend([dense, unembed]);
                bufs.extend(kvbufs);
                bufs
            },
            ctx,
        };
        e.labels[0] = e.record(std::slice::from_ref(&e.cmd), 1, &e.ds, 0)?.0;
        e.reset()?;
        Ok(e)
    }

    /// Records the model for `tn` tokens at positions pos0 .. pos0 + tn, with scratch `s` (the GPU reads pos0 and the
    /// embeddings from `io`; pos0 is passed here too, for a prefill chunk's ring copies).
    /// Records into cmds[0], moving on to the next one whenever the estimated GPU time of the current one passes
    /// PART_SECONDS (prefill only); returns the labels and the number of command buffers used.
    fn record(&self, cmds: &[Cmd], tn: usize, s: &Scratch, pos0: usize) -> Result<(Vec<String>, usize)> {
        let (base, lc) = (self.base, self.core_start);
        let batched = tn > 1;
        let r = Rec { cmds, cur: Default::default(), p: &self.p, prof: self.prof.as_ref(), labels: Default::default(), tn };
        r.cmd().begin(!batched)?;
        if let Some(ts) = &self.prof {
            r.cmd().reset_timestamps(ts).timestamp(ts, 0);
        }
        // estimated seconds on the RX 9070, fitted to chunk timings: per run, plus attention on full layers
        let run_cost = |sliding: bool| 0.85 * tn as f64 / 2048.0 / self.sched.len() as f64
            + if sliding { 0.0 } else { 6.3e-10 * (tn * (pos0 + tn)) as f64 };
        let mut part_cost = 0.0;
        let rows = |a: u64, i: usize, n: usize| a + (i * tn * n * 4) as u64; // row block i of [.][tn][n]
        let x0 = self.io.addr + 256;
        let params = self.io.addr;
        let blk = |i: u32| rows(s.blocks, i as usize, D);
        let mut hin = x0;
        let mut nb = 0u32;
        r.copy(x0, blk(0), tn * D); // layer 0 starts block 0
        for (run, &(li, pass)) in self.sched.iter().enumerate() {
            let l = &self.offs[li];
            part_cost += run_cost(l.sliding);
            if batched && part_cost > PART_SECONDS && r.cur.get() + 1 < cmds.len() {
                r.cmd().end()?;
                r.cur.set(r.cur.get() + 1);
                r.cmd().begin(false)?;
                r.cmd().barrier();
                part_cost = run_cost(l.sliding);
            }
            let loop_msgs = pass >= 1;
            if li == lc && loop_msgs {
                // keep the previous pass's last appended block (slot 2) and final state for the messages; the pass
                // restarts from the pre-loop state, which is still block 1
                r.copy(blk(2), s.prev[0], tn * D);
                r.copy(hin, s.prev[1], tn * D);
                hin = s.pre_h;
                nb = 1;
            }
            let hout = if li + 1 == lc { s.pre_h } else if hin == s.h[0] { s.h[1] } else { s.h[0] };
            let [khist, vhist, ahist, mhist] = [0, 3 * 1024, 6 * 1024, 6 * 1024 + 3 * D].map(|o| self.hist[run] + 4 * o as u64);
            let (kc, vc) = self.kv[run];
            // attention inputs: mixes, then (loop passes 2+) message gates
            if let Some(q) = l.attn_q {
                r.mix(s.blocks, nb, hin, base + q, l.n_attn_q, s.xmix, 0);
            }
            let n_in = l.n_attn_q.max(1) as usize;
            let src = |i: usize| if l.attn_q.is_some() { rows(s.xmix, i.min(n_in - 1), D) } else { hin };
            let mut xin = [src(0), src(1), src(2)];
            let msg = |i: usize| rows(s.msgs, i, D);
            if loop_msgs && let Some(g) = l.gates {
                let q = base + self.glob[0] + (((li - lc) * 4) * D * 4) as u64;
                r.mix(s.prev[0], 1, s.prev[1], q, 4, s.msgs, 0);
                let gv = |i: usize| s.gv + (i * 64 * tn * 4) as u64;
                for i in 0..3 {
                    r.go("gate", &self.p.gate, [8, tn as u32, 1], Push::new().u64(xin[i]).u64(msg(i)).u64(base + g[i].0).u64(gv(i)), i == 2);
                }
                for i in 0..3 {
                    let push = Push::new().u64(xin[i]).u64(msg(i)).u64(base + g[i].1).u64(gv(i)).u64(rows(s.xg, i, D));
                    r.go("gate", &self.p.gate_out, [9, tn as u32, 1], push, i == 2);
                    xin[i] = rows(s.xg, i, D);
                }
            }
            // Q, K, V (input norms fused)
            let kvr = l.kv_rows as usize;
            if batched {
                for i in 0..3 {
                    r.norm16(xin[i], base + l.in_norms[i], rows(s.a16, i, D / 2), D, i == 2);
                }
                r.gemm("gemm qkv", rows(s.a16, 0, D / 2), base + l.wq, s.qp, NQ, D, NQ, false);
                r.gemm("gemm qkv", rows(s.a16, 1, D / 2), base + l.wk, s.kp, kvr, D, NKV, false);
                r.gemm("gemm qkv", rows(s.a16, 2, D / 2), base + l.wv, s.vp, kvr, D, NKV, true);
            } else {
                r.mv("mv qkv", base + l.wq, xin[0], s.qp, NQ, D, base + l.in_norms[0], 0.0, None, false);
                r.mv("mv qkv", base + l.wk, xin[1], s.kp, kvr, D, base + l.in_norms[1], 0.0, None, false);
                r.mv("mv qkv", base + l.wv, xin[2], s.vp, kvr, D, base + l.in_norms[2], 0.0, None, true);
            }
            let full = (!l.sliding) as u32;
            let push = Push::new().u64(s.qp).u64(s.kp).u64(s.vp).u64(base + l.qscale).u64(base + l.rscale);
            let push = push.u64(base + l.kconv).u64(base + l.vconv).u64(khist).u64(vhist).u64(kc).u64(vc).u64(params);
            let (kch, vch) = if batched { (s.kch, s.vch) } else { (0, 0) };
            let push = push.u64(kch).u64(vch);
            r.go("attn_prep", &self.p.attn_prep, [64, tn as u32, 1], push.u32(full).u32(!batched as u32).u32(self.kvq), true);
            if batched {
                r.hist(s.kp, khist, 1024, NKV, 1, false);
                r.hist(s.vp, vhist, 1024, NKV, 1, false);
            }
            if batched {
                r.go("proj16", &self.p.proj16, [38, 1, 1], Push::new().u64(base + l.relproj).u64(s.p16), true);
                let push = Push::new().u64(s.qp).u64(s.p16).u64(kc).u64(vc).u64(params).u64(s.o).u64(kch).u64(vch);
                r.go("flash", &self.p.flash, [8, tn.div_ceil(64) as u32, 1], push.u32(full).u32(tn as u32), true);
                if l.sliding {
                    // the chunk's last (up to) 1024 keys and values into the ring, in up to two contiguous pieces
                    let first = tn.saturating_sub(RING);
                    let mut t = first;
                    while t < tn {
                        let slot = (pos0 + t) % RING;
                        let n = (RING - slot).min(tn - t);
                        for (src, dst) in [(kch, kc), (vch, vc)] {
                            r.copy_nb(src + (t * 1024) as u64, dst + (slot * 1024) as u64, n * 256);
                        }
                        t += n;
                    }
                }
            } else {
                let push = Push::new().u64(s.qp).u64(base + l.relproj).u64(kc).u64(vc).u64(params).u64(s.o);
                // split-K over the keys (the context length is only known at run time), then merge
                r.go("attention", &self.p.attention, [8, SPLITS as u32, 1], push.u64(s.part).u32(full), true);
                let push = Push::new().u64(s.part).u64(s.qp).u64(s.o).u32(SPLITS as u32);
                r.go("attn_merge", &self.p.attn_merge, [24, 1, 1], push, true);
            }
            // wo, then the post-attention conv; the residual restarts at block boundaries
            let addend = if l.boundary { 0 } else { hin };
            if batched {
                r.norm16(s.o, 0, s.a16, 3072, true);
                r.gemm("gemm wo", s.a16, base + l.wo, s.ao, D, 3072, D, true);
                r.seqconv(s.ao, 1, [ahist, base + l.attn_sconv, addend, s.resid, 0, 0]);
                r.hist(s.ao, ahist, D, D, 1, true);
            } else {
                r.mv("mv wo", base + l.wo, s.o, 0, D, 3072, 0, 0.0, Some([ahist, base + l.attn_sconv, addend, s.resid, 0, 0]), true);
            }
            // MoE: mix, (loop passes 2+) gate, router and experts with the MLP norm fused in
            let nb_mlp = nb + l.boundary as u32;
            r.mix(s.blocks, nb_mlp, s.resid, base + l.mlp_q, 1, s.mm, 0);
            let mut mlp_in = s.mm;
            if loop_msgs && let Some(g) = l.gates {
                r.go("gate", &self.p.gate, [8, tn as u32, 1], Push::new().u64(s.mm).u64(msg(3)).u64(base + g[3].0).u64(s.gv), true);
                let push = Push::new().u64(s.mm).u64(msg(3)).u64(base + g[3].1).u64(s.gv).u64(s.mg);
                r.go("gate", &self.p.gate_out, [9, tn as u32, 1], push, true);
                mlp_in = s.mg;
            }
            let ids = if batched { s.pids } else { s.ids + (run * 32) as u64 };
            if batched {
                r.norm16(mlp_in, base + l.mlp_norm, s.a16, D, true);
                r.gemm("gemm router", s.a16, base + l.router, s.rl, 128, D, 128, true);
            } else {
                r.mv("mv router", base + l.router, mlp_in, s.rl, 128, D, base + l.mlp_norm, 0.0, None, true);
            }
            r.go("topk", &self.p.topk, [tn as u32, 1, 1], Push::new().u64(s.rl).u64(base + l.router_bias).u64(ids).u64(s.wts).f32(8.0), true);
            // experts, then the post-MLP conv; it also starts the next block when the next layer reads this output
            if l.boundary {
                nb += 1;
            }
            let next_reads_me = self.sched.get(run + 1).is_some_and(|&(nl, np)| !(nl == lc && np >= 1));
            let to_block = next_reads_me && self.offs[self.sched[run + 1].0].boundary;
            let conv = [mhist, base + l.mlp_sconv, s.resid, hout, if to_block { blk(nb) } else { 0 }, self.debug.addr + (run * D * 4) as u64];
            let (table, factors) = (base + l.table, base + l.factors);
            let where_ = if l.is_loop { "loop" } else if l.fmt == 0 { "outer nvfp4" } else { "outer mxfp8" };
            if batched {
                r.go("group", &self.p.group, [1, 1, 1], Push::new().u64(ids).u64(s.list).u64(s.tiles).u32(8 * tn as u32).u32(128), true);
                let tiles = (8 * tn / 256 + 128) as u32;
                let ex = |a: u64, y: u64, mode: u32, k: usize| {
                    let push = Push::new().u64(a).u64(0).u64(y).u64(table).u64(factors).u64(s.list).u64(s.tiles).u64(s.wts);
                    push.u32(0).u32(D as u32).u32(k as u32).u32(mode).u32(l.fmt).u32(D as u32)
                };
                r.go(&format!("gemm up {where_}"), &self.p.gemm, [(D / 64) as u32, tiles, 1], ex(s.a16, s.pact, 1, D), true);
                r.go(&format!("gemm down {where_}"), &self.p.gemm, [(D / 64) as u32, tiles, 1], ex(s.pact, s.parts, 2, 1152), true);
                r.seqconv(s.parts, 8, conv);
                r.hist(s.parts, mhist, D, 8 * D, 8, true);
            } else {
                let push = Push::new().u64(mlp_in).u64(base + l.mlp_norm).u64(ids).u64(table).u64(factors).u64(s.act).u32(l.fmt);
                r.go(&format!("moe_up {where_}"), &self.p.moe_up, [72, 8, 1], push, true);
                let push = conv_push(Push::new().u64(s.act).u64(ids).u64(s.wts).u64(table).u64(factors), conv).u32(l.fmt);
                r.go(&format!("moe_down {where_}"), &self.p.moe_down, [(D / 16) as u32, 1, 1], push, true);
            }
            hin = hout;
        }
        // logits of the last token
        let last = ((tn - 1) * D * 4) as u64;
        let push = Push::new().u64(s.blocks + last).u64(hin + last).u64(base + self.glob[1]).u64(s.mm).u64(base + self.glob[2]);
        r.go("mix", &self.p.mix, [1, 1, 1], push.u32(nb).u32(D as u32).u32(tn as u32), true);
        r.mv("mv unembed", self.unembed, s.mm, self.logits.addr, self.vocab, D, 0, self.softcap, None, true);
        if !batched {
            r.cmd().copy(&self.dscratch, s.ids - self.dscratch.addr, &self.routes, 0, self.routes.size);
        }
        r.cmd().host_barrier();
        r.cmd().end()?;
        Ok((r.labels.take(), r.cur.get() + 1))
    }

    /// Switches the simulated KV format (see `kvq`); takes effect for what is written from now on.
    pub fn set_kvq(&mut self, spec: &str) -> Result<()> {
        self.kvq = parse_kvq(spec)?;
        self.labels[0] = self.record(std::slice::from_ref(&self.cmd), 1, &self.ds, 0)?.0;
        Ok(())
    }

    /// Starts a new sequence (clears conv histories; KV slots are simply overwritten).
    pub fn reset(&mut self) -> Result<()> {
        let c = Cmd::new(&self.ctx)?;
        c.begin(false)?;
        c.fill(&self.state, 0, self.state.size, 0);
        c.end()?;
        c.submit_wait()?;
        self.pos = 0;
        Ok(())
    }

    /// Writes pos0 and the normalized embeddings of `tokens` to `io` (rows in parallel: they come from the mmapped
    /// checkpoint, so this is mostly page faults on a cold start).
    fn upload(&self, tokens: &[u32]) {
        use rayon::prelude::*;
        self.io.write(0, &[self.pos as u32]);
        let dst = unsafe { std::slice::from_raw_parts_mut(self.io.ptr().add(256) as *mut f32, tokens.len() * D) };
        let (embed, norm) = (self.embed, &self.embed_norm[..]);
        dst.par_chunks_mut(D).zip(tokens).for_each(|(x, &t)| {
            let row = &embed[t as usize * D * 2..(t as usize + 1) * D * 2];
            let raw: Vec<f32> = row.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
            let r = 1.0 / (raw.iter().map(|v| v * v).sum::<f32>() / D as f32 + 1e-6).sqrt();
            for ((o, v), g) in x.iter_mut().zip(&raw).zip(norm) {
                *o = g * (v * r);
            }
        });
    }

    /// Runs one token at the current position; returns the softcapped logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        ensure!(self.pos < self.max_ctx, "context full ({} tokens)", self.max_ctx);
        self.upload(&[token]);
        self.cmd.submit_wait()?;
        self.pos += 1;
        self.cache.observe(&self.routes.read(0, 8 * self.n_runs))?;
        Ok(self.logits.read(0, self.vocab))
    }

    /// Runs a prompt in chunks of up to CHUNK tokens; returns the logits after its last token. The chunk scratch
    /// is borrowed from the expert cache (or, if its pools are too small, allocated) and the cache refilled after.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(self.pos + tokens.len() <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        if tokens.len() == 1 {
            return self.step(tokens[0]);
        }
        let tn = tokens.len().min(CHUNK);
        let bytes = Scratch::new(0, tn, self.n_runs).1;
        let lent = self.cache.borrow(bytes, 0)?;
        let own = match lent {
            Some(_) => None,
            None => Some(Buffer::new(&self.ctx, bytes, Mem::Device)?),
        };
        let base = lent.unwrap_or_else(|| own.as_ref().unwrap().addr);
        let sc = Scratch::new(base, tn, self.n_runs).0;
        let mut logits = Vec::new();
        for chunk in tokens.chunks(CHUNK) {
            if chunk.len() == 1 {
                logits = self.step(chunk[0])?;
                continue;
            }
            self.upload(chunk);
            let (labels, parts) = self.record(&self.pcmd, chunk.len(), &sc, self.pos)?;
            self.labels[1] = labels;
            for c in &self.pcmd[..parts] {
                c.submit(&[], &[])?;
            }
            for c in &self.pcmd[..parts] {
                c.wait()?;
            }
            self.pos += chunk.len();
            logits = self.logits.read(0, self.vocab);
        }
        if own.is_none() {
            self.cache.give_back(0)?;
        }
        Ok(logits)
    }

    /// GPU time per kernel for the last decode step (or prefill chunk), in ms, largest first (BANANA_PROFILE=1).
    pub fn profile(&self, prefill: bool) -> Result<Vec<(String, f64, usize)>> {
        let Some(ts) = &self.prof else { return Ok(Vec::new()) };
        let labels = &self.labels[prefill as usize];
        let t = ts.read_ns(labels.len() as u32 + 1)?;
        let mut acc: std::collections::BTreeMap<&str, (f64, usize)> = Default::default();
        for (i, l) in labels.iter().enumerate() {
            let e = acc.entry(l).or_default();
            e.0 += (t[i + 1] - t[i]) / 1e6;
            e.1 += 1;
        }
        let mut v: Vec<_> = acc.into_iter().map(|(k, (ms, n))| (k.to_string(), ms, n)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(v)
    }

    /// Fraction of outer-layer expert uses served from VRAM so far.
    pub fn cache_hit_rate(&self) -> f64 {
        self.cache.hits as f64 / self.cache.uses.max(1) as f64
    }

    /// Output of layer run `run` for the last token.
    pub fn run_output(&self, run: usize) -> Vec<f32> {
        self.debug.read(run * D * 4, D)
    }
}

struct Scratch {
    part: u64,
    p16: u64,
    h: [u64; 2],
    pre_h: u64,
    blocks: u64,
    prev: [u64; 2],
    msgs: u64,
    xmix: u64,
    xg: u64,
    qp: u64,
    kp: u64,
    vp: u64,
    o: u64,
    ao: u64,
    resid: u64,
    mm: u64,
    mg: u64,
    rl: u64,
    ids: u64,
    pids: u64,
    wts: u64,
    act: u64,
    pact: u64,
    parts: u64,
    a16: u64,
    gv: u64,
    list: u64,
    tiles: u64,
    kch: u64,
    vch: u64,
}

impl Scratch {
    /// Layout for `c` tokens from `base`; also returns the size in bytes.
    fn new(base: u64, c: usize, n_runs: usize) -> (Self, u64) {
        let mut a = Arena { base, off: 0 };
        let s = Self {
            h: [a.f32s(c * D), a.f32s(c * D)],
            pre_h: a.f32s(c * D),
            blocks: a.f32s(5 * c * D),
            prev: [a.f32s(c * D), a.f32s(c * D)],
            msgs: a.f32s(4 * c * D),
            xmix: a.f32s(3 * c * D),
            xg: a.f32s(3 * c * D),
            qp: a.f32s(c * NQ),
            kp: a.f32s(c * NKV),
            vp: a.f32s(c * NKV),
            o: a.f32s(c * 3072),
            part: a.f32s(24 * SPLITS * 130),
            p16: a.f32s(16 * 608),
            ao: a.f32s(c * D),
            resid: a.f32s(c * D),
            mm: a.f32s(c * D),
            mg: a.f32s(c * D),
            rl: a.f32s(c * 128),
            ids: a.f32s(8 * n_runs),
            pids: a.f32s(8 * c),
            wts: a.f32s(8 * c),
            act: a.f32s(8 * 1152),
            pact: a.f32s(8 * c * 1152 / 2),
            parts: a.f32s(8 * c * D),
            a16: a.f32s(3 * c * D / 2),
            gv: a.f32s(4 * 64 * c),
            list: a.f32s(8 * c),
            tiles: a.f32s(4 + 4 * (8 * c / 64 + 128)),
            kch: a.f32s(c * 256),
            vch: a.f32s(c * 256),
        };
        (s, a.off)
    }
}

/// The residual conv epilogue's fields: [history, weights, addend, dst, dst2, dst3] (0 = unused).
fn conv_push(p: Push, c: [u64; 6]) -> Push {
    c.into_iter().fold(p, Push::u64)
}

/// Records dispatches for `tn` tokens, each followed by a full barrier unless it runs alongside the next one.
struct Rec<'a, P = Pipes> {
    cmds: &'a [Cmd],
    cur: std::cell::Cell<usize>,
    p: &'a P,
    prof: Option<&'a Timestamps>,
    labels: std::cell::RefCell<Vec<String>>,
    tn: usize,
}

impl<P> Rec<'_, P> {
    fn cmd(&self) -> &Cmd {
        &self.cmds[self.cur.get()]
    }
    fn go(&self, label: &str, pl: &Pipeline, groups: [u32; 3], push: Push, barrier: bool) {
        self.cmd().dispatch(pl, groups, &push.0);
        if barrier {
            self.cmd().barrier();
        }
        if let Some(ts) = self.prof {
            let mut l = self.labels.borrow_mut();
            l.push(label.to_string());
            self.cmd().timestamp(ts, l.len() as u32);
        }
    }
}

impl Rec<'_> {
    /// y = W x' (x' = rms(x) * nw if nw != 0); cap > 0: softcapped; conv: the residual conv epilogue instead of y.
    #[allow(clippy::too_many_arguments)]
    fn mv(&self, label: &str, w: u64, x: u64, y: u64, n: usize, k: usize, nw: u64, cap: f32, conv: Option<[u64; 6]>, barrier: bool) {
        let push = conv_push(Push::new().u64(w).u64(x).u64(y).u64(nw), conv.unwrap_or_default());
        let push = push.u32(n as u32).u32(k as u32).f32(cap).u32((nw != 0) as u32);
        self.go(label, &self.p.matvec, [n.div_ceil(8) as u32, 1, 1], push, barrier);
    }
    /// Y[tn][ldy] = A W^T for dense bf16 W [n][k], A bf16 [tn][k].
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, label: &str, a: u64, w: u64, y: u64, n: usize, k: usize, ldy: usize, barrier: bool) {
        let push = Push::new().u64(a).u64(w).u64(y).u64(0).u64(0).u64(0).u64(0).u64(0);
        let push = push.u32(self.tn as u32).u32(n as u32).u32(k as u32).u32(0).u32(0).u32(ldy as u32);
        self.go(label, &self.p.gemm, [n.div_ceil(64) as u32, self.tn.div_ceil(256) as u32, 1], push, barrier);
    }
    /// bf16 GEMM input rows: rms(x) * nw (nw != 0) or x.
    fn norm16(&self, x: u64, nw: u64, out: u64, k: usize, barrier: bool) {
        let push = Push::new().u64(x).u64(nw).u64(out).u32(k as u32).u32((nw != 0) as u32);
        self.go("norm16", &self.p.norm16, [self.tn as u32, 1, 1], push, barrier);
    }
    /// Prefill residual conv; c as for conv_push.
    fn seqconv(&self, src: u64, parts: u32, c: [u64; 6]) {
        let push = Push::new().u64(src).u64(c[0]).u64(c[1]).u64(c[2]).u64(c[3]).u64(c[4]).u64(c[5]);
        self.go("seqconv", &self.p.seqconv, [(D / 256) as u32, self.tn as u32, 1], push.u32(self.tn as u32).u32(parts), true);
    }
    /// Advances a conv history past the chunk: x_t = sum of `parts` rows of n at src + t*stride.
    fn hist(&self, src: u64, hist: u64, n: usize, stride: usize, parts: u32, barrier: bool) {
        let push = Push::new().u64(src).u64(hist).u32(n as u32).u32(stride as u32).u32(parts).u32(n as u32).u32(self.tn as u32);
        self.go("hist", &self.p.hist, [n.div_ceil(256) as u32, 1, 1], push, barrier);
    }
    /// For each token: nq queries over [blocks .. nb) + cur, [.][tn][D] layout; nw != 0: also the final norm.
    #[allow(clippy::too_many_arguments)]
    fn mix(&self, blocks: u64, nb: u32, cur: u64, q: u64, nq: u32, out: u64, nw: u64) {
        let push = Push::new().u64(blocks).u64(cur).u64(q).u64(out).u64(nw).u32(nb).u32(D as u32).u32(self.tn as u32);
        self.go("mix", &self.p.mix, [nq, self.tn as u32, 1], push, true);
    }
    fn copy(&self, src: u64, dst: u64, n: usize) {
        let push = Push::new().u64(src).u64(dst).u32(n as u32);
        self.go("copy", &self.p.copy, [n.div_ceil(256) as u32, 1, 1], push, true);
    }
    /// A copy that nothing later in the recording reads (no barrier).
    fn copy_nb(&self, src: u64, dst: u64, n: usize) {
        let push = Push::new().u64(src).u64(dst).u32(n as u32);
        self.go("copy", &self.p.copy, [n.div_ceil(256) as u32, 1, 1], push, false);
    }
}

/// "fp8" (0), or "kbits,vbits[,norot]" with bits in 2..=8 -> the `kvq` word.
fn parse_kvq(spec: &str) -> Result<u32> {
    if spec == "fp8" {
        return Ok(0);
    }
    let f: Vec<&str> = spec.split(',').collect();
    let q = |s: &str| -> Result<u32> {
        let b: u32 = s.trim().parse()?;
        ensure!((2..=8).contains(&b), "KV bits must be 2..=8");
        Ok((1 << (b - 1)) - 1)
    };
    ensure!(f.len() >= 2, "BANANA_KVQ: fp8 or kbits,vbits[,norot]");
    Ok(q(f[0])? | q(f[1])? << 8 | ((f.get(2) == Some(&"norot")) as u32) << 16)
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.cache.save_profile();
    }
}
