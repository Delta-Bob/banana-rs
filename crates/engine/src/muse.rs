//! Muse Glimmer 1.5 (`muse-glimmer`) text engine on the GPU.
//!
//! Dense 52-layer GQA transformer. The weights are repacked from Q4_K to the INT4 scheme they were trained in (see
//! `pack`; token embeddings stay on the host). Linears are int8 GEMMs (`lin`), decode and
//! verifying the drafts of `draft` up to 16 tokens at once. The 39 local layers keep a ring KV cache of the 2048
//! window plus slack for dropped drafts, the 13 global layers a full-context cache; K/V may be f16, q8 (per-32 f32
//! scale) or q4 (per-32 f16 scale/offset). The kernels around the linears are `blocks`'. The math is `cpu_ref::muse`'s.

mod cache;
pub mod draft;
pub mod vision;

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use model::ggml::{GgmlType, row};
use model::muse::{Drafter, POST_NORM_EPS, Weights};
use vk::{Buffer, Cmd, Context, Mem, Pipeline, PipelineOptions, Push, SparseBuffer};

use super::blocks::{A8, Blocks, CHAIN, HD, KV_F16, KV_Q4, KV_Q8, Keys, Shape};
use super::convo::{self, Image, image_row};
use super::lin::{FEW, HALF, Input, Kernels, Lin};
use super::pack::Packer;
use super::vit::Vit;
use cache::{Parked, Snap};
use draft::Draft;

const D: usize = 6656;
const NHEAD: usize = 32;
const NKV: usize = 2;
const NFF: usize = 19968;
const SHAPE: Shape = Shape { d: D, heads: NHEAD, kv_heads: NKV, ff: NFF, gated: true, ring: RING, qk_norm: true };
const HQ: usize = SHAPE.hq(); // 4096
const NQKV: usize = SHAPE.qkv(); // 8704: q | k | v | gate
const N_GU: usize = 2 * NFF; // 39936
const WAVE: u32 = 32;
/// The most tokens a decode step can verify.
pub const NT: usize = FEW;
/// Slots of a local layer's KV ring: the window, and the tokens a dropped draft may have overwritten.
const RING: usize = 2048 + 64;
/// Prefill snapshots about every this many tokens.
const SNAP_EVERY: usize = 16384;
/// Granularity in which a global layer's KV cache takes VRAM. What does not fit goes to system RAM, page by page.
const KV_PAGE: u64 = 8 << 20;
/// Key-range splits of prefill attention in global layers: 2 KV heads x 64 token blocks x 3 is a multiple of ~7 x 56 CUs.
const SPLITS: usize = 3;
/// ... and at most in a decode step of up to 16 tokens, one token block per KV head: 2 x 28 workgroups are two for each of
/// the 28 WGPs, whose shared memory holds no more.
const MAX_SPLITS: usize = 28;

struct LayerA {
    attn_norm: u64,
    attn_post_norm: u64,
    ffn_norm: u64,
    ffn_post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    qkv: Lin,
    o: Lin,
    gateup: Lin,
    down: Lin,
    local: bool,
    kv_base: u64,
}

struct Pipes {
    lin: Kernels,
    blocks: Blocks,
    copy: Pipeline,
    vit: Vit,
}

fn p_opts(spec: Vec<u32>) -> PipelineOptions {
    PipelineOptions { spec, subgroup_size: Some(WAVE) }
}

fn build_pipes(ctx: &Arc<Context>) -> Result<Pipes> {
    let pipe = |name: &str, spv: &[u8], spec: &[u32]| Pipeline::new(ctx, name, spv, &p_opts(spec.to_vec()));
    Ok(Pipes {
        lin: Kernels::new(ctx)?,
        blocks: Blocks::new(ctx, SHAPE)?,
        copy: pipe("copy", shaders::COPY, &[])?,
        vit: Vit::new(ctx, vision::SHAPE)?,
    })
}

/// Scratch addresses inside one device buffer. `mp` is the row count a GEMM works on: 16 or 32, or a multiple of 256.
struct Scratch {
    x: u64,      // f32 [chunk][D]
    a8: u64,     // int8 [mp][D or HQ], the GEMM input
    as8: u64,    // f32 [D / 256][mp], its scales
    ff: u64,     // int8 [mp][NFF], the FFN down input
    ffs: u64,    // f32 [NFF / 256][mp], its scales
    y: u64,      // gate_up (f16), or f32: qkv and the attention partials
    kv_tmp: u64, // the chunk's K/V before they enter a ring
    feat: u64,   // with a drafter, f32 [mp][D]: its context features; while it runs, its convolutions' dynamic part
}

/// `y` holds the qkv rows, the attention partials and their (max, sum), or the gate_up rows (f16).
fn y_bytes(mp: usize) -> usize {
    let attn = |mp: usize, splits: usize| mp * NQKV * 4 + splits * mp * (HQ + 2 * NHEAD) * 4 + 1024;
    attn(mp, SPLITS).max(attn(NT, MAX_SPLITS)).max(mp * N_GU * 2)
}

impl Scratch {
    /// At `base`; also returns the bytes it takes.
    fn new(base: u64, chunk: usize, fmt: u32, draft: bool) -> (Self, u64) {
        let mut off = 0u64;
        let mut al = |bytes: usize| {
            let a = base + off;
            off = (off + bytes as u64).next_multiple_of(256);
            a
        };
        let mp = chunk.next_multiple_of(256);
        let s = Self {
            x: al(mp * D * 4),
            a8: al(mp * D),
            as8: al(mp * D / 256 * 4),
            ff: al(mp * NFF),
            ffs: al(mp * NFF / 256 * 4),
            y: al(y_bytes(mp)),
            kv_tmp: al((mp * SHAPE.kv_stride(fmt)).max(NT * draft::KV_STRIDE)),
            feat: if draft { al(mp * D * 4) } else { 0 },
        };
        (s, off)
    }
}

fn softcap(c: &model::muse::Config, v: f32) -> f32 {
    c.softcap * (v * c.logit_scale / c.softcap).tanh()
}


pub struct Engine {
    ctx: Arc<Context>,
    w: Weights,
    _weights: Buffer,
    /// The local layers' KV rings (then the drafter's), and a cache per global layer whose memory grows with the context.
    kv: Buffer,
    kv_global: Vec<SparseBuffer>,
    /// The prompt cache (`cache`): snapshots of this conversation, by position, and other conversations, the most recent last.
    snaps: Vec<Snap>,
    parked: Vec<Parked>,
    /// Grows to `vision::SCRATCH_BYTES` with the first image.
    scratch: SparseBuffer,
    embed_host: Buffer,
    logits: Buffer,
    cmd: Cmd,
    p: Pipes,
    s: Scratch,
    layers: Vec<LayerA>,
    head: Lin,
    output_norm: u64,
    /// `set_ablation`'s direction (0: none).
    ablate: u64,
    _draft_weights: Option<Buffer>,
    draft: Option<Draft>,
    vocab: usize,
    /// Which rows of `logits` have been through `row`.
    capped: u32,
    pub n_layers: usize,
    max_ctx: usize,
    pos: usize,
    tokens: Vec<u32>,
    kv_fmt: u32,
    stride: usize,
    pub chunk: usize,
    pub vocab_size: usize,
    last_nt: usize,
    /// The last step's tree.
    parents: u64,
    images: Vec<Image>,
    scratch_base: u64,
}

impl Engine {
    /// `drafter`: a DFlash-2 GGUF for speculative decoding (`draft`)
    pub fn load_with(path: impl AsRef<Path>, max_ctx: usize, drafter: Option<&Path>, kv: &str) -> Result<Self> {
        ensure!(max_ctx >= 1, "context must be positive");
        let kv_fmt = match kv {
            "f16" => KV_F16,
            "q8" => KV_Q8,
            "q4r" | "q4" => KV_Q4,
            v => bail!("KV format {v}: use f16, q8 or q4r"),
        };
        let w = Weights::load(path)?;
        let c = w.cfg.clone();
        ensure!(c.n_embd == D && c.n_layer == 52 && c.n_head == NHEAD && c.n_head_kv == NKV && c.head_dim == HD, "unexpected Muse Glimmer shape");
        ensure!(c.n_ff == NFF && c.n_rot == HD, "unexpected Muse Glimmer FFN/RoPE shape");
        let ctx = Arc::new(Context::new(false)?);

        // Pack all text weights except token_embd (kept on host) into VRAM.
        let mut pk = Packer::new();
        let mut layers = Vec::new();
        for (i, l) in w.layers.iter().enumerate() {
            layers.push(LayerA {
                attn_norm: pk.f32s(&l.attn_norm),
                attn_post_norm: pk.f32s(&l.attn_post_norm),
                ffn_norm: pk.f32s(&l.ffn_norm),
                ffn_post_norm: pk.f32s(&l.ffn_post_norm),
                q_norm: pk.f32s(&l.attn_q_norm),
                k_norm: pk.f32s(&l.attn_k_norm),
                qkv: pk.q4(&[&l.attn_q, &l.attn_k, &l.attn_v, &l.attn_gate])?,
                o: pk.q4(&[&l.attn_o])?,
                gateup: pk.q4(&[&l.ffn_gate, &l.ffn_up])?,
                down: pk.q4(&[&l.ffn_down])?,
                local: c.local[i],
                kv_base: 0,
            });
        }
        let mut output_norm = pk.f32s(&w.output_norm);
        let mut head = pk.q4(&[&w.output])?;
        let ablate = match crate::ABLATION.lock().unwrap().as_deref() {
            Some(b) => {
                ensure!(b.len() == 4 * D, "ablation: want one row of {D} f32");
                Some(pk.f32s(&b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>()))
            }
            None => None,
        };
        let total = pk.bytes();
        let weights_buf = pk.upload(&ctx)?;
        let base = weights_buf.addr;
        for l in &mut layers {
            for a in [&mut l.attn_norm, &mut l.attn_post_norm, &mut l.ffn_norm, &mut l.ffn_post_norm, &mut l.q_norm, &mut l.k_norm] {
                *a += base;
            }
            for m in [&mut l.qkv, &mut l.o, &mut l.gateup, &mut l.down] {
                m.rebase(base);
            }
        }
        head.rebase(base);
        output_norm += base;
        let ablate = ablate.map_or(0, |a| a + base);
        let (draft_weights, mut draft) = match drafter {
            Some(p) => Draft::load(&ctx, &Drafter::load(p, &c)?).with_context(|| format!("{}", p.display())).map(|(b, d)| (Some(b), Some(d)))?,
            None => (None, None),
        };

        // KV cache: per local layer a ring, per global layer `max_ctx` positions.
        ensure!(c.sliding_window + NT <= RING, "unexpected sliding window {}", c.sliding_window);
        let stride = SHAPE.kv_stride(kv_fmt);
        let n_local = layers.iter().filter(|l| l.local).count() as u64;
        let n_global = layers.len() as u64 - n_local;
        let ring_bytes = (RING * stride) as u64;
        let local_bytes = n_local * ring_bytes + if draft.is_some() { draft::KV_BYTES as u64 } else { 0 };
        let global_bytes = n_global * max_ctx as u64 * stride as u64;
        let kv_buf = Buffer::new(&ctx, local_bytes, Mem::Device)?;
        let kv_global = (0..n_global)
            .map(|_| SparseBuffer::new(&ctx, max_ctx as u64 * stride as u64, KV_PAGE))
            .collect::<Result<Vec<_>>>()?;
        let (mut li, mut gi) = (0, 0);
        for l in &mut layers {
            if l.local {
                l.kv_base = kv_buf.addr + li * ring_bytes;
                li += 1;
            } else {
                l.kv_base = kv_global[gi].addr;
                gi += 1;
            }
        }
        if let Some(d) = &mut draft {
            d.kv = kv_buf.addr + n_local * ring_bytes;
        }

        // 1024 tokens per chunk amortizes per-layer submits and attention workgroups while fitting VRAM at 262k;
        // prefill submits a few layers at a time so no submission runs long enough to trip radv's ~2 s queue timeout.
        let chunk = std::env::var("MUSE_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024);
        ensure!(chunk >= 2, "MUSE_CHUNK must be at least 2");
        let (_, text_scratch) = Scratch::new(0, chunk, kv_fmt, draft.is_some());
        let mut scratch_buf = SparseBuffer::new(&ctx, text_scratch.max(vision::SCRATCH_BYTES as u64), 2 << 20)?;
        scratch_buf.ensure_resident(text_scratch)?;
        let sb = scratch_buf.addr;
        let (s, _) = Scratch::new(sb, chunk, kv_fmt, draft.is_some());
        let embed_host = Buffer::new(&ctx, (4 * D * chunk.max(NT)) as u64, Mem::Upload)?;
        let vocab = w.output.rows();
        let logits = Buffer::new(&ctx, (4 * NT * (head.n() + draft::RANK)) as u64, Mem::Readback)?;
        let p = build_pipes(&ctx)?;
        let cmd = Cmd::new(&ctx)?;

        eprintln!(
            "  muse      {} layers ({} local, {} global), {} KV, chunk {}, weights {:.2} GiB, KV {:.2} GiB",
            c.n_layer, n_local, n_global,
            match kv_fmt { KV_F16 => "f16", KV_Q8 => "q8", _ => "q4" },
            chunk, total as f64 / (1<<30) as f64, (local_bytes + global_bytes) as f64 / (1<<30) as f64,
        );
        let e = Self {
            ctx: ctx.clone(),
            w,
            _weights: weights_buf,
            kv: kv_buf,
            kv_global,
            snaps: Vec::new(),
            parked: Vec::new(),
            scratch: scratch_buf,
            embed_host,
            logits,
            cmd,
            p,
            s,
            layers,
            head,
            output_norm,
            ablate,
            _draft_weights: draft_weights,
            draft,
            vocab,
            capped: 0,
            n_layers: c.n_layer,
            max_ctx,
            pos: 0,
            tokens: Vec::new(),
            kv_fmt,
            stride,
            chunk,
            vocab_size: vocab,
            last_nt: 1,
            parents: CHAIN,
            images: Vec::new(),
            scratch_base: sb,
        };
        e.w.gguf.release_except(&[e.w.tok_embd.data]);
        Ok(e)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.snaps.clear();
        self.tokens.clear();
        self.images.clear();
        Ok(())
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn room(&self) -> usize {
        self.max_ctx - self.pos
    }

    pub fn has_drafter(&self) -> bool {
        self.draft.is_some()
    }

    /// Drops the last `n` tokens: at most `RING - 2048` once the rings have wrapped, as the dropped positions
    /// overwrote that many older ones.
    pub fn rewind(&mut self, n: usize) {
        assert!(n <= RING - self.w.cfg.sliding_window || self.pos <= RING, "Muse rewind of {n} tokens at position {}", self.pos);
        if n > 0 {
            self.pos -= n;
            self.snaps.retain(|s| s.at <= self.pos);
            self.tokens.truncate(self.pos);
            self.images.retain(|im| im.end() <= self.pos);
        }
    }

    fn prepare_embeddings(&self, toks: &[u32], pos0: usize) -> Result<()> {
        for &t in toks {
            ensure!((t as usize) < self.vocab, "token {t} out of range");
        }
        assert!(!self.embed_host.ptr().is_null());
        let out = unsafe { std::slice::from_raw_parts_mut(self.embed_host.ptr() as *mut f32, toks.len() * D) };
        use rayon::prelude::*;
        out.par_chunks_mut(D).enumerate().for_each(|(i, row_out)| {
            let pos = pos0 + i;
            if let Some(emb) = image_row(&self.images, D, pos) {
                row_out.copy_from_slice(emb);
                return;
            }
            let tok = toks[i] as usize;
            row(&self.w.tok_embd, tok, row_out);
            let ss: f32 = row_out.iter().map(|v| v * v).sum();
            let r = (ss / D as f32 + self.w.cfg.eps).sqrt().recip();
            row_out.iter_mut().for_each(|v| *v *= r);
        });
        Ok(())
    }

    /// Stages raw Q4_K token embedding rows for the GPU embedding kernel (text-only chunks).
    fn prepare_embed_rows(&self, toks: &[u32]) -> Result<()> {
        for &t in toks {
            ensure!((t as usize) < self.vocab, "token {t} out of range");
        }
        let rb = self.w.tok_embd.ty.row_bytes(D);
        let n = toks.len() * rb;
        assert!(n <= self.embed_host.size as usize);
        let dst = unsafe { std::slice::from_raw_parts_mut(self.embed_host.ptr(), n) };
        let src = &self.w.tok_embd.data;
        for (i, &tok) in toks.iter().enumerate() {
            let o = tok as usize * rb;
            dst[i * rb..(i + 1) * rb].copy_from_slice(&src[o..o + rb]);
        }
        Ok(())
    }

    /// `raw`: without the model's RMS norm.
    fn embed_gpu(&self, rows: usize, dst: u64, raw: bool) {
        let eps = (!raw).then_some(self.w.cfg.eps);
        self.p.blocks.embed(self.embed_host.addr, dst, rows, eps).record(&self.cmd);
    }

    /// `row(i)` before `cap`, if `row(i)` was not called.
    pub fn raw_row(&self, i: usize) -> &[f32] {
        assert!(i < NT && self.capped >> i & 1 == 0);
        // SAFETY: the GPU finished writing the readback buffer, and only `&mut self` changes it.
        unsafe { std::slice::from_raw_parts((self.logits.ptr() as *const f32).add(i * self.head.n()), self.vocab) }
    }

    /// The scale and soft cap a logit goes through.
    pub fn cap(&self, v: f32) -> f32 {
        softcap(&self.w.cfg, v)
    }

    /// Row `i` of the last step's logits (`verify`: after token `i`; else the only one, 0).
    pub fn row(&mut self, i: usize) -> &[f32] {
        assert!(i < NT);
        // SAFETY: the GPU finished writing the readback buffer, and the exclusive borrow keeps it alive.
        let out = unsafe { std::slice::from_raw_parts_mut((self.logits.ptr() as *mut f32).add(i * self.head.n()), self.vocab) };
        if self.capped & 1 << i == 0 {
            self.capped |= 1 << i;
            let c = &self.w.cfg;
            use rayon::prelude::*;
            out.par_chunks_mut(8192).for_each(|p| p.iter_mut().for_each(|v| *v = softcap(c, *v)));
        }
        out
    }

    /// A GEMM input from f32 rows `x`: normed by (weights, eps), or as they are.
    fn norm(&self, rows: usize, mp: usize, x: u64, w: Option<(u64, f32)>, out: A8) {
        self.p.blocks.norm(x, w, out, rows, mp).record(&self.cmd);
    }

    /// The end of a sublayer: x += norm(y) * post, then the next GEMM input from x with norm weights `next`.
    fn post_norm(&self, rows: usize, mp: usize, post: u64, next: u64) {
        let s = &self.s;
        self.p.blocks.post_norm(s.x, s.y, (post, POST_NORM_EPS), (next, self.w.cfg.eps), (s.a8, s.as8), self.ablate, rows, mp).record(&self.cmd);
    }

    /// The FFN of the GEMM input in `a8`, to `y`.
    fn ffn(&self, gateup: &Lin, down: &Lin, rows: usize, mp: usize) {
        let s = &self.s;
        self.gemm(gateup, (s.a8, s.as8), s.y, N_GU, mp, HALF);
        self.p.blocks.glu(s.y, (s.ff, s.ffs), rows, mp).record(&self.cmd);
        self.gemm(down, (s.ff, s.ffs), s.y, D, mp, 0);
    }

    /// Attention of the qkv rows in `y` -> gated `a8`; their K/V enter the layer's cache.
    fn attend(&self, layer: &LayerA, pos0: usize, t: usize, mp: usize) {
        let (b, s, c, cmd) = (&self.p.blocks, &self.s, &self.w.cfg, &self.cmd);
        let new = if layer.local { s.kv_tmp } else { layer.kv_base + (pos0 * self.stride) as u64 };
        b.rope_kv(s.y, (layer.q_norm, layer.k_norm, c.eps), new, self.kv_fmt, layer.local.then_some(c.rope_base), 0, pos0, t, self.parents).record(cmd);
        let keys = if layer.local { (pos0 + t).min(c.sliding_window) } else { pos0 + t };
        let splits = if mp <= NT { keys.div_ceil(256).min(MAX_SPLITS) } else if layer.local { 1 } else { SPLITS };
        let part = s.y + (mp * NQKV * 4) as u64;
        assert!(b.parts(part, splits, t).1 <= s.kv_tmp);
        let kv = if layer.local {
            Keys { new, ring: layer.kv_base, window: Some(c.sliding_window), fmt: self.kv_fmt }
        } else {
            Keys { new: layer.kv_base, ring: 0, window: None, fmt: self.kv_fmt }
        };
        b.attend(s.y, &kv, part, splits, pos0, t, self.parents).record(cmd);
        b.merge(s.y, part, splits, (s.a8, s.as8), t, mp).record(cmd);
        if layer.local {
            b.commit(new, layer.kv_base, self.kv_fmt, pos0, t).record(cmd);
        }
    }

    /// `mp` rows of int8 input `a` with its scales, times `lin`, to `y` (f32, or f16 with `HALF`; `ADD`: added to it).
    fn gemm(&self, lin: &Lin, (a, scales): A8, y: u64, ldy: usize, mp: usize, flags: u32) {
        self.p.lin.gemm(lin, Input { f16: 0, a8: a, scales }, mp, y, ldy, flags).for_each(|op| op.record(&self.cmd));
    }

    fn copy_f32(&self, src: u64, dst: u64, n: usize) {
        let push = Push::new().u64(src).u64(dst).u32(n as u32);
        self.cmd.dispatch(&self.p.copy, [n.div_ceil(256) as u32, 1, 1], &push.0).barrier();
    }

    /// Logits of `rows` rows of `x` from row `first` on.
    fn head(&mut self, first: usize, rows: usize) {
        let a8 = (self.s.a8, self.s.as8);
        let mp = rows.next_multiple_of(16);
        self.norm(rows, mp, self.s.x + (first * D * 4) as u64, Some((self.output_norm, self.w.cfg.eps)), a8);
        self.gemm(&self.head, a8, self.logits.addr, self.head.n(), mp, 0);
        self.cmd.host_barrier();
        self.capped = 0;
    }

    /// Runs `toks` at the current position. `logits`: of how many rows, from the last back.
    fn run_chunk(&mut self, toks: &[u32], logits: usize) -> Result<()> {
        let (pos0, t) = (self.pos, toks.len());
        for b in &mut self.kv_global {
            b.ensure_resident(((pos0 + t) * self.stride) as u64)?;
        }
        let mp = if t <= NT { t.next_multiple_of(16) } else { t.next_multiple_of(256) };
        let gpu_embed = self.images.is_empty() && self.w.tok_embd.ty == GgmlType::Q4K;
        if gpu_embed {
            self.prepare_embed_rows(toks)?;
        } else {
            self.prepare_embeddings(toks, pos0)?;
        }
        self.cmd.begin(false)?;
        self.cmd.host_write_barrier();
        let (x, y, a8) = (self.s.x, self.s.y, (self.s.a8, self.s.as8));
        if gpu_embed {
            self.embed_gpu(t, x, false);
        } else {
            self.copy_f32(self.embed_host.addr, x, t * D);
        }
        let draft = self.draft.as_ref();
        self.norm(t, mp, x, Some((self.layers[0].attn_norm, self.w.cfg.eps)), a8);
        for (li, layer) in self.layers.iter().enumerate() {
            if let Some(d) = draft {
                self.tap(d, li, t, mp);
            }
            self.gemm(&layer.qkv, a8, y, NQKV, mp, 0);
            self.attend(layer, pos0, t, mp);
            self.gemm(&layer.o, a8, y, D, mp, 0);
            self.post_norm(t, mp, layer.attn_post_norm, layer.ffn_norm);
            self.ffn(&layer.gateup, &layer.down, t, mp);
            self.post_norm(t, mp, layer.ffn_post_norm, self.layers.get(li + 1).map_or(self.output_norm, |l| l.attn_norm));
            // A few layers per submission: a whole chunk at long context could near radv's ~2 s queue timeout.
            if mp > NT && li % 8 == 7 {
                self.cmd.end()?;
                self.cmd.submit_wait()?;
                self.cmd.begin(false)?;
            }
        }
        if let Some(d) = draft {
            self.feed(d, pos0, t, mp, self.parents);
        }
        if logits > 0 {
            self.head(t - logits, logits);
        }
        self.cmd.end()?;
        self.cmd.submit_wait()?;
        self.pos += t;
        self.tokens.extend_from_slice(toks);
        self.last_nt = t;
        Ok(())
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_with(tokens, &mut |_| true)
    }

    /// `progress` gets the tokens done after each chunk; false stops there (and returns no logits).
    pub fn prefill_with(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize) -> bool) -> Result<Vec<f32>> {
        ensure!(tokens.len() <= self.max_ctx - self.pos, "context full ({} tokens)", self.max_ctx);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut done = 0;
        for chunk in tokens.chunks(self.chunk) {
            done += chunk.len();
            self.run_chunk(chunk, (done == tokens.len()) as usize)?;
            if !progress(done) {
                return Ok(Vec::new());
            }
            // a place to go back to if a later prompt changes something after it
            if self.pos % SNAP_EVERY < chunk.len() && done < tokens.len() {
                self.save()?;
            }
        }
        Ok(self.row(0).to_vec())
    }

    /// Computes the logits after tokens `first..first + n` of the last prefill chunk (its hidden states stay in scratch
    /// until the next run); `row(i)` then has those after token `first + i`.
    pub fn chunk_logits(&mut self, first: usize, n: usize) -> Result<()> {
        ensure!(n <= NT && first + n <= self.last_nt, "no prefill rows {first}..{}", first + n);
        self.cmd.begin(false)?;
        self.head(first, n);
        self.cmd.end()?;
        self.cmd.submit_wait()
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        Ok(self.verify_view(&[token])?.to_vec())
    }

    /// Runs up to `NT` tokens at the cost of about one; `row(i)` then has the logits after token i.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!((1..=NT).contains(&tokens.len()), "Muse Glimmer verifies 1 to {NT} tokens per step");
        ensure!(self.pos + tokens.len() <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        self.run_chunk(tokens, tokens.len())
    }

    /// `verify` of a tree of drafts: token i follows token `parents[i]`, an earlier one (the first, the context);
    /// 16 at most. `accept` must come next.
    pub fn verify_tree(&mut self, tokens: &[u32], parents: &[usize]) -> Result<()> {
        assert!(parents.len() == tokens.len() && parents.len() <= 16 && parents.iter().enumerate().all(|(i, &p)| p < i.max(1)));
        self.parents = parents.iter().enumerate().fold(0, |m, (i, &p)| m | (p as u64) << (4 * i));
        let r = self.verify(tokens);
        if r.is_err() {
            self.parents = CHAIN;
        }
        r
    }

    /// Keeps the last step's tokens up to `node`, and drops those not on the way to it.
    pub fn accept(&mut self, mut node: usize) -> Result<()> {
        let parents = std::mem::replace(&mut self.parents, CHAIN);
        let (pos0, mut path) = (self.pos - self.last_nt, 1u32 << node);
        while node > 0 {
            node = if self.last_nt > 16 { node - 1 } else { (parents >> (4 * node)) as usize & 15 };
            path |= 1 << node;
        }
        let n = path.count_ones() as usize;
        let kept: Vec<u32> = (0..self.last_nt).filter(|i| path >> i & 1 == 1).map(|i| self.tokens[pos0 + i]).collect();
        if path as u64 != (1u64 << n) - 1 {
            self.cmd.begin(false)?;
            let gather = |kv, slots, stride| self.p.blocks.gather(kv, slots, stride, pos0, path).record(&self.cmd);
            for l in &self.layers {
                gather(l.kv_base, if l.local { RING } else { self.max_ctx }, self.stride);
            }
            if let Some(d) = &self.draft {
                (0..draft::LAYERS).for_each(|i| gather(d.ring(i), RING, draft::KV_STRIDE));
            }
            self.cmd.end()?;
            self.cmd.submit_wait()?;
        }
        self.rewind(self.last_nt - n);
        self.tokens[pos0..].copy_from_slice(&kept);
        Ok(())
    }

    /// The logits after the first of `tokens`.
    pub fn verify_view(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.verify(tokens)?;
        Ok(self.row(0))
    }

    pub fn add_image(&mut self, key: u64, start: usize, nx: usize, ny: usize, emb: Vec<f32>) -> Result<()> {
        convo::add_image(&mut self.images, D, (key, start, nx, ny), emb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rope_kv` against an f64 reference at small and very large positions (no model needed): RoPE angles
    /// reach `pos` radians, far past the range RDNA's sin/cos take directly.
    #[test]
    fn rope_kv_large_positions() -> Result<()> {
        let ctx = Arc::new(Context::new(false)?);
        let b = Blocks::new(&ctx, SHAPE)?;
        let cmd = Cmd::new(&ctx)?;
        let (t, base, eps) = (4usize, 10_000f32, 1e-6f32);
        let qkv_bytes = t * NQKV * 4;
        let kv_bytes = t * SHAPE.kv_stride(KV_F16);
        let buf = Buffer::new(&ctx, (qkv_bytes + kv_bytes + 2 * HD * 4) as u64, Mem::Readback)?;
        let (qn, kn) = (qkv_bytes + kv_bytes, qkv_bytes + kv_bytes + HD * 4);
        let qw: Vec<f32> = (0..HD).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        buf.write(qn, &qw);
        buf.write(kn, &vec![1f32; HD]);
        // a chain, and a tree of two branches from token 0
        for (pos0, parents, depth) in [3usize, 1_500, 70_000, 250_000].into_iter().flat_map(|p| [(p, CHAIN, [0, 1, 2, 3]), (p, 0x1000, [0, 1, 1, 2])]) {
            let x: Vec<f32> = (0..t * NQKV).map(|i| ((i * 2654435761) % 1000) as f32 / 500.0 - 1.0).collect();
            buf.write(0, &x);
            let norms = (buf.addr + qn as u64, buf.addr + kn as u64, eps);
            cmd.begin(false)?;
            b.rope_kv(buf.addr, norms, buf.addr + qkv_bytes as u64, KV_F16, Some(base), 0, pos0, t, parents).record(&cmd);
            cmd.host_barrier().end()?;
            cmd.submit_wait()?;
            let got_q = buf.read::<f32>(0, t * NQKV);
            let got_kv = buf.read::<u16>(qkv_bytes, kv_bytes / 2);
            // reference: RMS norm * w, then interleaved RoPE with angles in f64
            let want = |src: &[f32], w: &[f32], pos: usize| -> Vec<f64> {
                let ms = src.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / HD as f64;
                let r = 1.0 / (ms + eps as f64).sqrt();
                let mut y: Vec<f64> = src.iter().zip(w).map(|(v, g)| *v as f64 * r * *g as f64).collect();
                for i in 0..HD / 2 {
                    let a = pos as f64 * (base as f64).powf(-((2 * i) as f64) / HD as f64);
                    let (c, s) = (a.cos(), a.sin());
                    let (u, v) = (y[2 * i], y[2 * i + 1]);
                    y[2 * i] = u * c - v * s;
                    y[2 * i + 1] = u * s + v * c;
                }
                y
            };
            let mut worst = 0f64;
            for ti in 0..t {
                let row = &x[ti * NQKV..(ti + 1) * NQKV];
                for h in 0..NHEAD {
                    let w = want(&row[h * HD..(h + 1) * HD], &qw, pos0 + depth[ti]);
                    for d in 0..HD {
                        worst = worst.max((got_q[ti * NQKV + h * HD + d] as f64 - w[d]).abs());
                    }
                }
                for h in 0..NKV {
                    let w = want(&row[HQ + h * HD..HQ + (h + 1) * HD], &[1f32; HD], pos0 + depth[ti]);
                    for d in 0..HD {
                        let g = f16_to_f32(got_kv[ti * 4 * HD + h * HD + d]) as f64;
                        worst = worst.max((g - w[d]).abs());
                    }
                }
            }
            eprintln!("pos {pos0}: max abs error {worst:.2e}");
            // f32 angles carry ~pos * 2^-24 rad of rounding; values are O(1)
            let tol = 1e-2 + (pos0 + t) as f64 * 2e-7;
            assert!(worst < tol, "RoPE at pos {pos0}: max abs error {worst:.3e} > {tol:.1e}");
        }
        Ok(())
    }

    /// `gather` on a ring that wraps inside the tree (no model needed).
    #[test]
    fn gather_moves_path() -> Result<()> {
        let ctx = Arc::new(Context::new(false)?);
        let b = Blocks::new(&ctx, SHAPE)?;
        let cmd = Cmd::new(&ctx)?;
        let (ring, words, pos0) = (40usize, 320usize, 70usize);
        let buf = Buffer::new(&ctx, (ring * words * 4) as u64, Mem::Readback)?;
        let old: Vec<u32> = (0..(ring * words) as u32).collect();
        for path in [0b10101011u32, 0b1000_0000_0000_0001, 0xFFFF, 0b1110_1101] {
            buf.write(0, &old);
            cmd.begin(false)?;
            b.gather(buf.addr, ring, words * 4, pos0, path).record(&cmd);
            cmd.host_barrier().end()?;
            cmd.submit_wait()?;
            let mut want = old.clone();
            for (to, from) in (0..16).filter(|i| path >> i & 1 == 1).enumerate() {
                let (to, from) = ((pos0 + to) % ring * words, (pos0 + from) % ring * words);
                want[to..to + words].copy_from_slice(&old[from..from + words]);
            }
            assert!(buf.read::<u32>(0, ring * words) == want, "path {path:b}");
        }
        Ok(())
    }

    fn f16_to_f32(h: u16) -> f32 {
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
        let v = if e == 0 { m as f32 * 2f32.powi(-24) } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15) };
        if s == 1 { -v } else { v }
    }
}

