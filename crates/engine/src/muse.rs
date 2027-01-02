//! Muse Glimmer 1.5 (`muse-glimmer`) text engine on the GPU.
//!
//! Dense 52-layer GQA transformer. The weights are repacked from Q4_K to the INT4 scheme they were trained in (see
//! `pack`; token embeddings stay on the host). Linears are int8 GEMMs (`lin`), decode and
//! verifying the drafts of `draft` up to 16 tokens at once. The 39 local layers keep a ring KV cache of the 2048
//! window plus slack for dropped drafts, the 13 global layers a full-context cache; K/V may be f16, q8 (per-32 f32
//! scale) or q4 (per-32 f16 scale/offset); the global ones' may
//! also be half of that (`half`). The kernels around the linears are `blocks`'. The math is `cpu_ref::muse`'s.

mod cache;
pub mod draft;
mod half;
mod stage;
pub mod vision;

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use model::ggml::{GgmlType, row};
use model::muse::{Drafter, POST_NORM_EPS, Weights};
use vk::{Buffer, Cmd, Context, Mem, Pipeline, PipelineOptions, Push, SparseBuffer};

pub use super::blocks::{CHAIN, Tree};
use super::blocks::{A8, Blocks, HALF_ROW, HD, KV_F16, KV_Q4, KV_Q8, Keys, SCANNED, Shape, Step};
use super::convo::{self, Image, image_row};
use super::lin::{FEW, HALF, Input, Kernels, Lin, scale_bytes};
use super::pack::Packer;
use super::vit::Vit;
use cache::{Parked, Snap};
use draft::Draft;
use stage::Stage;

const D: usize = 6656;
const NHEAD: usize = 32;
const NKV: usize = 2;
const NFF: usize = 19968;
const SHAPE: Shape = Shape { d: D, heads: NHEAD, kv_heads: NKV, ff: NFF, gated: true, ring: RING, qk_norm: true };
const HQ: usize = SHAPE.hq(); // 4096
const NQKV: usize = SHAPE.qkv(); // 8704: q | k | v | gate
const N_GU: usize = 2 * NFF; // 39936
const WAVE: u32 = 32;
/// The most tokens a decode step can verify in one session, and in all.
pub const NT: usize = 32;
pub const ROWS: usize = FEW;
/// Slots of a local layer's KV ring: the window, and the tokens a dropped draft may have overwritten.
const RING: usize = 2048 + 64;
/// Prefill snapshots about every this many tokens.
const SNAP_EVERY: usize = 16384;
/// Granularity in which a global layer's KV cache takes VRAM. What does not fit goes to system RAM, page by page.
const KV_PAGE: u64 = 2 << 20;
/// Key-range splits of prefill attention in global layers: 2 KV heads x 64 token blocks x 3 is a multiple of ~7 x 56 CUs.
const SPLITS: usize = 3;
/// ... and at most per session in a decode step of up to 16 tokens, one token block per KV head: 2 x 28 workgroups are two for each of
/// the 28 WGPs, whose shared memory holds no more.
const MAX_SPLITS: usize = 28;
/// The most positions a session can have: those steps' attention lists at most 1024 tiles of 64 for each split (fattn.glsl MOST).
pub const MOST_KEYS: usize = 1024 * MAX_SPLITS * 64;
/// From this context on, a decode step's attention in global layers takes two dispatches (`Step`).
const FAR: usize = 8192;
/// Splits of those steps for the newest positions, which a half-size cache leaves to a ring.
const HOT_SPLITS: usize = 4;
/// Steps that a scan serves. With 4, attention misses what a new token looks up: 15% worse perplexity in recall.
const SCAN_EVERY: usize = 2;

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
    /// Its place among the local or the global layers.
    kv: usize,
}

/// A conversation: its caches, and where it is.
struct Session {
    /// The local layers' KV rings, with a half-size cache also the global layers', then the drafter's.
    rings: Buffer,
    /// The K of every global layer, then the V of each: caches whose memory grows with the context.
    global: Vec<SparseBuffer>,
    /// The prompt cache (`cache`): snapshots by position.
    snaps: Vec<Snap>,
    pos: usize,
    /// The first position not in the half-size cache, if there is one (`half`).
    cold: usize,
    tokens: Vec<u32>,
    images: Vec<Image>,
    /// Its rows in the last step (first, count), and their tree.
    rows: (usize, usize),
    parents: Tree,
    drafted: draft::Drafted,
    /// What the last scan of the global layers' keys found, one layer after the other, and what it is good for.
    mass: Buffer,
    scan: Option<Scan>,
    /// When it last ran, in steps of the engine.
    used: u64,
}

impl Session {
    /// `n_global` global layers; `rings`: bytes of its rings; `mem`: where they are.
    fn new(ctx: &Arc<Context>, n_global: usize, max_ctx: usize, stride: usize, rings: u64, mem: Mem) -> Result<Self> {
        Ok(Self {
            rings: Buffer::new(ctx, rings, mem)?,
            global: (0..2 * n_global).map(|_| SparseBuffer::new(ctx, (max_ctx * stride / 2) as u64, KV_PAGE)).collect::<Result<_>>()?,
            snaps: Vec::new(),
            pos: 0,
            cold: 0,
            tokens: Vec::new(),
            images: Vec::new(),
            rows: (0, 1),
            parents: CHAIN,
            drafted: Default::default(),
            mass: Buffer::new(ctx, n_global as u64 * mass_bytes(max_ctx), mem)?,
            scan: None,
            used: 0,
        })
    }
}

/// A scan of the keys (`Step::Scan`) serves its own step and those after it.
#[derive(Clone, Copy)]
struct Scan {
    /// The first position that it did not see.
    seen: usize,
    /// The scanned token that stands for each of the last step's.
    reps: [u8; NT],
    /// The one for the token the next step begins with.
    next: u8,
    steps: usize,
}

impl Scan {
    fn bits(&self) -> u64 {
        self.reps.iter().enumerate().fold(0, |b, (i, &r)| b | (r as u64) << (2 * i))
    }
}

/// What a session runs in a step. `parents`: the tokens' tree.
#[derive(Clone, Copy)]
pub struct Part<'a> {
    pub session: usize,
    pub toks: &'a [u32],
    pub parents: Tree,
}

/// A `Part`'s rows in the step's: from `r0` on, `t` of them, at position `pos0`.
#[derive(Clone, Copy)]
struct Span {
    session: usize,
    r0: usize,
    t: usize,
    pos0: usize,
    /// How many positions the global caches have in this step.
    kept: usize,
    parents: Tree,
    /// Its attention leaves nothing out.
    exact: bool,
    /// Its attention is split as in a step of few rows.
    few: bool,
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
    as8: u64,    // f32 [D / 256][mp], its scales, then its sums
    ff: u64,     // int8 [mp][NFF], the FFN down input
    ffs: u64,    // f32 [NFF / 256][mp], its scales, then its sums
    y: u64,      // gate_up (f16), or f32: qkv and the attention partials
    kv_tmp: u64, // the chunk's K/V before they enter a ring
    feat: u64,   // with a drafter, f32 [mp][D]: its context features; while it runs, its convolutions' dynamic part
}

/// `y` holds the qkv rows, the attention partials and their (max, sum), or the gate_up rows (f16).
fn y_bytes(mp: usize) -> usize {
    let attn = |mp: usize, splits: usize| mp * NQKV * 4 + splits * mp * (HQ + 2 * NHEAD) * 4 + 4096;
    // a step of a chunk may have `ROWS` rows with the most splits
    (attn(mp, SPLITS) + ROWS * (MAX_SPLITS - SPLITS) * (HQ + 2 * NHEAD) * 4).max(mp * N_GU * 2)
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
            as8: al(scale_bytes(D, mp)),
            ff: al(mp * NFF),
            ffs: al(scale_bytes(NFF, mp)),
            y: al(y_bytes(mp)),
            kv_tmp: al((mp * SHAPE.kv_stride(fmt)).max(ROWS * draft::KV_STRIDE)),
            feat: if draft { al(mp * D * 4) } else { 0 },
        };
        (s, off)
    }
}

/// A layer's part of `Session.mass`.
fn mass_bytes(max_ctx: usize) -> u64 {
    SHAPE.mass(MAX_SPLITS, max_ctx).next_multiple_of(256)
}

fn softcap(c: &model::muse::Config, v: f32) -> f32 {
    c.softcap * (v * c.logit_scale / c.softcap).tanh()
}


/// Submits what `cmd` has, so that the GPU begins while the rest is recorded: in `other`, which takes its place.
fn go(cmd: &mut Cmd, other: &mut Cmd) -> Result<()> {
    cmd.end()?;
    cmd.submit()?;
    std::mem::swap(cmd, other);
    cmd.wait()?;
    cmd.begin(false)?;
    Ok(())
}

pub struct Engine {
    ctx: Arc<Context>,
    w: Weights,
    _weights: Buffer,
    /// As many as were needed at once so far, up to `most`.
    sessions: Vec<Session>,
    most: usize,
    /// Tokens the sessions may hold, what they share counted once (`make_way`).
    pool: usize,
    /// Decode steps of a session whose context is all in VRAM use all of it, instead of the part that matters. For one that
    /// decodes alone: with several, that takes too long.
    pub exact: bool,
    /// Steps leave the hidden states of all their rows, for `chunk_logits`, not only of those with logits.
    pub all_rows: bool,
    /// The session that all methods but `run` and `draft_all` are about.
    cur: usize,
    steps: u64,
    /// Accepted paths of draft trees whose K/V rows are yet to move (session, position, path): `begin` does it.
    moves: Vec<(usize, usize, u32)>,
    stage: Stage,
    /// Conversations in host memory, the most recent last.
    parked: Vec<Parked>,
    /// Grows to `vision::SCRATCH_BYTES` with the first image.
    scratch: SparseBuffer,
    embed_host: Buffer,
    logits: Buffer,
    cmd: Cmd,
    /// The step's first commands, which run while the others are recorded (`go`).
    head_start: Cmd,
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
    capped: u64,
    pub n_layers: usize,
    max_ctx: usize,
    kv_fmt: u32,
    /// Bytes of a position's K/V in a ring, and in a global cache.
    ring_stride: usize,
    stride: usize,
    /// The parameters of the half-size cache, and the slots of the global layers' rings.
    half: Option<(Buffer, usize)>,
    pub chunk: usize,
    pub vocab_size: usize,
    scratch_base: u64,
}

impl Engine {
    /// `drafter`: a DFlash-2 GGUF for speculative decoding (`draft`)
    pub fn load_with(path: impl AsRef<Path>, max_ctx: usize, drafter: Option<&Path>, kv: &str) -> Result<Self> {
        Self::load_sessions(path, max_ctx, drafter, kv, 1, max_ctx)
    }

    /// ... that can have `n` sessions of up to `max_ctx` tokens, one now, more by `add_session`. `pool`: tokens in all of them.
    pub fn load_sessions(path: impl AsRef<Path>, max_ctx: usize, drafter: Option<&Path>, kv: &str, n: usize, pool: usize) -> Result<Self> {
        ensure!(max_ctx >= 1, "context must be positive");
        ensure!(max_ctx <= MOST_KEYS, "Muse takes at most {MOST_KEYS} tokens in a conversation, not {max_ctx}");
        let kv_fmt = match kv {
            "f16" => KV_F16,
            "q8" => KV_Q8,
            "q4r" | "q4" | "q2r" => KV_Q4,
            v => bail!("KV format {v}: use f16, q8, q4r or q2r"),
        };
        let w = Weights::load(path)?;
        let c = w.cfg.clone();
        ensure!(c.n_embd == D && c.n_layer == 52 && c.n_head == NHEAD && c.n_head_kv == NKV && c.head_dim == HD, "unexpected Muse Glimmer shape");
        ensure!(c.n_ff == NFF && c.n_rot == HD, "unexpected Muse Glimmer FFN/RoPE shape");
        let ctx = Arc::new(Context::new(false)?);

        // Pack all text weights except token_embd (kept on host) into VRAM.
        let mut pk = Packer::new();
        let mut layers: Vec<LayerA> = Vec::new();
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
                kv: layers.iter().filter(|l| l.local == c.local[i]).count(),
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
        let (draft_weights, draft) = match drafter {
            Some(p) => Draft::load(&ctx, &Drafter::load(p, &c)?).with_context(|| format!("{}", p.display())).map(|(b, d)| (Some(b), Some(d)))?,
            None => (None, None),
        };

        // KV cache: per local layer a ring, per global layer `max_ctx` positions.
        ensure!(c.sliding_window + NT <= RING, "unexpected sliding window {}", c.sliding_window);
        let ring_stride = SHAPE.kv_stride(kv_fmt);
        let stride = if kv == "q2r" { SHAPE.half_stride() } else { ring_stride };
        let n_local = layers.iter().filter(|l| l.local).count() as u64;
        let n_global = layers.len() as u64 - n_local;
        // 1024 tokens per chunk amortizes per-layer submits and attention workgroups while fitting VRAM at 262k;
        // prefill submits a few layers at a time so no submission runs long enough to trip radv's ~2 s queue timeout.
        let chunk = std::env::var("MUSE_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024);
        ensure!(chunk >= 2, "MUSE_CHUNK must be at least 2");
        let half = if kv == "q2r" { Some((half::upload(&ctx, n_global as usize)?, half::slots(chunk.max(NT)))) } else { None };
        let slots = n_local * RING as u64 + half.as_ref().map_or(0, |h| n_global * h.1 as u64);
        let local_bytes = slots * ring_stride as u64 + if draft.is_some() { draft::KV_BYTES as u64 } else { 0 };
        let global_bytes = 2 * n_global * (max_ctx * stride / 2).next_multiple_of(KV_PAGE as usize) as u64;
        let session = Session::new(&ctx, n_global as usize, max_ctx, stride, local_bytes, Mem::Device)?;

        let (_, text_scratch) = Scratch::new(0, chunk, kv_fmt, draft.is_some());
        let mut scratch_buf = SparseBuffer::new(&ctx, text_scratch.max(vision::SCRATCH_BYTES as u64), 2 << 20)?;
        scratch_buf.ensure_resident(text_scratch)?;
        let sb = scratch_buf.addr;
        let (s, _) = Scratch::new(sb, chunk, kv_fmt, draft.is_some());
        let embed_host = Buffer::new(&ctx, (4 * D * chunk.max(ROWS)) as u64, Mem::Upload)?;
        let vocab = w.output.rows();
        let logits = Buffer::new(&ctx, (4 * ROWS * (head.n() + draft::RANK)) as u64, Mem::Readback)?;
        let p = build_pipes(&ctx)?;
        let (cmd, head_start) = (Cmd::new(&ctx)?, Cmd::new(&ctx)?);
        let mut stage = Stage::new(&ctx, n_global as usize, global_bytes / 2)?;
        stage.grow(&ctx)?;
        stage.check(pool as u64 * global_bytes / max_ctx as u64);

        eprintln!(
            "  muse      {} layers ({} local, {} global), {} KV, chunk {}, weights {:.2} GiB, KV up to {:.2} GiB per conversation",
            c.n_layer, n_local, n_global,
            if kv == "q4r" { "q4" } else { kv },
            chunk, total as f64 / (1<<30) as f64, (local_bytes + global_bytes) as f64 / (1<<30) as f64,
        );
        let e = Self {
            ctx: ctx.clone(),
            w,
            _weights: weights_buf,
            sessions: vec![session],
            most: n,
            pool,
            exact: false,
            all_rows: false,
            cur: 0,
            steps: 0,
            moves: Vec::new(),
            stage,
            parked: Vec::new(),
            scratch: scratch_buf,
            embed_host,
            logits,
            cmd,
            head_start,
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
            kv_fmt,
            ring_stride,
            stride,
            half,
            chunk,
            vocab_size: vocab,
            scratch_base: sb,
        };
        e.w.gguf.release_except(&[e.w.tok_embd.data]);
        Ok(e)
    }

    fn on(&self) -> &Session {
        &self.sessions[self.cur]
    }

    fn on_mut(&mut self) -> &mut Session {
        &mut self.sessions[self.cur]
    }

    pub fn sessions(&self) -> usize {
        self.sessions.len()
    }

    pub fn current(&self) -> usize {
        self.cur
    }

    /// Makes session `i` the current one.
    pub fn select(&mut self, i: usize) {
        assert!(i < self.sessions.len());
        self.cur = i;
    }

    pub fn reset(&mut self) -> Result<()> {
        self.stage.settle()?;
        let s = self.on_mut();
        (s.pos, s.cold) = (0, 0);
        s.scan = None;
        s.snaps.clear();
        s.tokens.clear();
        s.images.clear();
        s.global.iter_mut().try_for_each(|b| b.trim(0))
    }

    pub fn tokens(&self) -> &[u32] {
        &self.on().tokens
    }

    pub fn pool(&self) -> usize {
        self.pool
    }

    /// Tokens that the session has room for.
    pub fn room(&self) -> usize {
        self.max_ctx - self.on().pos
    }

    /// Where a layer keeps a session's K, its V, and the bytes between two positions' in either.
    fn kv_base(&self, session: usize, l: &LayerA) -> (u64, u64, usize) {
        let s = &self.sessions[session];
        if l.local {
            return self.p.blocks.joint(s.rings.addr + (l.kv * RING * self.ring_stride) as u64, self.kv_fmt);
        }
        (s.global[l.kv].addr, s.global[l.kv + s.global.len() / 2].addr, self.stride / 2)
    }

    /// Where a global layer keeps the session's newest K/V, in how many slots, if older ones are in a half-size cache.
    fn hot_ring(&self, session: usize, l: &LayerA) -> Option<(u64, usize)> {
        let &(_, slots) = self.half.as_ref().filter(|_| !l.local)?;
        let before = (self.n_layers - self.stage.layers()) * RING + l.kv * slots;
        Some((self.sessions[session].rings.addr + (before * self.ring_stride) as u64, slots))
    }

    /// How many of session `i`'s positions are in the global caches.
    fn kept(&self, i: usize) -> usize {
        let s = &self.sessions[i];
        if self.half.is_some() { s.cold } else { s.pos }
    }

    /// The K/V ring of the drafter's layer `i`.
    fn draft_ring(&self, session: usize, i: usize) -> u64 {
        let r = &self.sessions[session].rings;
        r.addr + r.size - (draft::KV_BYTES - i * RING * draft::KV_STRIDE) as u64
    }

    /// Starts recording, first of all the moves that `accept` left.
    fn begin(&mut self) -> Result<()> {
        self.cmd.begin(false)?;
        if self.moves.is_empty() {
            return Ok(());
        }
        for (i, pos0, path) in std::mem::take(&mut self.moves) {
            let gather = |kv, slots, stride| self.p.blocks.gather(kv, slots, stride, pos0, path).push(&self.cmd);
            for l in &self.layers {
                let (k, v, stride) = self.kv_base(i, l);
                if l.local {
                    gather(k, RING, stride);
                } else if let Some((ring, slots)) = self.hot_ring(i, l) {
                    gather(ring, slots, self.ring_stride);
                } else {
                    gather(k, self.max_ctx, stride);
                    gather(v, self.max_ctx, stride);
                }
            }
            if self.draft.is_some() {
                (0..draft::LAYERS).for_each(|l| gather(self.draft_ring(i, l), RING, draft::KV_STRIDE));
            }
        }
        self.cmd.transfer_barrier();
        Ok(())
    }

    pub fn has_drafter(&self) -> bool {
        self.draft.is_some()
    }

    /// Drops the last `n` tokens: at most `RING - 2048` once the rings have wrapped, as the dropped positions
    /// overwrote that many older ones.
    pub fn rewind(&mut self, n: usize) {
        let window = self.w.cfg.sliding_window;
        let s = self.on_mut();
        assert!(n <= RING - window || s.pos <= RING, "Muse rewind of {n} tokens at position {}", s.pos);
        if n > 0 {
            s.pos -= n;
            // its ring still has them: what is where depends on the position alone
            s.cold = s.cold.min(half::cold(s.pos));
            s.scan = None;
            s.snaps.retain(|x| x.at <= s.pos);
            s.tokens.truncate(s.pos);
            s.images.retain(|im| im.end() <= s.pos);
        }
    }

    /// Embeddings of a session's `toks` at `pos0`, images included, to the staging rows from `r0` on.
    fn prepare_embeddings(&self, session: usize, toks: &[u32], pos0: usize, r0: usize) -> Result<()> {
        for &t in toks {
            ensure!((t as usize) < self.vocab, "token {t} out of range");
        }
        ensure!(self.sessions[session].images.iter().all(|im| im.end() <= pos0 || im.start >= pos0 + toks.len() || !im.emb.is_empty()), "an image's embeddings are gone");
        assert!(!self.embed_host.ptr().is_null());
        let out = unsafe { std::slice::from_raw_parts_mut((self.embed_host.ptr() as *mut f32).add(r0 * D), toks.len() * D) };
        use rayon::prelude::*;
        out.par_chunks_mut(D).enumerate().for_each(|(i, row_out)| {
            let pos = pos0 + i;
            if let Some(emb) = image_row(&self.sessions[session].images, D, pos) {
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
    fn prepare_embed_rows(&self, toks: &[u32], r0: usize) -> Result<()> {
        for &t in toks {
            ensure!((t as usize) < self.vocab, "token {t} out of range");
        }
        let rb = self.w.tok_embd.ty.row_bytes(D);
        let n = toks.len() * rb;
        assert!(r0 * rb + n <= self.embed_host.size as usize);
        let dst = unsafe { std::slice::from_raw_parts_mut(self.embed_host.ptr().add(r0 * rb), n) };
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

    /// A session's `row(i)` before `cap`, if `row(i)` was not called.
    pub fn raw_row(&self, session: usize, i: usize) -> &[f32] {
        let i = self.sessions[session].rows.0 + i;
        assert!(i < ROWS && self.capped >> i & 1 == 0);
        // SAFETY: the GPU finished writing the readback buffer, and only `&mut self` changes it.
        unsafe { std::slice::from_raw_parts((self.logits.ptr() as *const f32).add(i * self.head.n()), self.vocab) }
    }

    /// The scale and soft cap a logit goes through.
    pub fn cap(&self, v: f32) -> f32 {
        softcap(&self.w.cfg, v)
    }

    /// Row `i` of the last step's logits (`verify`: after token `i`; else the only one, 0).
    pub fn row(&mut self, i: usize) -> &[f32] {
        let i = self.on().rows.0 + i;
        assert!(i < ROWS);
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

    /// The end of a sublayer: x += norm(y) * post, for the rows of `x` from `first` on, then the next GEMM input from them with
    /// norm weights `next`.
    fn post_norm(&self, first: usize, rows: usize, mp: usize, post: u64, next: u64) {
        let s = &self.s;
        self.p.blocks.post_norm(s.x + (first * D * 4) as u64, s.y, (post, POST_NORM_EPS), (next, self.w.cfg.eps), (s.a8, s.as8), self.ablate, rows, mp).record(&self.cmd);
    }

    /// The FFN of the GEMM input in `a8`, to `y`.
    fn ffn(&self, gateup: &Lin, down: &Lin, rows: usize, mp: usize) {
        let s = &self.s;
        self.gemm(gateup, (s.a8, s.as8), s.y, N_GU, mp, HALF);
        self.p.blocks.glu(s.y, (s.ff, s.ffs), rows, mp).record(&self.cmd);
        self.gemm(down, (s.ff, s.ffs), s.y, D, mp, 0);
    }

    /// Attention of the qkv rows in `y` -> gated `a8`; their K/V enter the layer's caches. The sessions go side by side.
    fn attend(&self, layer: &LayerA, spans: &[Span], mp: usize) {
        let (b, s, c, cmd) = (&self.p.blocks, &self.s, &self.w.cfg, &self.cmd);
        let y = |x: &Span| s.y + (x.r0 * NQKV * 4) as u64;
        // `rope_kv`'s for `Keys::Half`: the FFN's memory is free
        let turned = |x: &Span| s.ff + (x.r0 * HALF_ROW * 4) as u64;
        let params = self.half.as_ref().filter(|_| !layer.local).map(|h| half::params(&h.0, layer.kv));
        let new = |x: &Span| {
            if layer.local {
                return b.joint(s.kv_tmp + (x.r0 * self.ring_stride) as u64, self.kv_fmt);
            }
            let (k, v, stride) = self.kv_base(x.session, layer);
            (k + (x.pos0 * stride) as u64, v + (x.pos0 * stride) as u64, stride)
        };
        for x in spans {
            let (to, slots) = self.hot_ring(x.session, layer).map_or_else(|| (new(x), 0), |(ring, slots)| (b.joint(ring, self.kv_fmt), slots));
            let half = params.filter(|_| x.kept > 0).map(|p| (p, turned(x)));
            b.rope_kv(y(x), (layer.q_norm, layer.k_norm, c.eps), to, self.kv_fmt, layer.local.then_some(c.rope_base), slots, x.pos0, x.t, x.parents, half).push(cmd);
        }
        cmd.barrier();
        let mut part = s.y + (mp * NQKV * 4) as u64;
        let mut spots = Vec::with_capacity(spans.len());
        for x in spans {
            let keys = if layer.local { (x.pos0 + x.t).min(c.sliding_window) } else { x.pos0 + x.t };
            // regardless of the other sessions: a session's results do not depend on them
            let splits = if x.few { keys.div_ceil(256).min(if layer.local { MAX_SPLITS / 4 } else { MAX_SPLITS }) } else if layer.local { 1 } else { SPLITS };
            // a scan of this step, or of one before
            let ses = &self.sessions[x.session];
            let scan = ses.scan.filter(|_| !layer.local).map(|c| (ses.mass.addr + layer.kv as u64 * mass_bytes(self.max_ctx), c));
            // the first splits are for the global cache, the others for a ring next to it
            let cold = match x.kept {
                _ if params.is_none() => splits,
                0 => 0,
                _ if scan.is_some() => splits - HOT_SPLITS,
                n => splits - (splits * (keys - n)).div_ceil(keys).min(splits - 1),
            };
            spots.push((part, splits, cold, scan));
            part = b.parts(part, splits, x.t).1.next_multiple_of(256);
        }
        let attend = |x: &Span, keys: &Keys, part, splits, step| {
            let t = if let Step::Scan(_) = step { x.t.min(SCANNED) } else { x.t };
            let (q, pos0) = if let Keys::Half { .. } = keys { (turned(x), x.kept) } else { (y(x), x.pos0) };
            b.attend(q, keys, self.kv_fmt, part, splits, step, pos0, t, x.parents).push(cmd)
        };
        let all = |k: &Keys| match *k { Keys::All { at, from, staged, values } if params.is_some() => Keys::Half { at, from, staged, values }, k => k };
        let newest = |x: &Span, (part, ml): (u64, u64), splits: usize, cold: usize, step| {
            if let Some((at, slots)) = self.hot_ring(x.session, layer) {
                let rows = (cold * x.t) as u64;
                attend(x, &Keys::Ring { at, slots, from: x.kept }, (part + rows * (HQ * 4) as u64, ml + rows * (NHEAD * 8) as u64), splits - cold, step);
            }
        };
        for (x, &(part, splits, cold, scan)) in spans.iter().zip(&spots) {
            let out = (part, b.parts(part, splits, x.t).0);
            if scan.is_none() {
                newest(x, out, splits, cold, if x.exact { Step::Exact } else { Step::All });
            }
            if cold == 0 || scan.is_some_and(|(_, c)| c.steps > 0) {
                continue;
            }
            let (at, values, stride) = self.kv_base(x.session, layer);
            let step = scan.map_or(if x.exact { Step::Exact } else { Step::All }, |(mass, _)| Step::Scan(mass));
            if layer.local {
                attend(x, &Keys::Window { new: new(x).0, ring: at, window: c.sliding_window }, out, splits, step);
            } else {
                self.stage.read(cmd, x.session, layer.kv, (at, values), stride, |keys| attend(x, &all(keys), out, cold, step));
            }
        }
        if spots.iter().any(|s| s.3.is_some()) {
            cmd.barrier();
        }
        for (x, &(part, splits, cold, scan)) in spans.iter().zip(&spots) {
            if let Some((mass, scan)) = scan {
                let out = (part, b.parts(part, splits, x.t).0);
                newest(x, out, splits, cold, Step::Exact);
                // few tiles: read where they are
                let (at, values, _) = self.kv_base(x.session, layer);
                attend(x, &all(&Keys::All { at, from: 0, staged: [(0, 0); 2], values }), out, cold, Step::Pick(mass, scan.bits(), scan.seen));
            }
        }
        assert!(part <= s.kv_tmp);
        cmd.barrier();
        for (i, (x, (part, splits, cold, _))) in spans.iter().zip(spots).enumerate() {
            let rows = if i + 1 < spans.len() { x.t } else { mp - x.r0 }; // the last also clears the padding
            b.merge(y(x), part, splits, (s.a8 + (x.r0 * HQ) as u64, s.as8 + 4 * x.r0 as u64), x.t, mp, rows, params.map_or((0, 0), |p| (cold, p))).push(cmd);
            if layer.local {
                b.commit(new(x).0, self.kv_base(x.session, layer).0, self.kv_fmt, x.pos0, x.t).push(cmd);
            }
        }
        cmd.barrier();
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

    /// Runs `toks` in the current session. `logits`: of how many rows, from the last back.
    fn run_chunk(&mut self, toks: &[u32], logits: usize) -> Result<()> {
        let parents = self.on().parents;
        self.run(&[Part { session: self.cur, toks, parents }], logits)
    }

    /// Runs each part's tokens at its session's position (a session is in one part at most): up to `chunk` in all. `logits`:
    /// of how many rows, up to `ROWS`, from the last back; `row` then has a session's.
    pub fn run(&mut self, parts: &[Part], logits: usize) -> Result<()> {
        let mut spans = Vec::with_capacity(parts.len());
        let mut rows = 0;
        for p in parts {
            let s = &mut self.sessions[p.session];
            let (pos0, t) = (s.pos, p.toks.len());
            ensure!(pos0 + t <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
            let kept = if self.half.is_some() { s.cold.max(half::cold(pos0)) } else { pos0 + t };
            spans.push(Span { session: p.session, r0: rows, t, pos0, kept, parents: p.parents, exact: false, few: false });
            rows += t;
        }
        spans.iter().try_for_each(|x| self.make_room(x.session, x.kept))?;
        let t = rows;
        assert!(t <= self.chunk.max(ROWS) && logits <= ROWS.min(t));
        for x in &mut spans {
            let s = &mut self.sessions[x.session];
            // in a step of many rows, those that want logits
            x.few = t <= ROWS || x.r0 >= t - logits && x.t <= NT;
            x.exact = self.exact && x.few && x.t <= NT && s.global[s.global.len() / 2].bound().1 >= (x.kept * self.stride / 2) as u64;
            if x.exact {
                s.scan = None;
                continue;
            }
            s.scan = s.scan.filter(|c| x.few && x.t <= NT && c.steps < SCAN_EVERY).map(|c| Scan { reps: [c.next; NT], ..c });
            if s.scan.is_none() && x.few && x.t <= NT && x.kept >= FAR {
                // the first tokens are the likeliest; the others go by the one before them
                let mut reps = [0; NT];
                (0..x.t).for_each(|i| reps[i] = if i < SCANNED { i as u8 } else { reps[x.parents.parent(i)] });
                s.scan = Some(Scan { seen: x.kept.min(x.pos0), reps, next: 0, steps: 0 });
            }
        }
        let mp = if t <= ROWS { t.next_multiple_of(16) } else { t.next_multiple_of(256) };
        let gpu_embed = spans.iter().all(|x| self.sessions[x.session].images.iter().all(|im| im.end() <= x.pos0 || im.start >= x.pos0 + x.t)) && self.w.tok_embd.ty == GgmlType::Q4K;
        for (p, x) in parts.iter().zip(&spans) {
            if gpu_embed {
                self.prepare_embed_rows(p.toks, x.r0)?;
            } else {
                self.prepare_embeddings(p.session, p.toks, x.pos0, x.r0)?;
            }
        }
        let sessions: Vec<usize> = spans.iter().map(|x| x.session).collect();
        self.staged(&sessions)?;
        self.begin()?;
        self.cmd.host_write_barrier();
        if let Some((params, _)) = &self.half {
            for x in spans.iter().filter(|x| x.kept > self.sessions[x.session].cold) {
                for l in self.layers.iter().filter(|l| !l.local) {
                    let (k, v, _) = self.kv_base(x.session, l);
                    self.p.blocks.halve(self.hot_ring(x.session, l).unwrap(), (k, v), half::params(params, l.kv), self.sessions[x.session].cold, x.kept).push(&self.cmd);
                }
            }
        }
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
            self.attend(layer, &spans, mp);
            // after the last attention only the rows that get logits matter
            let last = li + 1 == self.layers.len() && !self.all_rows && logits < t;
            if last && logits == 0 {
                break;
            }
            self.gemm(&layer.o, a8, y, D, mp, 0);
            self.post_norm(0, t, mp, layer.attn_post_norm, layer.ffn_norm);
            let (first, rows, mp) = if last { (t - logits, logits, logits.next_multiple_of(16)) } else { (0, t, mp) };
            if last {
                self.norm(rows, mp, x + (first * D * 4) as u64, Some((layer.ffn_norm, self.w.cfg.eps)), a8);
            }
            self.ffn(&layer.gateup, &layer.down, rows, mp);
            self.post_norm(first, rows, mp, layer.ffn_post_norm, self.layers.get(li + 1).map_or(self.output_norm, |l| l.attn_norm));
            if mp <= ROWS && li == 0 {
                go(&mut self.cmd, &mut self.head_start)?;
            }
            // A few layers per submission: a whole chunk at long context could near radv's ~2 s queue timeout.
            if mp > ROWS && li % 8 == 7 {
                self.cmd.end()?;
                self.cmd.submit()?;
                let globals = self.layers[..=li].iter().filter(|l| !l.local).count();
                self.stage.wait_for(&self.cmd, globals, &self.sessions, self.stride / 2)?;
                self.cmd.begin(false)?;
            }
        }
        if let Some(d) = draft {
            self.feed(d, &spans, t, mp);
        }
        if logits > 0 {
            self.head(t - logits, logits);
        }
        self.cmd.end()?;
        self.cmd.submit()?;
        self.stage.wait_for(&self.cmd, usize::MAX, &self.sessions, self.stride / 2)?;
        self.stage.spend();
        self.steps += 1;
        for (p, x) in parts.iter().zip(&spans) {
            let s = &mut self.sessions[p.session];
            s.pos += x.t;
            s.cold = if self.half.is_some() { x.kept } else { 0 };
            s.tokens.extend_from_slice(p.toks);
            // a long video's would take GBs
            s.images.iter_mut().filter(|im| im.end() <= s.pos).for_each(|im| im.emb = Arc::default());
            // rows without logits do not count
            s.rows = (x.r0.saturating_sub(t - logits), x.t);
            s.used = self.steps;
            if let Some(c) = &mut s.scan {
                (c.next, c.steps) = (c.reps[(x.t - 1).min(NT - 1)], c.steps + 1);
            }
        }
        Ok(())
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_with(tokens, &mut |_| true)
    }

    /// Whether a prompt whose last `n` tokens just ran should leave a snapshot, a place to go back to if a later one changes
    /// something after it.
    pub fn snap_due(&self, n: usize) -> bool {
        self.on().pos % SNAP_EVERY < n
    }

    /// `progress` gets the tokens done after each chunk; false stops there (and returns no logits).
    pub fn prefill_with(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize) -> bool) -> Result<Vec<f32>> {
        ensure!(tokens.len() <= self.room(), "context full ({} tokens)", self.max_ctx);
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
            if self.snap_due(chunk.len()) && done < tokens.len() {
                self.save()?;
            }
        }
        Ok(self.row(0).to_vec())
    }

    /// Computes the logits after tokens `first..first + n` of the last prefill chunk (its hidden states stay in scratch
    /// until the next run); `row(i)` then has those after token `first + i`.
    pub fn chunk_logits(&mut self, first: usize, n: usize) -> Result<()> {
        ensure!(self.all_rows && n <= NT && first + n <= self.on().rows.1, "no prefill rows {first}..{}", first + n);
        self.begin()?;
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
        self.run_chunk(tokens, tokens.len())
    }

    /// `verify` of a tree of drafts: token i follows token `parents[i]`, an earlier one (the first, the context).
    /// `accept` must come next.
    pub fn verify_tree(&mut self, tokens: &[u32], parents: &[usize]) -> Result<()> {
        assert!(parents.len() == tokens.len());
        self.on_mut().parents = Tree::new(parents);
        let r = self.verify(tokens);
        if r.is_err() {
            self.on_mut().parents = CHAIN;
        }
        r
    }

    /// Runs parts of up to `NT` tokens each, `ROWS` in all: `verify` for several
    /// sessions at the cost of about one. `accept` must come next for each.
    pub fn verify_all(&mut self, parts: &[Part]) -> Result<()> {
        self.verify_with(&[], parts)
    }

    /// `verify_all`, and in the same step `prompts` of other sessions, without logits: `chunk` tokens in all.
    pub fn verify_with(&mut self, prompts: &[Part], parts: &[Part]) -> Result<()> {
        ensure!(parts.iter().all(|p| (1..=NT).contains(&p.toks.len())), "Muse Glimmer verifies 1 to {NT} tokens per session");
        self.run(&[prompts, parts].concat(), parts.iter().map(|p| p.toks.len()).sum())?;
        parts.iter().for_each(|p| self.sessions[p.session].parents = p.parents);
        Ok(())
    }

    /// Keeps the last step's tokens up to `node`, and drops those not on the way to it.
    pub fn accept(&mut self, mut node: usize) -> Result<()> {
        let cur = self.cur;
        let s = self.on_mut();
        let parents = std::mem::replace(&mut s.parents, CHAIN);
        let last = s.rows.1;
        let scan = s.scan.map(|c| Scan { next: c.reps[node], ..c });
        let (pos0, mut path) = (s.pos - last, 1u32 << node);
        while node > 0 {
            node = parents.parent(node);
            path |= 1 << node;
        }
        let n = path.count_ones() as usize;
        let kept: Vec<u32> = (0..last).filter(|i| path >> i & 1 == 1).map(|i| s.tokens[pos0 + i]).collect();
        if path as u64 != (1u64 << n) - 1 {
            self.moves.push((cur, pos0, path));
        }
        self.rewind(last - n);
        self.on_mut().scan = scan;
        self.on_mut().tokens[pos0..].copy_from_slice(&kept);
        Ok(())
    }

    /// The logits after the first of `tokens`.
    pub fn verify_view(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.verify(tokens)?;
        Ok(self.row(0))
    }

    /// Whether the image at `start` has its embeddings: `run` drops them once it is past it, but a prompt may go on inside.
    pub fn has_image(&self, start: usize) -> bool {
        self.on().images.iter().any(|im| im.start == start && !im.emb.is_empty())
    }

    /// Adds an image behind the others, or its embeddings again.
    pub fn add_image(&mut self, key: u64, start: usize, nx: usize, ny: usize, emb: Vec<f32>) -> Result<()> {
        if let Some(im) = self.on_mut().images.iter_mut().find(|im| (im.key, im.start, im.nx * im.ny * D) == (key, start, emb.len())) {
            im.emb = Arc::new(emb);
            return Ok(());
        }
        convo::add_image(&mut self.on_mut().images, D, (key, start, nx, ny), emb)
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
        for (pos0, parents, depth) in [3usize, 1_500, 70_000, 250_000, 600_000, (1 << 20) - 4].into_iter().flat_map(|p| [(p, CHAIN, [0, 1, 2, 3]), (p, Tree::new(&[0, 0, 0, 1]), [0, 1, 1, 2])]) {
            let x: Vec<f32> = (0..t * NQKV).map(|i| ((i * 2654435761) % 1000) as f32 / 500.0 - 1.0).collect();
            buf.write(0, &x);
            let norms = (buf.addr + qn as u64, buf.addr + kn as u64, eps);
            cmd.begin(false)?;
            b.rope_kv(buf.addr, norms, b.joint(buf.addr + qkv_bytes as u64, KV_F16), KV_F16, Some(base), 0, pos0, t, parents, None).record(&cmd);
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

