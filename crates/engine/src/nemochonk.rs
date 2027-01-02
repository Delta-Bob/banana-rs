//! NemoChonk Nano (`nemochonk`) on the GPU: 40 layers of gated delta nets (32) and sparse attention (8) on 3 residual streams,
//! 28 of them with 512 experts, most of which stay in RAM (`experts`).
//!
//! `run` records and submits a step as it goes, the same way for a chunk of the prompt and for one token. A layer chooses
//! its experts before its mixer, so the CPU fetches the missing ones while the GPU does the mixer: the command
//! buffer ends before the experts, and the next one is submitted once they are in VRAM.

mod experts;
mod head;
mod long;
mod park;
mod ram;
pub mod vision;

use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use model::ggml::dequant_row;
use model::gguf::{Gguf, Tensor};
use model::nemochonk::{D, EXPERTS, Ffn, TOP, USED, Weights};
use rayon::prelude::*;
use vk::{Buffer, Cmd, Context, HostEvent, Mem, Pipeline, PipelineOptions, Push, Timestamps};

use super::lin::{Fmt, Input, Kernels, Lin, Part, RELU2, TALL};
use super::convo::{self, Image};
use super::qwen4::DraftVocab;
use super::vit::Vit;
use super::{Arena, Pack, Rec, ty_id};
use experts::{Experts, guess_at, route_at};
use head::Signs;

/// Tokens per step of prefill.
const CHUNK: usize = 2048;
/// Tokens whose attention selection runs at once, up to FULL tokens of context; fewer behind them.
const GROUP: usize = 128;
const FULL: usize = 262144;
/// The most context, which it was trained for.
const MOST: usize = 1 << 20;
/// KV formats, as the shaders know them.
const KV_F16: u32 = 0;
const KV_Q4R: u32 = 2;
const KV_Q2R: u32 = 3;
/// q2r (nc_attn_prep.comp): bytes of a page's 4-bit index keys and of its blocks, of a position's 4-bit K and V, and how many
/// positions are read from those, the newest.
const Q2_PAGE: u64 = 256 * 72 + 64 * 528;
const HOT: usize = 288;
const RING: usize = 16384;
/// Steps of up to this many tokens use the decode kernel.
const FEW: usize = 4;
const FF: usize = 4096;
/// Snapshots of the delta nets' states (42 MB each, in host memory).
const SNAPS: usize = 6;
/// Tokens a step can have logits for.
pub const NT: usize = 3;
/// A second draft pays if the first is at least this sure, and it is worth running if both together are this sure.
pub const SECOND: [f32; 2] = [0.6, 0.5];
const LATENT: usize = 768;
/// Bytes of a delta net's state.
const STATE: usize = 24 * 128 * 64 * 4;
/// q | k (3 steps) | v (3) of the delta net, then the output gate, beta (3 x 24) and alpha (24).
const QKV: usize = 3072 + 3 * (3072 + 1536);
const DELTA: usize = QKV + 1536 + 96;
const V: usize = 1536;
/// q | k | v | index key | index head weights
const ATTN: usize = 4096 + 256 + 256 + 128 + 4;
/// MoE layers, with the MTP block's.
const EXPERTS_LAYERS: usize = 29;
/// How many of them a submission of a small step has: the driver resets a GPU that waits for seconds, as it
/// would for experts from a slow disk.
const SEGMENT: usize = 3;
const EPS: f32 = 1e-5;
const WAVE: u32 = 32;
/// Floats per token that attention uses of `Scratch::big`, but for the scores.
const ATTENDS: usize = 14336;
/// VRAM left to others.
const SPARE: u64 = 600 << 20;

enum Mixer {
    Delta { proj: Lin, out: Lin, conv: u64, dt: u64, a: u64, norm: u64, ring: u64, state: u64, mid: u64 },
    /// `kv`: the layer's part of the first KV page.
    /// `hot`: q2r's 4-bit records of the last RING positions.
    Attn { proj: Lin, out: Lin, iq: Lin, iq_norm: u64, ik_norm: u64, kv: u64, hot: u64 },
}

enum Mlp {
    None,
    Dense([Lin; 2]),
    /// `li`: its place among the MoE layers; `router`: also the latent projection.
    Moe { li: usize, router: Lin, bias: u64, shared: [Lin; 2], norm: u64, up: Lin },
}

struct LayerA {
    mixer: Mixer,
    mlp: Mlp,
    /// What nc_mix needs after the mixer, and after the mlp.
    mix: [Mix; 2],
}

/// A write to the streams and the reads that follow it (nc_mix.comp).
#[derive(Clone, Copy, Default)]
struct Mix {
    par: u64,
    norms: [u64; 2],
    reads: usize,
    /// `set_ablation`'s directions for the write (0: none).
    dir: u64,
}

/// Bytes of the logits in `Engine::hints`.
const HINTS: usize = 2 * FEW * (EXPERTS + LATENT) * 4;

/// A MoE layer's router (without the latent's rows), for its choice from the streams as the layer before has them after its mixer.
struct Guess {
    router: Lin,
    bias: u64,
}

/// How sure a draft is of the token at `i` of its scores (the softmax).
pub fn sure(scores: &[f32], i: usize) -> f32 {
    let top = scores.chunks(64).map(|c| c.iter().fold(f32::MIN, |a, &v| if v > a { v } else { a }));
    let max = top.clone().fold(f32::MIN, f32::max);
    // (what is far below the best adds nothing)
    let sum: f32 = scores.chunks(64).zip(top).filter(|c| c.1 > max - 14.0).flat_map(|c| c.0).map(|v| (v - max).exp()).sum();
    (scores[i] - max).exp() / sum
}

/// q2r: where the positions begin that are read from 4-bit records once there are `end`.
fn hot_from(was: usize, end: usize) -> usize {
    was.max(end.saturating_sub(RING).next_multiple_of(4))
}

/// What a step does: reads a prompt (with the logits of its last token, or none), also into the MTP block's KV; the trunk
/// alone, with the logits of up to NT tokens; or the MTP block, with logits or only its KV rows.
#[derive(Clone, Copy, PartialEq)]
enum Do {
    Read(bool),
    Verify,
    Draft,
    Row,
}

/// The MTP block, an attention and MoE layer with one stream: from a token and the trunk's output before it to the output
/// for the token after it.
struct Mtp {
    /// (its experts' pages)
    _w: Weights,
    norms: u64,
    proj: Lin,
    start: Mix,
    layer: LayerA,
}

struct Pipes {
    lin: Kernels,
    /// [streams start | plain | two inputs | plain, ablated | two inputs, ablated][reads - 1]
    mix: Vec<[Pipeline; 2]>,
    ops: Vec<Pipeline>,
    delta_prep: Pipeline,
    delta_scan: Pipeline,
    /// Both and the delta output at once, for a step of 1, 2 .. FEW tokens.
    delta: [Pipeline; FEW],
    attn_prep: Pipeline,
    /// q2r: what makes blocks of 4-bit records
    cold: Pipeline,
    /// [for many tokens | for a few]
    iscore: [Pipeline; 2],
    pselect: Pipeline,
    attn: Pipeline,
    /// [64 | 16 | 1 splits]
    merge: [Pipeline; 3],
    copy: Pipeline,
    vit: Vit,
}

// nc_ops modes
const LNORM: usize = 0;
const DELTA_OUT: usize = 1;
const ROUTE: usize = 2;
const MERGE: usize = 3;
const MTP_IN: usize = 4;
const GUESS: usize = 5;

fn pipelines(ctx: &Arc<Context>, kvf: u32) -> Result<Pipes> {
    let p = |name: &str, spv: &[u8], s: [u32; 3], shape: &[u32]| {
        let spec = [&[s[0], s[1], s[2], 0, 0, 0, 0, WAVE], shape].concat();
        Pipeline::new(ctx, name, spv, &PipelineOptions { spec, subgroup_size: Some(WAVE) })
    };
    let mix = |init: u32, two: u32, ablate: u32| {
        let of = |reads: u32| Pipeline::new(ctx, "nc_mix", shaders::NC_MIX, &PipelineOptions { spec: vec![init, two, reads, ablate], subgroup_size: Some(WAVE) });
        Ok::<_, anyhow::Error>([of(1)?, of(2)?])
    };
    let delta = |tn: u32| p("nc_delta", shaders::NC_DELTA, [tn, 0, 0], &[]);
    let merge = |splits: u32| p("nc_attn_merge", shaders::NC_ATTN_MERGE, [splits, 0, 0], &[]);
    Ok(Pipes {
        lin: Kernels::new(ctx)?,
        mix: vec![mix(1, 0, 0)?, mix(0, 0, 0)?, mix(0, 1, 0)?, mix(0, 0, 1)?, mix(0, 1, 1)?],
        ops: [256, 32, 512, 384, 256, 512].iter().enumerate().map(|(m, &wg)| p("nc_ops", shaders::NC_OPS, [m as u32, wg, 0], &[])).collect::<Result<_>>()?,
        delta_prep: p("q4_delta_prep", shaders::Q4_DELTA_PREP, [0; 3], &[QKV as u32, 96, DELTA as u32, 72, 24])?,
        delta_scan: p("q4_delta_scan", shaders::Q4_DELTA_SCAN, [0; 3], &[24, 24, 64, 3])?,
        delta: [delta(1)?, delta(2)?, delta(3)?, delta(4)?],
        attn_prep: p("nc_attn_prep", shaders::NC_ATTN_PREP, [0; 3], &[])?,
        cold: p("q4_cold", shaders::Q4_COLD, [0, 0, 1], &[])?,
        iscore: [p("nc_iscore", shaders::NC_ISCORE, [ATTN as u32, kvf, 0], &[])?, p("q4_iscore", shaders::Q4_ISCORE, [kvf.max(KV_Q4R), 0, 0], &[1, ATTN as u32, 1])?],
        pselect: p("q4_pselect", shaders::Q4_PSELECT, [2, 0, 0], &[1])?,
        attn: p("nc_attn", shaders::NC_ATTN, [kvf, 0, 0], &[])?,
        merge: [merge(64)?, merge(16)?, merge(1)?],
        copy: p("copy", shaders::COPY, [0; 3], &[])?,
        vit: Vit::new(ctx, vision::SHAPE)?,
    })
}

/// Scratch, all per token of a step.
#[derive(Clone, Copy)]
struct Scratch {
    /// f32: the streams [3][D]; what goes into them [D], and the routed experts' part [D]
    streams: u64,
    y: u64,
    y2: u64,
    /// f16: the sublayer's input [D]; the router's [D]; the latent [768]
    x: u64,
    short: u64,
    latent: u64,
    /// f32 [10]: the weights of the chosen experts; then, for all tokens, which these are
    wts: u64,
    /// The selected positions u32 [TOP]; scores of GROUP tokens, twice (in `big`, behind what else attention has there)
    sel: u64,
    scores: u64,
    /// The rest is reused by every step of a layer.
    big: u64,
    /// int8 [FF] and its scales: the input of a product with unpacked weights
    a8: u64,
    /// f16 [D]: the trunk's outputs of the last step
    hidden: u64,
}

impl Scratch {
    fn new(base: u64, max_ctx: usize) -> (Self, u64) {
        let mut a = Arena { base, off: 0 };
        let mut f = |n: usize| a.f32s(n * CHUNK);
        let s = Self {
            streams: f(3 * D), y: f(D), y2: f(D), x: f(D / 2), short: f(D / 2), latent: f(LATENT / 2), wts: f(2 * USED), sel: f(TOP),
            scores: 0, a8: f(FF / 4 + FF / 256), hidden: f(D / 2), big: f((DELTA + QKV + 96 + V + 1024).max(ATTENDS + GROUP * max_ctx.min(FULL).next_multiple_of(256) / CHUNK)),
        };
        (Self { scores: s.big + (4 * ATTENDS * CHUNK) as u64, ..s }, a.off)
    }
}

/// What records a step's dispatches: of `tn` tokens from position `pos0` on, with what is in `s`.
struct Step<'r, 'a> {
    r: &'r Rec<'a, Pipes>,
    p: &'r Pipes,
    s: Scratch,
    tn: usize,
    pos0: usize,
    /// With the kernels for a few tokens.
    few: bool,
    /// The delta nets go on from the state before the last so many tokens.
    back: usize,
    /// [pos0, 0, 0]
    params: u64,
    pg: u32,
    kvf: u32,
    shelf: &'r Shelf,
}

/// Where the weights that a layer multiplies with are unpacked to int8, so that many tokens decode them once.
struct Shelf {
    at: u64,
    /// For the whole layer, not one product.
    keeps: bool,
    /// (weights, where they are), and the bytes used
    has: std::cell::RefCell<(Vec<(u64, u64)>, usize)>,
}

/// Bytes of a `Shelf` that keeps a layer's weights, and of one for a product: the delta net's first is the largest.
const SHELF: usize = 128 << 20;
const SHELF_ONE: usize = 60 << 20;

impl Shelf {
    fn new(at: u64, keeps: bool) -> Self {
        Self { at, keeps, has: Default::default() }
    }
    fn clear(&self) {
        *self.has.borrow_mut() = Default::default();
    }
    /// Where the weights `w` are, and whether they have yet to be put there.
    fn get(&self, w: u64, bytes: usize) -> (u64, bool) {
        let (has, end) = &mut *self.has.borrow_mut();
        if let Some(h) = has.iter().find(|h| h.0 == w) {
            return (h.1, false);
        }
        let at = self.at + *end as u64;
        *end += bytes.next_multiple_of(4096);
        assert!(*end <= if self.keeps { SHELF } else { SHELF_ONE }, "a layer's weights are too large");
        has.push((w, at));
        (at, true)
    }
}

impl Step<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, label: &str, m: &Lin, a: u64, y: u64, ldy: usize, flags: u32, barrier: bool) {
        let (lin, tn) = (&self.p.lin, self.tn);
        // In int8, as the decode kernels round their input: the codebook formats and large Q8_0 parts, where enough rows share the unpacking.
        let codes = |p: &Part| p.n % 128 == 0 && match p.fmt {
            Fmt::Gguf(3) => p.n * m.k > 4 << 20,
            Fmt::Gguf(ty) => (7..=13).contains(&ty),
            _ => false,
        };
        if !self.few && (self.shelf.keeps || tn >= 512) && m.k % 256 == 0 && m.k <= FF && m.parts.iter().any(codes) {
            let (int8, rest): (Vec<_>, Vec<_>) = m.parts.iter().cloned().partition(codes);
            if !self.shelf.keeps {
                self.shelf.clear();
            }
            let x = Input { f16: a, a8: self.s.a8, scales: self.s.a8 + (FF * CHUNK) as u64 };
            self.r.op(label, lin.to_i8_rows(x, m.k, tn), false);
            let ws: Vec<u64> = int8.iter().map(|p| {
                let (at, new) = self.shelf.get(p.w, p.n * m.k + p.n * m.k / 64);
                if new {
                    self.r.op(label, lin.unpack(p, m.k, at), false);
                }
                at
            }).collect();
            self.r.cmd().barrier();
            let rest = Lin { k: m.k, parts: rest };
            lin.gemm(&rest, Input::f16(a), tn, y, ldy, flags).for_each(|op| self.r.op(label, op, false));
            for (p, w) in int8.iter().zip(ws) {
                let y = y + ((if flags & RELU2 != 0 { 2 } else { 4 }) * p.r0) as u64;
                self.r.op(label, lin.gemm_i8(w, (p.n, m.k), x, tn, y, ldy, flags), false);
            }
            self.r.cmd().barrier();
            return;
        }
        let ops: Vec<_> = if self.few { lin.few(m, a, tn, y, ldy, flags).collect() } else { lin.gemm(m, Input::f16(a), tn, y, ldy, flags).collect() };
        let n = ops.len();
        ops.into_iter().enumerate().for_each(|(i, op)| self.r.op(label, op, barrier && i + 1 == n));
    }

    fn mix(&self, kind: usize, m: &Mix, u: u64, x: u64) {
        let s = &self.s;
        let push = Push::new().u64(s.streams).u64(u).u64(s.y2).u64(m.par).u64(m.norms[0]).u64(m.norms[1]).u64(x).u64(s.short).u64(m.dir).f32(EPS);
        let kind = if m.dir == 0 { kind } else { kind + 2 };
        self.r.go("mix", &self.p.mix[kind][m.reads - 1], [self.tn as u32, 1, 1], push, true);
    }

    fn ops(&self, label: &str, mode: usize, groups: [u32; 3], a: [u64; 5], eps: f32) {
        self.r.go(label, &self.p.ops[mode], groups, Push::new().u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]).u64(a[4]).f32(eps).u32(DELTA as u32), true);
    }

    /// n floats per token further than `Scratch::big`.
    fn big(&self, n: usize) -> u64 {
        self.s.big + (4 * n * self.tn.next_multiple_of(256)) as u64
    }

    /// A layer's delta net or attention, from s.x to s.y; `rows_only`: just its KV rows.
    fn mixer(&self, l: &LayerA, rows_only: bool) {
        let (r, p, s, tn, pos0, few, t32) = (self.r, self.p, &self.s, self.tn, self.pos0, self.few, self.tn as u32);
        match &l.mixer {
            Mixer::Delta { proj, out, conv, dt, a, norm, ring, state, mid } => {
                self.gemm("delta proj", proj, s.x, s.big, DELTA, TALL, true);
                let (dq, o) = (self.big(DELTA), self.big(DELTA + QKV + 96));
                let from = if self.back > 0 { *mid + ((self.back - 1) * STATE) as u64 } else { *state };
                if few {
                    let push = Push::new().u64(s.big).u64(*conv).u64(*ring).u64(*dt).u64(*a).u64(dq).u64(*norm).u64(*state).u64(from).u64(*mid).u64(self.params);
                    r.go("delta", &p.delta[tn - 1], [24, 1, 1], push, true);
                } else {
                    let push = Push::new().u64(s.big).u64(*conv).u64(*ring).u64(*dt).u64(*a).u64(dq).u64(self.params).f32(1e-6);
                    r.go("delta prep", &p.delta_prep, [(QKV / 128) as u32, t32, 1], push, true);
                    for t in tn.saturating_sub(4)..tn {
                        let (src, dst) = (s.big + (t * DELTA * 4) as u64, ring + (((pos0 + t) % 8) * QKV * 4) as u64);
                        r.go("ring", &p.copy, [(QKV / 256) as u32, 1, 1], Push::new().u64(src).u64(dst).u32(QKV as u32), false);
                    }
                    r.go("delta scan", &p.delta_scan, [48, 1, 1], Push::new().u64(dq).u64(*state).u64(o).u32(t32).u32(0).u64(from).u64(*mid), true);
                    self.ops("delta out", DELTA_OUT, [24, t32, 1], [o, dq, *norm, s.big + 4 * QKV as u64, 0], EPS);
                }
                self.gemm("mixer out", out, dq, s.y, D, 0, true);
            }
            Mixer::Attn { proj, out, iq, iq_norm, ik_norm, kv, hot } => {
                let (qr, iqr) = (self.big(ATTN), self.big(ATTN + 4096));
                let part = self.big(ATTN + 4096 + 512);
                let params = self.params;
                let first = TOP.saturating_sub(pos0).min(tn);
                let index = first < tn && !rows_only;
                if index { // (beside the projection, and the index query beside what comes after that)
                    r.go("index norm", &p.ops[LNORM], [t32, 1, 1], Push::new().u64(s.x).u64(part).u64(*iq_norm).u64(0).u64(0).f32(1e-6).u32(0), false);
                }
                let (hot, mask) = (*hot, RING as u32 - 1);
                self.gemm("attn proj", proj, s.x, s.big, ATTN, 0, true);
                if index {
                    self.gemm("index q", iq, part, iqr, 512, 0, false);
                }
                let push = Push::new().u64(s.big).u64(*ik_norm).u64(qr).u64(*kv).u64(params).f32(1e-6).u32(self.pg).u32(self.kvf).u32(mask).u64(hot);
                r.go("attn prep", &p.attn_prep, [19, t32, 1], push, true);
                if self.kvf == KV_Q2R && pos0 / 4 < (pos0 + tn) / 4 {
                    let push = Push::new().u64(*kv + 256 * 72).u64(hot).u64(params).u32(self.pg).u32(t32).u32(mask);
                    r.go("cold kv", &p.cold, [2, ((pos0 + tn) / 4 - pos0 / 4) as u32, 1], push, rows_only);
                }
                if rows_only {
                    return;
                }
                let stride = (pos0 + tn).next_multiple_of(256);
                let group = if stride <= FULL { GROUP } else { GROUP * FULL / stride / 32 * 32 };
                // (a group's selection runs beside the next one's scores)
                let half = |t0: usize| s.scores + ((t0 - first) / group % 2 * 2 * group * stride) as u64;
                let score = |t0: usize| {
                    let g = group.min(tn - t0) as u32;
                    let push = Push::new().u64(iqr).u64(*kv).u64(half(t0)).u64(params).u32(t0 as u32).u32(g).u32(stride as u32).u32(self.pg).u32(2);
                    let groups = [(stride / 256) as u32, g.div_ceil(if few { 32 } else { GROUP as u32 }), 1];
                    r.go("index score", &p.iscore[few as usize], groups, push.u64(s.big + 4 * (ATTN - 4) as u64), true);
                };
                if first < tn {
                    score(first);
                }
                for t0 in (first..tn).step_by(group) {
                    let push = Push::new().u64(half(t0)).u64(s.sel).u64(params).u32(TOP as u32).u32(t0 as u32).u32(stride as u32);
                    let next = t0 + group < tn;
                    r.go("index select", &p.pselect, [group.min(tn - t0) as u32, 1, 1], push, !next);
                    if next {
                        score(t0 + group);
                    }
                }
                let (splits, merge) = if few { (64, 0) } else if tn <= 16 { (16, 1) } else { (1, 2) };
                let push = Push::new().u64(qr).u64(*kv).u64(s.sel).u64(part).u64(params).u32(TOP as u32).u32(splits).u32(self.pg).u32(mask).u64(hot);
                r.go("attn", &p.attn, [splits, 1, t32], push, true);
                r.go("attn merge", &p.merge[merge], [16, t32, 1], Push::new().u64(part).u64(qr).u32(self.kvf), true);
                self.gemm("mixer out", out, qr, s.y, D, 0, true);
            }
        }
    }
}

pub struct Engine {
    ctx: Arc<Context>,
    w: Weights,
    /// Weights; the delta nets' states, q2r's records of the block that is not complete yet (`tails`) and the trunk's last output;
    /// scratch; the states before the last token; q2r's records of the last RING positions
    bufs: [Buffer; 5],
    p: Pipes,
    /// Two for steps of many tokens, in turn; a step of a few takes one per SEGMENT MoE layers.
    cmds: Vec<Cmd>,
    routed: [HostEvent; 2],
    /// For steps of a few tokens, per MoE layer: its experts' up matrices are there, and their down matrices.
    events: Vec<[HostEvent; 2]>,
    layers: Vec<LayerA>,
    start: Mix,
    /// Per MoE layer, to run its router early (`Experts::foresee`).
    guess: Vec<Guess>,
    /// The logits of the last guess for an even layer and for an odd one [2][FEW][EXPERTS + LATENT], and per layer how far
    /// the real ones are from them on average [EXPERTS].
    hints: Buffer,
    /// For prompts of more than FEW tokens, once there was one.
    long: Option<long::Long>,
    head: Lin,
    signs: Option<Signs>,
    /// The head's rows that drafts are scored with.
    short: Option<DraftVocab>,
    mtp: Option<Mtp>,
    /// The next step starts from the state before this many of the last tokens (`rewind`).
    back: usize,
    /// q2r: the first position that is read from the 4-bit records.
    hot: usize,
    /// Where the trunk's last step began.
    begun: usize,
    /// Positions that have their row of the MTP block's KV.
    mtp_at: usize,
    /// The MTP block reads its own output, of a draft of this many tokens, not the trunk's (`draft_next`).
    chain: Option<usize>,
    s: Scratch,
    x: Experts,
    /// The token embeddings, if there is RAM for them (else in the file).
    embd: Option<Vec<u8>>,
    /// Host memory: params, embeddings [CHUNK][D] f32; the routes [CHUNK][10]; logits
    input: Buffer,
    routes: Buffer,
    logits: Buffer,
    /// In VRAM, written by the CPU, one half per command buffer: the rows of each expert, and its tiles (q4_gemm.comp)
    lists: Buffer,
    prof: Option<Timestamps>,
    labels: Vec<String>,
    /// 4 KiB units from one KV page (of all layers) to the next, and of a layer in it
    pg: u32,
    kvf: u32,
    pub tokens: Vec<u32>,
    images: Vec<Image>,
    /// The delta nets' states after so many of the tokens, in order.
    snaps: Vec<(usize, Buffer)>,
    /// The latest last.
    parked: Vec<park::Parked>,
    pub max_ctx: usize,
    pub vocab: usize,
    /// Seconds spent waiting for routes and fetching experts.
    pub waits: [f64; 2],
}

const LIST: usize = 4 * CHUNK * USED;
const TILES: usize = 16 * (CHUNK * USED / 256 + 2 * EXPERTS);

impl Engine {
    /// `mtp`: a GGUF with the MTP block, for `draft`.
    pub fn load_with(path: impl AsRef<Path>, max_ctx: usize, kv: &str, mtp: Option<&Path>) -> Result<Self> {
        let kvf = match kv {
            "f16" => KV_F16,
            "q4r" | "q4" => KV_Q4R,
            "q2r" => KV_Q2R,
            _ => bail!("KV format {kv}: NemoChonk has q4r, q2r and f16"),
        };
        ensure!((1..=MOST).contains(&max_ctx), "NemoChonk takes at most {MOST} tokens in a conversation, not {max_ctx}");
        let w = Weights::load(path)?;
        let ablate: Vec<f32> = crate::ABLATION.lock().unwrap().iter().flatten().copied().collect::<Vec<u8>>().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        ensure!(ablate.is_empty() || ablate.len() == w.layers.len() * 3 * D, "ablation: NemoChonk wants 3 rows of {D} f32 for each of its {} layers", w.layers.len());
        let ctx = Arc::new(Context::new(false)?);
        let mut pk = Pack::default();
        let lin = |pk: &mut Pack, w: &Weights, i: usize, names: &[&str]| -> Result<Lin> {
            Lin::narrow(pk, &names.iter().map(|s| w.at(i, &format!("{s}.weight"))).collect::<Result<Vec<_>>>()?)
        };
        let head_read = [&model::ggml::to_f32(w.gguf.get("hc_head_read.weight")?)[..], &[0.0; 3]].concat();
        let head_norm = pk.f32(&model::ggml::to_f32(w.gguf.get("output_norm.weight")?));
        // The reads before layer i's mixer: its input, and its router's.
        let n = w.layers.len();
        let reads = |pk: &mut Pack, i: usize| -> Result<(Vec<f32>, [u64; 2], usize)> {
            if i == n {
                return Ok((head_read.clone(), [head_norm, head_norm], 1));
            }
            let norm = pk.f32(&w.f32s(i, &["attn_norm.weight"])?);
            let mut r = w.f32s(i, &["hc_attn_read.weight"])?;
            if matches!(w.layers[i].1, Ffn::Moe) {
                r.extend(w.f32s(i, &["hc_moe_read.weight"])?);
                return Ok((r, [norm, pk.f32(&w.f32s(i, &["ffn_pre_exp_norm.weight"])?)], 2));
            }
            r.extend([0.0; 3]);
            Ok((r, [norm, norm], 1))
        };
        let mix = |pk: &mut Pack, write: Vec<f32>, (r, norms, reads): (Vec<f32>, [u64; 2], usize)| Mix { par: pk.f32(&[write, r].concat()), norms, reads, dir: 0 };
        let r0 = reads(&mut pk, 0)?;
        let mut start = mix(&mut pk, vec![0.0; 12], r0);
        let (n_attn, n_delta) = (w.layers.iter().filter(|l| l.0).count() + mtp.is_some() as usize, w.layers.iter().filter(|l| !l.0).count());
        // KV pages of 256 positions: index keys, K, V (nc_attn_prep.comp)
        let own = match kvf { KV_F16 => 65536 + 2 * 256 * 512, KV_Q2R => Q2_PAGE, _ => 65536 + 2 * 256 * 144u64 }.div_ceil(4096);
        let kv_bytes = (max_ctx.div_ceil(256) * n_attn) as u64 * (own << 12);
        // (snapshots are copies of it)
        let tails = (n_delta * (8 * QKV * 4 + STATE)) as u64;
        let state = Buffer::new(&ctx, tails + (n_attn * 4 * HOT + 2 * D) as u64, Mem::Device)?;
        let ring = Buffer::new(&ctx, if kvf == KV_Q2R { (n_attn * RING * HOT) as u64 } else { 256 }, Mem::Device)?;
        let mid = Buffer::new(&ctx, (n_delta * (NT - 1) * STATE) as u64, Mem::Device)?;
        let attn_mixer = |pk: &mut Pack, w: &Weights, i: usize, at: u64| -> Result<Mixer> {
            Ok(Mixer::Attn {
                proj: lin(pk, w, i, &["attn_q", "attn_k", "attn_v", "indexer.attn_k", "indexer.proj"])?,
                out: lin(pk, w, i, &["attn_output"])?,
                iq: lin(pk, w, i, &["indexer.attn_q_b"])?,
                iq_norm: pk.f32(&w.f32s(i, &["indexer.q_norm.weight", "indexer.q_norm.bias"])?),
                ik_norm: pk.f32(&w.f32s(i, &["indexer.k_norm.weight", "indexer.k_norm.bias"])?),
                kv: at * (own << 12),
                hot: ring.addr + at * (RING * HOT) as u64,
            })
        };
        let moe = |pk: &mut Pack, w: &Weights, i: usize, pairs: &mut Vec<(Tensor, Tensor)>| -> Result<Mlp> {
            pairs.push((w.at(i, "ffn_up_exps.weight")?.clone(), w.at(i, "ffn_down_exps.weight")?.clone()));
            Ok(Mlp::Moe {
                li: pairs.len() - 1,
                router: lin(pk, w, i, &["ffn_gate_inp", "ffn_latent_down"])?,
                bias: pk.f32(&w.f32s(i, &["exp_probs_b.bias"])?),
                shared: [lin(pk, w, i, &["ffn_up_shexp"])?, lin(pk, w, i, &["ffn_down_shexp"])?],
                norm: pk.f32(&w.f32s(i, &["ffn_routed_norm.weight"])?),
                up: lin(pk, w, i, &["ffn_latent_up"])?,
            })
        };
        let (mut layers, mut pairs) = (Vec::new(), Vec::new());
        let (mut attns, mut deltas) = (0, 0);
        for (i, (attn, ffn)) in w.layers.iter().enumerate() {
            let mixer = if *attn {
                attns += 1;
                attn_mixer(&mut pk, &w, i, attns - 1)?
            } else {
                deltas += 1;
                let ring = state.addr + (deltas - 1) * (8 * QKV * 4) as u64;
                Mixer::Delta {
                    proj: lin(&mut pk, &w, i, &["attn_q", "attn_k", "attn_v", "attn_gate", "ssm_beta", "ssm_alpha"])?,
                    out: lin(&mut pk, &w, i, &["attn_output"])?,
                    conv: pk.f32(&w.f32s(i, &["ssm_conv1d.weight"])?),
                    dt: pk.f32(&w.f32s(i, &["ssm_dt.bias"])?),
                    a: pk.f32(&w.f32s(i, &["ssm_a.weight"])?),
                    norm: pk.f32(&w.f32s(i, &["ssm_norm.weight"])?),
                    ring,
                    state: state.addr + (n_delta * 8 * QKV * 4) as u64 + (deltas - 1) * STATE as u64,
                    mid: mid.addr + (deltas - 1) * ((NT - 1) * STATE) as u64,
                }
            };
            let mlp = match ffn {
                Ffn::None => Mlp::None,
                Ffn::Dense => Mlp::Dense([lin(&mut pk, &w, i, &["ffn_up"])?, lin(&mut pk, &w, i, &["ffn_down"])?]),
                Ffn::Moe => moe(&mut pk, &w, i, &mut pairs)?,
            };
            let next = reads(&mut pk, i + 1)?;
            let attn_write = w.f32s(i, &["hc_attn_mix.weight", "hc_attn_write.weight"])?;
            let mut mixes = if let Ffn::None = ffn {
                [mix(&mut pk, attn_write, next), Mix::default()]
            } else {
                let norm = pk.f32(&w.f32s(i, &["ffn_norm.weight"])?);
                // (and what the next layer's router would read now: `Experts::foresee`)
                let ahead = (i + 1..n).find(|&j| matches!((ffn, &w.layers[j].1), (Ffn::Moe, Ffn::Moe)));
                let (next_read, next_norm) = match ahead {
                    Some(j) => (w.f32s(j, &["hc_moe_read.weight"])?, pk.f32(&w.f32s(j, &["ffn_pre_exp_norm.weight"])?)),
                    None => (vec![0.0; 3], norm),
                };
                let read = [w.f32s(i, &["hc_ffn_read.weight"])?, next_read].concat();
                [mix(&mut pk, attn_write, (read, [norm, next_norm], 1 + ahead.is_some() as usize)), mix(&mut pk, w.f32s(i, &["hc_ffn_mix.weight", "hc_ffn_write.weight"])?, next)]
            };
            if let Some(rows) = ablate.chunks_exact(3 * D).nth(i).filter(|r| r.iter().any(|&v| v != 0.0)) {
                let dir = pk.f32(rows);
                mixes.iter_mut().filter(|m| m.reads > 0).for_each(|m| m.dir = dir);
            }
            layers.push(LayerA { mixer, mlp, mix: mixes });
        }
        let mut mtp = mtp.map(|p| -> Result<Mtp> {
            let (w, i) = (Weights::load(p)?, n);
            let f = |pk: &mut Pack, s: &str| Ok::<_, anyhow::Error>(pk.f32(&w.f32s(i, &[s])?));
            // one stream: S = u, then S += u
            let par = pk.f32(&[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1., 1., 0., 0., 1., 0., 0.]);
            let (ffn, out) = (f(&mut pk, "ffn_norm.weight")?, f(&mut pk, "nextn.shared_head_norm.weight")?);
            let to = |a: u64, b: u64, reads: usize| Mix { par, norms: [a, b], reads, dir: 0 };
            Ok(Mtp {
                norms: pk.f32(&w.f32s(i, &["nextn.enorm.weight", "nextn.hnorm.weight"])?),
                proj: lin(&mut pk, &w, i, &["nextn.eh_proj"])?,
                start: to(f(&mut pk, "attn_norm.weight")?, f(&mut pk, "ffn_pre_exp_norm.weight")?, 2),
                layer: LayerA { mixer: attn_mixer(&mut pk, &w, i, n_attn as u64 - 1)?, mlp: moe(&mut pk, &w, i, &mut pairs)?, mix: [to(ffn, ffn, 1), to(out, out, 1)] },
                _w: w,
            })
        }).transpose()?;
        let mut head = Lin::new(&mut pk, &[w.gguf.get("output.weight")?])?;
        let mut signs = Signs::new(&mut pk, w.gguf.get("output.weight")?);
        let short = mtp.is_some().then(|| DraftVocab::new(&ctx, w.gguf.get("output.weight")?)).transpose()?;
        let weights = Buffer::with_priority(&ctx, pk.0.len() as u64, Mem::Rebar, 1.0)?;
        weights.write(0, &pk.0);
        let (base, packed) = (weights.addr, pk.0.len());
        drop(pk); // (before `Experts` looks how much RAM there is)
        head.rebase(base);
        signs.iter_mut().for_each(|s| (s.at, s.scales) = (s.at + base, s.scales + base));
        let fix = |m: &mut Mix| {
            m.par += base;
            m.norms.iter_mut().for_each(|a| *a += base);
            if m.dir != 0 {
                m.dir += base;
            }
        };
        fix(&mut start);
        if let Some(m) = &mut mtp {
            fix(&mut m.start);
            m.norms += base;
            m.proj.rebase(base);
        }
        for l in layers.iter_mut().chain(mtp.as_mut().map(|m| &mut m.layer)) {
            l.mix.iter_mut().for_each(fix);
            match &mut l.mixer {
                Mixer::Delta { proj, out, conv, dt, a, norm, .. } => {
                    [proj, out].into_iter().for_each(|m| m.rebase(base));
                    [conv, dt, a, norm].into_iter().for_each(|v| *v += base);
                }
                Mixer::Attn { proj, out, iq, iq_norm, ik_norm, .. } => {
                    [proj, out, iq].into_iter().for_each(|m| m.rebase(base));
                    [iq_norm, ik_norm].into_iter().for_each(|v| *v += base);
                }
            }
            match &mut l.mlp {
                Mlp::None => {}
                Mlp::Dense(m) => m.iter_mut().for_each(|m| m.rebase(base)),
                Mlp::Moe { router, bias, shared: [a, b], norm, up, .. } => {
                    [router, a, b, up].into_iter().for_each(|m| m.rebase(base));
                    [bias, norm].into_iter().for_each(|v| *v += base);
                }
            }
        }
        let scratch = Buffer::new(&ctx, Scratch::new(0, max_ctx).1, Mem::Device)?;
        let s = Scratch::new(scratch.addr, max_ctx).0;
        let vocab = head.n();
        let input = Buffer::new(&ctx, (256 + 4 * D * CHUNK) as u64, Mem::Upload)?;
        let routes = Buffer::new(&ctx, (4 * USED * CHUNK) as u64, Mem::Readback)?;
        let logits = Buffer::new(&ctx, (4 * vocab * NT) as u64, Mem::Readback)?;
        let lists = Buffer::new(&ctx, (2 * (LIST + TILES)) as u64, Mem::Rebar)?;
        let p = pipelines(&ctx, kvf)?;
        let prof = std::env::var_os("BANANA_PROFILE").map(|_| Timestamps::new(&ctx, 65536)).transpose()?;
        let (budget, used, _) = ctx.memory_budget().into_iter().find(|h| h.2).unwrap_or((0, 0, true));
        let room = budget.saturating_sub(used + SPARE) / 4096 * 4096;
        ensure!(room > kv_bytes + (2 << 30), "too little free VRAM: {} MiB for the KV cache and experts", room >> 20);
        let kv = Arc::new(Buffer::with_priority(&ctx, room, Mem::Rebar, 0.9)?);
        for l in layers.iter_mut().chain(mtp.as_mut().map(|m| &mut m.layer)) {
            if let Mixer::Attn { kv: at, .. } = &mut l.mixer {
                *at += kv.addr;
            }
        }
        // (all but the experts and the embeddings is in VRAM now)
        for w in std::iter::once(&w).chain(mtp.as_ref().map(|m| &m._w)) {
            let keep: Vec<&[u8]> = pairs.iter().flat_map(|(a, b)| [a.data, b.data]).chain([w.gguf.get("token_embd.weight")?.data]).collect();
            w.gguf.release_except(&keep);
        }
        let mut x = Experts::new(&ctx, kv, kv_bytes, pairs)?;
        let embd = w.gguf.get("token_embd.weight")?.data;
        let embd = x.room(embd.len()).then(|| {
            let mut v = vec![0; embd.len()];
            v.par_chunks_mut(4 << 20).zip(embd.par_chunks(4 << 20)).for_each(|(o, i)| o.copy_from_slice(i));
            Gguf::release(embd);
            v
        });
        x.load();
        eprintln!("  nemochonk {:.2} GiB of weights, {:.2} GiB for experts, less up to {:.2} for the KV cache", packed as f64 / (1u64 << 30) as f64, room as f64 / (1u64 << 30) as f64, kv_bytes as f64 / (1u64 << 30) as f64);
        let routers = layers.iter().filter_map(|l| if let Mlp::Moe { router, bias, .. } = &l.mlp { Some((router.clone(), *bias)) } else { None });
        let gate = |r: Lin| Lin { k: r.k, parts: r.parts.into_iter().filter(|p| p.r0 < EXPERTS).collect() };
        let guess: Vec<_> = routers.map(|(router, bias)| Guess { router: gate(router), bias }).collect();
        let hints = Buffer::new(&ctx, (HINTS + guess.len() * EXPERTS * 4) as u64, Mem::Rebar)?;
        hints.write(0, &vec![0u8; hints.size as usize]);
        let mut e = Self {
            cmds: (0..3 + EXPERTS_LAYERS / SEGMENT).map(|_| Cmd::new(&ctx)).collect::<Result<_>>()?,
            routed: [HostEvent::new(&ctx)?, HostEvent::new(&ctx)?],
            events: x.layers.iter().map(|_| Ok([HostEvent::new(&ctx)?, HostEvent::new(&ctx)?])).collect::<Result<_>>()?,
            ctx, w, bufs: [weights, state, scratch, mid, ring], p, layers, start, guess, hints, long: None, head, signs, short, mtp, back: 0, hot: 0, begun: 0, mtp_at: 0, chain: None, s, x, embd, input, routes, logits, lists, prof,
            labels: Vec::new(), pg: (n_attn as u64 * own) as u32, kvf, tokens: Vec::new(), images: Vec::new(), snaps: Vec::new(), parked: Vec::new(), max_ctx, vocab, waits: [0.0; 2],
        };
        e.reset()?;
        Ok(e)
    }

    /// An empty context.
    pub fn reset(&mut self) -> Result<()> {
        self.tokens.clear();
        self.images.clear();
        self.snaps.clear();
        (self.back, self.hot, self.mtp_at) = (0, 0, 0);
        self.short.iter_mut().for_each(|s| s.seen = 0);
        let c = &self.cmds[0];
        c.begin(false)?.fill(&self.bufs[1], 0, self.bufs[1].size, 0).end()?;
        c.submit_wait()
    }

    /// Keeps what it can of the context for the prompt `ids` with `images` (first slot, content key): all of it, or up to a
    /// snapshot (`save`); returns how many tokens.
    fn keep(&mut self, ids: &[u32], images: &[(usize, u64)]) -> Result<usize> {
        let same = self.tokens.len();
        let ends = self.snaps.iter().map(|s| s.0);
        let at = convo::reusable(&self.tokens, &self.images, ends.clone(), ids, images);
        if convo::reusable(&self.tokens, &self.images, ends.chain([same]), ids, images) == same {
            self.images.retain(|im| im.start < same); // (not those of a prompt that was given up)
            if self.catch_up()? {
                return Ok(same);
            }
        }
        // (the KV rows behind a snapshot are still those of the same tokens: it only grows)
        self.snaps.retain(|s| s.0 <= at);
        let Some((to, from)) = self.snaps.pop() else {
            self.reset()?;
            return Ok(0);
        };
        let done = self.go_back(&from, at);
        self.snaps.push((to, from));
        done?;
        (self.back, self.begun, self.mtp_at) = (0, at - 1, at);
        self.short.iter_mut().for_each(|s| s.back(at));
        self.tokens.truncate(at);
        self.images.retain(|im| im.start < at);
        Ok(at)
    }

    /// Takes the state from a copy, and for the next draft the trunk's output for the last token.
    fn go_back(&mut self, from: &Buffer, at: usize) -> Result<()> {
        // (the ring may have moved on: older positions are read from their blocks)
        self.hot = self.hot.min(at / 4 * 4);
        let (c, row) = (&self.cmds[0], 2 * D as u64);
        c.begin(false)?.transfer_barrier().copy(from, 0, &self.bufs[1], 0, from.size);
        c.copy(from, from.size - row, &self.bufs[2], self.s.hidden - self.bufs[2].addr, row);
        self.tails(at, |ring, tail| { c.copy(from, tail, &self.bufs[4], ring, HOT as u64); });
        c.transfer_barrier().end()?;
        c.submit_wait()
    }

    /// q2r: calls `f` for each record of the block that the first `n` tokens do not complete, with where it is in the ring and in the
    /// state (`bufs`).
    fn tails(&self, n: usize, mut f: impl FnMut(u64, u64)) {
        if self.kvf == KV_Q2R {
            let layers = self.bufs[4].size as usize / (RING * HOT);
            let at = self.bufs[1].size as usize - 2 * D - layers * 4 * HOT;
            for (l, i) in (0..layers).flat_map(|l| (n / 4 * 4..n).map(move |i| (l, i))) {
                f(((l * RING + i % RING) * HOT) as u64, (at + (l * 4 + i % 4) * HOT) as u64);
            }
        }
    }

    /// Puts what `tails` are of into the state, for a copy of it.
    fn keep_tails(&self) -> Result<()> {
        let c = &self.cmds[0];
        c.begin(false)?.transfer_barrier();
        self.tails(self.tokens.len(), |ring, tail| { c.copy(&self.bufs[4], ring, &self.bufs[1], tail, HOT as u64); });
        c.transfer_barrier().end()?;
        c.submit_wait()
    }

    /// Gives the MTP block's KV the rows it lacks, those of accepted drafts; whether it has all of them then.
    fn catch_up(&mut self) -> Result<bool> {
        let n = self.tokens.len();
        if self.mtp.is_some() && (self.begun + 1..n).contains(&self.mtp_at) && self.mtp_at + NT > n {
            let rows = self.tokens[self.mtp_at..].to_vec();
            self.run(&rows, self.mtp_at, Do::Row)?;
        }
        Ok(self.mtp.is_none() || self.mtp_at == n)
    }

    /// Takes a snapshot of the delta nets' states, which cannot go back otherwise.
    pub fn save(&mut self) -> Result<()> {
        let at = self.tokens.len();
        if at == 0 || self.back > 0 || self.snaps.iter().any(|s| s.0 == at) {
            return Ok(());
        }
        let b = if self.snaps.len() == SNAPS {
            let at: Vec<usize> = self.snaps.iter().map(|s| s.0).collect();
            self.snaps.remove(convo::least(&at, usize::MAX).unwrap()).1
        } else { Buffer::new(&self.ctx, self.bufs[1].size, Mem::Upload)? };
        self.keep_tails()?;
        self.copy_state(&self.bufs[1], &b)?;
        self.snaps.push((at, b));
        self.snaps.sort_by_key(|s| s.0);
        Ok(())
    }

    fn copy_state(&self, from: &Buffer, to: &Buffer) -> Result<()> {
        let c = &self.cmds[0];
        c.begin(false)?.transfer_barrier().copy(from, 0, to, 0, from.size).transfer_barrier().end()?;
        c.submit_wait()
    }

    /// Puts an image of `encode_image` at `start` of the prompt to come.
    pub fn add_image(&mut self, key: u64, start: usize, n: usize, emb: Vec<f32>) -> Result<()> {
        convo::add_image(&mut self.images, D, (key, start, n, 1), emb)
    }

    pub fn has_image(&self, start: usize) -> bool {
        self.images.iter().any(|im| im.start == start)
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The MTP block's scores for the token after `next`, the tokens chosen since its last draft (all but the last have run),
    /// and which tokens they are of: the common ones and those of the context.
    pub fn draft(&mut self, next: &[u32]) -> Result<(&[f32], &[u32])> {
        let Some(short) = &mut self.short else { bail!("no MTP block") };
        let mut rows = short.take(&self.tokens, next);
        if !rows.is_empty() {
            rows.reverse();
            let mut seen = std::collections::HashSet::new();
            rows.retain(|r| seen.insert(r.0));
            let (c, from, n) = (&self.cmds[0], self.head.parts[0].w - self.bufs[0].addr, short.row as u64);
            c.begin(false)?.transfer_barrier();
            rows.iter().for_each(|&(h, t)| { c.copy(&self.bufs[0], from + t as u64 * n, &short.buf, h as u64 * n, n); });
            c.transfer_barrier().end()?;
            c.submit_wait()?;
        }
        self.run(next, self.tokens.len() + 1 - next.len(), Do::Draft)?;
        let ids = &self.short.as_ref().unwrap().token;
        Ok((&self.scores(1)[..ids.len()], ids))
    }

    /// The scores for the token after `token`, which the draft just made (of `rows` tokens) chose: the block once more, on
    /// its own output. Its KV row is a guess, which the next draft replaces.
    pub fn draft_next(&mut self, token: u32, rows: usize) -> Result<(&[f32], &[u32])> {
        let at = self.mtp_at;
        self.chain = Some(rows);
        let done = self.run(&[token], self.tokens.len() + 1, Do::Draft);
        (self.chain, self.mtp_at) = (None, at);
        done?;
        let ids = &self.short.as_ref().unwrap().token;
        Ok((&self.scores(1)[..ids.len()], ids))
    }

    /// Instead of `draft`, when the drafts come from elsewhere: only what the block must know of `next` for its later ones.
    pub fn skip_draft(&mut self, next: &[u32]) -> Result<()> {
        ensure!(self.mtp.is_some(), "no MTP block");
        self.run(next, self.tokens.len() + 1 - next.len(), Do::Row)
    }

    /// Takes back the last `n` tokens of a step, all but its first at most.
    pub fn rewind(&mut self, n: usize) {
        assert!(self.back == 0 && n < NT && self.tokens.len() > self.begun + n);
        self.tokens.truncate(self.tokens.len() - n);
        self.back = n;
    }

    fn scores(&self, rows: usize) -> &[f32] {
        // SAFETY: mapped, and the GPU is idle until the next call
        unsafe { std::slice::from_raw_parts(self.logits.ptr() as *const f32, self.vocab * rows) }
    }

    /// Runs up to NT tokens; the logits of each, where the GPU left them.
    pub fn verify_view(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        ensure!(tokens.len() <= NT && self.tokens.len() + tokens.len() <= self.max_ctx, "too many tokens");
        self.run(tokens, self.tokens.len(), Do::Verify)?;
        self.tokens.extend_from_slice(tokens);
        Ok(self.scores(tokens.len()))
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.prefill(&[token])
    }

    /// Runs `tokens`; the logits of the last.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_with(tokens, &mut |_| true)
    }

    /// `prefill`, calling `progress` with the tokens done after each chunk; false stops there, without logits.
    pub fn prefill_with(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize) -> bool) -> Result<Vec<f32>> {
        let all = self.advance(tokens, progress)?;
        Ok(if tokens.is_empty() || !all { Vec::new() } else { self.logits.read(0, self.vocab) })
    }

    /// Whether it got to the end.
    fn advance(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize) -> bool) -> Result<bool> {
        ensure!(self.tokens.len() + tokens.len() <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        // (not only long ones: experts that pass through come sooner than those that need a place)
        if tokens.len() > FEW && self.x.streams() {
            return self.advance_long(tokens, progress);
        }
        let mut done = 0;
        for c in tokens.chunks(CHUNK) {
            done += c.len();
            self.run(c, self.tokens.len(), Do::Read(done == tokens.len()))?;
            self.tokens.extend_from_slice(c);
            if done < tokens.len() && convo::snap_due(self.tokens.len(), c.len()) {
                self.save()?;
            }
            if !progress(done) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The embeddings of tokens at position `at` on, or of the images there.
    fn embed(&self, toks: &[u32], at: usize, emb: &mut [f32]) -> Result<()> {
        let table = self.w.gguf.get("token_embd.weight")?;
        let (rows, bytes) = (self.embd.as_deref().unwrap_or(table.data), table.ty.row_bytes(D));
        let images = &self.images;
        let row = |(i, (o, &t)): (usize, (&mut [f32], &u32))| {
            if let Some(e) = convo::image_row(images, D, at + i) {
                return o.copy_from_slice(e);
            }
            let mut v = [0f32; D]; // (the buffer is write-combined)
            dequant_row(table.ty, &rows[t as usize * bytes..][..bytes], &mut v);
            o.copy_from_slice(&v);
        };
        if toks.len() <= FEW { // (waking the threads takes longer)
            emb.chunks_mut(D).zip(toks).enumerate().for_each(row);
        } else {
            emb.par_chunks_mut(D).zip(toks).enumerate().for_each(row);
        }
        Ok(())
    }

    /// Runs up to CHUNK tokens from position `pos0` on.
    fn run(&mut self, toks: &[u32], pos0: usize, what: Do) -> Result<()> {
        let tn = toks.len();
        let trunk = matches!(what, Do::Read(_) | Do::Verify);
        let mtp = self.mtp.as_ref().filter(|_| what != Do::Verify);
        self.x.set_kv(((pos0 + tn).div_ceil(256) * self.pg as usize * 4096) as u64);
        self.hot = hot_from(self.hot, pos0 + tn);
        self.input.write(0, &[pos0 as u32, 0, self.hot as u32]);
        // SAFETY: mapped, and the GPU is idle
        self.embed(toks, pos0, unsafe { std::slice::from_raw_parts_mut(self.input.ptr().add(256) as *mut f32, tn * D) })?;
        // A step of a few tokens is submitted without waiting for its routes: the GPU waits at each layer until its experts are there.
        let few = tn <= FEW;
        if few {
            self.x.wake();
            self.events.iter().flatten().try_for_each(|e| e.reset())?;
            for li in 0..self.events.len() { // (see `Experts::chosen`)
                [route_at(li), guess_at(li)].iter().for_each(|&at| self.routes.write(at, &[u32::MAX; USED * FEW]));
            }
        }
        let (mut chose, mut served) = (Vec::new(), 0);
        let r = Rec { cmds: &self.cmds, cur: Default::default(), p: &self.p, prof: self.prof.as_ref(), labels: Default::default(), tn };
        let (s, p, t32) = (&self.s, &self.p, tn as u32);
        self.routed[0].reset()?;
        r.cmd().begin(false)?.barrier();
        if let Some(ts) = &self.prof {
            r.cmd().reset_timestamps(ts).timestamp(ts, 0);
        }
        // (at the end of `big`, which is free whenever a product starts)
        let shelf = Shelf::new(self.bufs[2].addr + self.bufs[2].size - SHELF_ONE as u64, false);
        let st = Step { r: &r, p, s: *s, tn, pos0, few, back: self.back, params: self.input.addr, pg: self.pg, kvf: self.kvf, shelf: &shelf };
        let gemm = |label: &str, m: &Lin, a: u64, y: u64, ldy: usize, flags: u32, barrier: bool| st.gemm(label, m, a, y, ldy, flags, barrier);
        let mix = |kind: usize, m: &Mix, u: u64, x: u64| st.mix(kind, m, u, x);
        let ops = |label: &str, mode: usize, groups: [u32; 3], a: [u64; 5], eps: f32| st.ops(label, mode, groups, a, eps);
        let big = |n: usize| st.big(n);
        // the trunk's output for position i of its last step, and for the one before this step
        let hidden = |i: usize| s.hidden + (i * 2 * D) as u64;
        let before = self.bufs[1].addr + self.bufs[1].size - 2 * D as u64;
        let keep = |from: u64| r.go("ring", &p.copy, [(D / 512) as u32, 1, 1], Push::new().u64(from).u64(before).u32(D as u32 / 2), true);
        let emb = self.input.addr + 256;
        let hint = |li: usize| [self.hints.addr + (li % 2 * HINTS / 2) as u64, self.hints.addr + (HINTS + li * EXPERTS * 4) as u64];
        let n = if trunk { self.layers.len() } else { 0 };
        if trunk {
            if self.back > 0 {
                keep(hidden(pos0 - 1 - self.begun));
            }
            mix(0, &self.start, emb, s.x);
        }
        for (i, l) in self.layers[..n].iter().chain(mtp.map(|m| &m.layer)).enumerate() {
            let rows_only = i == n && what != Do::Draft;
            if few && i == 1 && trunk {
                // the GPU starts while the rest is recorded
                r.cmd().end()?;
                r.cmd().submit()?;
                r.cur.set(r.cur.get() + 1);
                r.cmd().begin(false)?.barrier();
            }
            if let Some(m) = mtp && i == n {
                let (h0, h) = if let Some(rows) = self.chain { (s.x + (2 * D * (rows - 1)) as u64, 0) } else if trunk { (before, hidden(0)) } else { (hidden(pos0 - 1 - self.begun), hidden(pos0 - self.begun)) };
                ops("mtp input", MTP_IN, [t32, 1, 1], [emb, s.big, m.norms, h0, h], EPS);
                gemm("mtp input", &m.proj, s.big, s.y, D, 0, true);
                mix(0, &m.start, s.y, s.x);
            }
            if let Mlp::Moe { li, router, bias, .. } = &l.mlp && !rows_only {
                let to = self.routes.addr + if few { route_at(*li) as u64 } else { 0 };
                let push = Push::new().u64(s.y2).u64(to).u64(*bias).u64(s.wts).u64(s.latent).f32(EPS).u32((USED * CHUNK) as u32);
                let [was, off] = if few && *li > 0 && *li < self.guess.len() { hint(*li) } else { [0; 2] };
                let push = push.u64(was).u64(off);
                gemm("router", router, s.short, s.y2, EXPERTS + LATENT, 0, true);
                // (in a small step beside the mixer's first product: the CPU watches for what it writes)
                r.go("route", &p.ops[ROUTE], [t32, 1, 1], push, !few);
                if !few {
                    r.cmd().set_host(&self.routed[r.cur.get()]);
                }
            }
            st.mixer(l, rows_only);
            if rows_only {
                break;
            }
            // (what the trunk ends with stays, for the MTP block)
            let x = if i + 1 == n { s.hidden } else { s.x };
            mix(1, &l.mix[0], s.y, if let Mlp::None = l.mlp { x } else { s.x });
            match &l.mlp {
                Mlp::None => {}
                Mlp::Dense([up, down]) => {
                    gemm("ffn", up, s.x, s.big, up.n(), RELU2, true);
                    gemm("ffn", down, s.big, s.y, D, 0, true);
                    mix(1, &l.mix[1], s.y, x);
                }
                Mlp::Moe { li, shared: [up, down], norm, up: latent_up, .. } => {
                    let (act, out) = (s.big, big(USED * FF / 2));
                    let shared = big(USED * (FF + LATENT) / 2);
                    if few {
                        // While the CPU may still be at it: the shared expert, and what the next layer will choose if the experts of
                        // this one change little (the mixer's `mix` left its router's input).
                        let guess = if i < n { self.guess.get(li + 1) } else { None };
                        let [gy, off] = hint(li + 1);
                        if let Some(g) = guess {
                            gemm("guess", &g.router, s.short, gy, EXPERTS + LATENT, 0, false);
                        }
                        gemm("shared", up, s.x, shared, FF, RELU2, true);
                        if let Some(g) = guess {
                            let push = Push::new().u64(gy).u64(self.routes.addr + guess_at(li + 1) as u64).u64(g.bias).u64(0).u64(0).f32(EPS).u32(0).u64(0).u64(off);
                            r.go("guess", &p.ops[GUESS], [t32, 1, 1], push, false);
                        }
                        gemm("shared", down, shared, s.y, D, 0, true);
                        r.cmd().wait_host(&self.events[*li][0]);
                        chose.push(*li);
                        let (table, e) = (self.x.table.addr + (li * EXPERTS * 8) as u64, &self.x.layers[*li]);
                        let ids = s.wts + (4 * USED * CHUNK) as u64;
                        for (label, t, a, y, off, mode, div) in [("experts up", &e.up, s.latent, act, 0, 3, USED as u32), ("experts down", &e.down, act, out, e.down_off, 2, 1)] {
                            let push = Push::new().u64(a).u64(0).u64(y).u64(table).u64(ids);
                            let n = t.dims[1] as usize;
                            if mode == 2 {
                                r.cmd().wait_host(&self.events[*li][1]);
                            }
                            r.op(label, p.lin.few_op(ty_id(t.ty)?, (n, t.cols()), (tn * USED, 1), push, [mode, n as u32, off as u32, div]), true);
                        }
                        ops("experts sum", MERGE, [t32, 1, 1], [out, s.latent, *norm, s.wts, 0], EPS);
                        gemm("latent up", latent_up, s.latent, s.y2, D, 0, true);
                        mix(2, &l.mix[1], s.y, x);
                        if chose.len() % SEGMENT == 0 {
                            r.cmd().end()?;
                            r.cmd().submit()?;
                            r.cur.set(r.cur.get() + 1);
                            r.cmd().begin(false)?.barrier();
                            if chose.len() == SEGMENT {
                                self.x.tend(); // (while the GPU works)
                            }
                        }
                        // (what is not submitted yet has not chosen)
                        while served < chose.len() / SEGMENT * SEGMENT && Experts::chosen(&self.routes, route_at(chose[served]), tn) {
                            self.x.serve(chose[served], tn, &self.events, &self.routes, &mut self.waits)?;
                            served += 1;
                        }
                        continue;
                    }
                    gemm("shared", up, s.x, shared, FF, RELU2, true);
                    gemm("shared", down, shared, s.y, D, 0, true);
                    self.x.fetch(*li, tn, &r, &self.routed, &self.routes, &mut self.waits, |x, k, need| {
                        // this command buffer's lists: the experts' rows [a = 10 token + slot], and tiles of up to 256 of them
                        let at = k * (LIST + TILES);
                        let (mut list, mut tiles) = (Vec::new(), vec![0u32; 4]);
                        for (e, rows) in need {
                            for c in rows.chunks(256) {
                                tiles.extend([*e as u32, list.len() as u32, c.len() as u32, 0]);
                                list.extend_from_slice(c);
                            }
                        }
                        tiles[0] = tiles.len() as u32 / 4 - 1;
                        self.lists.write(at, &list);
                        self.lists.write(at + LIST, &tiles);
                        let (table, at) = (x.table.addr + (li * EXPERTS * 8) as u64, self.lists.addr + at as u64);
                        let l = &x.layers[*li];
                        for (label, t, a, y, off, mode) in [("experts up", &l.up, s.latent, act, 0, 3), ("experts down", &l.down, act, out, l.down_off, 2)] {
                            let (k, n) = (t.cols() as u32, t.dims[1] as u32);
                            let push = Push::new().u64(a).u64(0).u64(y).u64(table).u64(at).u64(at + LIST as u64)
                                .u32(t32).u32(n).u32(k).u32(mode).u32(n).u32(off as u32).u32(0).u64(p.lin.grid.addr);
                            r.go(label, &p.lin.f16_gemm(ty_id(t.ty)?), [n / 64, tiles[0], 1], push, true);
                        }
                        Ok(())
                    })?;
                    ops("experts sum", MERGE, [t32, 1, 1], [out, s.latent, *norm, s.wts, 0], EPS);
                    gemm("latent up", latent_up, s.latent, s.y2, D, 0, true);
                    mix(2, &l.mix[1], s.y, x);
                }
            }
        }
        if trunk {
            keep(hidden(tn - 1));
        }
        let rows = match what { Do::Read(last) => last as usize, Do::Verify => tn, Do::Draft => 1, Do::Row => 0 };
        if rows > 0 {
            let x = if trunk { s.hidden } else { s.x } + (2 * D * (tn - rows)) as u64;
            let short = self.short.as_ref().filter(|_| what == Do::Draft).map(|s| s.lin());
            let head = short.as_ref().unwrap_or(&self.head);
            match &self.signs {
                Some(signs) if short.is_none() => signs.score(&p.lin, head, x, rows, s.big, self.logits.addr).into_iter().for_each(|op| r.op("output", op, true)),
                _ => p.lin.few(head, x, rows, self.logits.addr, head.n(), 0).for_each(|op| r.op("output", op, true)),
            }
        }
        r.cmd().host_barrier().end()?;
        r.cmd().submit()?;
        let mut result = Ok(());
        for &li in &chose[served..] {
            if result.is_ok() {
                result = self.x.serve(li, tn, &self.events, &self.routes, &mut self.waits);
            }
            if result.is_err() {
                self.events[li].iter().try_for_each(|e| e.set())?; // (the GPU must not wait for ever)
            }
        }
        if few {
            // (waiting in the kernel wakes up late)
            while !r.cmd().done() {
                std::hint::spin_loop();
            }
        }
        r.cmds.iter().try_for_each(|c| c.wait())?;
        result?;
        if !few {
            self.x.tend();
        }
        self.labels = r.labels.take();
        if trunk {
            (self.back, self.begun) = (0, pos0);
        }
        if what != Do::Verify {
            self.mtp_at = pos0 + tn;
        }
        Ok(())
    }

    /// With BANANA_PROFILE: the last step's GPU time in ms and dispatches by label.
    pub fn profile(&self) -> Result<Vec<(String, f64, usize)>> {
        let Some(ts) = &self.prof else { return Ok(Vec::new()) };
        let t = ts.read_ns(self.labels.len() as u32 + 1)?;
        let mut v: Vec<(String, f64, usize)> = Vec::new();
        for (l, w) in self.labels.iter().zip(t.windows(2)) {
            let ms = (w[1] - w[0]) / 1e6;
            match v.iter_mut().find(|x| x.0 == *l) {
                Some(x) => (x.1, x.2) = (x.1 + ms, x.2 + 1),
                None => v.push((l.clone(), ms, 1)),
            }
        }
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.push(("whole step".into(), (t[t.len() - 1] - t[0]) / 1e6, 1));
        Ok(v)
    }

    /// Experts read from the file since the model was loaded, and those copied from VRAM back to RAM.
    pub fn moves(&self) -> [u64; 2] {
        [self.x.from_file, self.x.saves]
    }

    /// Of the experts used, how many were in VRAM.
    pub fn cache_hit_rate(&self) -> f64 {
        1.0 - self.x.misses as f64 / self.x.uses.max(1) as f64
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.x.save_profile();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The delta net of a small step (nc_delta.comp) gives the bits of the three kernels of the prompt, for a token alone as among others
    /// (no model needed).
    #[test]
    fn delta_step() -> Result<()> {
        let ctx = Arc::new(Context::new(false)?);
        let p = pipelines(&ctx, 2)?;
        let rnd = |n: usize, seed: usize, scale: f32, add: f32| -> Vec<f32> { (0..n).map(|i| (((i + seed).wrapping_mul(2654435761) >> 7 & 0xffff) as f32 / 32768.0 - 1.0) * scale + add).collect() };
        for tn in 1..=FEW {
            for pos in [5, 1006, 2003, 3004, 4001] {
                let mut a = Arena { base: 0, off: 0 };
                let [proj, conv, ring, dt, rate, norm, state, from, mid, dq, o, params] = [tn * DELTA, 4 * QKV, 8 * QKV, 24, 24, 1536, STATE / 4, STATE / 4, STATE / 2, tn * (QKV + 96), tn * 1536, 64].map(|n| a.f32s(n));
                let run = |new: bool, single: bool| -> Result<Vec<Vec<f32>>> {
                    let b = Buffer::new(&ctx, a.off, Mem::Readback)?;
                    b.bytes_mut().fill(0);
                    b.write(proj as usize, &rnd(tn * DELTA, pos, 2.0, 0.1));
                    b.write(conv as usize, &rnd(4 * QKV, 2, 0.5, 0.2));
                    b.write(ring as usize, &rnd(8 * QKV, 3, 2.0, 0.0));
                    b.write(dt as usize, &rnd(24, 4, 1.0, 0.0));
                    b.write(rate as usize, &rnd(24, 5, 0.05, -0.1));
                    b.write(norm as usize, &rnd(1536, 6, 0.5, 1.0));
                    b.write(from as usize, &rnd(STATE / 4, 7, 0.1, 0.0));
                    (0..tn).for_each(|t| b.write(params as usize + 16 * t, &[(pos + t) as u32]));
                    let at = |v: u64| b.addr + v;
                    let c = Cmd::new(&ctx)?;
                    c.begin(false)?.barrier();
                    if new && single { // a token a step
                        for t in 0..tn {
                            let (pr, o) = (at(proj) + (4 * t * DELTA) as u64, at(dq) + (2 * t * 1536) as u64);
                            let push = Push::new().u64(pr).u64(at(conv)).u64(at(ring)).u64(at(dt)).u64(at(rate)).u64(o).u64(at(norm)).u64(at(state)).u64(at(if t == 0 { from } else { state })).u64(at(mid)).u64(at(params) + 16 * t as u64);
                            c.dispatch(&p.delta[0], [24, 1, 1], &push.0).barrier();
                        }
                    } else if new {
                        let push = Push::new().u64(at(proj)).u64(at(conv)).u64(at(ring)).u64(at(dt)).u64(at(rate)).u64(at(dq)).u64(at(norm)).u64(at(state)).u64(at(from)).u64(at(mid)).u64(at(params));
                        c.dispatch(&p.delta[tn - 1], [24, 1, 1], &push.0);
                    } else {
                        let t32 = tn as u32;
                        let push = Push::new().u64(at(proj)).u64(at(conv)).u64(at(ring)).u64(at(dt)).u64(at(rate)).u64(at(dq)).u64(at(params)).f32(1e-6);
                        c.dispatch(&p.delta_prep, [(QKV / 128) as u32, t32, 1], &push.0).barrier();
                        for t in 0..tn {
                            c.dispatch(&p.copy, [(QKV / 256) as u32, 1, 1], &Push::new().u64(at(proj) + (t * DELTA * 4) as u64).u64(at(ring) + (((pos + t) % 8) * QKV * 4) as u64).u32(QKV as u32).0);
                        }
                        c.dispatch(&p.delta_scan, [48, 1, 1], &Push::new().u64(at(dq)).u64(at(state)).u64(at(o)).u32(t32).u32(0).u64(at(from)).u64(at(mid)).0).barrier();
                        c.dispatch(&p.ops[DELTA_OUT], [24, t32, 1], &Push::new().u64(at(o)).u64(at(dq)).u64(at(norm)).u64(at(proj) + 4 * QKV as u64).u64(0).f32(EPS).u32(DELTA as u32).0);
                    }
                    c.host_barrier().end()?;
                    c.submit_wait()?;
                    let out: Vec<f32> = b.read::<u16>(dq as usize, tn * 1536).into_iter().map(model::quant::f16_to_f32).collect();
                    Ok(vec![out, b.read(state as usize, STATE / 4), b.read(ring as usize, 8 * QKV), b.read(mid as usize, STATE / 2)])
                };
                let (old, new, one) = (run(false, false)?, run(true, false)?, run(true, true)?);
                let bits = |v: &Vec<f32>| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                for (i, what) in ["output", "state", "last channels", "earlier states"].iter().enumerate() {
                    assert!(bits(&old[i]) == bits(&new[i]), "{tn} tokens at {pos}: {what}");
                    assert!(i == 3 || bits(&one[i]) == bits(&new[i]), "{tn} tokens at {pos}, one by one: {what}");
                }
            }
        }
        Ok(())
    }

    /// The selection (q4_pselect.comp) takes the best TOP keys, of equal ones the first, however many there are (no model needed).
    #[test]
    fn selection() -> Result<()> {
        let ctx = Arc::new(Context::new(false)?);
        let p = pipelines(&ctx, KV_Q2R)?;
        // (`kinds`: how many different scores there are)
        for (n, kinds) in [(5000, 65536), (FULL, 65536), (FULL + 1, 65536), (600_001, 300), (MOST, 65536), (MOST, 40), (MOST, 1)] {
            let scores: Vec<u16> = (0..n as u64).map(|i| (((i * i * 7 + i + 11).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % kinds) as u16).collect();
            let b = Buffer::new(&ctx, (256 + 4 * TOP + 2 * MOST) as u64, Mem::Readback)?;
            b.write(0, &[n as u32 - 1]);
            b.write(256 + 4 * TOP, &scores);
            let push = Push::new().u64(b.addr + (256 + 4 * TOP) as u64).u64(b.addr + 256).u64(b.addr).u32(TOP as u32).u32(0).u32(MOST as u32);
            let c = Cmd::new(&ctx)?;
            c.begin(false)?.barrier();
            c.dispatch(&p.pselect, [1, 1, 1], &push.0).host_barrier().end()?;
            c.submit_wait()?;
            let mut want: Vec<u32> = (0..n as u32).collect();
            want.sort_by_key(|&i| (std::cmp::Reverse(scores[i as usize]), i));
            want.truncate(TOP);
            want.sort();
            assert!(b.read::<u32>(256, TOP) == want, "{n} keys of {kinds} scores");
        }
        Ok(())
    }

    /// An ablated write is a plain one of what the directions leave of it (no model needed).
    #[test]
    fn ablated_mix() -> Result<()> {
        let ctx = Arc::new(Context::new(false)?);
        let p = pipelines(&ctx, 2)?;
        let rnd = |n: usize, seed: usize| -> Vec<f32> { (0..n).map(|i| ((i + seed).wrapping_mul(2654435761) >> 7 & 0xffff) as f32 / 32768.0 - 1.0).collect() };
        const T: usize = 5;
        let (u, u2, dir) = (rnd(T * D, 1), rnd(T * D, 2), rnd(3 * D, 3).iter().map(|v| v / 40.0).collect::<Vec<_>>());
        let left: Vec<f32> = u.chunks(D).zip(u2.chunks(D)).flat_map(|(a, b)| {
            let u: Vec<f32> = a.iter().zip(b).map(|(a, b)| a + b).collect();
            let along: Vec<f32> = dir.chunks(D).map(|d| d.iter().zip(&u).map(|(d, u)| d * u).sum()).collect();
            (0..D).map(|i| u[i] - (0..3).map(|k| along[k] * dir[k * D + i]).sum::<f32>()).collect::<Vec<_>>()
        }).collect();
        let mut a = Arena { base: 0, off: 0 };
        let [s, ua, u2a, par, norm, o, short, dira] = [T * 3 * D, T * D, T * D, 18, D, T * D / 2, T * D / 2, 3 * D].map(|n| a.f32s(n));
        let run = |kind: usize, u: &[f32], dir_at: u64| -> Result<(Vec<f32>, Vec<u16>)> {
            let b = Buffer::new(&ctx, a.off, Mem::Readback)?;
            for (at, v) in [(s, &rnd(T * 3 * D, 4)[..]), (ua, u), (u2a, &u2), (par, &rnd(18, 5)), (norm, &rnd(D, 6)), (dira, &dir)] {
                b.write(at as usize, v);
            }
            let at = |v: u64| b.addr + v;
            let push = Push::new().u64(at(s)).u64(at(ua)).u64(at(u2a)).u64(at(par)).u64(at(norm)).u64(at(norm)).u64(at(o)).u64(at(short)).u64(if dir_at > 0 { at(dir_at) } else { 0 }).f32(EPS);
            let c = Cmd::new(&ctx)?;
            c.begin(false)?.barrier();
            c.dispatch(&p.mix[kind][1], [T as u32, 1, 1], &push.0).host_barrier().end()?;
            c.submit_wait()?;
            Ok((b.read(s as usize, T * 3 * D), b.read(o as usize, T * D)))
        };
        let (want, got, off) = (run(1, &left, 0)?, run(4, &u, dira)?, run(2, &u, 0)?);
        let far = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let f = |v: &[u16]| v.iter().map(|&v| model::quant::f16_to_f32(v)).collect::<Vec<_>>();
        let (s, o) = (far(&want.0, &got.0), far(&f(&want.1), &f(&got.1)));
        let (s0, o0) = (far(&want.0, &off.0), far(&f(&want.1), &f(&off.1)));
        eprintln!("  streams apart {s:.1e}, reads {o:.1e}; without ablation {s0:.1e}, {o0:.1e}");
        assert!(s < 1e-4 && o < 2e-3 && s0 > 1e-2 && o0 > 1e-2);
        Ok(())
    }
}
