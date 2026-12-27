//! Speculative decoding with Muse's DFlash-2 drafter: 5 bidirectional layers over a block of the last token and 15 masks,
//! attending to features of the last 2048 tokens' residuals (`tap`, `feed`). One pass gives 16 candidates for each
//! of the 15 positions; which one continues the text best depends on the one picked before it (`Engine::draft_scores`).

use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use model::gguf::Tensor;
use model::muse::Drafter;
use model::quant::bf16_to_f32;
use vk::{Buffer, Context, Pipeline, Push};

use crate::blocks::{Blocks, CHAIN, HD, KV_F16, Shape};
use crate::lin::{ADD, Lin};
use crate::pack::Packer;
use super::{D, Engine, HQ, RING, ROWS, SHAPE, Span};

const NKV: usize = 8;
const DRAFT: Shape = Shape { kv_heads: NKV, gated: false, ..SHAPE };
/// Columns of a qkv row: q | k | v.
const QKV: usize = DRAFT.qkv();
/// Bytes of K/V per position and layer (f16), and of all the rings.
pub const KV_STRIDE: usize = 2 * NKV * HD * 2;
pub const LAYERS: usize = 5;
pub const KV_BYTES: usize = LAYERS * RING * KV_STRIDE;
/// Row stride of a convolution's dynamic part (4 x 416 values, padded).
const DYN: usize = 1792;
pub const RANK: usize = 256;
/// Tokens of a block: the last one and those drafted after it.
pub const BLOCK: usize = 16;

/// Tokens that `draft_all` drafts at once for each of `n` sessions, the known first one included: whole blocks for as many as fit
/// a pass, else halves or quarters, as a step has few rows for each then.
pub fn block(n: usize) -> usize {
    [BLOCK, BLOCK / 2].into_iter().find(|b| n * b <= ROWS).unwrap_or(BLOCK / 4)
}
/// Candidates per position.
pub const TOP: usize = 16;
/// Key-range splits of its attention: 8 KV heads x 4 token groups x 12 waves.
const SPLITS: usize = 12;

struct Layer {
    attn_norm: u64,
    ffn_norm: u64,
    q_norm: u64,
    k_norm: u64,
    qkv: Lin,
    o: Lin,
    gateup: Lin,
    down: Lin,
    /// Around attention and the FFN: base coefficients and the projection to the dynamic ones.
    conv: [(u64, Lin); 2],
}

pub struct Draft {
    blocks: Blocks,
    dattn: Arc<Pipeline>,
    conv: Arc<Pipeline>,
    top: Arc<Pipeline>,
    taps: Vec<usize>,
    mask: u32,
    eps: f32,
    rope_base: f32,
    /// A part per tap.
    fc: Vec<Lin>,
    ctx_norm: u64,
    output_norm: u64,
    layers: Vec<Layer>,
    sel: Lin,
    /// BF16 [vocab][RANK] of a token as predecessor and as successor.
    prev: Vec<u8>,
    next: Vec<u8>,
}

/// What a session's last block came to.
#[derive(Default)]
pub(super) struct Drafted {
    /// Candidates and their own scores, by position.
    cands: Vec<([u32; TOP], [f32; TOP])>,
    /// The selector's [position][RANK], from the block's first token on.
    gate: Vec<f32>,
}

/// The rows of Q or K projections, reordered within each head from RoPE pairs (i, i + 64) to (2i, 2i + 1).
fn interleave<T>(v: impl ExactSizeIterator<Item = T>) -> Vec<T> {
    let mut v: Vec<Option<T>> = v.map(Some).collect();
    (0..v.len()).map(|i| v[i / HD * HD + i % HD / 2 + i % 2 * (HD / 2)].take().unwrap()).collect()
}

fn q4k_rows(t: &Tensor) -> Result<std::slice::ChunksExact<'_, u8>> {
    ensure!(t.ty == model::ggml::GgmlType::Q4K, "expected Q4_K, got {:?}", t.ty);
    Ok(t.data.chunks_exact(t.ty.row_bytes(t.cols())))
}

impl Draft {
    pub fn load(ctx: &Arc<Context>, w: &Drafter) -> Result<(Buffer, Self)> {
        let mut pk = Packer::new();
        let part = w.fc.ty.row_bytes(D);
        let fc = (0..w.taps.len()).map(|i| Ok(pk.q4_rows(q4k_rows(&w.fc)?.map(|r| &r[i * part..(i + 1) * part]).collect()))).collect::<Result<_>>()?;
        let layers = w.layers.iter().map(|l| {
            let mut qkv = interleave(q4k_rows(&l.q)?);
            qkv.extend(interleave(q4k_rows(&l.k)?));
            qkv.extend(q4k_rows(&l.v)?);
            Ok(Layer {
                attn_norm: pk.f32s(&l.attn_norm),
                ffn_norm: pk.f32s(&l.ffn_norm),
                q_norm: pk.f32s(&interleave(l.q_norm.iter().copied())),
                k_norm: pk.f32s(&interleave(l.k_norm.iter().copied())),
                qkv: pk.q4_rows(qkv),
                o: pk.q4(&[&l.o])?,
                gateup: pk.q4(&[&l.ffn_gate, &l.ffn_up])?,
                down: pk.q4(&[&l.ffn_down])?,
                conv: [0, 1].map(|i| (pk.f32s(&l.conv[i].0), pk.i8(&l.conv[i].1))),
            })
        }).collect::<Result<_>>()?;
        let blocks = Blocks::new(ctx, DRAFT)?;
        let mut d = Self {
            dattn: blocks.pipe("muse_dattn", shaders::MUSE_DATTN)?,
            conv: blocks.pipe("muse_conv", shaders::MUSE_CONV)?,
            top: blocks.pipe("top", shaders::TOP)?,
            blocks,
            taps: w.taps.clone(),
            mask: w.mask,
            eps: w.eps,
            rope_base: w.rope_base,
            fc,
            ctx_norm: pk.f32s(&w.ctx_norm),
            output_norm: pk.f32s(&w.output_norm),
            layers,
            sel: pk.i8(&w.sel_hidden),
            prev: w.sel_prev.data.to_vec(),
            next: w.sel_next.data.to_vec(),
        };
        let buf = pk.upload(ctx)?;
        w.gguf.release_except(&[]);
        for a in [&mut d.ctx_norm, &mut d.output_norm] {
            *a += buf.addr;
        }
        d.fc.iter_mut().for_each(|l| l.rebase(buf.addr));
        d.sel.rebase(buf.addr);
        for l in &mut d.layers {
            for a in [&mut l.attn_norm, &mut l.ffn_norm, &mut l.q_norm, &mut l.k_norm] {
                *a += buf.addr;
            }
            for m in [&mut l.qkv, &mut l.o, &mut l.gateup, &mut l.down] {
                m.rebase(buf.addr);
            }
            for (b, p) in &mut l.conv {
                *b += buf.addr;
                p.rebase(buf.addr);
            }
        }
        Ok((buf, d))
    }
}

impl Engine {
    /// Before target layer `li`: adds its input residual's share to the context features.
    pub(super) fn tap(&self, d: &Draft, li: usize, t: usize, mp: usize) {
        let Some(i) = d.taps.iter().position(|&l| l == li) else { return };
        let ff = (self.s.ff, self.s.ffs);
        self.norm(t, mp, self.s.x, None, ff);
        self.gemm(&d.fc[i], ff, self.s.feat, D, mp, if i == 0 { 0 } else { ADD });
    }

    /// The tokens' context features -> K/V in the drafter's rings.
    pub(super) fn feed(&self, d: &Draft, spans: &[Span], t: usize, mp: usize) {
        let a8 = (self.s.a8, self.s.as8);
        self.norm(t, mp, self.s.feat, Some((d.ctx_norm, d.eps)), a8);
        for (i, l) in d.layers.iter().enumerate() {
            self.gemm(&l.qkv.rows(HQ, QKV - HQ), a8, self.s.y + 4 * HQ as u64, QKV, mp, 0);
            for x in spans {
                self.draft_rope(d, l, x, self.draft_ring(x.session, i), RING);
            }
            self.cmd.barrier();
        }
    }

    /// Q (in `y`) and K normed and rotated, K/V to `kv`.
    fn draft_rope(&self, d: &Draft, l: &Layer, x: &Span, kv: u64, ring: usize) {
        let y = self.s.y + (x.r0 * QKV * 4) as u64;
        d.blocks.rope_kv(y, (l.q_norm, l.k_norm, d.eps), d.blocks.joint(kv, KV_F16), KV_F16, Some(d.rope_base), ring, x.pos0, x.t, x.parents, None).push(&self.cmd);
    }

    /// Drafts the 15 tokens after `last`, the token the next step runs first.
    pub fn draft(&mut self, last: u32) -> Result<()> {
        self.draft_all(&[(self.cur, last)])
    }

    /// `draft` for several sessions (session, its last token), a `block` for each.
    pub fn draft_all(&mut self, lasts: &[(usize, u32)]) -> Result<()> {
        let b = block(lasts.len());
        lasts.chunks(ROWS / b).try_for_each(|c| self.draft_some(c, b))
    }

    fn draft_some(&mut self, lasts: &[(usize, u32)], b: usize) -> Result<()> {
        self.begin()?;   // it moves rows of the drafter's too, so before that is taken
        let d = self.draft.take().context("no drafter")?;
        let r = self.run_draft(&d, lasts, b);
        self.draft = Some(d);
        r?;
        for (k, &(i, _)) in lasts.iter().enumerate() {
            // those of the block's first token are not needed
            let cands = (k * b + 1..(k + 1) * b).map(|r| {
                let at = r * 8 * TOP;
                (self.logits.read(at, TOP).try_into().unwrap(), self.logits.read(at + 4 * TOP, TOP).try_into().unwrap())
            }).collect();
            let gate = self.logits.read(8 * TOP * ROWS + 4 * k * b * RANK, b * RANK);
            self.sessions[i].drafted = Drafted { cands, gate };
        }
        Ok(())
    }

    fn run_draft(&mut self, d: &Draft, lasts: &[(usize, u32)], b: usize) -> Result<()> {
        let mp = (lasts.len() * b).next_multiple_of(16);
        ensure!((1..=ROWS).contains(&mp), "drafts for {} sessions", lasts.len());
        let mut spans = Vec::with_capacity(lasts.len());
        for (k, &(session, last)) in lasts.iter().enumerate() {
            let mut block = vec![d.mask; b];
            block[0] = last;
            self.prepare_embed_rows(&block, k * b)?;
            spans.push(Span { session, r0: k * b, t: b, pos0: self.sessions[session].pos, kept: 0, parents: CHAIN, exact: false, few: true });
        }
        let s = &self.s;
        let a8 = (s.a8, s.as8);
        self.cmd.host_write_barrier();
        self.embed_gpu(mp, s.x, true);
        let mut parts = Vec::with_capacity(spans.len());
        let mut end = s.y + (mp * QKV * 4) as u64;
        for _ in &spans {
            let ml = d.blocks.parts(end, SPLITS, b);
            parts.push((end, ml.0));
            end = ml.1.next_multiple_of(256);
        }
        for (i, l) in d.layers.iter().enumerate() {
            self.conv_in(d, mp, b, l.attn_norm, &l.conv[0]);
            self.gemm(&l.qkv, a8, s.y, QKV, mp, 0);
            let new = |x: &Span| s.kv_tmp + (x.r0 * KV_STRIDE) as u64;
            spans.iter().for_each(|x| self.draft_rope(d, l, x, new(x), 0));
            self.cmd.barrier();
            let y = |x: &Span| s.y + (x.r0 * QKV * 4) as u64;
            for (x, &(part, ml)) in spans.iter().zip(&parts) {
                let push = Push::new().u64(y(x)).u64(new(x)).u64(self.draft_ring(x.session, i)).u64(part).u64(ml).u32(x.pos0 as u32).u32(SPLITS as u32).u32(b as u32);
                self.cmd.dispatch(&d.dattn, [NKV as u32, b as u32 / 4, SPLITS as u32], &push.0);
            }
            self.cmd.barrier();
            for (x, &(part, _)) in spans.iter().zip(&parts) {
                d.blocks.merge(y(x), part, SPLITS, (s.a8 + (x.r0 * HQ) as u64, s.as8 + 4 * x.r0 as u64), b, mp, b, (0, 0)).push(&self.cmd);
            }
            self.cmd.barrier();
            self.gemm(&l.o, a8, s.y, D, mp, 0);
            self.conv(d, mp, b, 0, l.conv[0].0, 1);
            self.conv_in(d, mp, b, l.ffn_norm, &l.conv[1]);
            self.ffn(&l.gateup, &l.down, mp, mp);
            self.conv(d, mp, b, 0, l.conv[1].0, 1);
            if i == 0 {
                super::go(&mut self.cmd, &mut self.head_start)?;
            }
        }
        self.norm(mp, mp, s.x, Some((d.output_norm, d.eps)), a8);
        self.gemm(&self.head, a8, s.y, self.head.n(), mp, 0);
        self.gemm(&d.sel, a8, self.logits.addr + (8 * TOP * ROWS) as u64, RANK, mp, 0);
        let push = Push::new().u64(s.y).u64(self.logits.addr).u32(self.vocab as u32).u32(self.head.n() as u32);
        self.cmd.dispatch(&d.top, [mp as u32, 1, 1], &push.0);
        self.cmd.host_barrier().end()?;
        self.cmd.submit_wait()
    }

    /// A sublayer's input: the normed residual through the convolution's first side.
    fn conv_in(&self, d: &Draft, mp: usize, b: usize, norm: u64, (base, proj): &(u64, Lin)) {
        let a8 = (self.s.a8, self.s.as8);
        self.norm(mp, mp, self.s.x, Some((norm, d.eps)), a8);
        self.gemm(proj, a8, self.s.feat, DYN, mp, 0);
        self.conv(d, mp, b, norm, *base, 0);
    }

    fn conv(&self, d: &Draft, mp: usize, b: usize, norm: u64, base: u64, side: u32) {
        let s = &self.s;
        let push = Push::new().u64(s.x).u64(s.y).u64(norm).u64(base).u64(s.feat).u64(s.a8).u64(s.as8).f32(d.eps).u32(side).u32(mp as u32).u32(b as u32);
        self.cmd.dispatch(&d.conv, [mp as u32, 1, 1], &push.0).barrier();
    }

    /// How many tokens were drafted for a session.
    pub fn drafted(&self, session: usize) -> usize {
        self.sessions[session].drafted.cands.len()
    }

    /// A session's candidates for the `i`th drafted token and their scores (logits, without the target's scale and cap), given the token `prev` before it.
    pub fn draft_scores(&self, session: usize, i: usize, prev: u32) -> ([u32; TOP], [f32; TOP]) {
        let d = self.draft.as_ref().expect("no drafter");
        let (ids, mut scores) = self.sessions[session].drafted.cands[i];
        let gate = &self.sessions[session].drafted.gate[(i + 1) * RANK..][..RANK];
        let code = |table: &[u8], id: u32, j: usize| {
            let o = (id as usize * RANK + j) * 2;
            bf16_to_f32(u16::from_le_bytes([table[o], table[o + 1]]))
        };
        let from: Vec<f32> = gate.iter().enumerate().map(|(j, g)| g * code(&d.prev, prev, j)).collect();
        for (s, &id) in scores.iter_mut().zip(&ids) {
            *s += from.iter().enumerate().map(|(j, f)| f * code(&d.next, id, j)).sum::<f32>();
        }
        (ids, scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::{Cmd, Mem};

    /// `top` against a sort, with many equal values (no model needed).
    #[test]
    fn top_of_rows() -> Result<()> {
        let ctx = Arc::new(Context::new(false)?);
        let pl = Blocks::new(&ctx, DRAFT)?.pipe("top", shaders::TOP)?;
        let (rows, n, ld) = (3, 201_003, 201_024);
        let out = 4 * rows * ld;
        let buf = Buffer::new(&ctx, (out + 8 * TOP * rows) as u64, Mem::Readback)?;
        let x: Vec<f32> = (0..rows * ld).map(|i| if i % ld < n { ((i * 2654435761) >> 7) as u16 as f32 / [64.0, 1.0, 4096.0][i / ld] - 9.0 } else { 1e9 }).map(|v| if v > 1e8 { v } else { v.floor() }).collect();
        buf.write(0, &x);
        let cmd = Cmd::new(&ctx)?;
        cmd.begin(false)?;
        cmd.dispatch(&pl, [rows as u32, 1, 1], &Push::new().u64(buf.addr).u64(buf.addr + out as u64).u32(n as u32).u32(ld as u32).0);
        cmd.host_barrier().end()?;
        cmd.submit_wait()?;
        for (r, x) in x.chunks(ld).enumerate() {
            let mut want: Vec<u32> = (0..n as u32).collect();
            want.sort_by(|&a, &b| x[b as usize].total_cmp(&x[a as usize]));   // stable: the first of equals
            want.truncate(TOP);
            assert_eq!(buf.read::<u32>(out + 8 * TOP * r, TOP), want);
            assert_eq!(buf.read::<f32>(out + 8 * TOP * r + 4 * TOP, TOP), want.iter().map(|&i| x[i as usize]).collect::<Vec<_>>());
        }
        Ok(())
    }
}
