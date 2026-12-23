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
use super::{D, Engine, HQ, RING, SHAPE};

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
    /// The layers' K/V rings.
    pub kv: u64,
    /// The last block's candidates and their own scores, by position.
    cands: Vec<([u32; TOP], [f32; TOP])>,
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
            kv: 0,
            cands: Vec::new(),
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

/// The `TOP` largest values of `v`, unordered.
fn top(v: &[f32]) -> ([u32; TOP], [f32; TOP]) {
    let (mut ids, mut best) = ([0; TOP], [f32::NEG_INFINITY; TOP]);
    let mut low = 0;
    for (c, chunk) in v.chunks(64).enumerate() {
        if chunk.iter().fold(false, |a, &x| a | (x > best[low])) {
            for (i, &x) in chunk.iter().enumerate() {
                if x > best[low] {
                    (ids[low], best[low]) = ((c * 64 + i) as u32, x);
                    low = (0..TOP).min_by(|&a, &b| best[a].total_cmp(&best[b])).unwrap();
                }
            }
        }
    }
    (ids, best)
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
    pub(super) fn feed(&self, d: &Draft, pos0: usize, t: usize, mp: usize, parents: u64) {
        let a8 = (self.s.a8, self.s.as8);
        self.norm(t, mp, self.s.feat, Some((d.ctx_norm, d.eps)), a8);
        for (i, l) in d.layers.iter().enumerate() {
            self.gemm(&l.qkv.rows(HQ, QKV - HQ), a8, self.s.y + 4 * HQ as u64, QKV, mp, 0);
            self.draft_rope(d, l, d.ring(i), pos0, t, RING, parents);
        }
    }

    /// Q (in `y`) and K normed and rotated, K/V to `kv`.
    fn draft_rope(&self, d: &Draft, l: &Layer, kv: u64, pos0: usize, t: usize, ring: usize, parents: u64) {
        d.blocks.rope_kv(self.s.y, (l.q_norm, l.k_norm, d.eps), kv, KV_F16, Some(d.rope_base), ring, pos0, t, parents).record(&self.cmd);
    }

    /// Drafts the 15 tokens after `last`, the token the next step runs first.
    pub fn draft(&mut self, last: u32) -> Result<()> {
        let mut d = self.draft.take().context("no drafter")?;
        let r = self.run_draft(&d, last);
        if r.is_ok() {
            use rayon::prelude::*;
            let rows = unsafe { std::slice::from_raw_parts(self.logits.ptr() as *const f32, BLOCK * self.head.n()) };
            d.cands = rows.par_chunks(self.head.n()).skip(1).map(|r| top(&r[..self.vocab])).collect();
        }
        self.draft = Some(d);
        r
    }

    fn run_draft(&mut self, d: &Draft, last: u32) -> Result<()> {
        let mut block = [d.mask; BLOCK];
        block[0] = last;
        self.prepare_embed_rows(&block)?;
        let s = &self.s;
        let a8 = (s.a8, s.as8);
        self.cmd.begin(false)?;
        self.cmd.host_write_barrier();
        self.embed_gpu(BLOCK, s.x, true);
        for (i, l) in d.layers.iter().enumerate() {
            self.conv_in(d, l.attn_norm, &l.conv[0]);
            self.gemm(&l.qkv, a8, s.y, QKV, BLOCK, 0);
            self.draft_rope(d, l, s.kv_tmp, self.pos, BLOCK, 0, CHAIN);
            let part = s.y + (BLOCK * QKV * 4) as u64;
            let part_ml = d.blocks.parts(part, SPLITS, BLOCK).0;
            let push = Push::new().u64(s.y).u64(s.kv_tmp).u64(d.ring(i)).u64(part).u64(part_ml).u32(self.pos as u32).u32(SPLITS as u32);
            self.cmd.dispatch(&d.dattn, [NKV as u32, BLOCK as u32 / 4, SPLITS as u32], &push.0).barrier();
            d.blocks.merge(s.y, part, SPLITS, a8, BLOCK, BLOCK).record(&self.cmd);
            self.gemm(&l.o, a8, s.y, D, BLOCK, 0);
            self.conv(d, 0, l.conv[0].0, 1);
            self.conv_in(d, l.ffn_norm, &l.conv[1]);
            self.ffn(&l.gateup, &l.down, BLOCK, BLOCK);
            self.conv(d, 0, l.conv[1].0, 1);
        }
        self.norm(BLOCK, BLOCK, s.x, Some((d.output_norm, d.eps)), a8);
        self.gemm(&self.head, a8, self.logits.addr, self.head.n(), BLOCK, 0);
        self.gemm(&d.sel, a8, self.logits.addr + (4 * BLOCK * self.head.n()) as u64, RANK, BLOCK, 0);
        self.cmd.host_barrier().end()?;
        self.cmd.submit_wait()
    }

    /// A sublayer's input: the normed residual through the convolution's first side.
    fn conv_in(&self, d: &Draft, norm: u64, (base, proj): &(u64, Lin)) {
        let a8 = (self.s.a8, self.s.as8);
        self.norm(BLOCK, BLOCK, self.s.x, Some((norm, d.eps)), a8);
        self.gemm(proj, a8, self.s.feat, DYN, BLOCK, 0);
        self.conv(d, norm, *base, 0);
    }

    fn conv(&self, d: &Draft, norm: u64, base: u64, side: u32) {
        let s = &self.s;
        let push = Push::new().u64(s.x).u64(s.y).u64(norm).u64(base).u64(s.feat).u64(s.a8).u64(s.as8).f32(d.eps).u32(side);
        self.cmd.dispatch(&d.conv, [BLOCK as u32, 1, 1], &push.0).barrier();
    }

    /// Candidates for the `i`th drafted token and their scores (logits, without the target's scale and cap), given the token `prev` before it.
    pub fn draft_scores(&self, i: usize, prev: u32) -> ([u32; TOP], [f32; TOP]) {
        let d = self.draft.as_ref().expect("no drafter");
        let (ids, mut scores) = d.cands[i];
        let gate = self.logits.read::<f32>(4 * (BLOCK * self.head.n() + (i + 1) * RANK), RANK);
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

impl Draft {
    pub(super) fn ring(&self, layer: usize) -> u64 {
        self.kv + (layer * RING * KV_STRIDE) as u64
    }
}
