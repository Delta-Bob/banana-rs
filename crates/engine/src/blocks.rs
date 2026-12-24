//! The blocks of an ordinary text model around its linears (`lin`): embedding, norms, gated FFN activation, RoPE and KV
//! cache writes, and attention, each one tuned kernel compiled for the model's `Shape`. A model's forward pass
//! strings their `Op`s together (`muse.rs`: `run_chunk`); parts no other model has stay in the model's own files.

use std::sync::Arc;

use anyhow::{Result, ensure};
use vk::{Context, Pipeline, PipelineOptions, Push};

use super::lin::Op;

/// Dimensions of an attention head.
pub const HD: usize = 128;
/// Tokens a scan (`Step`) may have.
pub const SCANNED: usize = 4;
/// Most key-range splits (fattn_merge.comp).
const MAX_SPLITS: usize = 48;

pub const KV_F16: u32 = 0;
pub const KV_Q8: u32 = 1;
pub const KV_Q4: u32 = 2;

/// Bytes of a K or V head in 4 positions of the half-size cache, and of its parameters (kv_half.glsl).
pub const HALF_BYTES: usize = 144;
pub const HALF_PARAMS: usize = 99584;
/// What `rope_kv` leaves for attention to such a cache per token (f32).
pub const HALF_ROW: usize = 4096 + 128;

/// The up to 32 tokens of a decode step form a tree, by each one's parent, an earlier token (the first: 0). 5 bits each, 12 to
/// a word.
#[derive(Clone, Copy, PartialEq)]
pub struct Tree(pub [u64; 3]);

/// Each token follows the one before. More than 32 always do.
pub const CHAIN: Tree = {
    let (mut t, mut i) = ([0; 3], 1);
    while i < 32 {
        t[i / 12] |= (i as u64 - 1) << (5 * (i % 12));
        i += 1;
    }
    Tree(t)
};

impl Tree {
    pub fn new(parents: &[usize]) -> Self {
        assert!(parents.len() <= 32 && parents.iter().enumerate().all(|(i, &p)| p < i.max(1)));
        let mut t = [0; 3];
        parents.iter().enumerate().for_each(|(i, &p)| t[i / 12] |= (p as u64) << (5 * (i % 12)));
        Self(t)
    }

    pub fn parent(&self, i: usize) -> usize {
        (self.0[i / 12] >> (5 * (i % 12))) as usize & 31
    }
}

/// Bytes of a cached K or V head.
pub fn head_bytes(fmt: u32) -> usize {
    match fmt {
        KV_F16 => 256,
        KV_Q8 => 144,
        _ => 72,
    }
}

/// What the kernels are compiled for (shape.glsl).
#[derive(Clone, Copy)]
pub struct Shape {
    /// Residual width.
    pub d: usize,
    pub heads: usize,
    pub kv_heads: usize,
    /// FFN width.
    pub ff: usize,
    /// The qkv rows end in `heads * HD` columns that gate the attention's output.
    pub gated: bool,
    /// KV slots of a sliding-window layer.
    pub ring: usize,
    /// Q and K heads are RMS-normed.
    pub qk_norm: bool,
}

impl Shape {
    /// Columns of q, and of the attention's output.
    pub const fn hq(&self) -> usize {
        self.heads * HD
    }
    /// Columns of a qkv row: q | k | v | (gate).
    pub const fn qkv(&self) -> usize {
        self.hq() * (1 + self.gated as usize) + 2 * self.kv_heads * HD
    }
    /// Bytes at `Step::Scan`'s address for `keys` keys.
    pub fn mass(&self, splits: usize, keys: usize) -> u64 {
        ((2 * splits + keys.div_ceil(64)) * SCANNED * self.heads * 4) as u64
    }
    /// Bytes of a position's K and V in one layer.
    pub fn kv_stride(&self, fmt: u32) -> usize {
        2 * self.kv_heads * head_bytes(fmt)
    }
    /// ... in the half-size cache (which keeps them by 4).
    pub fn half_stride(&self) -> usize {
        2 * self.kv_heads * HALF_BYTES / 4
    }
}

pub struct Blocks {
    pub shape: Shape,
    spec: Vec<u32>,
    ctx: Arc<Context>,
    embed: Arc<Pipeline>,
    norm: Arc<Pipeline>,
    glu: Arc<Pipeline>,
    rope_kv: Arc<Pipeline>,
    fattn: Arc<Pipeline>,
    /// The same of half-size keys, and what writes them.
    fattn_half: Arc<Pipeline>,
    kv_half: Arc<Pipeline>,
    merge: Arc<Pipeline>,
    kv_copy: Arc<Pipeline>,
    kv_gather: Arc<Pipeline>,
}

/// An int8 GEMM input: values and scales.
pub type A8 = (u64, u64);

/// Where an attention finds its K/V.
#[derive(Clone, Copy)]
pub enum Keys {
    /// Of a window (positions): from `pos0` on at `new`, older ones in the ring at `ring`.
    Window { new: u64, ring: u64, window: usize },
    /// Of all positions: K at `at`, but from `from` on two runs, up to a position each, are elsewhere; V at `values`.
    All { at: u64, from: usize, staged: [(u64, usize); 2], values: u64 },
    /// `All`, of a half-size cache whose positions (whole tiles of 64) are all before the tokens; for Q it takes what `rope_kv`
    /// left for that.
    Half { at: u64, from: usize, staged: [(u64, usize); 2], values: u64 },
    /// Of all positions from `from` on, in a ring of `slots` at `at`.
    Ring { at: u64, slots: usize, from: usize },
}

/// How attention goes over the keys: once, or first over the keys alone to find which tiles of 64 matter (what it needs to
/// know goes to the address), then over those.
#[derive(Clone, Copy)]
pub enum Step {
    All,
    /// `All` leaves out the tiles that hardly matter; this does not.
    Exact,
    Scan(u64),
    /// With the tokens' stand-ins in the scan (2 bits each), and the scan's first position.
    Pick(u64, u64, usize),
}

impl Blocks {
    pub fn new(ctx: &Arc<Context>, s: Shape) -> Result<Self> {
        ensure!(s.d % 512 == 0 && s.d <= 8192 && s.ff % 512 == 0, "blocks: unsupported width {} or FFN width {}", s.d, s.ff);
        ensure!(s.heads % 8 == 0 && s.heads % s.kv_heads == 0 && matches!(s.heads / s.kv_heads, 1 | 2 | 4 | 8 | 16), "blocks: unsupported heads {} / {}", s.heads, s.kv_heads);
        let spec = [s.d, s.heads, s.kv_heads, s.ff, s.qkv(), s.gated as usize, s.ring, s.qk_norm as usize].map(|v| v as u32).to_vec();
        let pipe = |name: &str, spv: &[u8]| Self::compile(ctx, &spec, name, spv);
        Ok(Self {
            embed: pipe("embed", shaders::EMBED)?,
            norm: pipe("norm", shaders::NORM)?,
            glu: pipe("glu", shaders::GLU)?,
            rope_kv: pipe("rope_kv", shaders::ROPE_KV)?,
            fattn: pipe("fattn", shaders::FATTN)?,
            fattn_half: pipe("fattn_half", shaders::FATTN_HALF)?,
            kv_half: pipe("kv_half", shaders::KV_HALF)?,
            merge: pipe("fattn_merge", shaders::FATTN_MERGE)?,
            kv_copy: pipe("kv_copy", shaders::KV_COPY)?,
            kv_gather: pipe("kv_gather", shaders::KV_GATHER)?,
            shape: s,
            ctx: ctx.clone(),
            spec,
        })
    }

    fn compile(ctx: &Arc<Context>, spec: &[u32], name: &str, spv: &[u8]) -> Result<Arc<Pipeline>> {
        Ok(Arc::new(Pipeline::new(ctx, name, spv, &PipelineOptions { spec: spec.to_vec(), subgroup_size: Some(32) })?))
    }

    /// A model's own kernel, for the same shape.
    pub fn pipe(&self, name: &str, spv: &[u8]) -> Result<Arc<Pipeline>> {
        Self::compile(&self.ctx, &self.spec, name, spv)
    }

    /// x f32 [rows][d] from raw Q4_K embedding rows; `eps`: RMS-normed.
    pub fn embed(&self, src: u64, x: u64, rows: usize, eps: Option<f32>) -> Op {
        let push = Push::new().u64(src).u64(x).f32(eps.unwrap_or(1.0)).u32(eps.is_none() as u32);
        Op { pl: self.embed.clone(), groups: [rows as u32, 1, 1], push }
    }

    /// A GEMM input of `mp` rows from the first `rows` of x f32: normed by (weights, eps), or as they are.
    pub fn norm(&self, x: u64, w: Option<(u64, f32)>, (a, scales): A8, rows: usize, mp: usize) -> Op {
        let (w, eps, mode) = w.map_or((0, 1.0, 2), |(w, eps)| (w, eps, 0));
        let push = Push::new().u64(x).u64(0).u64(0).u64(w).u64(a).u64(0).f32(0.0).f32(eps).u32(rows as u32).u32(mp as u32).u32(mode).u32(0).u64(scales).u64(0);
        Op { pl: self.norm.clone(), groups: [mp as u32, 1, 1], push }
    }

    /// The end of a sublayer: x += norm(y) * post, then the next GEMM input from x with norm weights `next`. `ablate`: a
    /// unit vector to remove from what is added (or 0).
    pub fn post_norm(&self, x: u64, y: u64, (post, eps_post): (u64, f32), (next, eps): (u64, f32), (a, scales): A8, ablate: u64, rows: usize, mp: usize) -> Op {
        let push = Push::new().u64(x).u64(y).u64(post).u64(next).u64(a).u64(x).f32(eps_post).f32(eps).u32(rows as u32).u32(mp as u32).u32(1).u32(0).u64(scales).u64(ablate);
        Op { pl: self.norm.clone(), groups: [mp as u32, 1, 1], push }
    }

    /// The FFN's down input: silu(gate) * up of gate_up f16 [rows][2 ff].
    pub fn glu(&self, gate_up: u64, (a, scales): A8, rows: usize, mp: usize) -> Op {
        let push = Push::new().u64(gate_up).u64(scales).u64(a).u32(rows as u32).u32(mp as u32);
        Op { pl: self.glu.clone(), groups: [(mp * self.shape.ff / 512) as u32, 1, 1], push }
    }

    /// Q (in place in `qkv` [t][qkv]) and K normed by weights `qn`, `kn` and turned by `rope` (base), K/V in format `fmt` to
    /// `k` and `v`, a slot every `stride` bytes: token i to slot i, or of a ring (its slots, else 0) to slot pos0 + i.
    /// `parents`: the tokens' tree. `half`: a half-size cache's parameters, and where Q goes for `Keys::Half` too.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_kv(&self, qkv: u64, (qn, kn, eps): (u64, u64, f32), (k, v, stride): (u64, u64, usize), fmt: u32, rope: Option<f32>, ring: usize, pos0: usize, t: usize, parents: Tree, half: Option<(u64, u64)>) -> Op {
        let (params, turned) = half.unwrap_or_default();
        let push = Push::new().u64(qkv).u64(qn).u64(kn).u64(k).u64(v).u32(pos0 as u32).u32(rope.is_some() as u32).u32(fmt).f32(eps).f32(rope.unwrap_or(1.0)).u32(ring as u32).u64(parents.0[0]).u64(parents.0[1]).u64(parents.0[2]).u32(stride as u32).u64(params).u64(turned);
        Op { pl: self.rope_kv.clone(), groups: [t as u32, 1, 1], push }
    }

    /// A cache with a position's V right after its K, for `rope_kv`.
    pub fn joint(&self, kv: u64, fmt: u32) -> (u64, u64, usize) {
        let stride = self.shape.kv_stride(fmt);
        (kv, kv + stride as u64 / 2, stride)
    }

    /// Where `attend` leaves the splits' (max, sum) when their outputs are at `part`, and the end of it all.
    pub fn parts(&self, part: u64, splits: usize, t: usize) -> (u64, u64) {
        let ml = part + ((splits * t * self.shape.hq() * 4) as u64).next_multiple_of(256);
        (ml, ml + (splits * t * self.shape.heads * 2 * 4) as u64)
    }

    /// Causal attention of the t tokens at `pos0`, a workgroup per (KV head, tokens that share 16 waves, split of the key
    /// range): partial outputs at `part` and `ml`, for `merge`. `parents`: the tokens' tree.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(&self, qkv: u64, k: &Keys, fmt: u32, (part, ml): (u64, u64), splits: usize, step: Step, pos0: usize, t: usize, parents: Tree) -> Op {
        let s = &self.shape;
        let (new, ring, local, window, mid, (ring2, staged), values) = match *k {
            Keys::Window { new, ring, window } => (new, ring, 1, window, 0, (0, 0), 0),
            Keys::All { at, from, staged: [(ring, mid), rest], values } | Keys::Half { at, from, staged: [(ring, mid), rest], values } => (at, ring, 0, from, mid, rest, values),
            Keys::Ring { at, slots, from } => (at, 0, 2, from, slots, (0, 0), 0),
        };
        let (mode, mass, reps, seen) = match step { Step::All => (0, 0, 0, 0), Step::Exact => (3, 0, 0, 0), Step::Scan(m) => (1, m, 0, 0), Step::Pick(m, reps, seen) => (2, m, reps, seen) };
        assert!(!matches!(step, Step::Scan(_)) || t <= SCANNED);
        let push = Push::new().u64(qkv).u64(new).u64(ring).u64(ring2).u64(part).u64(ml)
            .u32(pos0 as u32).u32(local).u32(fmt).u32(window as u32).u32(t as u32).u32(splits as u32).u64(parents.0[0]).u64(parents.0[1]).u64(parents.0[2]).u32(mid as u32).u32(staged as u32).u32(mode).u64(mass).u64(values).u64(reps).u32(seen as u32);
        let pl = if let Keys::Half { .. } = k { &self.fattn_half } else { &self.fattn };
        Op { pl: pl.clone(), groups: [s.kv_heads as u32, t.div_ceil(256 * s.kv_heads / s.heads) as u32, splits as u32], push }
    }

    /// Writes positions `from` to `to` (multiples of 4) of a ring of q4 rows to the half-size cache of `k` and `v`.
    pub fn halve(&self, (ring, slots): (u64, usize), (k, v): (u64, u64), params: u64, from: usize, to: usize) -> Op {
        let push = Push::new().u64(ring).u64(k).u64(v).u64(params).u32(slots as u32).u32((from / 4) as u32);
        Op { pl: self.kv_half.clone(), groups: [2 * self.shape.kv_heads as u32, ((to - from) / 4) as u32, 1], push }
    }

    /// The attention's output (gated by the qkv rows' last columns if `gated`), as t rows of the `mp` of `o`'s GEMM input;
    /// those from `t` to `rows` get zeros. `half`: how many of the splits, the first, are of `Keys::Half`, and the parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn merge(&self, qkv: u64, part: u64, splits: usize, (a, scales): A8, t: usize, mp: usize, rows: usize, (cold, params): (usize, u64)) -> Op {
        assert!(splits <= MAX_SPLITS);
        let push = Push::new().u64(part).u64(self.parts(part, splits, t).0).u64(qkv).u64(a).u32(splits as u32).u32(t as u32).u32(mp as u32).u32(cold as u32).u64(scales).u64(params);
        Op { pl: self.merge.clone(), groups: [rows as u32, 1, 1], push }
    }

    /// The K/V of the t tokens at `pos0` from `kv` to a window layer's ring.
    pub fn commit(&self, kv: u64, ring: u64, fmt: u32, pos0: usize, t: usize) -> Op {
        let (slots, stride) = (self.shape.ring, self.shape.kv_stride(fmt));
        let n = t.min(slots);
        let push = Push::new().u64(kv + ((t - n) * stride) as u64).u64(ring).u32(n as u32).u32((pos0 + t - n) as u32).u32(slots as u32).u32((stride / 4) as u32);
        Op { pl: self.kv_copy.clone(), groups: [n as u32, 1, 1], push }
    }

    /// Keeps a path of the tree at `pos0`: the K/V rows (`stride` bytes) pos0 + i, for the bits i of `path`, move to pos0,
    /// pos0 + 1, ... in a cache of `slots`.
    pub fn gather(&self, kv: u64, slots: usize, stride: usize, pos0: usize, path: u32) -> Op {
        let push = Push::new().u64(kv).u32(pos0 as u32).u32(slots as u32).u32(stride as u32 / 4).u32(path);
        Op { pl: self.kv_gather.clone(), groups: [stride.div_ceil(1024) as u32, 1, 1], push }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::quant::{f16_to_f32, f32_to_f16};
    use vk::{Buffer, Cmd, Mem};

    /// Attention of shapes with 1 to 16 query heads per KV head against an f64 reference (no model needed): a global layer
    /// with some keys staged, and a window layer whose older keys are in the ring; the last tile is partial. Then a decode step's tree in each.
    #[test]
    fn attention_shapes() -> Result<()> {
        let ctx = Arc::new(Context::new(false)?);
        for kv_heads in [16, 8, 4, 2, 1] {
            let s = Shape { d: 2048, heads: 16, kv_heads, ff: 4096, gated: false, ring: 320, qk_norm: false };
            let b = Blocks::new(&ctx, s)?;
            let (g, stride) = (s.heads / kv_heads, s.kv_stride(KV_F16) / 2);
            let tree = |t: usize| Tree::new(&(0..t).map(|i: usize| if i < 5 { i / 4 } else { i - 4 }).collect::<Vec<_>>()); // three branches from token 0, one splits at token 1
            for (window, pos0, t, splits, parents) in [(None, 90, 53, 3, CHAIN), (Some(200), 450, 53, 2, CHAIN), (None, 90, 13, 2, tree(13)), (Some(200), 450, 13, 2, tree(13)), (None, 90, 29, 2, tree(29)), (Some(200), 450, 29, 2, tree(29))] {
                let n = pos0 + t;
                let val = |i: usize| ((i.wrapping_mul(2654435761) >> 7) % 2001) as f32 / 1000.0 - 1.0;
                let kv: Vec<u16> = (0..n * stride).map(|i| f32_to_f16(val(i + 7))).collect();
                let q: Vec<f32> = (0..t * s.qkv()).map(|i| 3.0 * val(i)).collect();
                let bytes = |x: usize| (x * 4).next_multiple_of(256);
                let mp = 256;
                let (kv_at, ring_at) = (bytes(q.len()), bytes(q.len()) + bytes(n * stride));
                let part_at = ring_at + bytes(s.ring * stride);
                let a_at = part_at + bytes(splits * t * (s.hq() + 2 * s.heads) + 64);
                let sc_at = a_at + mp * s.hq();
                let mass_at = sc_at + bytes(mp * s.hq() / 256);
                let buf = Buffer::new(&ctx, mass_at as u64 + s.mass(splits, n), Mem::Readback)?;
                buf.write(0, &q);
                for p in 0..n {
                    let row = &kv[p * stride..(p + 1) * stride];
                    match window {
                        None => {
                            // K, some of it where a ring would be, then all V
                            let (k, v) = row.split_at(stride / 2);
                            buf.write(match p { 20..50 => ring_at + (p + 100) * stride, 50..84 => ring_at + (p - 50) * stride, _ => kv_at + p * stride }, k);
                            buf.write(kv_at + (n + p) * stride, v);
                        }
                        Some(_) if p >= pos0 => buf.write(kv_at + 2 * (p - pos0) * stride, row),
                        Some(_) => buf.write(ring_at + 2 * (p % s.ring) * stride, row),
                    }
                }
                let at = |o: usize| buf.addr + o as u64;
                let cmd = Cmd::new(&ctx)?;
                cmd.begin(false)?;
                let keys = match window {
                    Some(window) => Keys::Window { new: at(kv_at), ring: at(ring_at), window },
                    None => Keys::All { at: at(kv_at), from: 20, staged: [(at(ring_at + 120 * stride), 50), (at(ring_at), 84)], values: at(kv_at + n * stride) },
                };
                let steps = if window.is_none() && t == 13 { vec![Step::Scan(at(mass_at)), Step::Pick(at(mass_at), 0b1111_1010_0101_1110_0100, pos0)] } else { vec![Step::All, Step::Exact] };
                for step in steps {
                    let t = if let Step::Scan(_) = step { SCANNED } else { t };
                    b.attend(at(0), &keys, KV_F16, (at(part_at), b.parts(at(part_at), splits, t).0), splits, step, pos0, t, parents).record(&cmd);
                }
                b.merge(at(0), at(part_at), splits, (at(a_at), at(sc_at)), t, mp, mp, (0, 0)).record(&cmd);
                cmd.host_barrier().end()?;
                cmd.submit_wait()?;
                let (a, sc) = (buf.read::<i8>(a_at, t * s.hq()), buf.read::<f32>(sc_at, mp * s.hq() / 256));
                let mut worst = 0f64;
                for ti in 0..t {
                    // the token's position and the keys it sees: its path back to the step's first token, and all before
                    let mut keys = vec![pos0 + ti];
                    while *keys.last().unwrap() > pos0 {
                        let i = keys.last().unwrap() - pos0;
                        keys.push(pos0 + if t > 32 { i - 1 } else { parents.parent(i) });
                    }
                    let pos = pos0 + keys.len() - 1;
                    let lo = window.map_or(0, |w| (pos + 1).saturating_sub(w));
                    keys.extend(lo..pos0);
                    keys.retain(|&k| k >= lo);
                    for h in 0..s.heads {
                        let qh = &q[ti * s.qkv() + h * HD..][..HD];
                        let head = |p: usize, v: usize| &kv[p * stride + (v * kv_heads + h / g) * HD..][..HD];
                        let dots: Vec<f64> = keys.iter().map(|&p| {
                            qh.iter().zip(head(p, 0)).map(|(x, y)| *x as f64 * f16_to_f32(*y) as f64).sum::<f64>() / (HD as f64).sqrt()
                        }).collect();
                        let m = dots.iter().cloned().fold(f64::MIN, f64::max);
                        let z: f64 = dots.iter().map(|d| (d - m).exp()).sum();
                        for d in 0..HD {
                            let want: f64 = dots.iter().enumerate().map(|(i, x)| (x - m).exp() / z * f16_to_f32(head(keys[i], 1)[d]) as f64).sum();
                            let c = h * HD + d;
                            let got = a[ti * s.hq() + c] as f64 * sc[c / 256 * mp + ti] as f64;
                            worst = worst.max((got - want).abs());
                        }
                    }
                }
                eprintln!("{g} query heads per KV head, window {window:?}, {t} tokens: max abs error {worst:.2e}");
                assert!(worst < 3e-2, "{g} query heads per KV head, window {window:?}: {worst}");
            }
        }
        Ok(())
    }
}
