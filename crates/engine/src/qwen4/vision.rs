//! Qwen4’s Vulkan vision encoder for llama.cpp `qwen3vl_merger` mmproj files.
//! The host prepares image patches, position embeddings, and RoPE before GPU execution.

use std::path::Path;

use anyhow::{Result, ensure};
use model::ggml::GgmlType;
use model::gguf::{Gguf, Tensor, Value};
use model::qwen4::row;
use rayon::prelude::*;
use vk::{Buffer, Cmd, Mem, Push};

use crate::lin::{Input, Lin};
use crate::vit::{HEADS, Put, Shape, Tile, as_bytes, f16_bits};

const E: usize = 1152;
pub(super) const SHAPE: Shape = Shape { e: E, erf: false, adjacent: false };
const HD: usize = E / HEADS;
const PATCH: usize = 16;
/// merged tokens per image (llama.cpp's defaults for Qwen-VL: 8 .. 46 x 46)
const MIN_TOKENS: usize = 8;
const MAX_TOKENS: usize = 46 * 46;

pub struct Vision {
    g: Gguf,
    n_layer: usize,
    eps: f32,
    /// the patch filter: of images [E][3 x 16 x 16], both frames' summed, and of pairs of a video's [E][2 x 3 x 16 x 16]
    patch: [Vec<f32>; 2],
    /// learned position embeddings [side][side][E]
    pos: Vec<f32>,
    side: usize,
    /// output width (the LLM's)
    pub dim: usize,
}

/// llama.cpp's size for an image of w x h: aspect kept, sides multiples of 32, 8 to 2116 merged tokens.
pub fn target_size(w: usize, h: usize) -> (usize, usize) {
    let f = (2 * PATCH) as f32;
    let (lo, hi) = ((MIN_TOKENS * 4 * PATCH * PATCH) as f32, (MAX_TOKENS * 4 * PATCH * PATCH) as f32);
    let (wf, hf) = (w as f32, h as f32);
    let mut wb = f.max((wf / f).round_ties_even() * f);
    let mut hb = f.max((hf / f).round_ties_even() * f);
    if wb * hb > hi {
        let beta = (hf * wf / hi).sqrt();
        hb = f.max((hf / beta / f).floor() * f);
        wb = f.max((wf / beta / f).floor() * f);
    } else if wb * hb < lo {
        let beta = (lo / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() * f;
        wb = (wf * beta / f).ceil() * f;
    }
    (wb as usize, hb as usize)
}

/// The size of a video's `n` frames of w x h (Hugging Face's `Qwen3VLVideoProcessor` with the model's settings and
/// `cap_pixels_per_frame`, as qwen-vl-utils has it): aspect kept, sides multiples of 32, up to 768 merged tokens, and 12288 for
/// all pairs.
pub fn frame_size(n: usize, w: usize, h: usize) -> (usize, usize) {
    const F: f64 = (2 * PATCH) as f64;
    const LEAST: usize = 4096;
    const MOST: usize = 25_165_824;
    let most = ((768 * 4 * PATCH * PATCH).min(MOST / n).max(LEAST * 105 / 100) * n) as f64;
    let (mut wf, mut hf) = (w as f64, h as f64);
    if wf < F || hf < F {
        let scale = (F / wf).max(F / hf);
        (wf, hf) = ((wf * scale).floor(), (hf * scale).floor());
    }
    let t = n.next_multiple_of(2) as f64;
    let sides = [wf, hf].map(|v| (v / F).round_ties_even() * F);
    let area = t * sides[0] * sides[1];
    let sides = if area > most {
        let beta = (t * wf * hf / most).sqrt();
        [wf, hf].map(|v| F.max((v / beta / F).floor() * F))
    } else if area < LEAST as f64 {
        let beta = (LEAST as f64 / (t * wf * hf)).sqrt();
        [wf, hf].map(|v| (v * beta / F).ceil() * F)
    } else {
        sides
    };
    (sides[0] as usize, sides[1] as usize)
}

#[test]
fn frame_sizes() {
    assert_eq!(frame_size(6, 640, 360), (640, 352));
    assert_eq!(frame_size(6, 1920, 1080), (1152, 640)); // 768 tokens at most
    assert_eq!(frame_size(768, 1920, 1080), (224, 128)); // the whole video's
    assert_eq!(frame_size(2, 16, 16), (64, 64));
}

fn f32s(t: &Tensor) -> Vec<f32> {
    let mut v = vec![0f32; t.rows() * t.cols()];
    v.chunks_exact_mut(t.cols()).enumerate().for_each(|(r, o)| row(t, r, o));
    v
}

impl Vision {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let g = Gguf::open(path)?;
        ensure!(g.str("clip.projector_type")? == "qwen3vl_merger", "not a Qwen3-VL mmproj");
        ensure!(g.usize("clip.vision.embedding_length")? == E && g.usize("clip.vision.attention.head_count")? == HEADS, "unexpected ViT size");
        ensure!(g.usize("clip.vision.patch_size")? == PATCH && g.usize("clip.vision.spatial_merge_size")? == 2, "unexpected patching");
        ensure!(g.arr("clip.vision.is_deepstack_layers").map_or(true, |a| a.iter().all(|v| matches!(v, Value::Bool(false)))), "deepstack layers are not supported");
        let (a, b) = (f32s(g.get("v.patch_embd.weight")?), f32s(g.get("v.patch_embd.weight.1")?));
        let kp = 3 * PATCH * PATCH;
        let patch = [a.iter().zip(&b).map(|(a, b)| a + b).collect(), a.chunks(kp).zip(b.chunks(kp)).flat_map(|(a, b)| [a, b]).flatten().copied().collect()];
        let pos = f32s(g.get("v.position_embd.weight")?);
        let side = ((pos.len() / E) as f64).sqrt() as usize;
        ensure!(side * side * E == pos.len(), "position embeddings are not square");
        ensure!(g.get("mm.0.weight")?.cols() == 4 * E, "merger input is not 4 x {E}");
        Ok(Self {
            n_layer: g.usize("clip.vision.block_count")?,
            eps: g.f32("clip.vision.attention.layer_norm_epsilon")?,
            dim: g.get("mm.2.weight")?.rows(),
            patch,
            pos,
            side,
            g,
        })
    }

    /// How many pairs of a video's frames of w x h `encode_pairs` takes: as much as the largest image.
    pub fn pairs_at_once(w: usize, h: usize) -> usize {
        (MAX_TOKENS / (w * h / (4 * PATCH * PATCH))).max(1)
    }

    /// The encoder's inputs for `items` of `K` RGB frames each (w x h, both multiples of 32: see `target_size`): (n patches of
    /// one, its nx, ny, pixels [items][n][K][3 x 16 x 16] in [-1, 1], position embeddings [items][n][E], RoPE (cos, sin)
    /// [items][n][36]), patches in 2 x 2 merge order (merged tokens row-major).
    fn prep<const K: usize>(&self, items: &[[&[u8]; K]], w: usize, h: usize) -> Result<(usize, usize, usize, Vec<f32>, Vec<f32>, Vec<(f32, f32)>)> {
        ensure!(w.is_multiple_of(2 * PATCH) && h.is_multiple_of(2 * PATCH) && items.iter().flatten().all(|f| f.len() == 3 * w * h), "image size");
        let (gw, gh) = (w / PATCH, h / PATCH);
        let (n, nx, ny) = (gw * gh, gw / 2, gh / 2);
        let kp = 3 * PATCH * PATCH;
        // (y, x) of patch i
        let yx = |i: usize| ((i / 4 / nx) * 2 + i % 4 / 2, (i / 4 % nx) * 2 + i % 2);
        let mut pix = vec![0f32; items.len() * n * K * kp];
        pix.par_chunks_mut(kp).enumerate().for_each(|(i, p)| {
            let ((y, x), rgb) = (yx(i / K % n), items[i / K / n][i % K]);
            for (j, v) in p.iter_mut().enumerate() {
                let (c, ky, kx) = (j / (PATCH * PATCH), j / PATCH % PATCH, j % PATCH);
                *v = rgb[((y * PATCH + ky) * w + x * PATCH + kx) * 3 + c] as f32 / 127.5 - 1.0;
            }
        });
        // position embeddings, bilinear with corners aligned (ggml_interpolate), as is when the grid matches
        let s = self.side;
        let sf = |o: usize| if o > 1 && s > 1 { (o - 1) as f32 / (s - 1) as f32 } else { o as f32 / s as f32 };
        let (sx, sy) = (sf(gw), sf(gh));
        let lerp = |f: f32| {
            let a = (f.floor() as usize).min(s - 1);
            (a, (a + 1).min(s - 1), (f - a as f32).clamp(0.0, 1.0))
        };
        let mut pos = vec![0f32; n * E];
        pos.par_chunks_mut(E).enumerate().for_each(|(i, o)| {
            let (y, xx) = yx(i);
            let ((x0, x1, dx), (y0, y1, dy)) = if gw == s && gh == s { ((xx, xx, 0.0), (y, y, 0.0)) } else { (lerp(xx as f32 / sx), lerp(y as f32 / sy)) };
            let at = |r: usize, c: usize| &self.pos[(r * s + c) * E..(r * s + c + 1) * E];
            let (a, b, c, d) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
            for e in 0..E {
                o[e] = a[e] * (1.0 - dx) * (1.0 - dy) + b[e] * dx * (1.0 - dy) + c[e] * (1.0 - dx) * dy + d[e] * dx * dy;
            }
        });
        // 2D RoPE angles: pair (i, i + 36) of a head turns by (i < 18 ? y : x) * 10000^(-(i % 18) / 18)
        let rope = (0..n)
            .flat_map(|p| {
                let (y, xx) = yx(p);
                (0..HD / 2).map(move |i| {
                    let th = (if i < HD / 4 { y } else { xx }) as f32 * 10000f32.powf(-((i % (HD / 4)) as f32) / (HD / 4) as f32);
                    (th.cos(), th.sin())
                })
            })
            .collect::<Vec<_>>();
        Ok((n, nx, ny, pix, pos.repeat(items.len()), rope.repeat(items.len())))
    }

}

/// Bytes of one host staging slot: the tensors of one stage of `encode_image` (the embedding, a layer, the merger).
const SLOT: usize = 64 << 20;

impl super::Engine {
    /// Encode an RGB image with f16 inputs to the matrix multiplies (f32 accumulation and
    /// residual stream). Weights go to VRAM a stage at a time (the host fills one slot while the GPU runs the other);
    /// activations use VRAM lent by the expert cache, as prefill does.
    pub fn encode_image(&mut self, v: &Vision, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize, Vec<f32>)> {
        self.encode(v, &[[rgb]], w, h)
    }

    /// Pairs of a video's frames, up to `Vision::pairs_at_once`, into embeddings [pairs][nx * ny][dim].
    pub fn encode_pairs(&mut self, v: &Vision, pairs: &[[&[u8]; 2]], w: usize, h: usize) -> Result<Vec<f32>> {
        Ok(self.encode(v, pairs, w, h)?.2)
    }

    fn encode<const K: usize>(&mut self, v: &Vision, items: &[[&[u8]; K]], w: usize, h: usize) -> Result<(usize, usize, Vec<f32>)> {
        let (one, nx, ny, pix, pos, rope) = v.prep(items, w, h)?;
        let n = one * items.len();
        let windows: Vec<_> = (0..items.len()).map(|i| (i * one, 0, one, 1)).collect();
        self.settle()?;
        // VRAM: x f32 [n][E] | a16 f16 [n][4320] | y f32 [n][4320] | q, k, v f16 [3][16][n][80] | rope [n][36][2] | stage weights
        let (kf, al) = (4320, |b: usize| b.next_multiple_of(256) as u64);
        let sizes = [al(n * E * 4), al(n * kf * 2), al(n * kf * 4), al(3 * HEADS * n * 80 * 2), al(n * 36 * 8), SLOT as u64];
        let bytes: u64 = sizes.iter().sum();
        let lent = self.cache.borrow(bytes, self.kv_bytes(self.pos + super::NT + 1))?;
        let own = if lent.is_none() { Some(Buffer::new(&self.ctx, bytes, Mem::Device)?) } else { None };
        let mut at = lent.unwrap_or_else(|| own.as_ref().unwrap().addr);
        let [x, a16, y, qkv, rp, wv] = sizes.map(|s| {
            at += s;
            at - s
        });
        let host = Buffer::new(&self.ctx, 2 * SLOT as u64, Mem::Upload)?;
        let out = Buffer::new(&self.ctx, (n / 4 * v.dim * 4) as u64, Mem::Readback)?;
        let p = &self.p;
        let cmds = &self.pcmd[..2];
        let vit = &p.vit;
        // y [m][ldy] = A f16 [m][k] W^T (W: ty, n rows of k)
        let gemm = |c: &Cmd, a: u64, wt: u64, ty: GgmlType, y: u64, m: usize, nn: usize, k: usize| {
            p.lin.gemm(&Lin::gguf(ty, wt, nn, k), Input::f16(a), m, y, nn, 0).for_each(|op| op.record(c));
        };
        let copy = |c: &Cmd, src: u64, dst: u64, bytes: usize| {
            for o in (0..bytes / 4).step_by(65535 * 256) {
                let k = (bytes / 4 - o).min(65535 * 256);
                c.dispatch(&p.copy, [k.div_ceil(256) as u32, 1, 1], &Push::new().u64(src + 4 * o as u64).u64(dst + 4 * o as u64).u32(k as u32).0);
            }
            c.barrier();
        };
        let ln = |c: &Cmd, wt: u64, b: u64, o: u64, m: usize| vit.norm(x, (wt, b), v.eps, o, Tile::all(m), false).record(c);
        let g = &v.g;
        let t = |s: &str| g.get(s);
        for s in 0..v.n_layer + 2 {
            let c = &cmds[s % 2];
            if s >= 2 {
                c.wait()?;
            }
            let mut put = Put { b: &host, base: s % 2 * SLOT, size: SLOT, off: 0 };
            c.begin(false)?;
            c.barrier(); // after the previous stage (submission order)
            if s == 0 {
                let p16: Vec<u16> = pix.par_iter().map(|&x| f16_bits(x)).collect();
                let (pa, pw, pb) = (put.bytes(as_bytes(&p16)), put.bytes(as_bytes(&v.patch[K - 1])), put.vec(t("v.patch_embd.bias")?)?);
                let ps = put.bytes(as_bytes(&pos));
                let rs = put.bytes(as_bytes(&rope));
                copy(c, host.addr + (s % 2 * SLOT) as u64, wv, put.off);
                copy(c, wv + rs, rp, n * 36 * 8);
                gemm(c, wv + pa, wv + pw, GgmlType::F32, x, n, E, K * 3 * PATCH * PATCH);
                vit.add(x, wv + ps, wv + pb, 0, Tile::all(n)).record(c);
            } else if s <= v.n_layer {
                let l = s - 1;
                let nm = |s: &str| format!("v.blk.{l}.{s}");
                let (l1w, l1b) = (put.vec(t(&nm("ln1.weight"))?)?, put.vec(t(&nm("ln1.bias"))?)?);
                let ((qw, _), qb) = (put.mat(t(&nm("attn_qkv.weight"))?), put.vec(t(&nm("attn_qkv.bias"))?)?);
                let ((ow, _), ob) = (put.mat(t(&nm("attn_out.weight"))?), put.vec(t(&nm("attn_out.bias"))?)?);
                let (l2w, l2b) = (put.vec(t(&nm("ln2.weight"))?)?, put.vec(t(&nm("ln2.bias"))?)?);
                let up = t(&nm("ffn_up.weight"))?;
                let ((uw, _), ub) = (put.mat(up), put.vec(t(&nm("ffn_up.bias"))?)?);
                let dn = t(&nm("ffn_down.weight"))?;
                let ((dw, dk), db) = (put.mat(dn), put.vec(t(&nm("ffn_down.bias"))?)?);
                let ff = up.rows();
                ensure!(dk <= kf && dn.cols() == ff, "unexpected FFN width");
                copy(c, host.addr + (s % 2 * SLOT) as u64, wv, put.off);
                ln(c, wv + l1w, wv + l1b, a16, n);
                gemm(c, a16, wv + qw, GgmlType::BF16, y, n, 3 * E, E);
                vit.qkv(y, wv + qb, rp, qkv, Tile::all(n), n, 1.0 / (HD as f32).sqrt()).record(c);
                vit.attend(c, qkv, a16, n, (n, 1), &windows, 1.0); // all patches of an item are one window; q is scaled already
                gemm(c, a16, wv + ow, GgmlType::BF16, y, n, E, E);
                vit.add(x, y, wv + ob, 0, Tile::all(n)).record(c);
                ln(c, wv + l2w, wv + l2b, a16, n);
                gemm(c, a16, wv + uw, GgmlType::BF16, y, n, ff, E);
                vit.gelu(y, wv + ub, a16, Tile::all(n), ff, dk).record(c);
                gemm(c, a16, wv + dw, GgmlType::BF16, y, n, E, dk);
                vit.add(x, y, wv + db, 0, Tile::all(n)).record(c);
            } else {
                let (lw, lb) = (put.vec(t("v.post_ln.weight")?)?, put.vec(t("v.post_ln.bias")?)?);
                let ((m0, k0), b0) = (put.mat(t("mm.0.weight")?), put.vec(t("mm.0.bias")?)?);
                let ((m2, k2), b2) = (put.mat(t("mm.2.weight")?), put.vec(t("mm.2.bias")?)?);
                let h0 = t("mm.0.weight")?.rows();
                ensure!(k0 == 4 * E && k2 == h0 && n / 4 * h0 <= n * kf, "unexpected merger");
                copy(c, host.addr + (s % 2 * SLOT) as u64, wv, put.off);
                ln(c, wv + lw, wv + lb, a16, n);
                gemm(c, a16, wv + m0, GgmlType::BF16, y, n / 4, h0, k0);
                vit.gelu(y, wv + b0, a16, Tile::all(n / 4), h0, h0).record(c);
                gemm(c, a16, wv + m2, GgmlType::BF16, y, n / 4, v.dim, k2);
                vit.bias(y, wv + b2, out.addr, n / 4, v.dim).record(c);
            }
            c.end()?;
            c.submit()?;
        }
        for c in cmds {
            c.wait()?;
        }
        if lent.is_some() {
            self.cache.give_back(self.kv_bytes(self.pos + super::NT + 1))?;
        }
        Ok((nx, ny, out.read(0, n / 4 * v.dim)))
    }
}
