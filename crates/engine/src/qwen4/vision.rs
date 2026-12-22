//! Qwen4’s Vulkan vision encoder for llama.cpp `qwen3vl_merger` mmproj files.
//! The host prepares image patches, position embeddings, and RoPE before GPU execution.

use std::path::Path;

use anyhow::{Result, ensure};
use model::ggml::GgmlType;
use model::gguf::{Gguf, Tensor, Value};
use vk::{Buffer, Cmd, Mem, Push};
use model::qwen4::row;
use rayon::prelude::*;

const E: usize = 1152;
const HEADS: usize = 16;
const HD: usize = E / HEADS;
const PATCH: usize = 16;
/// merged tokens per image (llama.cpp's defaults for Qwen-VL: 8 .. 46 x 46)
const MIN_TOKENS: usize = 8;
const MAX_TOKENS: usize = 46 * 46;

pub struct Vision {
    g: Gguf,
    n_layer: usize,
    eps: f32,
    /// the summed patch filter [E][3 x 16 x 16]
    patch: Vec<f32>,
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
        let patch: Vec<f32> = f32s(g.get("v.patch_embd.weight")?).iter().zip(f32s(g.get("v.patch_embd.weight.1")?)).map(|(a, b)| a + b).collect();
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

    /// The encoder's inputs for an RGB image (w x h, both multiples of 32: see `target_size`): (n patches, nx, ny,
    /// pixels [n][3 x 16 x 16] in [-1, 1], position embeddings [n][E], RoPE (cos, sin) [n][36]), patches in 2 x 2
    /// merge order (merged tokens row-major).
    fn prep(&self, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize, usize, Vec<f32>, Vec<f32>, Vec<(f32, f32)>)> {
        ensure!(w.is_multiple_of(2 * PATCH) && h.is_multiple_of(2 * PATCH) && rgb.len() == 3 * w * h, "image size");
        let (gw, gh) = (w / PATCH, h / PATCH);
        let (n, nx, ny) = (gw * gh, gw / 2, gh / 2);
        let kp = 3 * PATCH * PATCH;
        // (y, x) of patch i
        let yx = |i: usize| ((i / 4 / nx) * 2 + i % 4 / 2, (i / 4 % nx) * 2 + i % 2);
        let mut pix = vec![0f32; n * kp];
        pix.par_chunks_mut(kp).enumerate().for_each(|(i, p)| {
            let (y, x) = yx(i);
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
            .collect();
        Ok((n, nx, ny, pix, pos, rope))
    }

}

/// f32 -> f16 bits, round to nearest even (normal range; smaller magnitudes flush to zero)
fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let (sign, a) = (((b >> 16) & 0x8000) as u16, b & 0x7fff_ffff);
    if a < 0x3880_0000 {
        return sign;
    }
    let r = a + 0x0fff + ((a >> 13) & 1);
    sign | ((r >> 13) - (112 << 10)) as u16
}

/// Bytes of one host staging slot: the tensors of one stage of `encode_image` (the embedding, a layer, the merger).
const SLOT: usize = 64 << 20;

/// Lays tensors out in a host staging slot, 256-byte aligned; each returns its offset in the slot.
struct Put<'a> {
    b: &'a Buffer,
    base: usize,
    off: usize,
}

impl Put<'_> {
    fn bytes(&mut self, d: &[u8]) -> u64 {
        let at = self.off;
        self.off = (at + d.len()).next_multiple_of(256);
        assert!(self.off <= SLOT, "vision stage over {SLOT} bytes");
        self.b.write(self.base + at, d);
        at as u64
    }
    /// an F32 vector
    fn vec(&mut self, t: &Tensor) -> u64 {
        assert_eq!(t.ty, GgmlType::F32);
        self.bytes(t.data)
    }
    /// a matrix as stored; rows padded with zeros to a multiple of 32 columns (the GEMM's K step); (offset, K)
    fn mat(&mut self, t: &Tensor) -> (u64, usize) {
        let (k, rb) = (t.cols(), t.ty.row_bytes(t.cols()));
        if k.is_multiple_of(32) {
            return (self.bytes(t.data), k);
        }
        let (kp, el) = (k.next_multiple_of(32), rb / k);
        let mut v = vec![0u8; t.rows() * kp * el];
        v.chunks_exact_mut(kp * el).zip(t.data.chunks_exact(rb)).for_each(|(o, r)| o[..rb].copy_from_slice(r));
        (self.bytes(&v), kp)
    }
}

impl super::Engine {
    /// Encode an RGB image with f16 inputs to the matrix multiplies (f32 accumulation and
    /// residual stream). Weights go to VRAM a stage at a time (the host fills one slot while the GPU runs the other);
    /// activations use VRAM lent by the expert cache, as prefill does.
    pub fn encode_image(&mut self, v: &Vision, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize, Vec<f32>)> {
        let (n, nx, ny, pix, pos, rope) = v.prep(rgb, w, h)?;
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
        let vit = |c: &Cmd, mode: u32, groups: [u32; 3], a: [u64; 6], n: usize, cols: usize, kp: u32| {
            let push = Push::new().u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]).u64(a[4]).u64(a[5]).u32(n as u32).u32(cols as u32).u32(kp).u32(mode);
            c.dispatch(&p.vit, groups, &push.0).barrier();
        };
        let rows = |cols: usize| cols.div_ceil(256) as u32;
        // y [m][ldy] = A f16 [m][k] W^T (W: ty, n rows of k)
        let gemm = |c: &Cmd, a: u64, wt: u64, ty: GgmlType, y: u64, m: usize, nn: usize, k: usize| {
            let push = Push::new().u64(a).u64(wt).u64(y).u64(0).u64(0).u64(0).u32(m as u32).u32(nn as u32).u32(k as u32).u32(0).u32(nn as u32).u32(0).u32(0).u64(p.grid.addr);
            c.dispatch(&p.gemm[&super::ty_id(ty).unwrap()], [nn.div_ceil(64) as u32, m.div_ceil(256) as u32, 1], &push.0).barrier();
        };
        let copy = |c: &Cmd, src: u64, dst: u64, bytes: usize| {
            for o in (0..bytes / 4).step_by(65535 * 256) {
                let k = (bytes / 4 - o).min(65535 * 256);
                c.dispatch(&p.copy, [k.div_ceil(256) as u32, 1, 1], &Push::new().u64(src + 4 * o as u64).u64(dst + 4 * o as u64).u32(k as u32).0);
            }
            c.barrier();
        };
        let ln = |c: &Cmd, wt: u64, b: u64, o: u64, m: usize| vit(c, 0, [1, m as u32, 1], [x, 0, b, wt, o, 0], m, E, v.eps.to_bits());
        let g = &v.g;
        let t = |s: &str| g.get(s);
        for s in 0..v.n_layer + 2 {
            let c = &cmds[s % 2];
            if s >= 2 {
                c.wait()?;
            }
            let mut put = Put { b: &host, base: s % 2 * SLOT, off: 0 };
            c.begin(false)?;
            c.barrier(); // after the previous stage (submission order)
            if s == 0 {
                let p16: Vec<u16> = pix.par_iter().map(|&x| f16_bits(x)).collect();
                let (pa, pw, pb) = (put.bytes(bytemuck(&p16)), put.bytes(bytemuck(&v.patch)), put.vec(t("v.patch_embd.bias")?));
                let ps = put.bytes(bytemuck(&pos));
                let rs = put.bytes(bytemuck(&rope));
                copy(c, host.addr + (s % 2 * SLOT) as u64, wv, put.off);
                copy(c, wv + rs, rp, n * 36 * 8);
                gemm(c, wv + pa, wv + pw, GgmlType::F32, x, n, E, 3 * PATCH * PATCH);
                vit(c, 1, [rows(E), n as u32, 1], [x, wv + ps, wv + pb, 0, 0, 0], n, E, 0);
            } else if s <= v.n_layer {
                let l = s - 1;
                let nm = |s: &str| format!("v.blk.{l}.{s}");
                let (l1w, l1b) = (put.vec(t(&nm("ln1.weight"))?), put.vec(t(&nm("ln1.bias"))?));
                let ((qw, _), qb) = (put.mat(t(&nm("attn_qkv.weight"))?), put.vec(t(&nm("attn_qkv.bias"))?));
                let ((ow, _), ob) = (put.mat(t(&nm("attn_out.weight"))?), put.vec(t(&nm("attn_out.bias"))?));
                let (l2w, l2b) = (put.vec(t(&nm("ln2.weight"))?), put.vec(t(&nm("ln2.bias"))?));
                let up = t(&nm("ffn_up.weight"))?;
                let ((uw, _), ub) = (put.mat(up), put.vec(t(&nm("ffn_up.bias"))?));
                let dn = t(&nm("ffn_down.weight"))?;
                let ((dw, dk), db) = (put.mat(dn), put.vec(t(&nm("ffn_down.bias"))?));
                let ff = up.rows();
                ensure!(dk <= kf && dn.cols() == ff, "unexpected FFN width");
                copy(c, host.addr + (s % 2 * SLOT) as u64, wv, put.off);
                ln(c, wv + l1w, wv + l1b, a16, n);
                gemm(c, a16, wv + qw, GgmlType::BF16, y, n, 3 * E, E);
                vit(c, 3, [15, n as u32, 1], [0, y, wv + qb, 0, qkv, rp], n, 3 * E, 0);
                let part = (HEADS * n * 80 * 2) as u64; // all n patches are one window; q is scaled already
                let push = Push::new().u64(qkv).u64(qkv + part).u64(qkv + 2 * part).u64(a16);
                let push = push.u32(n as u32).u32(0).u32(0).u32(0).u32(0).u32(n as u32).u32(1).f32(1.0);
                c.dispatch(&p.vit_attn, [n.div_ceil(64) as u32, HEADS as u32, 1], &push.0).barrier();
                gemm(c, a16, wv + ow, GgmlType::BF16, y, n, E, E);
                vit(c, 1, [rows(E), n as u32, 1], [x, y, wv + ob, 0, 0, 0], n, E, 0);
                ln(c, wv + l2w, wv + l2b, a16, n);
                gemm(c, a16, wv + uw, GgmlType::BF16, y, n, ff, E);
                vit(c, 2, [rows(dk), n as u32, 1], [0, y, wv + ub, 0, a16, 0], n, ff, dk as u32);
                gemm(c, a16, wv + dw, GgmlType::BF16, y, n, E, dk);
                vit(c, 1, [rows(E), n as u32, 1], [x, y, wv + db, 0, 0, 0], n, E, 0);
            } else {
                let (lw, lb) = (put.vec(t("v.post_ln.weight")?), put.vec(t("v.post_ln.bias")?));
                let ((m0, k0), b0) = (put.mat(t("mm.0.weight")?), put.vec(t("mm.0.bias")?));
                let ((m2, k2), b2) = (put.mat(t("mm.2.weight")?), put.vec(t("mm.2.bias")?));
                let h0 = t("mm.0.weight")?.rows();
                ensure!(k0 == 4 * E && k2 == h0 && n / 4 * h0 <= n * kf, "unexpected merger");
                copy(c, host.addr + (s % 2 * SLOT) as u64, wv, put.off);
                ln(c, wv + lw, wv + lb, a16, n);
                gemm(c, a16, wv + m0, GgmlType::BF16, y, n / 4, h0, k0);
                vit(c, 2, [rows(h0), (n / 4) as u32, 1], [0, y, wv + b0, 0, a16, 0], n / 4, h0, h0 as u32);
                gemm(c, a16, wv + m2, GgmlType::BF16, y, n / 4, v.dim, k2);
                vit(c, 4, [rows(v.dim), (n / 4) as u32, 1], [0, y, wv + b2, 0, out.addr, 0], n / 4, v.dim, 0);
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

fn bytemuck<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers, viewed as their bytes
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
