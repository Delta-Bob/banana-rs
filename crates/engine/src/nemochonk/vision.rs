//! NemoChonk's vision encoder (a `pixtral` mmproj) on the GPU: patches, 30 layers of attention over the whole image and gated
//! SiLU, all with weight-only RMS norms, then 2 x 2 patches to a token. Weights go from the page cache to VRAM a stage at a
//! time; all of it uses VRAM lent by the expert slots.

use std::path::Path;

use anyhow::{Result, ensure};
use model::ggml::to_f32;
use model::gguf::{Gguf, Tensor};
use rayon::prelude::*;
use vk::{Buffer, Cmd, Mem};

use super::{D, Engine};
use crate::lin::{HALF, Input, Lin};
use crate::vit::{HEADS, Put, Shape, Tile, as_bytes, f16_bits};

/// Pixels a token's side covers.
const CELL: usize = 2 * PATCH;
/// The longest side.
const EDGE: usize = 1540;
const PATCH: usize = 14;
const PATCH_K: usize = (3 * PATCH * PATCH).next_multiple_of(32);
const E: usize = 2048;
const FF: usize = 6144;
const HD: usize = E / HEADS;
pub(super) const SHAPE: Shape = Shape { e: E, erf: true, adjacent: true };
/// Bytes for the weights of a stage: the largest is the merger's.
const STAGE: usize = 96 << 20;

pub struct Vision {
    g: Gguf,
    n_layer: usize,
    eps: f32,
    mean: Vec<f32>,
    std: Vec<f32>,
    /// What follows each row of tokens but the last.
    row_end: Vec<f32>,
}

/// The size an image is read at: at most EDGE a side, then up to whole tokens.
fn target_size(w: usize, h: usize) -> (usize, usize) {
    let r = (w.max(h) as f64 / EDGE as f64).max(1.0);
    let f = |x: usize| ((x as f64 / r).round_ties_even() as usize).max(1).next_multiple_of(CELL);
    (f(w), f(h))
}

/// The tokens of an image of w x h: rows of cells, with one between two rows.
pub fn tokens(w: usize, h: usize) -> usize {
    let (w, h) = target_size(w, h);
    (w / CELL + 1) * (h / CELL) - 1
}

/// Bicubic as OpenCV does it, which the model was trained with: sharper than usual (a = -0.75), and shrinks without smoothing.
/// The values stay unrounded: that alone makes a difference.
fn resize(rgb: &[u8], (w, h): (usize, usize), (tw, th): (usize, usize)) -> Vec<f32> {
    let taps = |n: usize, to: usize| -> Vec<[(usize, f32); 4]> {
        (0..to).map(|i| {
            let at = ((i as f64 + 0.5) * (n as f64 / to as f64) - 0.5) as f32;
            let (x, a) = (at - at.floor(), -0.75f32);
            let y = 1.0 - x;
            let near = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            let k = [a * x * y * y, near(x), near(y), a * y * x * x];
            std::array::from_fn(|j| ((at.floor() as isize + j as isize - 1).clamp(0, n as isize - 1) as usize, k[j]))
        }).collect()
    };
    let (cols, rows) = (taps(w, tw), taps(h, th));
    let mut out = vec![0.0; 3 * tw * th];
    out.par_chunks_mut(3 * tw).zip(&rows).for_each(|(o, ys)| {
        for (i, v) in o.iter_mut().enumerate() {
            *v = ys.iter().map(|&(y, a)| a * cols[i / 3].iter().map(|&(x, b)| b * rgb[(y * w + x) * 3 + i % 3] as f32).sum::<f32>()).sum();
        }
    });
    out
}

impl Vision {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let g = Gguf::open(path)?;
        ensure!(g.str("clip.projector_type")? == "pixtral", "not a Pixtral mmproj");
        for (k, want) in [
            ("projection_dim", D), ("patch_size", PATCH), ("embedding_length", E), ("feed_forward_length", FF),
            ("attention.head_count", HEADS), ("spatial_merge_size", 2), ("preproc_image_size", EDGE),
        ] {
            let v = g.usize(&format!("clip.vision.{k}"))?;
            ensure!(v == want, "vision {k} is {v}, expected {want}");
        }
        let f3 = |k: &str| -> Result<Vec<f32>> { Ok(g.arr(k)?.iter().filter_map(|v| v.as_f32()).collect()) };
        Ok(Self {
            n_layer: g.usize("clip.vision.block_count")?,
            eps: g.f32("clip.vision.attention.layer_norm_epsilon")?,
            mean: f3("clip.vision.image_mean")?,
            std: f3("clip.vision.image_std")?,
            row_end: to_f32(g.get("v.token_embd.img_break")?),
            g,
        })
    }
}

impl Engine {
    /// The embeddings [`tokens`][D] of an RGB image.
    pub fn encode_image(&mut self, v: &Vision, rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>> {
        ensure!(w * h > 0 && rgb.len() == 3 * w * h, "image size");
        let (from, (w, h)) = ((w, h), target_size(w, h));
        let rgb = resize(rgb, from, (w, h));
        let (gw, gh) = (w / PATCH, h / PATCH);
        let (n, out_n) = (gw * gh, gw * gh / 4);
        let np = n.next_multiple_of(256);
        // x f32 [np][E] | q, k, v (or the patches, or 2 x 2 of them) | a sublayer's input or output f16 [np][E] | a tile's products
        // f32 [2][256][FF] | f16 [256][FF] | rope (cos, sin) [np][HD / 2] | 2 stages of weights
        let sizes = [np * E * 4, 3 * np * E * 2, np * E * 2, 2 * 256 * FF * 4, 256 * FF * 2, np * HD / 2 * 8, 2 * STAGE];
        let off = self.x.lend(sizes.iter().sum::<usize>() as u64)? as usize;
        let mut at = self.x.buf.addr + off as u64;
        let [x, qkv, a, y, t16, rope, stages] = sizes.map(|s| {
            at += s as u64;
            at - s as u64
        });
        let host = |addr: u64| (addr - self.x.buf.addr) as usize;
        let out = Buffer::new(&self.ctx, (out_n.next_multiple_of(256) * D * 4) as u64, Mem::Readback)?;

        let mut pix = vec![0u16; np * PATCH_K];
        pix.par_chunks_mut(PATCH_K).take(n).enumerate().for_each(|(i, o)| {
            for (j, o) in o[..3 * PATCH * PATCH].iter_mut().enumerate() {
                let (c, ky, kx) = (j / (PATCH * PATCH), j / PATCH % PATCH, j % PATCH);
                let p = rgb[((i / gw * PATCH + ky) * w + i % gw * PATCH + kx) * 3 + c];
                *o = f16_bits((p / 255.0 - v.mean[c]) / v.std[c]);
            }
        });
        self.x.buf.write(host(qkv), &pix);
        // of a head's 64 pairs, the first half turn by y, the others by x, at every other of 64 speeds each
        let turns: Vec<(f32, f32)> = (0..n).into_par_iter().flat_map_iter(|i| (0..HD / 2).map(move |j| {
            let (at, k) = if j < HD / 4 { (i / gw, 2 * j) } else { (i % gw, 2 * j - HD / 2 + 1) };
            let th = at as f32 * 1e4f32.powf(-(k as f32) / (HD / 2) as f32);
            (th.cos(), th.sin())
        })).collect();
        self.x.buf.write(host(rope), &turns);

        let (p, vit) = (&self.p, &self.p.vit);
        // y [256][ldy] = in f16 W^T
        let gemm = |c: &Cmd, from: u64, (t, wt): (&Tensor, u64), y: u64, ldy: usize, flags: u32| {
            p.lin.gemm(&Lin::gguf(t.ty, wt, t.rows(), t.cols()), Input::f16(from), 256, y, ldy, flags).for_each(|op| op.record(c));
        };
        let tiles = |n: usize| (0..n).step_by(256).map(move |r0| Tile { r0, n: (n - r0).min(256), rows: 256 });
        let row = |base: u64, t: &Tile, w: usize| base + (t.r0 * w * 2) as u64;
        let all = Tile { r0: 0, n, rows: np };
        for s in 0..v.n_layer + 2 {
            let c = &self.cmds[s % 2];
            c.wait()?;
            let wv = stages + (s % 2 * STAGE) as u64;
            let mut put = Put { b: &self.x.buf, base: host(wv), size: STAGE, off: 0 };
            let mut vec = |s: &str| -> Result<u64> { Ok(wv + put.vec(v.g.get(s)?)?) };
            if s == 0 {
                let norm = vec("v.pre_ln.weight")?;
                let t = v.g.get("v.patch_embd.weight")?;
                let w = to_f32(t);
                let mut wide = vec![0f32; E * PATCH_K];
                wide.chunks_exact_mut(PATCH_K).zip(w.chunks_exact(3 * PATCH * PATCH)).for_each(|(o, w)| o[..w.len()].copy_from_slice(w));
                let w = wv + put.bytes(as_bytes(&wide));
                c.begin(false)?.barrier();
                for t in tiles(n) {
                    let patch = Lin::gguf(model::ggml::GgmlType::F32, w, E, PATCH_K);
                    p.lin.gemm(&patch, Input::f16(row(qkv, &t, PATCH_K)), 256, y, E, 0).for_each(|op| op.record(c));
                    vit.set(x, y, 0, 0, t).record(c);
                }
                vit.norm(x, (norm, 0), v.eps, x, all, true).record(c);
            } else if s <= v.n_layer {
                let name = |t: &str| format!("v.blk.{}.{t}.weight", s - 1);
                let (ln1, ln2) = (vec(&name("ln1"))?, vec(&name("ln2"))?);
                let mut mat = |s: &str| -> Result<(&Tensor, u64)> {
                    let t = v.g.get(&name(s))?;
                    Ok((t, wv + put.mat(t).0))
                };
                let (q, k, val, o) = (mat("attn_q")?, mat("attn_k")?, mat("attn_v")?, mat("attn_out")?);
                let (gate, up, down) = (mat("ffn_gate")?, mat("ffn_up")?, mat("ffn_down")?);
                c.begin(false)?.barrier();
                vit.norm(x, (ln1, 0), v.eps, a, all, false).record(c);
                for t in tiles(n) {
                    for (i, m) in [q, k, val].into_iter().enumerate() {
                        gemm(c, row(a, &t, E), m, y + (i * E * 4) as u64, 3 * E, 0);
                    }
                    vit.qkv(y, 0, rope, qkv, t, np, 1.0 / (HD as f32).sqrt()).record(c);
                }
                vit.attend(c, qkv, a, np, (n, 1), &[(0, 0, n, 1)], 1.0);
                for t in tiles(n) {
                    gemm(c, row(a, &t, E), o, y, E, 0);
                    vit.add(x, y, 0, 0, t).record(c);
                }
                vit.norm(x, (ln2, 0), v.eps, a, all, false).record(c);
                for t in tiles(n) {
                    let y2 = y + (256 * FF * 4) as u64;
                    gemm(c, row(a, &t, E), gate, y, FF, 0);
                    gemm(c, row(a, &t, E), up, y2, FF, 0);
                    vit.swiglu(y, y2, t16, Tile { r0: 0, ..t }, FF).record(c);
                    gemm(c, t16, down, y, E, 0);
                    vit.add(x, y, 0, 0, t).record(c);
                }
            } else {
                let norm = vec("mm.input_norm.weight")?;
                let mut mat = |s: &str| -> Result<(&Tensor, u64)> {
                    let t = v.g.get(s)?;
                    Ok((t, wv + put.mat(t).0))
                };
                let (merge, m1, m2) = (mat("mm.patch_merger.weight")?, mat("mm.1.weight")?, mat("mm.2.weight")?);
                c.begin(false)?.barrier();
                vit.norm(x, (norm, 0), v.eps, a, all, false).record(c);
                vit.shuffle(a, qkv, Tile { r0: 0, n: out_n, rows: out_n.next_multiple_of(256) }, gw).record(c);
                for t in tiles(out_n) {
                    let tile = Tile { r0: 0, ..t };
                    gemm(c, row(qkv, &t, 4 * E), merge, t16, E, HALF);
                    gemm(c, t16, m1, y, D, 0);
                    vit.gelu(y, 0, t16, tile, D, D).record(c);
                    gemm(c, t16, m2, y, D, 0);
                    vit.bias(y, 0, out.addr + (t.r0 * D * 4) as u64, t.n, D).record(c);
                }
                c.host_barrier();
            }
            c.end()?;
            c.submit()?;
        }
        self.cmds.iter().try_for_each(|c| c.wait())?;
        let cells: Vec<f32> = out.read(0, out_n * D);
        Ok(cells.chunks_exact(gw / 2 * D).collect::<Vec<_>>().join(&v.row_end[..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_follow_llama_cpp() {
        assert_eq!(target_size(560, 420), (560, 420));
        assert_eq!(target_size(1800, 1100), (1540, 952));
        assert_eq!(target_size(1, 9000), (28, 1540));
        assert_eq!((tokens(560, 420), tokens(1800, 1100)), (20 * 15 + 14, 55 * 34 + 33));
    }

    #[test]
    fn resize_keeps_flat_colours() {
        let out = resize(&[9, 200, 255].repeat(35), (7, 5), (28, 56));
        assert!(out.iter().zip([9.0, 200.0, 255.0].iter().cycle()).all(|(a, b)| (a - b).abs() < 1e-3));
    }
}
