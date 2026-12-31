//! Muse Glimmer 1.5 vision encoder (`muse-glimmer-1.5` mmproj) on the GPU.
//! A video is encoded by pairs of frames, each on its own as an image is (which stands for a pair of the same frame); several
//! go through together, stacked to a grid that is higher.
//! The host prepares image patches, bilinear position embeddings and patch ordering; the 50-layer ViT streams
//! each layer's weights (Q4_1 / Q8_0) through a host staging buffer and runs tiled GEMMs on the shared `q4_gemm_dense`
//! kernels, 2D-RoPE qkv epilogue, window-masked cooperative-matrix attention, pixel shuffle and the 3-layer BF16
//! adapter (exact-erf GELU, final weightless RMSNorm).

use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use model::ggml::{GgmlType, to_f32};
use model::gguf::{Gguf, Tensor};
use rayon::prelude::*;
use vk::{Buffer, Mem};

use super::Engine;
use crate::lin::{Input, Lin};
use crate::vit::{HEADS, Put, Shape, Tile, as_bytes, f16_bits};

/// 28-pixel (14-pixel patches, 2x2 merge) merged-token cell size.
pub const CELL: usize = 28;
/// llama.cpp's default cap for Muse Glimmer images (32 x 32 merged tokens).
pub const MAX_TOKENS: usize = 32 * 32;

/// Most merged tokens of a pair of a video's frames (Meta's processor config).
pub const PAIR_TOKENS: usize = 256;

const PATCH: usize = 14;
const PATCH_K: usize = 3 * PATCH * PATCH; // 588 input weights per patch and frame
/// Of one frame or two: the next multiple of 32, for the dense GEMM.
const fn patch_kpad(frames: usize) -> usize {
    (frames * PATCH_K).next_multiple_of(32)
}
const E: usize = 1536;
pub(super) const SHAPE: Shape = Shape { e: E, erf: true, adjacent: true };
const HD: usize = E / HEADS;
const FF: usize = 8960;
const SIDE: usize = 32;
const OUT_DIM: usize = 6656;
const ADAPTER_H: usize = 4096;
const WINDOW: usize = 32;
const MAX_PATCHES: usize = 4096;
const STAGE: usize = 64 << 20;

// Fixed in-scratch addresses for image sizes up to MAX_PATCHES (= 4096 patches, 1024 merged tokens).
const VX: usize = MAX_PATCHES * E * 4;
const VQKV: usize = 3 * MAX_PATCHES * E * 2;
const VATTN: usize = MAX_PATCHES * E * 2;
const VY: usize = 256 * FF * 4;
const VA16: usize = 256 * FF * 2;
const VPOS: usize = MAX_PATCHES * E * 4;
const VROPE: usize = MAX_PATCHES * HD / 2 * 8;
/// Bytes of scratch the vision encoder needs (reuses the text engine's scratch buffer).
pub const SCRATCH_BYTES: usize = VX + VQKV + VATTN + VY + VA16 + VPOS + VROPE + STAGE;

const OX: u64 = 0;
const OQKV: u64 = OX as u64 + VX as u64;
const OATTN: u64 = OQKV + VQKV as u64;
const OY: u64 = OATTN + VATTN as u64;
const OA16: u64 = OY + VY as u64;
const OPOS: u64 = OA16 + VA16 as u64;
const OROPE: u64 = OPOS + VPOS as u64;
const OSTAGE: u64 = OROPE + VROPE as u64;

pub struct Vision {
    g: Gguf,
    n_layer: usize,
    eps: f32,
    /// patch filter, padded to `patch_kpad`: of images [E][608], both frames' summed, and of pairs [E][1184]
    patch: [Vec<f32>; 2],
    /// learned position embeddings [side * side][E]
    pos: Vec<f32>,
    side: usize,
    /// output width (the LLM's)
    pub dim: usize,
}

/// Image target size in pixels: sides multiples of 28, <= MAX_TOKENS merged cells, aspect ratio kept.
pub fn target_size(w: usize, h: usize) -> (usize, usize) {
    target_size_within(w, h, MAX_TOKENS)
}

/// ... with at most `most` merged cells.
pub fn target_size_within(w: usize, h: usize, most: usize) -> (usize, usize) {
    let max_tokens = most as f64;
    let mut i_nph = h as f64 / CELL as f64;
    let mut i_npw = w as f64 / CELL as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens {
        i_nph = (max_tokens / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as i64, i_nph.ceil() as i64];
    let ws = [i_npw.floor() as i64, i_npw.ceil() as i64];
    let target_ar = h as f64 / w.max(1) as f64;
    let (mut best_nph, mut best_npw, mut best_d) = (-1i64, -1i64, 0.0f64);
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || nph * npw > most as i64 {
                continue;
            }
            let d = ((nph as f64) / (npw as f64) - target_ar).abs();
            let n_tokens = nph * npw;
            if best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_nph * best_npw) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if best_nph < 0 {
        best_nph = (i_nph.round() as i64).max(1);
        best_npw = (i_npw.round() as i64).max(1);
    }
    ((best_npw * CELL as i64) as usize, (best_nph * CELL as i64) as usize)
}

fn f32s(t: &Tensor) -> Result<Vec<f32>> {
    ensure!(t.ty == GgmlType::F32, "expected an F32 tensor");
    Ok(to_f32(t))
}

impl Vision {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let g = Gguf::open(path)?;
        ensure!(g.str("general.architecture")? == "clip", "not a clip mmproj");
        let pt = g.str("clip.vision.projector_type")?;
        ensure!(pt == "muse-glimmer-1.5", "unsupported Muse vision projector type {pt}");
        ensure!(g.usize("clip.vision.embedding_length")? == E, "unexpected ViT embedding length");
        ensure!(g.usize("clip.vision.feed_forward_length")? == FF, "unexpected ViT FFN length");
        ensure!(g.usize("clip.vision.attention.head_count")? == HEADS, "unexpected ViT head count");
        ensure!(g.usize("clip.vision.patch_size")? == PATCH, "unexpected patch size");
        ensure!(g.usize("clip.vision.spatial_merge_size")? == 2, "unexpected merge size");
        let n_layer = g.usize("clip.vision.block_count")?;
        ensure!(n_layer == 50, "unexpected ViT depth {n_layer}");
        let eps = g.f32("clip.vision.attention.layer_norm_epsilon")?;
        let raw = |n: &str| g.get(n).with_context(|| format!("vision tensor {n} missing"));
        let w0 = f32s(raw("v.patch_embd.weight")?)?;
        let w1 = f32s(raw("v.patch_embd.weight.1")?)?;
        ensure!(w0.len() == E * PATCH_K && w1.len() == E * PATCH_K, "unexpected patch embedding shape");
        let mut patch = [1, 2].map(|frames| vec![0f32; E * patch_kpad(frames)]);
        for e in 0..E {
            let src = e * PATCH_K;
            let (one, two) = (e * patch_kpad(1), e * patch_kpad(2));
            for k in 0..PATCH_K {
                patch[0][one + k] = w0[src + k] + w1[src + k];
                patch[1][two + k] = w0[src + k];
                patch[1][two + PATCH_K + k] = w1[src + k];
            }
        }
        let pos = f32s(raw("v.position_embd.weight")?)?;
        let side = ((pos.len() / E) as f64).sqrt() as usize;
        ensure!(side == SIDE && side * side * E == pos.len(), "unexpected position embedding table");
        let dim = raw("mm.2.weight")?.rows();
        ensure!(dim == OUT_DIM, "unexpected vision projection width {dim}");
        let chk = |name: &str, ty: GgmlType, cols: usize, rows: usize| -> Result<()> {
            let t = raw(name)?;
            ensure!(
                t.ty == ty && t.cols() == cols && t.rows() == rows,
                "{name}: expected {ty:?} [{cols}, {rows}], got {:?} [{}, {}]",
                t.ty, t.cols(), t.rows()
            );
            Ok(())
        };
        chk("v.pre_ln.weight", GgmlType::F32, E, 1)?;
        chk("v.pre_ln.bias", GgmlType::F32, E, 1)?;
        chk("v.post_ln.weight", GgmlType::F32, E, 1)?;
        chk("v.post_ln.bias", GgmlType::F32, E, 1)?;
        chk("mm.0.weight", GgmlType::BF16, 4 * E, ADAPTER_H)?;
        chk("mm.1.weight", GgmlType::BF16, ADAPTER_H, ADAPTER_H)?;
        chk("mm.2.weight", GgmlType::BF16, ADAPTER_H, dim)?;
        for i in 0..n_layer {
            let n = |s: &str| format!("v.blk.{i}.{s}");
            chk(&n("ln1.weight"), GgmlType::F32, E, 1)?;
            chk(&n("ln1.bias"), GgmlType::F32, E, 1)?;
            chk(&n("ln2.weight"), GgmlType::F32, E, 1)?;
            chk(&n("ln2.bias"), GgmlType::F32, E, 1)?;
            chk(&n("attn_q.weight"), GgmlType::Q4_1, E, E)?;
            chk(&n("attn_q.bias"), GgmlType::F32, E, 1)?;
            chk(&n("attn_k.weight"), GgmlType::Q4_1, E, E)?;
            chk(&n("attn_k.bias"), GgmlType::F32, E, 1)?;
            chk(&n("attn_v.weight"), GgmlType::Q8_0, E, E)?;
            chk(&n("attn_v.bias"), GgmlType::F32, E, 1)?;
            chk(&n("attn_out.weight"), GgmlType::Q4_1, E, E)?;
            chk(&n("attn_out.bias"), GgmlType::F32, E, 1)?;
            chk(&n("ffn_up.weight"), GgmlType::Q4_1, E, FF)?;
            chk(&n("ffn_up.bias"), GgmlType::F32, FF, 1)?;
            chk(&n("ffn_down.weight"), GgmlType::Q8_0, FF, E)?;
            chk(&n("ffn_down.bias"), GgmlType::F32, E, 1)?;
        }
        Ok(Self { g, n_layer, eps, patch, pos, side, dim })
    }

    /// How many pairs of w x h frames `encode_pairs` takes.
    pub fn pairs_at_once(w: usize, h: usize) -> usize {
        MAX_PATCHES / (w / PATCH * (h / PATCH))
    }

    /// The encoder's host inputs for `items` of `K` RGB frames each (w x h, both multiples of 28), one below the other:
    /// pixel patches as f16 bits [n_pad][`patch_kpad(K)`], and bilinear position embeddings [n][E].
    fn prep<const K: usize>(&self, items: &[[&[u8]; K]], w: usize, h: usize) -> Result<(Vec<u16>, Vec<f32>)> {
        ensure!(w.is_multiple_of(CELL) && h.is_multiple_of(CELL) && items.iter().flatten().all(|f| f.len() == 3 * w * h), "image size");
        let (gw, gh, kpad) = (w / PATCH, h / PATCH, patch_kpad(K));
        let n = gw * gh * items.len();
        ensure!((1..=MAX_PATCHES).contains(&n), "{n} image patches, maximum is {MAX_PATCHES}");
        let n_pad = n.next_multiple_of(256);
        let mut pix = vec![0u16; n_pad * kpad];
        pix.par_chunks_mut(kpad).take(n).enumerate().for_each(|(i, row)| {
            let (py, px) = (i / gw % gh, i % gw);
            for (rgb, row) in items[i / (gw * gh)].iter().zip(row.chunks_exact_mut(PATCH_K)) {
                for c in 0..3 {
                    for ky in 0..PATCH {
                        let src_row = (py * PATCH + ky) * w + px * PATCH;
                        for kx in 0..PATCH {
                            let v = rgb[(src_row + kx) * 3 + c] as f32 / 127.5 - 1.0;
                            row[c * PATCH * PATCH + ky * PATCH + kx] = f16_bits(v);
                        }
                    }
                }
            }
        });
        let x_taps: Vec<[(usize, f32); 2]> = (0..gw).map(|x| axis_taps(x, gw, self.side)).collect();
        let y_taps: Vec<[(usize, f32); 2]> = (0..gh).map(|y| axis_taps(y, gh, self.side)).collect();
        let mut pos = vec![0f32; n * E];
        pos.par_chunks_mut(E).enumerate().for_each(|(i, out)| {
            let (py, px) = (i / gw % gh, i % gw);
            let xt = x_taps[px];
            let yt = y_taps[py];
            for e in 0..E {
                let mut v = 0f32;
                for &(ty, wy) in &yt {
                    if wy == 0.0 {
                        continue;
                    }
                    for &(tx, wx) in &xt {
                        if wx != 0.0 {
                            v += wy * wx * self.pos[(ty * self.side + tx) * E + e];
                        }
                    }
                }
                out[e] = v;
            }
        });
        Ok((pix, pos))
    }
}

/// Bilinear axis taps into a `side`-length table for target coordinate `i` of `size`, align_corners=false,
/// zero padding: samples outside [0, side) get zero weight (HF `grid_sample(padding_mode="zeros")`).
fn axis_taps(i: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let src = (i as f32 + 0.5) * side as f32 / size as f32 - 0.5;
    let fl = src.floor();
    let d = src - fl;
    let t0 = fl as isize;
    let t1 = t0 + 1;
    let in0 = (0..side as isize).contains(&t0);
    let in1 = (0..side as isize).contains(&t1);
    [
        (t0.clamp(0, side as isize - 1) as usize, if in0 { 1.0 - d } else { 0.0 }),
        (t1.clamp(0, side as isize - 1) as usize, if in1 { d } else { 0.0 }),
    ]
}

impl Engine {
    /// Encode an RGB image into merged vision embeddings [nx*ny][dim] (rows in raster merged-token order).
    pub fn encode_image(&mut self, v: &Vision, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize, Vec<f32>)> {
        Ok((w / CELL, h / CELL, self.encode(v, &[[rgb]], w, h)?))
    }

    /// Encode pairs of a video's frames, up to `Vision::pairs_at_once`, into embeddings [pairs][nx*ny][dim].
    pub fn encode_pairs(&mut self, v: &Vision, pairs: &[[&[u8]; 2]], w: usize, h: usize) -> Result<Vec<f32>> {
        self.encode(v, pairs, w, h)
    }

    fn encode<const K: usize>(&mut self, v: &Vision, items: &[[&[u8]; K]], w: usize, h: usize) -> Result<Vec<f32>> {
        let (pix, pos) = v.prep(items, w, h)?;
        let (gw, gh, kpad, patch) = (w / PATCH, h / PATCH, patch_kpad(K), &v.patch[K - 1]);
        let n = gw * gh * items.len();
        let n_out = n / 4;
        let (n_pad, n_out_pad) = (n.next_multiple_of(256), n_out.next_multiple_of(256));
        self.scratch.ensure_resident(SCRATCH_BYTES as u64)?;
        let base = self.scratch_base;
        let (ax, aqkv, aattn, ay, aa16, apos, arope, astage) = (
            base + OX, base + OQKV, base + OATTN, base + OY, base + OA16, base + OPOS, base + OROPE, base + OSTAGE,
        );
        let host = Buffer::new(&self.ctx, STAGE as u64, Mem::Upload)?;
        let out = Buffer::new(&self.ctx, (n_out * v.dim * 4) as u64, Mem::Readback)?;
        let g = &v.g;
        let t = |s: &str| g.get(s);
        let ids = (
            GgmlType::F32,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::Q4_1,
        );
        let cmd = &self.cmd;
        let p = &self.p;

        let vit = &p.vit;
        // y tile [m=256][ldy] = A f16 * W^T (W: rows x k)
        let gemm = |ty: GgmlType, a: u64, wt: u64, y: u64, ldy: usize, nn: usize, k: usize| -> Result<()> {
            ensure!(nn % 64 == 0 && k % 32 == 0, "bad vision GEMM shape {nn}x{k}");
            p.lin.gemm(&Lin::gguf(ty, wt, nn, k), Input::f16(a), 256, y, ldy, 0).for_each(|op| op.record(cmd));
            Ok(())
        };
        let copy = |src: u64, dst: u64, nwords: usize| {
            self.copy_f32(src, dst, nwords);
        };
        let slot = || Put { b: &host, base: 0, size: STAGE, off: 0 };
        let all = Tile { r0: 0, n, rows: n_pad };
        let ln = |out: u64, w: u64, b: u64| vit.norm(ax, (astage + w, astage + b), v.eps, out, all, false).record(cmd);
        // ---- stage 0: patches, position embeddings, pre_ln, patch embedding ----
        let mut put0 = slot();
        let hpix = put0.bytes(as_bytes(&pix));
        let hpos = put0.bytes(as_bytes(&pos));
        // 2D RoPE angles: of a head's pairs the first half turn by x + 1, the others by y + 1
        const Q: usize = HD / 4;
        let turn: Vec<(f32, f32)> = (0..gw.max(gh) * Q).map(|i| {
            let a = (i / Q + 1) as f64 * 1e4f64.powf(-((i % Q) as f64) / Q as f64);
            (a.cos() as f32, a.sin() as f32)
        }).collect();
        let rope: Vec<(f32, f32)> = (0..n).flat_map(|i| [i % gw, i / gw % gh]).flat_map(|at| &turn[at * Q..][..Q]).copied().collect();
        let hrope = put0.bytes(as_bytes(&rope));
        let hw = put0.off as u64;
        let pw = put0.bytes(as_bytes(patch)) - hw;
        let pre_w = put0.vec(t("v.pre_ln.weight")?)? - hw;
        let pre_b = put0.vec(t("v.pre_ln.bias")?)? - hw;
        cmd.begin(false)?;
        cmd.host_write_barrier();
        copy(host.addr + hpix, aqkv, pix.len() / 2);
        copy(host.addr + hpos, apos, pos.len());
        copy(host.addr + hrope, arope, 2 * rope.len());
        copy(host.addr + hw, astage, (put0.off - hw as usize) / 4);
        for r0 in (0..n_pad).step_by(256) {
            let valid = (n - r0).min(256);
            gemm(ids.0, aqkv + (r0 * kpad * 2) as u64, astage + pw, ay, E, E, kpad)?;
            vit.set(ax, ay, 0, apos, Tile { r0, n: valid, rows: 256 }).record(cmd);
        }
        // pre_ln replaces the residual stream (there is no residual around ln_pre)
        vit.norm(ax, (astage + pre_w, astage + pre_b), v.eps, ax, all, true).record(cmd);
        cmd.host_barrier().end()?;
        cmd.submit_wait()?;

        // ---- 50 vision transformer layers ----
        for li in 0..v.n_layer {
            let nm = |s: &str| -> String { format!("v.blk.{li}.{s}") };
            let mut put = slot();
            let ln1w = put.vec(t(&nm("ln1.weight"))?)?;
            let ln1b = put.vec(t(&nm("ln1.bias"))?)?;
            let ln2w = put.vec(t(&nm("ln2.weight"))?)?;
            let ln2b = put.vec(t(&nm("ln2.bias"))?)?;
            let qw = put.mat(t(&nm("attn_q.weight"))?).0;
            let kw = put.mat(t(&nm("attn_k.weight"))?).0;
            let qb = put.vec(t(&nm("attn_q.bias"))?)?;
            let kb = put.vec(t(&nm("attn_k.bias"))?)?;
            let vb = put.vec(t(&nm("attn_v.bias"))?)?;
            let vw = put.mat(t(&nm("attn_v.weight"))?).0;
            let ow = put.mat(t(&nm("attn_out.weight"))?).0;
            let ob = put.vec(t(&nm("attn_out.bias"))?)?;
            let uw = put.mat(t(&nm("ffn_up.weight"))?).0;
            let ub = put.vec(t(&nm("ffn_up.bias"))?)?;
            let dw = put.mat(t(&nm("ffn_down.weight"))?).0;
            let db = put.vec(t(&nm("ffn_down.bias"))?)?;
            let stage_len = put.off;
            ensure!(kw == qw + (E * E / 32 * 20) as u64, "q/k weights must be contiguous in the stage");
            ensure!(kb == qb + 4 * E as u64 && vb == kb + 4 * E as u64, "q/k/v biases must be contiguous in the stage");
            cmd.begin(false)?;
            cmd.host_write_barrier();
            copy(host.addr, astage, stage_len / 4);
            // ln1 -> full f16
            ln(aattn, ln1w, ln1b);
            for r0 in (0..n_pad).step_by(256) {
                let valid = (n - r0).min(256);
                let a = aattn + (r0 * E * 2) as u64;
                gemm(ids.3, a, astage + qw, ay, 4608, 2 * E, E)?;
                gemm(ids.2, a, astage + vw, ay + (4 * 2 * E) as u64, 4608, E, E)?;
                vit.qkv(ay, astage + qb, arope, aqkv, Tile { r0, n: valid, rows: 256 }, n_pad, 1.0).record(cmd);
            }
            // attention: global layers every 4th and the last, otherwise 32x32-patch windows
            let global = (li + 1) % 4 == 0 || li + 1 == v.n_layer;
            let mut wins = Vec::new();
            for y0 in (0..items.len()).map(|i| i * gh) {
                if global {
                    wins.push((0usize, y0, gw, gh));
                    continue;
                }
                for wy in (0..gh).step_by(WINDOW) {
                    for wx in (0..gw).step_by(WINDOW) {
                        wins.push((wx, y0 + wy, (gw - wx).min(WINDOW), (gh - wy).min(WINDOW)));
                    }
                }
            }
            vit.attend(cmd, aqkv, aattn, n_pad, (gw, gh * items.len()), &wins, 1.0 / (HD as f32).sqrt());
            // attn_out projection + residual
            for r0 in (0..n_pad).step_by(256) {
                let valid = (n - r0).min(256);
                gemm(ids.3, aattn + (r0 * E * 2) as u64, astage + ow, ay, E, E, E)?;
                vit.add(ax, ay, astage + ob, 0, Tile { r0, n: valid, rows: 256 }).record(cmd);
            }
            ln(aattn, ln2w, ln2b);
            // FFN: up (Q4_1) -> GELU f16 tile -> down (Q8_0) -> residual
            for r0 in (0..n_pad).step_by(256) {
                let valid = (n - r0).min(256);
                gemm(ids.3, aattn + (r0 * E * 2) as u64, astage + uw, ay, FF, FF, E)?;
                vit.gelu(ay, astage + ub, aa16, Tile { r0: 0, n: valid, rows: 256 }, FF, FF).record(cmd);
                gemm(ids.2, aa16, astage + dw, ay, E, E, FF)?;
                vit.add(ax, ay, astage + db, 0, Tile { r0, n: valid, rows: 256 }).record(cmd);
            }
            cmd.host_barrier().end()?;
            cmd.submit_wait()?;
        }

        // ---- adapter stage 0: post_ln, pixel shuffle, mm0 + GELU ----
        let mut put = slot();
        let post_w = put.vec(t("v.post_ln.weight")?)?;
        let post_b = put.vec(t("v.post_ln.bias")?)?;
        let mm0 = put.mat(t("mm.0.weight")?).0;
        let stage_len = put.off;
        cmd.begin(false)?;
        cmd.host_write_barrier();
        copy(host.addr, astage, stage_len / 4);
        ln(aattn, post_w, post_b);
        vit.shuffle(aattn, aqkv, Tile { r0: 0, n: n_out, rows: n_out_pad }, gw).record(cmd);
        for r0 in (0..n_out_pad).step_by(256) {
            let valid = n_out.saturating_sub(r0).min(256);
            gemm(ids.1, aqkv + (r0 * 6144 * 2) as u64, astage + mm0, ay, ADAPTER_H, ADAPTER_H, 4 * E)?;
            vit.gelu(ay, 0, aattn, Tile { r0, n: valid, rows: 256 }, ADAPTER_H, ADAPTER_H).record(cmd);
        }
        cmd.host_barrier().end()?;
        cmd.submit_wait()?;

        // ---- adapter stage 1: mm1 + GELU ----
        let mut put = slot();
        let mm1 = put.mat(t("mm.1.weight")?).0;
        let stage_len = put.off;
        cmd.begin(false)?;
        cmd.host_write_barrier();
        copy(host.addr, astage, stage_len / 4);
        for r0 in (0..n_out_pad).step_by(256) {
            let valid = n_out.saturating_sub(r0).min(256);
            gemm(ids.1, aattn + (r0 * ADAPTER_H * 2) as u64, astage + mm1, ay, ADAPTER_H, ADAPTER_H, ADAPTER_H)?;
            vit.gelu(ay, 0, aattn, Tile { r0, n: valid, rows: 256 }, ADAPTER_H, ADAPTER_H).record(cmd);
        }
        cmd.host_barrier().end()?;
        cmd.submit_wait()?;

        // ---- adapter stage 2: mm2 -> weightless RMSNorm (eps = text rms_norm_eps) ----
        let mut put = slot();
        let mm2 = put.mat(t("mm.2.weight")?).0;
        let stage_len = put.off;
        let eps_out = self.w.cfg.eps;
        cmd.begin(false)?;
        cmd.host_write_barrier();
        copy(host.addr, astage, stage_len / 4);
        for r0 in (0..n_out).step_by(256) {
            let valid = (n_out - r0).min(256);
            gemm(ids.1, aattn + (r0 * ADAPTER_H * 2) as u64, astage + mm2, ay, v.dim, v.dim, ADAPTER_H)?;
            vit.rms(ay, out.addr, Tile { r0, n: valid, rows: valid }, v.dim, eps_out).record(cmd);
        }
        cmd.host_barrier().end()?;
        cmd.submit_wait()?;
        Ok(out.read::<f32>(0, n_out * v.dim))
    }
}

#[cfg(test)]
mod tests {
    use super::{PAIR_TOKENS, axis_taps, target_size, target_size_within};

    #[test]
    fn target_sizes_follow_llama_cpp_grid() {
        assert_eq!(target_size(28, 28), (28, 28));
        assert_eq!(target_size(112, 112), (112, 112));
        assert_eq!(target_size(896, 896), (896, 896));
        assert_eq!(target_size(1024, 1024), (896, 896)); // capped to 32x32 merged tokens
        assert_eq!(target_size(896, 448), (896, 448));
        assert_eq!(target_size(500, 300), (504, 308));
        assert_eq!(target_size(28, 784), (28, 784)); // 1 x 28 tokens
        assert_eq!(target_size_within(1920, 1080, PAIR_TOKENS), (588, 336)); // 21 x 12
        assert_eq!(target_size_within(720, 1280, PAIR_TOKENS), (336, 588));
    }

    #[test]
    fn axis_taps_zero_pad_outside_the_table() {
        let [a, b] = axis_taps(0, 64, 32);
        assert_eq!(a, (0, 0.0)); // raw tap -1 is zero padded
        assert!((b.1 - 0.75).abs() < 1e-6);
        assert_eq!(b.0, 0);
        let [a, b] = axis_taps(32, 64, 32); // centre: src = 15.75
        assert_eq!(a.0, 15);
        assert_eq!(b.0, 16);
        assert!((a.1 - 0.25).abs() < 1e-6 && (b.1 - 0.75).abs() < 1e-6);
        let [a, b] = axis_taps(63, 64, 32);
        assert_eq!(a.0, 31);
        assert!((a.1 - 0.75).abs() < 1e-6);
        assert_eq!(b.1, 0.0); // raw tap 32 is zero padded
    }
}
