//! Muse Glimmer 1.5 vision encoder (`muse-glimmer-1.5` mmproj) on the GPU.
//! The host prepares image patches, bilinear position embeddings and patch ordering; the 50-layer ViT streams
//! each layer's weights (Q4_1 / Q8_0) through a host staging buffer and runs tiled GEMMs on the shared `q4_gemm_dense`
//! kernels, 2D-RoPE qkv epilogue, window-masked cooperative-matrix attention, pixel shuffle and the 3-layer BF16
//! adapter (exact-erf GELU, final weightless RMSNorm).

use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use model::ggml::{GgmlType, to_f32};
use model::gguf::{Gguf, Tensor};
use rayon::prelude::*;
use vk::{Buffer, Mem, Push};

use super::Engine;

/// 28-pixel (14-pixel patches, 2x2 merge) merged-token cell size.
pub const CELL: usize = 28;
/// llama.cpp's default cap for Muse Glimmer images (32 x 32 merged tokens).
pub const MAX_TOKENS: usize = 32 * 32;

const PATCH: usize = 14;
const PATCH_K: usize = 3 * PATCH * PATCH; // 588 input weights per patch
const PATCH_KPAD: usize = 608; // next multiple of 32 for the dense GEMM
const E: usize = 1536;
const HEADS: usize = 16;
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
/// Bytes of scratch the vision encoder needs (reuses the text engine's scratch buffer).
pub const SCRATCH_BYTES: usize = VX + VQKV + VATTN + VY + VA16 + VPOS + STAGE;

const OX: u64 = 0;
const OQKV: u64 = OX as u64 + VX as u64;
const OATTN: u64 = OQKV + VQKV as u64;
const OY: u64 = OATTN + VATTN as u64;
const OA16: u64 = OY + VY as u64;
const OPOS: u64 = OA16 + VA16 as u64;
const OSTAGE: u64 = OPOS + VPOS as u64;

pub struct Vision {
    g: Gguf,
    n_layer: usize,
    eps: f32,
    /// summed temporal patch filter, padded to 608 columns: [E][608]
    patch: Vec<f32>,
    /// learned position embeddings [side * side][E]
    pos: Vec<f32>,
    side: usize,
    /// output width (the LLM's)
    pub dim: usize,
}

/// Image target size in pixels: sides multiples of 28, <= MAX_TOKENS merged cells, aspect ratio kept.
pub fn target_size(w: usize, h: usize) -> (usize, usize) {
    let max_tokens = MAX_TOKENS as f64;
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
            if nph < 1 || npw < 1 || nph * npw > MAX_TOKENS as i64 {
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
        let mut patch = vec![0f32; E * PATCH_KPAD];
        for e in 0..E {
            let src = e * PATCH_K;
            let dst = e * PATCH_KPAD;
            for k in 0..PATCH_K {
                patch[dst + k] = w0[src + k] + w1[src + k];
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

    /// The encoder's host inputs for an RGB image (w x h, both multiples of 28): patch grid, merged grid,
    /// pixel patches as f16 bits [n_pad][608], and bilinear position embeddings [n][E].
    fn prep(&self, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize, usize, usize, usize, usize, usize, Vec<u16>, Vec<f32>)> {
        ensure!(w.is_multiple_of(CELL) && h.is_multiple_of(CELL) && rgb.len() == 3 * w * h, "image size");
        let (gw, gh) = (w / PATCH, h / PATCH);
        let (nx, ny) = (gw / 2, gh / 2);
        let n = gw * gh;
        ensure!(n <= MAX_PATCHES, "image has {n} patches, maximum is {MAX_PATCHES}");
        let n_pad = n.next_multiple_of(256);
        let n_out = n / 4;
        let n_out_pad = n_out.next_multiple_of(256);
        let mut pix = vec![0u16; n_pad * PATCH_KPAD];
        pix.par_chunks_mut(PATCH_KPAD).take(n).enumerate().for_each(|(i, row)| {
            let (py, px) = (i / gw, i % gw);
            for c in 0..3 {
                for ky in 0..PATCH {
                    let src_row = (py * PATCH + ky) * w + px * PATCH;
                    for kx in 0..PATCH {
                        let v = rgb[(src_row + kx) * 3 + c] as f32 / 127.5 - 1.0;
                        row[c * PATCH * PATCH + ky * PATCH + kx] = f16_bits(v);
                    }
                }
            }
        });
        let x_taps: Vec<[(usize, f32); 2]> = (0..gw).map(|x| axis_taps(x, gw, self.side)).collect();
        let y_taps: Vec<[(usize, f32); 2]> = (0..gh).map(|y| axis_taps(y, gh, self.side)).collect();
        let mut pos = vec![0f32; n * E];
        pos.par_chunks_mut(E).enumerate().for_each(|(i, out)| {
            let (py, px) = (i / gw, i % gw);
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
        Ok((n, gw, gh, nx, ny, n_pad, n_out_pad, pix, pos))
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

fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers, viewed as their bytes
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Writes aligned tensor data into a host slot at `hoff`, returning device addresses relative to `dst`.
struct Put<'a> {
    host: &'a Buffer,
    hoff: usize,
    off: usize,
}

impl<'a> Put<'a> {
    fn new(host: &'a Buffer, hoff: usize, _dst: u64) -> Self {
        Self { host, hoff, off: 0 }
    }
    fn bytes(&mut self, d: &[u8]) -> u64 {
        let at = self.off;
        let n = (d.len() + 255) & !255;
        assert!(self.hoff + at + d.len() <= self.host.size as usize, "vision host slot overflow");
        self.host.write(self.hoff + at, d);
        self.off += n;
        at as u64
    }
    fn f32s(&mut self, v: &[f32]) -> u64 {
        self.bytes(as_bytes(v))
    }
    fn tensor(&mut self, t: &Tensor) -> u64 {
        self.bytes(t.data)
    }
}

impl Engine {
    /// Encode an RGB image into merged vision embeddings [nx*ny][dim] (rows in raster merged-token order).
    pub fn encode_image(&mut self, v: &Vision, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize, Vec<f32>)> {
        let (n, gw, gh, nx, ny, n_pad, n_out_pad, pix, pos) = v.prep(rgb, w, h)?;
        let n_out = n / 4;
        self.scratch.ensure_resident(SCRATCH_BYTES as u64)?;
        let base = self.scratch_base;
        let (ax, aqkv, aattn, ay, aa16, apos, astage) = (
            base + OX, base + OQKV, base + OATTN, base + OY, base + OA16, base + OPOS, base + OSTAGE,
        );
        let host = Buffer::new(&self.ctx, STAGE as u64, Mem::Upload)?;
        let out = Buffer::new(&self.ctx, (n_out * v.dim * 4) as u64, Mem::Readback)?;
        let g = &v.g;
        let t = |s: &str| g.get(s);
        let ids = (
            super::ty_id(GgmlType::F32)?,
            super::ty_id(GgmlType::BF16)?,
            super::ty_id(GgmlType::Q8_0)?,
            super::ty_id(GgmlType::Q4_1)?,
        );
        let cmd = &self.cmd;
        let p = &self.p;

        // Helper: dispatch a Muse ViT helper kernel.
        #[allow(clippy::too_many_arguments)]
        let vit = |mode: u32, groups: [u32; 3], a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, gg: u64,
                   rows: u32, cols: u32, p0: u32, p1: u32, p2: u32, p3: u32, eps: f32| {
            let push = Push::new()
                .u64(a).u64(b).u64(c).u64(d).u64(e).u64(f).u64(gg)
                .u32(rows).u32(cols).u32(mode).u32(p0).u32(p1).u32(p2).u32(p3).f32(eps);
            cmd.dispatch(&p.vit, groups, &push.0).barrier();
        };
        // y tile [m=256][ldy] = A f16 * W^T (W: rows x k)
        let gemm = |ty: u32, a: u64, wt: u64, y: u64, ldy: usize, nn: usize, k: usize| -> Result<()> {
            ensure!(nn % 64 == 0 && k % 32 == 0, "bad vision GEMM shape {nn}x{k}");
            let push = Push::new()
                .u64(a).u64(wt).u64(y).u64(0).u64(0).u64(0)
                .u32(256).u32(nn as u32).u32(k as u32).u32(0).u32(ldy as u32).u32(0).u32(0).u64(0);
            cmd.dispatch(&p.gemm[&ty], [nn.div_ceil(64) as u32, 1, 1], &push.0).barrier();
            Ok(())
        };
        let copy = |src: u64, dst: u64, nwords: usize| {
            self.copy_f32(src, dst, nwords);
        };
        let ln = |a: u64, out: u64, gamma: u64, beta: u64, eps: f32| {
            vit(0, [n_pad as u32, 1, 1], a, out, gamma, beta, 0, 0, 0, n as u32, E as u32, n_pad as u32, 0, 0, 0, eps);
        };

        // ---- stage 0: patches, position embeddings, pre_ln, patch embedding ----
        let mut put_pix = Put::new(&host, 0, aqkv);
        put_pix.bytes(as_bytes(&pix));
        let pix_len = put_pix.off;
        let mut put_pos = Put::new(&host, pix_len, apos);
        put_pos.f32s(&pos);
        let pos_len = put_pos.off;
        let mut put = Put::new(&host, pix_len + pos_len, astage);
        let pw = put.f32s(&v.patch);
        let pre_w = put.tensor(t("v.pre_ln.weight")?);
        let pre_b = put.tensor(t("v.pre_ln.bias")?);
        let stage_len = put.off;
        let hcur = pix_len + pos_len + stage_len;
        ensure!(hcur <= STAGE, "vision stage 0 exceeds {STAGE} bytes");
        cmd.begin(false)?;
        cmd.host_write_barrier();
        copy(host.addr, aqkv, pix_len / 4);
        copy(host.addr + pix_len as u64, apos, pos_len / 4);
        copy(host.addr + (pix_len + pos_len) as u64, astage, stage_len / 4);
        for r0 in (0..n_pad).step_by(256) {
            let valid = (n - r0).min(256);
            gemm(ids.0, aqkv + (r0 * PATCH_KPAD * 2) as u64, astage + pw, ay, E, E, PATCH_KPAD)?;
            vit(1, [((256 * E).div_ceil(256)) as u32, 1, 1], ay, ax, apos, 0, 0, 0, 0,
                valid as u32, E as u32, r0 as u32, 0, 0, 0, 0.0);
        }
        // pre_ln replaces the residual stream (there is no residual around ln_pre)
        vit(7, [n_pad as u32, 1, 1], ax, ax, astage + pre_w, astage + pre_b, 0, 0, 0,
            n as u32, E as u32, n_pad as u32, 0, 0, 0, v.eps);
        cmd.host_barrier().end()?;
        cmd.submit_wait()?;

        // ---- 50 vision transformer layers ----
        for li in 0..v.n_layer {
            let nm = |s: &str| -> String { format!("v.blk.{li}.{s}") };
            let mut put = Put::new(&host, 0, astage);
            let ln1w = put.tensor(t(&nm("ln1.weight"))?);
            let ln1b = put.tensor(t(&nm("ln1.bias"))?);
            let ln2w = put.tensor(t(&nm("ln2.weight"))?);
            let ln2b = put.tensor(t(&nm("ln2.bias"))?);
            let qw = put.tensor(t(&nm("attn_q.weight"))?);
            let kw = put.tensor(t(&nm("attn_k.weight"))?);
            let qb = put.tensor(t(&nm("attn_q.bias"))?);
            let kb = put.tensor(t(&nm("attn_k.bias"))?);
            let vw = put.tensor(t(&nm("attn_v.weight"))?);
            let vb = put.tensor(t(&nm("attn_v.bias"))?);
            let ow = put.tensor(t(&nm("attn_out.weight"))?);
            let ob = put.tensor(t(&nm("attn_out.bias"))?);
            let uw = put.tensor(t(&nm("ffn_up.weight"))?);
            let ub = put.tensor(t(&nm("ffn_up.bias"))?);
            let dw = put.tensor(t(&nm("ffn_down.weight"))?);
            let db = put.tensor(t(&nm("ffn_down.bias"))?);
            let stage_len = put.off;
            ensure!(kw == qw + (E * E / 32 * 20) as u64, "q/k weights must be contiguous in the stage");
            ensure!(stage_len <= STAGE, "vision layer stage exceeds {STAGE} bytes");
            let qkv_span = (n_pad * E * 2) as u64;
            let (qb_addr, kb_addr, vb_addr) = (aqkv, aqkv + qkv_span, aqkv + 2 * qkv_span);
            cmd.begin(false)?;
            cmd.host_write_barrier();
            copy(host.addr, astage, stage_len / 4);
            // ln1 -> full f16
            ln(ax, aattn, astage + ln1w, astage + ln1b, v.eps);
            for r0 in (0..n_pad).step_by(256) {
                let valid = (n - r0).min(256);
                let a = aattn + (r0 * E * 2) as u64;
                gemm(ids.3, a, astage + qw, ay, 4608, 2 * E, E)?;
                gemm(ids.2, a, astage + vw, ay + (4 * 2 * E) as u64, 4608, E, E)?;
                vit(2, [((valid * 2304).div_ceil(256)) as u32, 1, 1], ay, qb_addr, kb_addr, vb_addr,
                    astage + qb, astage + kb, astage + vb,
                    valid as u32, 4608, r0 as u32, gw as u32, n_pad as u32, 0, 0.0);
            }
            // attention: global layers every 4th and the last, otherwise 32x32-patch windows
            let global = (li + 1) % 4 == 0 || li + 1 == v.n_layer;
            let mut wins = Vec::new();
            if global {
                wins.push((0usize, 0usize, gw, gh));
            } else {
                for wy in (0..gh).step_by(WINDOW) {
                    for wx in (0..gw).step_by(WINDOW) {
                        wins.push((wx, wy, (gw - wx).min(WINDOW), (gh - wy).min(WINDOW)));
                    }
                }
            }
            for (x0, y0, ww, wh) in wins {
                let push = Push::new()
                    .u64(qb_addr).u64(kb_addr).u64(vb_addr).u64(aattn)
                    .u32(n_pad as u32).u32(gw as u32).u32(gh as u32)
                    .u32(x0 as u32).u32(y0 as u32).u32(ww as u32).u32(wh as u32).f32(1.0 / 96f32.sqrt());
                cmd.dispatch(&p.vit_attn, [((ww * wh).div_ceil(64)) as u32, HEADS as u32, 1], &push.0);
            }
            cmd.barrier();
            // attn_out projection + residual
            for r0 in (0..n_pad).step_by(256) {
                let valid = (n - r0).min(256);
                gemm(ids.3, aattn + (r0 * E * 2) as u64, astage + ow, ay, E, E, E)?;
                vit(3, [((valid * E).div_ceil(256)) as u32, 1, 1], ay, ax, astage + ob, 0, 0, 0, 0,
                    valid as u32, E as u32, r0 as u32, 0, 0, 0, 0.0);
            }
            ln(ax, aattn, astage + ln2w, astage + ln2b, v.eps);
            // FFN: up (Q4_1) -> GELU f16 tile -> down (Q8_0) -> residual
            for r0 in (0..n_pad).step_by(256) {
                let valid = (n - r0).min(256);
                gemm(ids.3, aattn + (r0 * E * 2) as u64, astage + uw, ay, FF, FF, E)?;
                vit(4, [((256 * (FF / 2)).div_ceil(256)) as u32, 1, 1], ay, aa16, astage + ub, 0, 0, 0, 0,
                    256, FF as u32, 0, valid as u32, FF as u32, 0, 0.0);
                gemm(ids.2, aa16, astage + dw, ay, E, E, FF)?;
                vit(3, [((valid * E).div_ceil(256)) as u32, 1, 1], ay, ax, astage + db, 0, 0, 0, 0,
                    valid as u32, E as u32, r0 as u32, 0, 0, 0, 0.0);
            }
            cmd.host_barrier().end()?;
            cmd.submit_wait()?;
        }

        // ---- adapter stage 0: post_ln, pixel shuffle, mm0 + GELU ----
        let mut put = Put::new(&host, 0, astage);
        let post_w = put.tensor(t("v.post_ln.weight")?);
        let post_b = put.tensor(t("v.post_ln.bias")?);
        let mm0 = put.tensor(t("mm.0.weight")?);
        let stage_len = put.off;
        ensure!(stage_len <= STAGE, "vision adapter stage exceeds {STAGE} bytes");
        cmd.begin(false)?;
        cmd.host_write_barrier();
        copy(host.addr, astage, stage_len / 4);
        ln(ax, aattn, astage + post_w, astage + post_b, v.eps);
        vit(6, [((n_out_pad * 3072).div_ceil(256)) as u32, 1, 1], aattn, aqkv, 0, 0, 0, 0, 0,
            n_out as u32, 6144, n_out_pad as u32, gw as u32, nx as u32, 0, 0.0);
        for r0 in (0..n_out_pad).step_by(256) {
            let valid = n_out.saturating_sub(r0).min(256);
            gemm(ids.1, aqkv + (r0 * 6144 * 2) as u64, astage + mm0, ay, ADAPTER_H, ADAPTER_H, 4 * E)?;
            vit(4, [((256 * (ADAPTER_H / 2)).div_ceil(256)) as u32, 1, 1], ay, aattn, 0, 0, 0, 0, 0,
                256, ADAPTER_H as u32, r0 as u32, valid as u32, ADAPTER_H as u32, 0, 0.0);
        }
        cmd.host_barrier().end()?;
        cmd.submit_wait()?;

        // ---- adapter stage 1: mm1 + GELU ----
        let mut put = Put::new(&host, 0, astage);
        let mm1 = put.tensor(t("mm.1.weight")?);
        let stage_len = put.off;
        ensure!(stage_len <= STAGE, "vision adapter stage exceeds {STAGE} bytes");
        cmd.begin(false)?;
        cmd.host_write_barrier();
        copy(host.addr, astage, stage_len / 4);
        for r0 in (0..n_out_pad).step_by(256) {
            let valid = n_out.saturating_sub(r0).min(256);
            gemm(ids.1, aattn + (r0 * ADAPTER_H * 2) as u64, astage + mm1, ay, ADAPTER_H, ADAPTER_H, ADAPTER_H)?;
            vit(4, [((256 * (ADAPTER_H / 2)).div_ceil(256)) as u32, 1, 1], ay, aattn, 0, 0, 0, 0, 0,
                256, ADAPTER_H as u32, r0 as u32, valid as u32, ADAPTER_H as u32, 0, 0.0);
        }
        cmd.host_barrier().end()?;
        cmd.submit_wait()?;

        // ---- adapter stage 2: mm2 -> weightless RMSNorm (eps = text rms_norm_eps) ----
        let mut put = Put::new(&host, 0, astage);
        let mm2 = put.tensor(t("mm.2.weight")?);
        let stage_len = put.off;
        ensure!(stage_len <= STAGE, "vision adapter stage exceeds {STAGE} bytes");
        let eps_out = self.w.cfg.eps;
        cmd.begin(false)?;
        cmd.host_write_barrier();
        copy(host.addr, astage, stage_len / 4);
        for r0 in (0..n_out).step_by(256) {
            let valid = (n_out - r0).min(256);
            gemm(ids.1, aattn + (r0 * ADAPTER_H * 2) as u64, astage + mm2, ay, v.dim, v.dim, ADAPTER_H)?;
            vit(5, [valid as u32, 1, 1], ay, out.addr, 0, 0, 0, 0, 0,
                valid as u32, v.dim as u32, r0 as u32, 0, 0, 0, eps_out);
        }
        cmd.host_barrier().end()?;
        cmd.submit_wait()?;
        let emb = out.read::<f32>(0, n_out * v.dim);
        Ok((nx, ny, emb))
    }
}

#[cfg(test)]
mod tests {
    use super::{axis_taps, target_size};

    #[test]
    fn target_sizes_follow_llama_cpp_grid() {
        assert_eq!(target_size(28, 28), (28, 28));
        assert_eq!(target_size(112, 112), (112, 112));
        assert_eq!(target_size(896, 896), (896, 896));
        assert_eq!(target_size(1024, 1024), (896, 896)); // capped to 32x32 merged tokens
        assert_eq!(target_size(896, 448), (896, 448));
        assert_eq!(target_size(500, 300), (504, 308));
        assert_eq!(target_size(28, 784), (28, 784)); // 1 x 28 tokens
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
