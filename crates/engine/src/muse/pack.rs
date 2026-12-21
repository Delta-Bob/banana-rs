//! Repacks weights for the GEMMs (`muse_gemm.glsl`) while uploading them. Muse's INT4 weights have one scale and offset
//! per 256 values; Q4_K repeats them in 8 sub-blocks (144 bytes). Here a matrix is a plane of 4-bit codes and a plane of
//! headers (f16 scale, f16 offset): 132 bytes per 256 values, the same codes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, ensure};
use model::ggml::{GgmlType, row};
use model::gguf::Tensor;
use model::quant::{f16_to_f32, f32_to_f16};
use rayon::prelude::*;
use vk::{Buffer, Cmd, Context, Mem};

const STAGE: usize = 128 << 20;
/// Bytes of a Q4_K block.
const Q4K: usize = 144;

/// An `[n][k]` matrix: device addresses of its codes and headers.
#[derive(Clone)]
pub struct Lin {
    pub w: u64,
    pub h: u64,
    /// Rows, padded to a multiple of 256.
    pub n: usize,
    pub k: usize,
    /// int8 codes instead of 4-bit ones
    pub wide: bool,
}

impl Lin {
    pub fn rebase(&mut self, base: u64) {
        self.w += base;
        self.h += base;
    }
    /// Rows `r0 .. r0 + n`.
    pub fn rows(&self, r0: usize, n: usize) -> Self {
        let code = if self.wide { self.k } else { self.k / 2 };
        Self { w: self.w + (r0 * code) as u64, h: self.h + (r0 * self.k / 64) as u64, n, ..*self }
    }
}

type Fill<'a> = Box<dyn Fn(usize, &mut [u8]) + Sync + 'a>;

/// Lays out planes of equal rows, each row written by a function; offsets are relative until `rebase`.
pub struct Packer<'a> {
    off: usize,
    /// (offset, bytes per row, rows, writes a row)
    planes: Vec<(usize, usize, usize, Fill<'a>)>,
    /// a block had more than one scale or offset
    uneven: Arc<AtomicBool>,
}

impl<'a> Packer<'a> {
    pub fn new() -> Self {
        Self { off: 0, planes: Vec::new(), uneven: Arc::default() }
    }

    pub fn bytes(&self) -> usize {
        self.off
    }

    fn plane(&mut self, row: usize, rows: usize, fill: Fill<'a>) -> u64 {
        let off = self.off;
        self.planes.push((off, row, rows, fill));
        self.off = (off + row * rows).next_multiple_of(256);
        off as u64
    }

    pub fn f32s(&mut self, v: &[f32]) -> u64 {
        let v: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.plane(v.len(), 1, Box::new(move |_, o| o.copy_from_slice(&v)))
    }

    /// Q4_K matrices of the same width, one below the other.
    pub fn q4(&mut self, ts: &[&'a Tensor]) -> Result<Lin> {
        let mut rows = Vec::new();
        for t in ts {
            ensure!(t.ty == GgmlType::Q4K && t.cols() == ts[0].cols(), "Muse text weights must be Q4_K (got {:?})", t.ty);
            rows.extend(t.data.chunks_exact(t.ty.row_bytes(t.cols())));
        }
        Ok(self.q4_rows(rows))
    }

    /// A matrix from rows of whole Q4_K blocks.
    pub fn q4_rows(&mut self, rows: Vec<&'a [u8]>) -> Lin {
        let (nb, n) = (rows[0].len() / Q4K, rows.len().next_multiple_of(256));
        let rows = Arc::new(rows);
        let r = rows.clone();
        let w = self.plane(nb * 128, n, Box::new(move |i, o| {
            for (o, b) in o.chunks_exact_mut(128).zip(r[i.min(r.len() - 1)].chunks_exact(Q4K)) {
                o.copy_from_slice(&b[16..]);
            }
        }));
        let uneven = self.uneven.clone();
        let h = self.plane(nb * 4, n, Box::new(move |i, o| {
            for (o, b) in o.chunks_exact_mut(4).zip(rows[i.min(rows.len() - 1)].chunks_exact(Q4K)) {
                // 8 scales, then 8 minima, of 6 bits: the low 4 bytes of each hold sub-blocks 0-3 and the top bits of 4-7
                let f = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]));
                let (s, m) = (b[4] & 63, b[8] & 63);
                let same = (0..4).all(|j| {
                    b[4 + j] & 63 == s && b[8 + j] & 63 == m
                        && (b[12 + j] & 15 | (b[4 + j] >> 6) << 4) == s && (b[12 + j] >> 4 | (b[8 + j] >> 6) << 4) == m
                });
                if !same {
                    uneven.store(true, Ordering::Relaxed);
                }
                o[..2].copy_from_slice(&f32_to_f16(f(0) * s as f32).to_le_bytes());
                o[2..].copy_from_slice(&f32_to_f16(f(2) * m as f32).to_le_bytes());
            }
        }));
        Lin { w, h, n, k: nb * 256, wide: false }
    }

    /// A float matrix as int8, with a scale per 256 values.
    pub fn i8(&mut self, t: &'a Tensor) -> Lin {
        let (k, rows, n) = (t.cols(), t.rows(), t.rows().next_multiple_of(256));
        let scaled = move |i: usize| {
            let mut v = vec![0f32; k];
            row(t, i.min(rows - 1), &mut v);
            let s: Vec<u16> = v.chunks(256).map(|b| f32_to_f16(b.iter().fold(1e-6, |m, x| x.abs().max(m)) / 127.0)).collect();
            (v, s)
        };
        let w = self.plane(k, n, Box::new(move |i, o| {
            let (v, s) = scaled(i);
            for (j, (o, x)) in o.iter_mut().zip(v).enumerate() {
                *o = (x / f16_to_f32(s[j / 256])).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }));
        let h = self.plane(k / 64, n, Box::new(move |i, o| {
            for (o, s) in o.chunks_exact_mut(4).zip(scaled(i).1) {
                o.copy_from_slice(&(s as u32).to_le_bytes());
            }
        }));
        Lin { w, h, n, k, wide: true }
    }

    /// Writes everything to a new device buffer.
    pub fn upload(self, ctx: &Arc<Context>) -> Result<Buffer> {
        let buf = Buffer::new(ctx, self.off as u64, Mem::Device)?;
        let stage = Buffer::new(ctx, STAGE as u64, Mem::Upload)?;
        let up = Cmd::new(ctx)?;
        let mut flush = |off: usize, len: usize| -> Result<()> {
            up.begin(false)?;
            up.copy(&stage, 0, &buf, off as u64, len as u64).transfer_barrier().end()?;
            up.submit_wait()
        };
        // consecutive small planes share a staging run
        let (mut start, mut used) = (0, 0);
        for (off, row, rows, fill) in &self.planes {
            for first in (0..*rows).step_by(STAGE / row) {
                let (at, len) = (off + first * row, (rows - first).min(STAGE / row) * row);
                if at + len - start > STAGE {
                    flush(start, used)?;
                    start = at;
                }
                used = at + len - start;
                stage.bytes_mut()[at - start..used].par_chunks_mut(*row).enumerate().for_each(|(i, o)| fill(first + i, o));
            }
        }
        flush(start, used)?;
        ensure!(!self.uneven.load(Ordering::Relaxed), "not Muse's INT4 weights: a Q4_K block has more than one scale (use the official GGUF)");
        Ok(buf)
    }
}
