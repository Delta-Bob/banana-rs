//! The output layer: a score for each of the 262144 tokens, the largest matrix of a step. Scoring them first with only the signs of
//! the weights (97 MB instead of 428) tells which ones can matter, and only these, about 1 in 16, are scored in full. The
//! others keep a cheap score, off by 1.7 or so: in 240 states none of them had a probability above 0.0005, and the likeliest token
//! was never under the best 250 of 262144 (see nc_head.comp).

use super::*;
use crate::lin::{Fmt, Op};

/// Added to the cheap scores that stay, so that together they have the probability that they should: errors, in an exponent, add up.
const SHIFT: f32 = -0.5;

pub(super) struct Signs {
    /// Bits [n / 32][k / 128][32 rows][16 bytes], and a scale per row f32.
    pub at: u64,
    pub scales: u64,
}

impl Signs {
    /// For a matrix that is worth it.
    pub fn new(pk: &mut Pack, t: &Tensor) -> Option<Self> {
        let (n, k, row) = (t.rows(), t.cols(), t.ty.row_bytes(t.cols()));
        if k % 256 != 0 || n % 16384 != 0 || row * 8 < 4 * k {
            return None;
        }
        let tile = 4 * k;
        let (mut bits, mut scales) = (vec![0u8; n / 32 * tile], vec![0f32; n]);
        bits.par_chunks_mut(tile).zip(scales.par_chunks_mut(32)).enumerate().for_each(|(i, (bits, scales))| {
            let mut v = vec![0f32; k];
            for (r, scale) in scales.iter_mut().enumerate() {
                dequant_row(t.ty, &t.data[(32 * i + r) * row..][..row], &mut v);
                // (unbiased for the part of x along the row)
                *scale = v.iter().map(|v| v * v).sum::<f32>() / v.iter().map(|v| v.abs()).sum::<f32>().max(1e-20);
                for (j, v) in v.chunks_exact(8).enumerate() {
                    bits[(j / 16 * 32 + r) * 16 + j % 16] = v.iter().enumerate().map(|(c, v)| ((*v >= 0.0) as u8) << c).sum();
                }
            }
        });
        Some(Self { at: pk.put(&bits), scales: pk.f32(&scales) })
    }

    /// The scores y [rows][n] for x [rows][k], f16; `tmp`: room for (n + 1) floats a row. In turn.
    pub fn score(&self, p: &Kernels, head: &Lin, x: u64, rows: usize, tmp: u64, y: u64) -> [Op; 3] {
        let (n, nt) = (head.n(), rows as u32);
        let Fmt::Gguf(ty) = head.parts[0].fmt else { unreachable!("GGUF weights") };
        let cut = tmp + (4 * n * rows) as u64;
        [[n.div_ceil(256) as u32, 1, 1], [nt, 1, 1], [n.div_ceil(512) as u32, nt, 1]].into_iter().enumerate().map(|(mode, groups)| {
            let push = Push::new().u64(x).u64(head.parts[0].w).u64(self.at).u64(self.scales).u64(tmp).u64(cut).u64(y).u64(p.grid.addr).u32(n as u32).f32(SHIFT);
            let nt = if mode == 0 { nt } else { 1 };
            Op { pl: p.pipe("nc_head", shaders::NC_HEAD, [ty, nt, head.k as u32, mode as u32, 0]), groups, push }
        }).collect::<Vec<_>>().try_into().ok().unwrap()
    }
}
