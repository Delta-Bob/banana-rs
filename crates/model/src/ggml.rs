//! ggml tensor types used by llama.cpp GGUF files, and their dequantization to f32.
//!
//! Each `dequant_*` follows ggml's reference `dequantize_row_*` (ggml-quants.c) in operation order, so the
//! results are bit-identical to it.

use anyhow::{Result, bail};

use crate::quant::{bf16_to_f32, f16_to_f32};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    IQ4NL,
    IQ4XS,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            _ => bail!("unsupported ggml type id {id}"),
        })
    }

    /// Values per block.
    pub fn block_len(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q8_0 | Self::IQ4NL => 32,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::IQ4XS => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q8_0 => 34,
            Self::IQ4NL => 18,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::IQ4XS => 136,
        }
    }

    /// Bytes of one row of `n` values.
    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_len() * self.block_bytes()
    }
}

/// The 16 IQ4_NL / IQ4_XS levels.
pub const IQ4NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn h(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// Dequantizes one row (`out.len()` values) of type `ty` from `src`.
pub fn dequant_row(ty: GgmlType, src: &[u8], out: &mut [f32]) {
    debug_assert_eq!(src.len(), ty.row_bytes(out.len()));
    let bl = ty.block_len();
    let bb = ty.block_bytes();
    for (o, b) in out.chunks_exact_mut(bl).zip(src.chunks_exact(bb)) {
        match ty {
            GgmlType::F32 => o[0] = f32::from_le_bytes(b.try_into().unwrap()),
            GgmlType::F16 => o[0] = h(b, 0),
            GgmlType::BF16 => o[0] = bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
            GgmlType::Q8_0 => {
                let d = h(b, 0);
                for (x, &q) in o.iter_mut().zip(&b[2..]) {
                    *x = q as i8 as f32 * d;
                }
            }
            GgmlType::IQ4NL => {
                let d = h(b, 0);
                let qs = &b[2..18];
                for j in 0..16 {
                    o[j] = d * IQ4NL_VALUES[(qs[j] & 0xF) as usize] as f32;
                    o[j + 16] = d * IQ4NL_VALUES[(qs[j] >> 4) as usize] as f32;
                }
            }
            GgmlType::IQ4XS => {
                let d = h(b, 0);
                let sh = u16::from_le_bytes([b[2], b[3]]);
                let sl = &b[4..8];
                let qs = &b[8..136];
                for ib in 0..8 {
                    let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let (q, y) = (&qs[16 * ib..16 * ib + 16], &mut o[32 * ib..32 * ib + 32]);
                    for j in 0..16 {
                        y[j] = dl * IQ4NL_VALUES[(q[j] & 0xF) as usize] as f32;
                        y[j + 16] = dl * IQ4NL_VALUES[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
            GgmlType::Q4K => {
                let (d, dmin) = (h(b, 0), h(b, 2));
                let sc = &b[4..16];
                let q = &b[16..144];
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, sc);
                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    let (qq, y) = (&q[32 * j..32 * j + 32], &mut o[64 * j..64 * j + 64]);
                    for l in 0..32 {
                        y[l] = d1 * (qq[l] & 0xF) as f32 - m1;
                        y[l + 32] = d2 * (qq[l] >> 4) as f32 - m2;
                    }
                }
            }
            GgmlType::Q5K => {
                let (d, dmin) = (h(b, 0), h(b, 2));
                let sc = &b[4..16];
                let qh = &b[16..48];
                let ql = &b[48..176];
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, sc);
                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
                    let (qq, y) = (&ql[32 * j..32 * j + 32], &mut o[64 * j..64 * j + 64]);
                    for l in 0..32 {
                        let hi1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                        let hi2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                        y[l] = d1 * ((qq[l] & 0xF) + hi1) as f32 - m1;
                        y[l + 32] = d2 * ((qq[l] >> 4) + hi2) as f32 - m2;
                    }
                }
            }
            GgmlType::Q6K => {
                let ql = &b[0..128];
                let qh = &b[128..192];
                let sc = &b[192..208];
                let d = h(b, 208);
                for n in 0..2 {
                    let (ql, qh, sc) = (&ql[64 * n..], &qh[32 * n..], &sc[8 * n..]);
                    let y = &mut o[128 * n..128 * n + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | (qh[l] & 3) << 4) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | ((qh[l] >> 2) & 3) << 4) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | ((qh[l] >> 4) & 3) << 4) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | ((qh[l] >> 6) & 3) << 4) as i32 - 32;
                        y[l] = d * (sc[is] as i8 as f32) * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8 as f32) * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8 as f32) * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8 as f32) * q4 as f32;
                    }
                }
            }
        }
    }
}

/// The 6-bit scale and min of sub-block `j` of a Q4_K / Q5_K block.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}
