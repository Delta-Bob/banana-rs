//! ggml tensor types used by llama.cpp GGUF files, and their dequantization to f32.
//!
//! Each `dequant_*` follows ggml's reference `dequantize_row_*` (ggml-quants.c) in operation order, so the
//! results are bit-identical to it.

use anyhow::{Result, bail};

use crate::gguf::Tensor;
use crate::quant::{bf16_to_f32, f16_to_f32};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_1,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    IQ4NL,
    IQ4XS,
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ3XXS,
    IQ3S,
    IQ1M,
    /// 8 blocks of ggml's (an exponent byte and 32 4-bit floats) count as one
    MXFP4,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            3 => Self::Q4_1,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            22 => Self::IQ2S,
            18 => Self::IQ3XXS,
            21 => Self::IQ3S,
            29 => Self::IQ1M,
            30 => Self::BF16,
            39 => Self::MXFP4,
            _ => bail!("unsupported ggml type id {id}"),
        })
    }

    /// Values per block.
    pub fn block_len(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_1 | Self::Q8_0 | Self::IQ4NL => 32,
            _ => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_1 => 20,
            Self::Q8_0 => 34,
            Self::IQ4NL => 18,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::IQ4XS => 136,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::IQ3XXS => 98,
            Self::IQ3S => 110,
            Self::IQ1M => 56,
            Self::MXFP4 => 136,
        }
    }

    /// Bytes of one row of `n` values.
    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_len() * self.block_bytes()
    }
}

/// The 16 IQ4_NL / IQ4_XS levels.
pub const IQ4NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The IQ1/IQ2/IQ3 codebooks (`ref/iq_grids.py`): grid entries of 8 (IQ2, IQ1) or 4 (IQ3) signed bytes.
pub static IQ_GRIDS: &[u8; 33792] = include_bytes!("iq_grids.bin");
const G_IQ2XXS: usize = 0;
const G_IQ2XS: usize = 2048;
const G_IQ2S: usize = 6144;
const G_IQ3XXS: usize = 14336;
const G_IQ3S: usize = 15360;
const G_IQ1S: usize = 17408;

/// ggml's ksigns_iq2xs: 7 sign bits plus an 8th that makes their count even.
fn ksigns(i: u32) -> u32 {
    i & 127 | (i & 127).count_ones() << 7 & 128
}

/// y[j] = db * grid byte j of entry e (n bytes each, at table offset g), negated where sign bit j is set.
fn grid(y: &mut [f32], db: f32, g: usize, n: usize, e: usize, signs: u32) {
    for (j, y) in y[..n].iter_mut().enumerate() {
        let v = db * IQ_GRIDS[g + n * e + j] as i8 as f32;
        *y = if signs >> j & 1 != 0 { -v } else { v };
    }
}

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
            GgmlType::Q4_1 => {
                let (d, m) = (h(b, 0), h(b, 2));
                for j in 0..16 {
                    o[j] = d * (b[4 + j] & 0xF) as f32 + m;
                    o[j + 16] = d * (b[4 + j] >> 4) as f32 + m;
                }
            }
            GgmlType::Q8_0 => {
                let d = h(b, 0);
                for (x, &q) in o.iter_mut().zip(&b[2..]) {
                    *x = q as i8 as f32 * d;
                }
            }
            GgmlType::MXFP4 => for (o, b) in o.chunks_exact_mut(32).zip(b.chunks_exact(17)) {
                let v = |q: u8| [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][q as usize & 7] * if q & 8 != 0 { -1.0 } else { 1.0 } * 2f32.powi(b[0] as i32 - 127);
                for j in 0..16 {
                    (o[j], o[j + 16]) = (v(b[1 + j]), v(b[1 + j] >> 4));
                }
            },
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
            GgmlType::IQ2XXS => {
                let d = h(b, 0);
                for ib in 0..8 {
                    let q = &b[2 + 8 * ib..10 + 8 * ib];
                    let a1 = u32::from_le_bytes(q[4..8].try_into().unwrap());
                    let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        grid(&mut o[32 * ib + 8 * l..], db, G_IQ2XXS, 8, q[l] as usize, ksigns(a1 >> (7 * l)));
                    }
                }
            }
            GgmlType::IQ2XS => {
                let d = h(b, 0);
                for ib in 0..8 {
                    let sc = b[66 + ib];
                    for l in 0..4 {
                        let q = u16::from_le_bytes([b[2 + 8 * ib + 2 * l], b[3 + 8 * ib + 2 * l]]) as u32;
                        let db = d * (0.5 + (sc >> (4 * (l / 2)) & 15) as f32) * 0.25;
                        grid(&mut o[32 * ib + 8 * l..], db, G_IQ2XS, 8, (q & 511) as usize, ksigns(q >> 9));
                    }
                }
            }
            GgmlType::IQ2S => {
                let d = h(b, 0);
                for ib in 0..8 {
                    let (qh, sc) = (b[66 + ib] as usize, b[74 + ib]);
                    for l in 0..4 {
                        let db = d * (0.5 + (sc >> (4 * (l / 2)) & 15) as f32) * 0.25;
                        let e = b[2 + 4 * ib + l] as usize | (qh << (8 - 2 * l)) & 0x300;
                        grid(&mut o[32 * ib + 8 * l..], db, G_IQ2S, 8, e, b[34 + 4 * ib + l] as u32);
                    }
                }
            }
            GgmlType::IQ3XXS => {
                let d = h(b, 0);
                for ib in 0..8 {
                    let a = u32::from_le_bytes(b[66 + 4 * ib..70 + 4 * ib].try_into().unwrap());
                    let db = d * (0.5 + (a >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let s = ksigns(a >> (7 * l));
                        let y = &mut o[32 * ib + 8 * l..];
                        grid(y, db, G_IQ3XXS, 4, b[2 + 8 * ib + 2 * l] as usize, s);
                        grid(&mut y[4..], db, G_IQ3XXS, 4, b[3 + 8 * ib + 2 * l] as usize, s >> 4);
                    }
                }
            }
            GgmlType::IQ3S => {
                let d = h(b, 0);
                for ib in 0..8 {
                    let db = d * (1 + 2 * (b[106 + ib / 2] >> (4 * (ib % 2)) & 15)) as f32;
                    let qh = b[66 + ib] as usize;
                    for m in 0..8 {
                        let e = b[2 + 8 * ib + m] as usize | (qh >> m & 1) << 8;
                        grid(&mut o[32 * ib + 4 * m..], db, G_IQ3S, 4, e, (b[74 + 4 * ib + m / 2] >> (4 * (m % 2))) as u32);
                    }
                }
            }
            GgmlType::IQ1M => {
                let sc = |i: usize| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]);
                let d = f16_to_f32((sc(0) >> 12) | (sc(1) >> 8) & 0xf0 | (sc(2) >> 4) & 0xf00 | sc(3) & 0xf000);
                for ib in 0..8 {
                    for l in 0..4 {
                        let s = sc(ib / 2) >> (6 * (ib % 2) + 3 * (l / 2)) & 7;
                        let dl = d * (2 * s + 1) as f32;
                        let qh = (b[32 + 2 * ib + l / 2] >> (4 * (l % 2))) as usize;
                        let e = b[4 * ib + l] as usize | (qh & 7) << 8;
                        let delta = if qh & 8 != 0 { -0.125 } else { 0.125 };
                        for j in 0..8 {
                            o[32 * ib + 8 * l + j] = dl * (IQ_GRIDS[G_IQ1S + 8 * e + j] as i8 as f32 + delta);
                        }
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

/// Row `r` of a matrix as f32.
pub fn row(t: &Tensor, r: usize, out: &mut [f32]) {
    let rb = t.ty.row_bytes(t.cols());
    dequant_row(t.ty, &t.data[r * rb..(r + 1) * rb], out);
}

/// All values of a (small) tensor as f32.
pub fn to_f32(t: &Tensor) -> Vec<f32> {
    let mut out = vec![0f32; t.rows() * t.cols()];
    let rb = t.ty.row_bytes(t.cols());
    for (o, r) in out.chunks_exact_mut(t.cols()).zip(t.data.chunks_exact(rb)) {
        dequant_row(t.ty, r, o);
    }
    out
}

/// The 6-bit scale and min of sub-block `j` of a Q4_K / Q5_K block.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}
