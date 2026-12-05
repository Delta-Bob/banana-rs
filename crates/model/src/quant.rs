//! Scalar number formats used by the checkpoint: bf16, f16, fp8 E4M3, fp4 E2M1 and UE8M0 scales.

use std::sync::LazyLock;

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as f32;
    match e {
        0 => s * m * (2.0f32).powi(-24),
        31 => {
            if m == 0.0 {
                s * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * (2.0f32).powi(e - 15),
    }
}

/// OCP fp8 E4M3 ("FN" variant: no infinities, 0x7F/0xFF are NaN), exactly as `torch.float8_e4m3fn`.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f32;
    if e == 0xF && b & 7 == 7 {
        return f32::NAN;
    }
    if e == 0 { s * m * (2.0f32).powi(-9) } else { s * (1.0 + m / 8.0) * (2.0f32).powi(e - 7) }
}

pub static E4M3: LazyLock<[f32; 256]> = LazyLock::new(|| std::array::from_fn(|i| e4m3_to_f32(i as u8)));

/// fp4 E2M1 code -> value.
pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// UE8M0 shared exponent -> 2^(s-127).
pub fn ue8m0_to_f32(s: u8) -> f32 {
    if s == 255 { f32::NAN } else { f32::from_bits(if s == 0 { 0x0040_0000 } else { (s as u32) << 23 }) }
}

/// One NVFP4 row: `codes` holds two values per byte (even element in the low nibble), one E4M3 scale per 16
/// values, and a per-tensor `factor` (amax / outer_scale_denominator). Computes `(e2m1 * scale) * factor`, the
/// same operation order as the reference dequantizer, so results are bit-identical.
pub fn dequant_nvfp4_row(codes: &[u8], scales: &[u8], factor: f32, out: &mut [f32]) {
    debug_assert_eq!(codes.len() * 2, out.len());
    debug_assert_eq!(scales.len() * 16, out.len());
    let lut = &*E4M3;
    for ((o, c), &s) in out.chunks_exact_mut(16).zip(codes.chunks_exact(8)).zip(scales) {
        let s = lut[s as usize];
        for (pair, &b) in o.chunks_exact_mut(2).zip(c) {
            pair[0] = E2M1[(b & 0xF) as usize] * s * factor;
            pair[1] = E2M1[(b >> 4) as usize] * s * factor;
        }
    }
}

/// One MXFP8 row: E4M3 values with one UE8M0 scale per 32.
pub fn dequant_mxfp8_row(vals: &[u8], scales: &[u8], out: &mut [f32]) {
    debug_assert_eq!(vals.len(), out.len());
    debug_assert_eq!(scales.len() * 32, out.len());
    let lut = &*E4M3;
    for ((o, v), &s) in out.chunks_exact_mut(32).zip(vals.chunks_exact(32)).zip(scales) {
        let s = ue8m0_to_f32(s);
        for (x, &b) in o.iter_mut().zip(v) {
            *x = lut[b as usize] * s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_known_values() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0xFE), -448.0);
        assert_eq!(e4m3_to_f32(0x01), 2.0f32.powi(-9));
        assert!(e4m3_to_f32(0x7F).is_nan());
    }

    #[test]
    fn ue8m0_values() {
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(120), 2.0f32.powi(-7));
    }

    #[test]
    fn bf16_roundtrip() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
    }
}
