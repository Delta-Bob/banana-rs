//! Scalar number formats: bf16 and f16.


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

/// Rounds to nearest, ties to even. For finite values below 65504.
pub fn f32_to_f16(x: f32) -> u16 {
    let (sign, a) = ((x.to_bits() >> 16) as u16 & 0x8000, x.abs());
    let m = if a < 2f32.powi(-14) {
        (a * 2f32.powi(24)).round_ties_even() as u32
    } else {
        ((a.to_bits() + 0xfff + ((a.to_bits() >> 13) & 1)) >> 13) - (112 << 10)
    };
    sign | m as u16
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16_round_trip() {
        for h in (0..0x7c00u16).chain(0x8000..0xfc00) {
            assert_eq!(super::f32_to_f16(super::f16_to_f32(h)), h);
        }
    }
}
