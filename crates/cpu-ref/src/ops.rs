//! Float32 building blocks. Rows are tokens: a `[T, K]` matrix is `T` contiguous rows of `K`.

use rayon::prelude::*;

/// `y [T, N] = x [T, K] · w [N, K]ᵀ`, split over output columns across threads.
pub fn linear(x: &[f32], t: usize, k: usize, w: &[f32], n: usize) -> Vec<f32> {
    assert_eq!(x.len(), t * k);
    assert_eq!(w.len(), n * k);
    let (xh, wh);
    let (x, w) = if emulate_f16_mm() {
        (xh, wh) = (f16_round(x), f16_round(w));
        (&xh[..], &wh[..])
    } else {
        (x, w)
    };
    let mut y = vec![0f32; t * n];
    let threads = rayon::current_num_threads();
    let chunk = n.div_ceil(threads * 2).max(16);
    let yp = SendPtr(y.as_mut_ptr());
    (0..n.div_ceil(chunk)).into_par_iter().for_each(|c| {
        let n0 = c * chunk;
        let nc = chunk.min(n - n0);
        let yp = yp;
        // SAFETY: every task writes a disjoint set of columns of y; x and w are only read.
        unsafe {
            matrixmultiply::sgemm(
                t,
                k,
                nc,
                1.0,
                x.as_ptr(),
                k as isize,
                1,
                w.as_ptr().add(n0 * k),
                1,
                k as isize,
                0.0,
                yp.0.add(n0),
                n as isize,
                1,
            );
        }
    });
    y
}

/// `y [T, n] = x [T, K] · w[row0..row0+n]ᵀ` for a quantized GGUF matrix `w` (rows of `K`): each thread
/// dequantizes a block of rows once and multiplies it with all `T` tokens.
pub fn qlinear(x: &[f32], t: usize, w: &model::gguf::Tensor, row0: usize, n: usize) -> Vec<f32> {
    let k = w.cols();
    assert_eq!(x.len(), t * k);
    assert!(row0 + n <= w.rows());
    let int8 = EMULATE_I8_MM.load(std::sync::atomic::Ordering::Relaxed) && w.ty == model::ggml::GgmlType::Q8_0 && k % 256 == 0;
    let mut xq;
    let x = if emulate_ggml_act() {
        xq = ggml_act_roundtrip(w.ty, x, k);
        &xq[..]
    } else if emulate_f16_mm() {
        xq = f16_round(x);
        if int8 {
            i8_round(&mut xq, |b| b.iter().fold(0f32, |m, v| v.abs().max(m)) / 127.0);
        }
        &xq[..]
    } else {
        x
    };
    let mut y = vec![0f32; t * n];
    let chunk = 64.min(n);
    let yp = SendPtr(y.as_mut_ptr());
    (0..n.div_ceil(chunk)).into_par_iter().for_each(|c| {
        let n0 = c * chunk;
        let nc = chunk.min(n - n0);
        let mut wd = vec![0f32; nc * k];
        for (r, o) in wd.chunks_exact_mut(k).enumerate() {
            model::qwen4::row(w, row0 + n0 + r, o);
        }
        if int8 {
            let (rb, r0) = (w.ty.row_bytes(k), row0 + n0);
            let mut blocks = w.data[r0 * rb..(r0 + nc) * rb].chunks_exact(8 * 34);
            i8_round(&mut wd, |_| {
                let b = blocks.next().unwrap();
                (0..8).map(|i| model::quant::f16_to_f32(u16::from_le_bytes([b[34 * i], b[34 * i + 1]]))).fold(0f32, |m, v| v.abs().max(m))
            });
        } else if emulate_f16_mm() {
            wd = f16_round(&wd);
        }
        let yp = yp;
        // SAFETY: every task writes a disjoint set of columns of y; x and wd are only read.
        unsafe {
            matrixmultiply::sgemm(t, k, nc, 1.0, x.as_ptr(), k as isize, 1, wd.as_ptr(), 1, k as isize, 0.0, yp.0.add(n0), n as isize, 1);
        }
    });
    y
}

/// `QWEN4_GGML_ACT=1`: round matmul inputs the way llama.cpp's CPU backend quantizes them (Q8_0 for Q8_0 /
/// IQ4_NL weights, Q8_K for K-quants and IQ4_XS, bf16 / f16 for those weights), to tell its rounding apart
/// from real differences when comparing against it.
pub static EMULATE_GGML_ACT: std::sync::LazyLock<std::sync::atomic::AtomicBool> = std::sync::LazyLock::new(|| {
    std::sync::atomic::AtomicBool::new(std::env::var("QWEN4_GGML_ACT").is_ok_and(|v| v == "1"))
});

pub fn emulate_ggml_act() -> bool {
    EMULATE_GGML_ACT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Rounds every matmul input and weight to f16 (as the GPU prefill GEMMs do), so that the CPU reference and the
/// GPU break near-ties in expert routing the same way when compared. Off unless set (QWEN4_F16_MM=1 or directly).
pub static EMULATE_F16_MM: std::sync::LazyLock<std::sync::atomic::AtomicBool> = std::sync::LazyLock::new(|| {
    std::sync::atomic::AtomicBool::new(std::env::var("QWEN4_F16_MM").is_ok_and(|v| v == "1"))
});

/// With `EMULATE_F16_MM`: products with Q8_0 weights in int8, as the GPU prefill does them: a scale per row and 256
/// columns of the input, and the 8 scales of 256 weights brought to the largest.
pub static EMULATE_I8_MM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Rounds every 256 values to multiples of their `scale`.
fn i8_round(x: &mut [f32], mut scale: impl FnMut(&[f32]) -> f32) {
    for b in x.chunks_exact_mut(256) {
        let s = scale(b).max(1e-20);
        b.iter_mut().for_each(|v| *v = (*v / s).round_ties_even() * s);
    }
}

pub fn emulate_f16_mm() -> bool {
    EMULATE_F16_MM.load(std::sync::atomic::Ordering::Relaxed)
}

fn f16_round(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| model::quant::f16_to_f32(f32_to_f16(*v))).collect()
}

pub fn ggml_act_roundtrip(ty: model::ggml::GgmlType, x: &[f32], k: usize) -> Vec<f32> {
    use model::ggml::GgmlType as G;
    let mut y = x.to_vec();
    match ty {
        G::Q8_0 | G::IQ4NL => y.chunks_exact_mut(32).for_each(|b| {
            let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let dh = model::quant::f16_to_f32(f32_to_f16(d));
            b.iter_mut().for_each(|v| *v = (*v * id).round() * dh);
        }),
        G::BF16 => y.iter_mut().for_each(|v| *v = model::quant::bf16_to_f32(f32_to_bf16(*v))),
        G::F16 => y.iter_mut().for_each(|v| *v = model::quant::f16_to_f32(f32_to_f16(*v))),
        G::F32 => {}
        _ => y.chunks_exact_mut(256).for_each(|b| {
            let mx = b.iter().copied().fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
            if mx == 0.0 {
                b.fill(0.0);
                return;
            }
            let is = -127.0 / mx;
            let d = 1.0 / is;
            b.iter_mut().for_each(|v| *v = ((*v * is).round().min(127.0)) * d);
        }),
    }
    debug_assert_eq!(y.len() % k, 0);
    y
}

pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

/// Round-to-nearest-even f32 -> f16 bits (finite inputs).
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = f32::from_bits(b & 0x7FFF_FFFF);
    if a >= 65520.0 {
        return sign | 0x7C00;
    }
    if a < 6.103_515_6e-5 {
        // subnormal: multiples of 2^-24
        return sign | (a * 16_777_216.0).round_ties_even() as u16;
    }
    let e = ((a.to_bits() >> 23) as i32) - 127;
    let m = a.to_bits() & 0x7F_FFFF;
    let shifted = (m | 0x80_0000) as u64;
    let r = (shifted + 0xFFF + ((shifted >> 13) & 1)) >> 13; // 11 bits incl. implicit one
    let (e, r) = if r >= 0x800 { (e + 1, r >> 1) } else { (e, r) };
    sign | (((e + 15) as u16) << 10) | (r as u16 & 0x3FF)
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// ggml's softplus: `x` above 20, else `ln(1 + eˣ)`.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `x * rsqrt(mean(x²) + eps)`, then times `w` if given.
pub fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => out.iter_mut().zip(x).zip(w).for_each(|((o, v), g)| *o = g * (v * r)),
        None => out.iter_mut().zip(x).for_each(|(o, v)| *o = v * r),
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}
