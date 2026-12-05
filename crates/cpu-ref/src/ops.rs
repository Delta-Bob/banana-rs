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
    let xq;
    let x = if emulate_ggml_act() {
        xq = ggml_act_roundtrip(w.ty, x, k);
        &xq[..]
    } else if emulate_f16_mm() {
        xq = f16_round(x);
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
        if emulate_f16_mm() {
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
        G::Q4K | G::Q5K | G::Q6K | G::IQ4XS => y.chunks_exact_mut(256).for_each(|b| {
            let mx = b.iter().copied().fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
            if mx == 0.0 {
                b.fill(0.0);
                return;
            }
            let is = -127.0 / mx;
            let d = 1.0 / is;
            b.iter_mut().for_each(|v| *v = ((*v * is).round().min(127.0)) * d);
        }),
        G::BF16 => y.iter_mut().for_each(|v| *v = model::quant::bf16_to_f32(f32_to_bf16(*v))),
        G::F16 => y.iter_mut().for_each(|v| *v = model::quant::f16_to_f32(f32_to_f16(*v))),
        G::F32 => {}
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

/// Row-wise RMS norm of a `[T, D]` matrix.
pub fn rms_norm_rows(x: &[f32], d: usize, w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| rms_norm(r, w, eps, o));
    out
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn softcap(x: f32, cap: f32) -> f32 {
    (x / cap).tanh() * cap
}

/// Scales `v` down to L2 norm `threshold` if it is longer: `v * min(1, threshold / (‖v‖ + 1e-6))`.
pub fn l2_clip(v: &mut [f32], threshold: f32) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let s = (threshold / (n + 1e-6)).min(1.0);
    v.iter_mut().for_each(|x| *x *= s);
}

/// Softmax-weighted mix ("attention residual"): for each token, the states are RMS-normed, scored against
/// each query with scale `1/sqrt(D)`, and the normed states are averaged with the softmax weights.
/// `states` are `[T, D]` matrices; returns one `[T, D]` matrix per query.
pub fn mix(queries: &[f32], states: &[&[f32]], t: usize, d: usize, eps: f32) -> Vec<Vec<f32>> {
    let nq = queries.len() / d;
    let scale = 1.0 / (d as f32).sqrt();
    let mut outs = vec![vec![0f32; t * d]; nq];
    let rows: Vec<Vec<Vec<f32>>> = (0..t)
        .into_par_iter()
        .map(|ti| {
            let normed: Vec<Vec<f32>> = states
                .iter()
                .map(|s| {
                    let mut o = vec![0f32; d];
                    rms_norm(&s[ti * d..(ti + 1) * d], None, eps, &mut o);
                    o
                })
                .collect();
            (0..nq)
                .map(|qi| {
                    let q = &queries[qi * d..(qi + 1) * d];
                    let logits: Vec<f32> = normed.iter().map(|n| dot(q, n) * scale).collect();
                    let p = softmax(&logits);
                    let mut o = vec![0f32; d];
                    for (n, w) in normed.iter().zip(&p) {
                        o.iter_mut().zip(n).for_each(|(a, b)| *a += w * b);
                    }
                    o
                })
                .collect()
        })
        .collect();
    for (ti, r) in rows.into_iter().enumerate() {
        for (qi, o) in r.into_iter().enumerate() {
            outs[qi][ti * d..(ti + 1) * d].copy_from_slice(&o);
        }
    }
    outs
}

pub fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

/// Causal depthwise convolution with conv1d taps `w [C, K]` (tap K-1 weights the current token) over the
/// `hist` of the previous K-1 inputs, then `(x + conv) / sqrt(K + 1)`. Updates `hist`.
pub fn short_conv(x: &[f32], t: usize, c: usize, w: &[f32], hist: &mut Vec<f32>) -> Vec<f32> {
    let k = w.len() / c;
    let ext = extend(hist, x, k, c);
    let scale = ((k + 1) as f32).sqrt();
    let mut out = vec![0f32; t * c];
    out.par_chunks_mut(c).enumerate().for_each(|(ti, o)| {
        for ch in 0..c {
            let mut acc = 0f32;
            for j in 0..k {
                acc += w[ch * k + j] * ext[(ti + j) * c + ch];
            }
            o[ch] = (acc + ext[(ti + k - 1) * c + ch]) / scale;
        }
    });
    *hist = ext[t * c..].to_vec();
    out
}

/// Dynamic short convolution: taps `static_w [K, C]` (tap index = backward distance) plus per-token taps
/// `dynw [T, heads * K]` shared within each head, then `(x + conv) / sqrt(2K + 1)`.
pub fn dynamic_conv(
    x: &[f32],
    t: usize,
    c: usize,
    static_w: &[f32],
    dynw: &[f32],
    heads: usize,
    hist: &mut Vec<f32>,
) -> Vec<f32> {
    let k = static_w.len() / c;
    let hd = c / heads;
    let ext = extend(hist, x, k, c);
    let scale = ((2 * k + 1) as f32).sqrt();
    let mut out = vec![0f32; t * c];
    out.par_chunks_mut(c).enumerate().for_each(|(ti, o)| {
        let dw = &dynw[ti * heads * k..(ti + 1) * heads * k];
        for ch in 0..c {
            let h = ch / hd;
            let mut acc = 0f32;
            for lag in 0..k {
                acc += ext[(ti + k - 1 - lag) * c + ch] * (static_w[lag * c + ch] + dw[h * k + lag]);
            }
            o[ch] = (acc + ext[(ti + k - 1) * c + ch]) / scale;
        }
    });
    *hist = ext[t * c..].to_vec();
    out
}

fn extend(hist: &[f32], x: &[f32], k: usize, c: usize) -> Vec<f32> {
    let mut ext = Vec::with_capacity(hist.len() + x.len());
    if hist.is_empty() {
        ext.resize((k - 1) * c, 0.0);
    } else {
        assert_eq!(hist.len(), (k - 1) * c);
        ext.extend_from_slice(hist);
    }
    ext.extend_from_slice(x);
    ext
}
