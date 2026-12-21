//! Slow float32 reference of the Muse Glimmer (`muse-glimmer`) text forward pass.
//!
//! Follows Hugging Face's `MuseGlimmerForConditionalGeneration` / llama.cpp's `src/models/muse-glimmer.cpp`
//! operation by operation. Matmuls dequantize GGUF weights to f32; everything else is f32. It is the oracle for
//! the GPU path.

use rayon::prelude::*;

use model::ggml::row;
use model::muse::{POST_NORM_EPS, Weights};

use crate::ops::{dot, qlinear, rms_norm, sigmoid, silu, softmax};

pub struct State {
    pub pos: usize,
    pub tokens: Vec<u32>,
    /// Per layer, `[seen, n_head_kv * head_dim]` after norm and (for local layers) RoPE.
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    /// When set, every layer's residual for the last token of each forward call is appended.
    pub trace: Option<Vec<Vec<f32>>>,
}

pub struct Model {
    pub w: Weights,
}

fn rms_weight(x: &[f32], w: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    rms_norm(x, w, eps, out);
}

impl Model {
    pub fn new(w: Weights) -> Self {
        Self { w }
    }

    pub fn new_state(&self) -> State {
        let n = self.w.cfg.n_layer;
        State { pos: 0, tokens: Vec::new(), k: vec![Vec::new(); n], v: vec![Vec::new(); n], trace: None }
    }

    pub fn forward(&self, st: &mut State, tokens: &[u32], logit_rows: &[usize]) -> Vec<Vec<f32>> {
        let c = &self.w.cfg;
        let (d, hq, hkv, hd) = (c.n_embd, c.n_head * c.head_dim, c.n_head_kv * c.head_dim, c.head_dim);
        let t = tokens.len();
        if t == 0 {
            return Vec::new();
        }
        let pos0 = st.pos;

        // Token embedding, then weightless RMS norm.
        let mut x = vec![0f32; t * d];
        x.par_chunks_mut(d).zip(tokens.par_iter()).for_each(|(o, &tok)| {
            let mut e = vec![0f32; d];
            row(&self.w.tok_embd, tok as usize, &mut e);
            rms_weight(&e, None, c.eps, o);
        });

        for (li, l) in self.w.layers.iter().enumerate() {
            let residual = x.clone();
            // Pre-attention RMS norm.
            let mut xn = vec![0f32; t * d];
            xn.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, i)| rms_weight(i, Some(&l.attn_norm), c.eps, o));

            let q = qlinear(&xn, t, &l.attn_q, 0, hq);
            let k = qlinear(&xn, t, &l.attn_k, 0, hkv);
            let v = qlinear(&xn, t, &l.attn_v, 0, hkv);
            let gate = qlinear(&xn, t, &l.attn_gate, 0, hq);

            let mut q = q;
            let mut k = k;
            let v = v;
            let local = c.local[li];
            q.par_chunks_mut(hq).enumerate().for_each(|(ti, qr)| {
                for h in 0..c.n_head {
                    let head = &mut qr[h * hd..(h + 1) * hd];
                    let src = head.to_vec();
                    rms_weight(&src, Some(&l.attn_q_norm), c.eps, head);
                    if local {
                        rope(head, pos0 + ti, c.rope_base, c.n_rot);
                    }
                }
            });
            k.par_chunks_mut(hkv).enumerate().for_each(|(ti, kr)| {
                for h in 0..c.n_head_kv {
                    let head = &mut kr[h * hd..(h + 1) * hd];
                    let src = head.to_vec();
                    rms_weight(&src, Some(&l.attn_k_norm), c.eps, head);
                    if local {
                        rope(head, pos0 + ti, c.rope_base, c.n_rot);
                    }
                }
            });
            // v needs no transform.

            st.k[li].extend_from_slice(&k);
            st.v[li].extend_from_slice(&v);

            // GQA attention, causal with a sliding window on local layers.
            let scale = 1.0 / (hd as f32).sqrt();
            let group = c.n_head / c.n_head_kv;
            let window = c.sliding_window;
            let mut attn = vec![0f32; t * hq];
            let cache_len = (pos0 + t) * hkv;
            let kc = if st.k[li].len() >= cache_len { &st.k[li][..cache_len] } else { &st.k[li][..] };
            let vc = if st.v[li].len() >= cache_len { &st.v[li][..cache_len] } else { &st.v[li][..] };
            attn.par_chunks_mut(hq).enumerate().for_each(|(ti, out_row)| {
                let p = pos0 + ti;
                let start = if local && p + 1 > window { p + 1 - window } else { 0 };
                for h in 0..c.n_head {
                    let qh = &q[ti * hq + h * hd..ti * hq + (h + 1) * hd];
                    let kh_id = h / group;
                    let mut scores = Vec::with_capacity(p - start + 1);
                    for pos in start..=p {
                        let kh = &kc[pos * hkv + kh_id * hd..pos * hkv + (kh_id + 1) * hd];
                        scores.push(dot(qh, kh) * scale);
                    }
                    let probs = softmax(&scores);
                    let o = &mut out_row[h * hd..(h + 1) * hd];
                    for (j, &pr) in probs.iter().enumerate() {
                        let pos = start + j;
                        let vh = &vc[pos * hkv + kh_id * hd..pos * hkv + (kh_id + 1) * hd];
                        for (oi, &vv) in o.iter_mut().zip(vh) {
                            *oi += pr * vv;
                        }
                    }
                }
            });

            // Output gate, o_proj, post-attention norm, residual.
            let mut gated = attn;
            gated.par_iter_mut().zip(gate.par_iter()).for_each(|(a, &g)| *a *= sigmoid(g));
            let mut o = qlinear(&gated, t, &l.attn_o, 0, d);
            o.par_chunks_mut(d).for_each(|r| {
                let src = r.to_vec();
                rms_weight(&src, Some(&l.attn_post_norm), POST_NORM_EPS, r);
            });
            x = residual.par_iter().zip(o.par_iter()).map(|(a, b)| a + b).collect();

            // FFN pre-norm, SwiGLU, down, post-FFN norm, residual.
            let residual = x.clone();
            let mut xn = vec![0f32; t * d];
            xn.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, i)| rms_weight(i, Some(&l.ffn_norm), c.eps, o));
            let fg = qlinear(&xn, t, &l.ffn_gate, 0, c.n_ff);
            let fu = qlinear(&xn, t, &l.ffn_up, 0, c.n_ff);
            let hidden: Vec<f32> = fg.par_iter().zip(fu.par_iter()).map(|(&g, &u)| silu(g) * u).collect();
            let mut ff = qlinear(&hidden, t, &l.ffn_down, 0, d);
            ff.par_chunks_mut(d).for_each(|r| {
                let src = r.to_vec();
                rms_weight(&src, Some(&l.ffn_post_norm), POST_NORM_EPS, r);
            });
            x = residual.par_iter().zip(ff.par_iter()).map(|(a, b)| a + b).collect();
            if let Some(tr) = &mut st.trace {
                tr.push(x[(t - 1) * d..].to_vec());
            }
        }

        st.pos += t;
        st.tokens.extend_from_slice(tokens);

        // Final norm, lm_head on selected rows, output multiplier and tanh softcap.
        let mut xn = vec![0f32; logit_rows.len() * d];
        for (ti, &r) in logit_rows.iter().enumerate() {
            rms_weight(&x[r * d..(r + 1) * d], Some(&self.w.output_norm), c.eps, &mut xn[ti * d..(ti + 1) * d]);
        }
        let mut logits = qlinear(&xn, logit_rows.len(), &self.w.output, 0, c.n_vocab);
        if c.softcap > 0.0 {
            logits.iter_mut().for_each(|v| {
                *v = c.softcap * ((*v * c.logit_scale) / c.softcap).tanh();
            });
        } else {
            logits.iter_mut().for_each(|v| *v *= c.logit_scale);
        }
        logits.chunks_exact(c.n_vocab).map(|r| r.to_vec()).collect()
    }
}

/// Rotary embedding in GGUF interleaved (NORM) order: pairs `(2i, 2i+1)` rotated by `pos * theta^(-2i/n_rot)`.
pub fn rope(x: &mut [f32], pos: usize, base: f32, n_rot: usize) {
    let n_rot = n_rot.min(x.len());
    for i in 0..n_rot / 2 {
        let f = (2 * i) as f32 / n_rot as f32;
        let theta = pos as f32 * base.powf(-f);
        let (c, s) = (theta.cos(), theta.sin());
        let (a, b) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
    }
}
