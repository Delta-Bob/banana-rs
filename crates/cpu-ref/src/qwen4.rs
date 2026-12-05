//! Slow float32 reference of the Qwen4 (`qwen4exp`) text forward pass.
//!
//! Follows llama.cpp's `src/models/qwen4exp.cpp` and the ggml CPU kernels it uses (gated delta net, lightning
//! indexer, top-k mask), operation by operation. Matmuls dequantize the GGUF weights to f32; everything else is
//! f32. It is the oracle for the GPU path.

use rayon::prelude::*;

use model::qwen4::{Config, Hc, Layer, Mixer, PleWeights, Weights, row};

use crate::ops::{dot, linear, qlinear, rms_norm, sigmoid, silu, softmax, softplus};

pub enum LayerState {
    /// Conv history `[kernel-1, channels]` and per value head the delta-net state `[v, k]` (ggml layout).
    Linear { conv: Vec<f32>, s: Vec<f32> },
    /// K and V `[pos, kv_heads * head_dim]` after norm and RoPE; raw indexer keys `[pos, idx_dim]`; pooled
    /// indexer keys `[pool, idx_dim]` (normed and rotated).
    Attn { k: Vec<f32>, v: Vec<f32>, idx_k: Vec<f32>, pooled: Vec<f32> },
}

pub struct State {
    pub pos: usize,
    pub tokens: Vec<u32>,
    pub layers: Vec<LayerState>,
    /// PLE conv history `[(kernel-1) * ngram, hc * n_embd]`.
    ple_hist: Vec<f32>,
    /// When set, every layer's residual streams for the last token of each forward call are appended.
    pub trace: Option<Vec<Vec<f32>>>,
    /// When set, each layer pushes every token's 9 most probable experts (id, router probability), token by token.
    pub route_trace: Option<Vec<Vec<(usize, f32)>>>,
    /// When set, every token's final residual streams (the MTP block's h) are appended, [t][hc n_embd].
    pub h_trace: Option<Vec<f32>>,
}

/// The MTP block's attention caches and next position.
pub struct MtpState {
    pub pos: usize,
    kv: LayerState,
}

pub struct Model {
    pub w: Weights,
}

impl Model {
    pub fn new(w: Weights) -> Self {
        Self { w }
    }

    pub fn cfg(&self) -> &Config {
        &self.w.cfg
    }

    pub fn new_state(&self) -> State {
        let c = self.cfg();
        let layers = (0..c.n_layer)
            .map(|i| {
                if c.recurrent[i] {
                    LayerState::Linear {
                        conv: vec![0.0; (c.conv_kernel - 1) * c.ssm_conv_dim()],
                        s: vec![0.0; c.ssm_heads * c.ssm_state * c.ssm_state],
                    }
                } else {
                    LayerState::Attn { k: vec![], v: vec![], idx_k: vec![], pooled: vec![] }
                }
            })
            .collect();
        let ple_hist = match &c.ple {
            Some(p) => vec![0.0; (p.conv_kernel - 1) * p.ngram * c.hc * c.n_embd],
            None => vec![],
        };
        State { pos: 0, tokens: vec![], layers, ple_hist, trace: None, route_trace: None, h_trace: None }
    }

    pub fn new_mtp_state(&self) -> MtpState {
        MtpState { pos: 0, kv: LayerState::Attn { k: vec![], v: vec![], idx_k: vec![], pooled: vec![] } }
    }

    /// The MTP block (see `model::qwen4::Mtp`) for rows at positions st.pos ..: the embeddings of `tokens` and
    /// the trunk's residual streams `h` [t][hc n_embd] of the positions before. Returns every row's logits.
    pub fn mtp_forward(&self, st: &mut MtpState, tokens: &[u32], h: &[f32]) -> Vec<Vec<f32>> {
        let c = self.cfg();
        let m = self.w.mtp.as_ref().expect("no MTP block");
        let (d, hc, t) = (c.n_embd, c.hc, tokens.len());
        let mut x = vec![0f32; t * hc * 2 * d];
        x.par_chunks_mut(hc * 2 * d).zip(tokens.par_iter()).enumerate().for_each(|(ti, (x, &tok))| {
            let mut e = vec![0f32; d];
            row(&self.w.tok_embd, tok as usize, &mut e);
            for s in 0..hc {
                let o = &mut x[s * 2 * d..(s + 1) * 2 * d];
                rms_norm(&e, Some(&m.enorm), c.eps, &mut o[..d]);
                rms_norm(&h[(ti * hc + s) * d..][..d], Some(&m.hnorm[s * d..(s + 1) * d]), c.eps, &mut o[d..]);
            }
        });
        let mut res = qlinear(&x, t * hc, &m.eh_proj, 0, d);
        let l = &m.layer;
        let (cur, inject) = self.hc_mix(&l.attn_hc, &res, t);
        let LayerState::Attn { k, v, idx_k, pooled } = &mut st.kv else { unreachable!() };
        let out = self.attention(l, &cur, t, st.pos, k, v, idx_k, pooled);
        hc_combine(&mut res, &out, &inject, d, hc);
        let (cur, inject) = self.hc_mix(&l.ffn_hc, &res, t);
        let out = self.ffn(l, &cur, t, None);
        hc_combine(&mut res, &out, &inject, d, hc);
        st.pos += t;
        let (x, _) = self.hc_mix(&m.head_hc, &res, t);
        let logits = qlinear(&x, t, &self.w.output, 0, self.w.output.rows());
        logits.chunks_exact(self.w.output.rows()).map(|r| r.to_vec()).collect()
    }

    /// Runs `tokens`, advancing `state`. Returns logits for the chunk rows in `logit_rows`.
    pub fn forward(&self, st: &mut State, tokens: &[u32], logit_rows: &[usize]) -> Vec<Vec<f32>> {
        let c = self.cfg();
        let (d, hc, t) = (c.n_embd, c.hc, tokens.len());
        let w = hc * d;
        let pos0 = st.pos;
        st.tokens.extend_from_slice(tokens);

        // the wide residual starts as hc copies of the embedding
        let mut res = vec![0f32; t * w];
        res.par_chunks_mut(w).zip(tokens.par_iter()).for_each(|(r, &tok)| {
            row(&self.w.tok_embd, tok as usize, &mut r[..d]);
            for s in 1..hc {
                r.copy_within(..d, s * d);
            }
        });

        for (il, l) in self.w.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                self.ple(p, &mut res, &st.tokens, pos0, &mut st.ple_hist);
            }
            let (cur, inject) = self.hc_mix(&l.attn_hc, &res, t);
            let out = match (&l.mixer, &mut st.layers[il]) {
                (Mixer::Linear { .. }, LayerState::Linear { conv, s }) => self.delta_net(l, &cur, t, conv, s),
                (Mixer::Attn { .. }, LayerState::Attn { k, v, idx_k, pooled }) => {
                    self.attention(l, &cur, t, pos0, k, v, idx_k, pooled)
                }
                _ => unreachable!(),
            };
            hc_combine(&mut res, &out, &inject, d, hc);
            let (cur, inject) = self.hc_mix(&l.ffn_hc, &res, t);
            let out = self.ffn(l, &cur, t, st.route_trace.as_mut());
            hc_combine(&mut res, &out, &inject, d, hc);
            if let Some(tr) = &mut st.trace {
                tr.push(res[(t - 1) * w..].to_vec());
            }
        }
        st.pos += t;
        if let Some(h) = &mut st.h_trace {
            h.extend_from_slice(&res);
        }

        let sel: Vec<f32> = logit_rows.iter().flat_map(|&r| res[r * w..(r + 1) * w].iter().copied()).collect();
        let (x, _) = self.hc_mix(&self.w.head_hc, &sel, logit_rows.len());
        let logits = qlinear(&x, logit_rows.len(), &self.w.output, 0, self.w.output.rows());
        logits.chunks_exact(self.w.output.rows()).map(|r| r.to_vec()).collect()
    }

    /// Hyper-connection mixer: grouped RMS norm, low-rank sigmoid gate, mean over the streams. Returns the
    /// mixed `[T, D]` input and the `[T, hc]` inject logits (empty for the output head).
    fn hc_mix(&self, h: &Hc, x: &[f32], t: usize) -> (Vec<f32>, Vec<f32>) {
        let c = self.cfg();
        let (d, hc, rank) = (c.n_embd, c.hc, c.hc_rank);
        let w = hc * d;
        let mut xn = vec![0f32; t * w];
        xn.par_chunks_mut(d).zip(x.par_chunks(d)).enumerate().for_each(|(i, (o, r))| {
            let s = i % hc;
            rms_norm(r, Some(&h.norm[s * d..(s + 1) * d]), c.eps, o);
        });
        let nd = h.down.rows();
        let mut lo_inj = qlinear(&xn, t, &h.down, 0, nd);
        lo_inj.iter_mut().for_each(|v| *v /= hc as f32);
        let lo: Vec<f32> = lo_inj.chunks_exact(nd).flat_map(|r| r[..rank].iter().map(|&v| silu(v))).collect();
        let inject: Vec<f32> = lo_inj.chunks_exact(nd).flat_map(|r| r[rank..].to_vec()).collect();
        let gate = qlinear(&lo, t, &h.up, 0, w);
        let mut mixed = vec![0f32; t * d];
        mixed.par_chunks_mut(d).enumerate().for_each(|(ti, m)| {
            for s in 0..hc {
                let o = ti * w + s * d;
                for i in 0..d {
                    m[i] += xn[o + i] * sigmoid(gate[o + i]);
                }
            }
            m.iter_mut().for_each(|v| *v *= 1.0 / hc as f32);
        });
        (mixed, inject)
    }

    fn delta_net(&self, l: &Layer, x: &[f32], t: usize, hist: &mut Vec<f32>, s: &mut [f32]) -> Vec<f32> {
        let Mixer::Linear { qkvz, beta_alpha, conv, dt_bias, a, norm, out } = &l.mixer else { unreachable!() };
        let c = self.cfg();
        let (n, ng, nh, kk) = (c.ssm_state, c.ssm_groups, c.ssm_heads, c.conv_kernel);
        let cd = c.ssm_conv_dim();
        let nz = c.ssm_inner();
        let proj = qlinear(x, t, qkvz, 0, cd + nz);
        let ba = qlinear(x, t, beta_alpha, 0, 2 * nh);

        // causal depthwise conv over [history | new], then SiLU
        let mut ext = hist.clone();
        for r in proj.chunks_exact(cd + nz) {
            ext.extend_from_slice(&r[..cd]);
        }
        let mut xc = vec![0f32; t * cd];
        xc.par_chunks_mut(cd).enumerate().for_each(|(ti, o)| {
            for ch in 0..cd {
                let mut acc = 0f32;
                for j in 0..kk {
                    acc += ext[(ti + j) * cd + ch] * conv[ch * kk + j];
                }
                o[ch] = silu(acc);
            }
        });
        *hist = ext[t * cd..].to_vec();

        // L2 norm of q and k heads, as ggml: rms_norm(x, eps/n) / sqrt(n)
        let l2 = |v: &mut [f32]| {
            let ms = v.iter().map(|x| x * x).sum::<f32>() / n as f32;
            let r = 1.0 / (ms + c.eps / n as f32).sqrt();
            let sc = 1.0 / (n as f32).sqrt();
            v.iter_mut().for_each(|x| *x = *x * r * sc);
        };
        for r in xc.chunks_exact_mut(cd) {
            r[..2 * ng * n].chunks_exact_mut(n).for_each(l2);
        }

        // recurrence per value head; value head h reads q/k head h % ng (the converter tiles the v heads)
        let scale = 1.0 / (n as f32).sqrt();
        let mut o = vec![0f32; t * nz];
        let op = SendPtr(o.as_mut_ptr());
        s.par_chunks_mut(n * n).enumerate().for_each(|(h, sh)| {
            let op = op;
            let kh = h % ng;
            let mut delta = vec![0f32; n];
            for ti in 0..t {
                let r = &xc[ti * cd..(ti + 1) * cd];
                let q = &r[kh * n..(kh + 1) * n];
                let k = &r[(ng + kh) * n..(ng + kh + 1) * n];
                let v = &r[(2 * ng + h) * n..(2 * ng + h + 1) * n];
                let beta = sigmoid(ba[ti * 2 * nh + h]);
                let g = softplus(ba[ti * 2 * nh + nh + h] + dt_bias[h]) * a[h];
                let decay = g.exp();
                sh.iter_mut().for_each(|x| *x *= decay);
                for j in 0..n {
                    delta[j] = (v[j] - dot(&sh[j * n..(j + 1) * n], k)) * beta;
                }
                for j in 0..n {
                    sh[j * n..(j + 1) * n].iter_mut().zip(k).for_each(|(x, kv)| *x += kv * delta[j]);
                }
                for j in 0..n {
                    // SAFETY: head h writes only its own columns of o.
                    unsafe { *op.0.add(ti * nz + h * n + j) = dot(&sh[j * n..(j + 1) * n], q) * scale };
                }
            }
        });

        // gated RMS norm: norm(o) * sigmoid(z)
        o.par_chunks_mut(nz).enumerate().for_each(|(ti, r)| {
            let z = &proj[ti * (cd + nz) + cd..(ti + 1) * (cd + nz)];
            for (hh, oh) in r.chunks_exact_mut(n).enumerate() {
                let src = oh.to_vec();
                rms_norm(&src, Some(norm), c.eps, oh);
                oh.iter_mut().zip(&z[hh * n..(hh + 1) * n]).for_each(|(v, zz)| *v *= sigmoid(*zz));
            }
        });
        qlinear(&o, t, out, 0, out.rows())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        l: &Layer,
        x: &[f32],
        t: usize,
        pos0: usize,
        kc: &mut Vec<f32>,
        vc: &mut Vec<f32>,
        idx_kc: &mut Vec<f32>,
        pooled: &mut Vec<f32>,
    ) -> Vec<f32> {
        let Mixer::Attn { q, k, v, o, q_norm, k_norm, idx_q, idx_k, idx_q_norm, idx_k_norm } = &l.mixer else {
            unreachable!()
        };
        let c = self.cfg();
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let (id, nih, kp) = (c.idx_dim, c.idx_heads, c.kpool);
        let qf = qlinear(x, t, q, 0, q.rows());
        let mut kn = qlinear(x, t, k, 0, nkv * hd);
        let vn = qlinear(x, t, v, 0, nkv * hd);
        let mut qs = vec![0f32; t * nh * hd];
        for ti in 0..t {
            let p = pos0 + ti;
            for h in 0..nh {
                let src = &qf[ti * 2 * nh * hd + h * 2 * hd..][..hd];
                let dst = &mut qs[(ti * nh + h) * hd..][..hd];
                rms_norm(src, Some(q_norm), c.eps, dst);
                self.rope(dst, p);
            }
            for h in 0..nkv {
                let r = &mut kn[(ti * nkv + h) * hd..][..hd];
                let src = r.to_vec();
                rms_norm(&src, Some(k_norm), c.eps, r);
                self.rope(r, p);
            }
        }
        if crate::ops::emulate_ggml_act() {
            // llama.cpp: f16 KV cache; flash attention converts Q to f16 too
            let r = |v: &mut [f32]| v.iter_mut().for_each(|x| *x = model::quant::f16_to_f32(crate::ops::f32_to_f16(*x)));
            r(&mut kn);
            r(&mut qs);
            let mut vn2 = vn.clone();
            r(&mut vn2);
            vc.extend_from_slice(&vn2);
        } else {
            vc.extend_from_slice(&vn);
        }
        kc.extend_from_slice(&kn);

        // indexer: raw keys are cached; each complete block of kp cells gets a pooled key (mean, norm, RoPE at
        // the block's first position)
        idx_kc.extend_from_slice(&qlinear(x, t, idx_k, 0, id));
        let n_pos = pos0 + t;
        while pooled.len() / id < n_pos / kp {
            let b = pooled.len() / id;
            let mut m = idx_kc[b * kp * id..][..id].to_vec();
            for j in 1..kp {
                m.iter_mut().zip(&idx_kc[(b * kp + j) * id..][..id]).for_each(|(a, x)| *a += x);
            }
            m.iter_mut().for_each(|a| *a *= 1.0 / kp as f32);
            let mut pk = vec![0f32; id];
            rms_norm(&m, Some(idx_k_norm), c.eps, &mut pk);
            self.rope(&mut pk, b * kp);
            pooled.extend_from_slice(&pk);
        }
        let mut iq = qlinear(x, t, idx_q, 0, nih * id);
        for (ti, r) in iq.chunks_exact_mut(nih * id).enumerate() {
            for hq in r.chunks_exact_mut(id) {
                let src = hq.to_vec();
                rms_norm(&src, Some(idx_q_norm), c.eps, hq);
                self.rope(hq, pos0 + ti);
            }
        }

        let top_pools = c.idx_top_k / kp;
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut out = vec![0f32; t * nh * hd];
        out.par_chunks_mut(nh * hd).enumerate().for_each(|(ti, orow)| {
            let p = pos0 + ti;
            // visible complete pools, then the incomplete tail
            let nv = (p + 1) / kp;
            let mut cells: Vec<usize> = if nv <= top_pools {
                (0..nv * kp).collect()
            } else {
                let qh = &iq[ti * nih * id..][..nih * id];
                let wgt = 1.0 / (id as f32).sqrt();
                let mut sc: Vec<(f32, usize)> = (0..nv)
                    .map(|b| {
                        let pk = &pooled[b * id..][..id];
                        let s: f32 = qh.chunks_exact(id).map(|q| dot(q, pk).max(0.0) * wgt).sum();
                        (s, b)
                    })
                    .collect();
                sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut pools: Vec<usize> = sc[..top_pools].iter().map(|x| x.1).collect();
                pools.sort();
                pools.iter().flat_map(|&b| b * kp..(b + 1) * kp).collect()
            };
            cells.extend(nv * kp..=p);
            for h in 0..nh {
                let kvh = h / group;
                let qv = &qs[(ti * nh + h) * hd..][..hd];
                let logits: Vec<f32> =
                    cells.iter().map(|&j| dot(qv, &kc[(j * nkv + kvh) * hd..][..hd]) * scale).collect();
                let pr = softmax(&logits);
                let oh = &mut orow[h * hd..(h + 1) * hd];
                for (&j, &w) in cells.iter().zip(&pr) {
                    oh.iter_mut().zip(&vc[(j * nkv + kvh) * hd..][..hd]).for_each(|(a, b)| *a += w * b);
                }
                let gate = &qf[ti * 2 * nh * hd + h * 2 * hd + hd..][..hd];
                oh.iter_mut().zip(gate).for_each(|(a, g)| *a *= sigmoid(*g));
            }
        });
        qlinear(&out, t, o, 0, o.rows())
    }

    /// NeoX-style RoPE on the first `n_rot` dims (IMRoPE with all position components equal, i.e. text).
    fn rope(&self, x: &mut [f32], pos: usize) {
        let c = self.cfg();
        let half = c.n_rot / 2;
        let theta_scale = c.rope_base.powf(-2.0 / c.n_rot as f32);
        let mut theta = pos as f32;
        for i in 0..half {
            let (sn, cs) = theta.sin_cos();
            let (ia, ib) = (i, i + half);
            let (a, b) = (x[ia], x[ib]);
            x[ia] = a * cs - b * sn;
            x[ib] = a * sn + b * cs;
            theta *= theta_scale;
        }
    }

    fn ffn(&self, l: &Layer, x: &[f32], t: usize, mut rt: Option<&mut Vec<Vec<(usize, f32)>>>) -> Vec<f32> {
        let c = self.cfg();
        let (d, ne, k, ff) = (c.n_embd, c.n_expert, c.n_expert_used, c.n_ff_exp);
        let logits = linear(x, t, d, &l.router, ne);
        let mut sel = vec![(0usize, 0f32); t * k];
        for (ti, lg) in logits.chunks_exact(ne).enumerate() {
            let p = softmax(lg);
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(a.cmp(b)));
            if let Some(rt) = rt.as_mut() {
                rt.push(idx[..9].iter().map(|&e| (e, p[e])).collect());
            }
            let sum: f32 = idx[..k].iter().map(|&e| p[e]).sum::<f32>().max(6.103_515_6e-5);
            for (j, &e) in idx[..k].iter().enumerate() {
                sel[ti * k + j] = (e, p[e] / sum);
            }
        }
        // per expert: its tokens' slots; outputs land per (token, slot) and are summed in slot order
        let mut by_e: Vec<Vec<usize>> = vec![vec![]; ne];
        for (slot, &(e, _)) in sel.iter().enumerate() {
            by_e[e].push(slot);
        }
        let ys: Vec<(Vec<usize>, Vec<f32>)> = by_e
            .into_par_iter()
            .enumerate()
            .filter(|(_, s)| !s.is_empty())
            .map(|(e, slots)| {
                let xe: Vec<f32> = slots.iter().flat_map(|&s| x[s / k * d..(s / k + 1) * d].iter().copied()).collect();
                let n = slots.len();
                let g = qlinear(&xe, n, &l.gate_exps, e * ff, ff);
                let u = qlinear(&xe, n, &l.up_exps, e * ff, ff);
                let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
                (slots, qlinear(&a, n, &l.down_exps, e * d, d))
            })
            .collect();
        let mut per_slot = vec![0f32; t * k * d];
        for (slots, y) in ys {
            for (i, &s) in slots.iter().enumerate() {
                per_slot[s * d..(s + 1) * d].copy_from_slice(&y[i * d..(i + 1) * d]);
            }
        }
        let fs = c.n_ff_shexp;
        let g = qlinear(x, t, &l.sh_gate, 0, fs);
        let u = qlinear(x, t, &l.sh_up, 0, fs);
        let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        let sh = qlinear(&a, t, &l.sh_down, 0, d);
        let mut out = vec![0f32; t * d];
        out.par_chunks_mut(d).enumerate().for_each(|(ti, o)| {
            for j in 0..k {
                let w = sel[ti * k + j].1;
                o.iter_mut().zip(&per_slot[(ti * k + j) * d..][..d]).for_each(|(a, y)| *a += y * w);
            }
            let sg = sigmoid(dot(&x[ti * d..(ti + 1) * d], &l.sh_gate_inp));
            o.iter_mut().zip(&sh[ti * d..(ti + 1) * d]).for_each(|(a, y)| *a += y * sg);
        });
        out
    }

    /// PLE n-gram hash embeddings, added to every hc stream before the layer's mixer.
    fn ple(&self, pw: &PleWeights, res: &mut [f32], all_tokens: &[u32], pos0: usize, hist: &mut Vec<f32>) {
        let c = self.cfg();
        let p = c.ple.as_ref().unwrap();
        let table = self.w.ple_table.as_ref().unwrap();
        let (d, hc) = (c.n_embd, c.hc);
        let w = hc * d;
        let t = res.len() / w;
        let nhd = p.n_heads() * p.dim;
        let mut emb = vec![0f32; t * nhd];
        emb.par_chunks_mut(nhd).enumerate().for_each(|(ti, e)| {
            let pos = pos0 + ti;
            let prev: Vec<Option<u32>> =
                (1..p.ngram).map(|s| pos.checked_sub(s).map(|q| all_tokens[q])).collect();
            for (h, &r) in p.rows(all_tokens[pos], &prev).iter().enumerate() {
                row(table, r as usize, &mut e[h * p.dim..(h + 1) * p.dim]);
            }
        });
        let key = qlinear(&emb, t, &pw.key, 0, w);
        let value = qlinear(&emb, t, &pw.value, 0, d);

        let mut gated = vec![0f32; t * w];
        let mut normed = vec![0f32; t * w];
        for ti in 0..t {
            for s in 0..hc {
                let o = ti * w + s * d;
                let g = s * d..(s + 1) * d;
                let mut kn = vec![0f32; d];
                let mut qn = vec![0f32; d];
                rms_norm(&key[o..o + d], Some(&pw.norm_key[g.clone()]), c.eps, &mut kn);
                rms_norm(&res[o..o + d], Some(&pw.norm_query[g.clone()]), c.eps, &mut qn);
                let sc = dot(&kn, &qn) * (1.0 / (d as f32).sqrt());
                let sgn = if sc > 0.0 { 1.0 } else if sc < 0.0 { -1.0 } else { 0.0 };
                let gate = sigmoid(sgn * sc.abs().max(1e-6).sqrt());
                for i in 0..d {
                    gated[o + i] = value[ti * d + i] * gate;
                }
                rms_norm(&gated[o..o + d], Some(&pw.norm_conv[g.clone()]), c.eps, &mut normed[o..o + d]);
            }
        }

        // depthwise causal conv dilated by the n-gram size: out[c, t] = sum_k w[c, k] x[c, t - (K-1-k)*dil]
        let (kk, dil) = (p.conv_kernel, p.ngram);
        let hl = (kk - 1) * dil;
        let mut ext = hist.clone();
        ext.extend_from_slice(&normed);
        res.par_chunks_mut(w).enumerate().for_each(|(ti, r)| {
            for ch in 0..w {
                let mut acc = 0f32;
                for j in 0..kk {
                    acc += pw.conv[ch * kk + j] * ext[(ti + hl - (kk - 1 - j) * dil) * w + ch];
                }
                r[ch] += gated[ti * w + ch] + silu(acc);
            }
        });
        *hist = ext[t * w..].to_vec();
    }
}

/// `x_s += 2 sigmoid(inject_s) * out` for every stream s.
fn hc_combine(res: &mut [f32], out: &[f32], inject: &[f32], d: usize, hc: usize) {
    res.par_chunks_mut(hc * d).enumerate().for_each(|(ti, r)| {
        for s in 0..hc {
            let wgt = 2.0 * sigmoid(inject[ti * hc + s]);
            r[s * d..(s + 1) * d].iter_mut().zip(&out[ti * d..(ti + 1) * d]).for_each(|(a, b)| *a += b * wgt);
        }
    });
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
