//! Slow, plain float32 reference of the Inkling 2 Mini text forward pass.
//!
//! It follows HF Transformers' `modeling_inkling2_loop.py` operation by operation, and is what every faster
//! path is tested against. Tokens are processed in chunks: a whole prompt at once, then one token at a time.

pub mod ops;
pub mod qwen4;

use rayon::prelude::*;

use model::{KvConv, Layer, MessageGate, TextConfig, Weights};
use ops::*;

/// Per layer-run state: KV cache (all positions; the reference does not evict) and the four conv histories.
#[derive(Default)]
pub struct RunCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    k_hist: Vec<f32>,
    v_hist: Vec<f32>,
    attn_hist: Vec<f32>,
    mlp_hist: Vec<f32>,
}

pub struct State {
    pub runs: Vec<RunCache>,
    pub pos: usize,
}

/// Values recorded during a forward pass, at the chunk rows listed in `keep`.
#[derive(Default)]
pub struct Trace {
    pub keep: Vec<usize>,
    pub embed: Vec<f32>,
    pub visit_out: Vec<Vec<f32>>,
    /// per visit: `[keep, n_experts]` logits, `[keep, top_k]` expert ids, `[keep, top_k]` weights
    pub router_logits: Vec<Vec<f32>>,
    pub router_idx: Vec<Vec<u32>>,
    pub router_w: Vec<Vec<f32>>,
    pub final_hidden: Vec<f32>,
}

impl Trace {
    pub fn new(keep: Vec<usize>) -> Self {
        Self { keep, ..Default::default() }
    }

    fn rows<T: Copy>(&self, x: &[T], width: usize) -> Vec<T> {
        self.keep.iter().flat_map(|&r| x[r * width..(r + 1) * width].iter().copied()).collect()
    }
}

pub struct Model {
    pub w: Weights,
}

struct Routing {
    logits: Vec<f32>,
    idx: Vec<u32>,
    weights: Vec<f32>,
}

impl Model {
    pub fn new(w: Weights) -> Self {
        Self { w }
    }

    pub fn cfg(&self) -> &TextConfig {
        &self.w.cfg
    }

    pub fn new_state(&self) -> State {
        State { runs: (0..self.cfg().num_runs()).map(|_| RunCache::default()).collect(), pos: 0 }
    }

    /// Runs `tokens` through the model, advancing `state`. Returns softcapped logits (unpadded vocab) for the
    /// chunk rows in `logit_rows`.
    pub fn forward(
        &self,
        state: &mut State,
        tokens: &[u32],
        logit_rows: &[usize],
        trace: Option<&mut Trace>,
    ) -> Vec<Vec<f32>> {
        let emb = self.embed(tokens);
        self.forward_embeds(state, emb, logit_rows, trace)
    }

    /// Normed token embeddings `[T, D]` (the input to the first layer).
    pub fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let d = self.cfg().hidden_size;
        let eps = self.cfg().rms_norm_eps;
        let mut emb = vec![0f32; tokens.len() * d];
        emb.par_chunks_mut(d).zip(tokens.par_iter()).for_each(|(row, &tok)| {
            let mut raw = vec![0f32; d];
            self.w.embed_row(tok as usize, &mut raw);
            rms_norm(&raw, Some(&self.w.embed_norm), eps, row);
        });
        emb
    }

    /// Like `forward`, from layer inputs `[T, D]` (embeddings, with image features spliced in).
    pub fn forward_embeds(
        &self,
        state: &mut State,
        emb: Vec<f32>,
        logit_rows: &[usize],
        mut trace: Option<&mut Trace>,
    ) -> Vec<Vec<f32>> {
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let t = emb.len() / d;
        let pos0 = state.pos;
        if let Some(tr) = trace.as_deref_mut() {
            tr.embed = tr.rows(&emb, d);
        }

        let lc = &cfg.loop_config;
        let mut h = emb;
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut run = 0;

        let mut step = |li: usize,
                        h: &mut Vec<f32>,
                        blocks: &mut Vec<Vec<f32>>,
                        msgs: Option<Vec<Vec<f32>>>,
                        run: &mut usize,
                        trace: &mut Option<&mut Trace>| {
            let layer = &self.w.layers[li];
            let (out, routing) =
                self.layer(layer, h, blocks, msgs.as_deref(), &mut state.runs[*run], pos0, t);
            if let Some(tr) = trace.as_deref_mut() {
                tr.visit_out.push(tr.rows(&out, d));
                let e = cfg.n_routed_experts;
                let k = cfg.num_experts_per_tok;
                tr.router_logits.push(tr.rows(&routing.logits, e));
                tr.router_idx.push(tr.rows(&routing.idx, k));
                tr.router_w.push(tr.rows(&routing.weights, k));
            }
            if layer.boundary {
                blocks.push(std::mem::replace(h, out));
            } else {
                *h = out;
            }
            *run += 1;
        };

        for li in 0..lc.core_start {
            step(li, &mut h, &mut blocks, None, &mut run, &mut trace);
        }
        let (pre_h, pre_blocks) = (h.clone(), blocks.clone());
        for li in lc.core_start..lc.core_end {
            step(li, &mut h, &mut blocks, None, &mut run, &mut trace);
        }
        for _pass in 1..lc.num_passes {
            // the states the previous pass appended, skipping its first, plus its final hidden state
            let mut prev: Vec<&[f32]> = blocks[pre_blocks.len() + 1..].iter().map(Vec::as_slice).collect();
            let prev_h = h.clone();
            prev.push(&prev_h);
            let mut msgs_all = Vec::new();
            for (i, _) in (lc.core_start..lc.core_end).enumerate() {
                let q = &self.w.message_queries[i * 4 * d..(i + 1) * 4 * d];
                msgs_all.push(mix(q, &prev, t, d, 1e-6));
            }
            drop(prev);
            h = pre_h.clone();
            blocks = pre_blocks.clone();
            for (li, msgs) in (lc.core_start..lc.core_end).zip(msgs_all) {
                step(li, &mut h, &mut blocks, Some(msgs), &mut run, &mut trace);
            }
        }
        for li in lc.core_end..cfg.num_hidden_layers {
            step(li, &mut h, &mut blocks, None, &mut run, &mut trace);
        }
        state.pos += t;

        let mut states: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        states.push(&h);
        let fin = mix(&self.w.output_query, &states, t, d, 1e-6).pop().unwrap();
        let fin = rms_norm_rows(&fin, d, Some(&self.w.norm), eps);
        if let Some(tr) = trace.as_deref_mut() {
            tr.final_hidden = tr.rows(&fin, d);
        }
        logit_rows.iter().map(|&r| self.logits(&fin[r * d..(r + 1) * d])).collect()
    }

    /// Output head: `30 * tanh(unembed · x / 30)` over the unpadded vocabulary.
    pub fn logits(&self, x: &[f32]) -> Vec<f32> {
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let cap = cfg.final_logit_softcapping;
        (0..cfg.unpadded_vocab_size)
            .into_par_iter()
            .with_min_len(1024)
            .map_init(
                || vec![0f32; d],
                |row, v| {
                    self.w.unembed_row(v, row);
                    softcap(dot(row, x), cap)
                },
            )
            .collect()
    }

    fn gate(&self, g: &MessageGate, x: &[f32], msg: &[f32], t: usize) -> Vec<f32> {
        let d = self.cfg().hidden_size;
        let r = g.forget.len() / d;
        let mut cat = vec![0f32; t * 2 * d];
        for ti in 0..t {
            let row = &mut cat[ti * 2 * d..(ti + 1) * 2 * d];
            rms_norm(&x[ti * d..(ti + 1) * d], None, 1e-6, &mut row[..d]);
            rms_norm(&msg[ti * d..(ti + 1) * d], None, 1e-6, &mut row[d..]);
        }
        let gh = linear(&cat, t, 2 * d, &g.down, r);
        let f = linear(&gh, t, r, &g.forget, d);
        let m = linear(&gh, t, r, &g.gain, d);
        (0..t * d).map(|i| (1.0 - f[i].tanh()) * x[i] + m[i].tanh() * msg[i]).collect()
    }

    fn layer(
        &self,
        l: &Layer,
        h: &[f32],
        blocks: &[Vec<f32>],
        msgs: Option<&[Vec<f32>]>,
        c: &mut RunCache,
        pos0: usize,
        t: usize,
    ) -> (Vec<f32>, Routing) {
        let cfg = self.cfg();
        let (d, eps) = (cfg.hidden_size, cfg.rms_norm_eps);
        let mut states: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        states.push(h);

        // Attention inputs: attention-residual mix, then message gates (loop passes 2+), then input norms.
        let mixed: Vec<Vec<f32>> =
            if l.attn_queries.is_empty() { vec![h.to_vec()] } else { mix(&l.attn_queries, &states, t, d, 1e-6) };
        let (xq, xk, xv) = if l.sliding {
            let m = &mixed[0];
            let n = &l.input_norms[0];
            match (msgs, &l.gates) {
                (Some(msgs), Some(g)) => (
                    rms_norm_rows(&self.gate(&g[0], m, &msgs[0], t), d, Some(n), eps),
                    rms_norm_rows(&self.gate(&g[1], m, &msgs[1], t), d, Some(n), eps),
                    rms_norm_rows(&self.gate(&g[2], m, &msgs[2], t), d, Some(n), eps),
                ),
                _ => {
                    let x = rms_norm_rows(m, d, Some(n), eps);
                    (x.clone(), x.clone(), x)
                }
            }
        } else {
            let pick = |i: usize| -> Vec<f32> {
                let m = &mixed[i.min(mixed.len() - 1)];
                let g = match (msgs, &l.gates) {
                    (Some(msgs), Some(g)) => self.gate(&g[i], m, &msgs[i], t),
                    _ => m.clone(),
                };
                rms_norm_rows(&g, d, Some(&l.input_norms[i]), eps)
            };
            (pick(0), pick(1), pick(2))
        };

        let a = self.attention(l, &xq, &xk, &xv, c, pos0, t);
        let a = short_conv(&a, t, d, &l.attn_sconv, &mut c.attn_hist);

        let mut local_blocks = states;
        local_blocks.pop();
        let residual: Vec<f32> = if l.boundary {
            local_blocks.push(h);
            a
        } else {
            h.iter().zip(&a).map(|(x, y)| x + y).collect()
        };
        local_blocks.push(&residual);
        let mut m = mix(&l.mlp_query, &local_blocks, t, d, 1e-6).pop().unwrap();
        if let (Some(msgs), Some(g)) = (msgs, &l.gates) {
            m = self.gate(&g[3], &m, &msgs[3], t);
        }
        let x = rms_norm_rows(&m, d, Some(&l.mlp_norm), eps);
        let (moe, routing) = self.moe(l, &x, t);
        let moe = short_conv(&moe, t, d, &l.mlp_sconv, &mut c.mlp_hist);
        (residual.iter().zip(&moe).map(|(r, y)| r + y).collect(), routing)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        l: &Layer,
        xq: &[f32],
        xk: &[f32],
        xv: &[f32],
        c: &mut RunCache,
        pos0: usize,
        t: usize,
    ) -> Vec<f32> {
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let (nh, nkv, hd, dr) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel);
        let kvd = nkv * hd;
        let ext = cfg.rel_extent;
        let full = !l.sliding;

        // Q: projection, learned per-channel scale, L2 clip, and log scaling on full layers.
        let mut q = linear(xq, t, d, &l.wq, nh * hd);
        let mut r = linear(xq, t, d, &l.wr, nh * dr);
        for ti in 0..t {
            let tau = if full { cfg.log_scale(pos0 + ti) } else { 1.0 };
            for h in 0..nh {
                let qh = &mut q[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
                qh.iter_mut().zip(&l.q_clip_scale[h * hd..(h + 1) * hd]).for_each(|(x, s)| *x *= s);
                l2_clip(qh, cfg.qk_l2_clip_threshold);
                qh.iter_mut().for_each(|x| *x *= tau);
                let rh = &mut r[(ti * nh + h) * dr..(ti * nh + h + 1) * dr];
                rh.iter_mut().zip(&l.rel_clip_scale[h * dr..(h + 1) * dr]).for_each(|(x, s)| *x *= s);
                l2_clip(rh, cfg.rel_l2_clip_threshold);
                rh.iter_mut().for_each(|x| *x *= tau);
            }
        }
        let sink = linear(xq, t, d, &l.w_sink, nh);
        let gate = linear(xq, t, d, &l.w_gate, nh * hd);

        // K and V: projection, short conv, then L2 clip (K) or per-head RMS norm (V).
        let conv = |kind: &KvConv, x_in: &[f32], hist: &mut Vec<f32>, w: &[f32]| -> Vec<f32> {
            let s = linear(x_in, t, d, w, kvd);
            match kind {
                KvConv::Static(cw) => short_conv(&s, t, kvd, cw, hist),
                KvConv::Dynamic { static_w, proj } => {
                    let dynw = linear(x_in, t, d, proj, proj.len() / d);
                    dynamic_conv(&s, t, kvd, static_w, &dynw, nkv, hist)
                }
            }
        };
        let mut k = conv(&l.k_conv, xk, &mut c.k_hist, &l.wk);
        let mut v = conv(&l.v_conv, xv, &mut c.v_hist, &l.wv);
        k.chunks_mut(hd).for_each(|kh| l2_clip(kh, cfg.qk_l2_clip_threshold));
        v.chunks_mut(hd).for_each(|vh| {
            let n = vh.to_vec();
            rms_norm(&n, None, cfg.rms_norm_eps, vh);
        });
        c.k.extend_from_slice(&k);
        c.v.extend_from_slice(&v);

        let scale = 1.0 / (hd as f32).sqrt();
        let window = if l.sliding { cfg.sliding_window_size } else { usize::MAX };
        let rep = nh / nkv;
        let (ck, cv) = (&c.k, &c.v);
        let mut out = vec![0f32; t * nh * hd];
        out.par_chunks_mut(hd).enumerate().for_each(|(i, o)| {
            let (ti, h) = (i / nh, i % nh);
            let p = pos0 + ti;
            let kvh = h / rep;
            let qh = &q[i * hd..(i + 1) * hd];
            let rh = &r[i * dr..(i + 1) * dr];
            let lo = if window == usize::MAX { 0 } else { (p + 1).saturating_sub(window) };
            let scores: Vec<f32> = (lo..=p)
                .map(|j| {
                    let kj = &ck[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                    let dist = p - j;
                    let bias = if dist < ext {
                        (0..dr).map(|e| rh[e] * l.rel_proj[e * ext + dist]).sum::<f32>()
                    } else {
                        0.0
                    };
                    dot(qh, kj) * scale + bias
                })
                .collect();
            let s = sink[i];
            let m = scores.iter().copied().fold(s, f32::max);
            let ex: Vec<f32> = scores.iter().map(|x| (x - m).exp()).collect();
            let denom = ex.iter().sum::<f32>() + (s - m).exp();
            for (j, e) in (lo..=p).zip(&ex) {
                let vj = &cv[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                let w = e / denom;
                o.iter_mut().zip(vj).for_each(|(a, b)| *a += w * b);
            }
        });
        for (o, g) in out.iter_mut().zip(&gate) {
            *o *= sigmoid(*g);
        }
        linear(&out, t, nh * hd, &l.wo, d)
    }

    fn moe(&self, l: &Layer, x: &[f32], t: usize) -> (Vec<f32>, Routing) {
        let cfg = self.cfg();
        let (d, ne, k, inter) = (cfg.hidden_size, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.intermediate_size);
        let logits = linear(x, t, d, &l.router, ne);
        let mut idx = vec![0u32; t * k];
        let mut wts = vec![0f32; t * k];
        for ti in 0..t {
            let scores: Vec<f32> = logits[ti * ne..(ti + 1) * ne].iter().map(|&z| sigmoid(z)).collect();
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| (scores[b] + l.router_bias[b]).total_cmp(&(scores[a] + l.router_bias[a])));
            let top = &order[..k];
            let sum: f32 = top.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;
            for (j, &e) in top.iter().enumerate() {
                idx[ti * k + j] = e as u32;
                wts[ti * k + j] = scores[e] / sum * cfg.route_scale;
            }
        }

        let mut out = vec![0f32; t * d];
        let mut w13 = vec![0f32; 2 * inter * d];
        let mut w2 = vec![0f32; d * inter];
        for e in 0..ne {
            let hits: Vec<(usize, f32)> =
                (0..t * k).filter(|&i| idx[i] as usize == e).map(|i| (i / k, wts[i])).collect();
            if hits.is_empty() {
                continue;
            }
            l.experts.dequant_w13(e, &mut w13);
            l.experts.dequant_w2(e, &mut w2);
            let xe: Vec<f32> = hits.iter().flat_map(|&(ti, _)| x[ti * d..(ti + 1) * d].iter().copied()).collect();
            let n = hits.len();
            let gu = linear(&xe, n, d, &w13, 2 * inter);
            let mut act = vec![0f32; n * inter];
            for i in 0..n {
                for j in 0..inter {
                    let g = gu[i * 2 * inter + j];
                    let u = gu[i * 2 * inter + inter + j];
                    act[i * inter + j] =
                        softcap(g, cfg.mlp_gate_softcap) * sigmoid(g) * softcap(u, cfg.mlp_up_softcap);
                }
            }
            let y = linear(&act, n, inter, &w2, d);
            for (i, &(ti, w)) in hits.iter().enumerate() {
                out[ti * d..(ti + 1) * d].iter_mut().zip(&y[i * d..(i + 1) * d]).for_each(|(o, v)| *o += v * w);
            }
        }
        (out, Routing { logits, idx, weights: wts })
    }
}
