//! Qwen4 (`qwen4exp`, e.g. Qwen4-35B-A3B) from a llama.cpp GGUF.
//!
//! The math follows llama.cpp's `src/models/qwen4exp.cpp` (see PLAN-qwen4.md). Matrices stay quantized in the
//! memory map (`gguf::Tensor`, rows of `dims[0]`); norms, conv taps and other small vectors are f32.

use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::ggml::{GgmlType, dequant_row};
use crate::gguf::{Gguf, Tensor};

const ARCH: &str = "qwen4exp";

#[derive(Clone, Debug)]
pub struct Ple {
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    pub eos: u32,
    pub dim: usize,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab: Vec<u64>,
}

impl Ple {
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Table rows for a token given its predecessors (`prev[s-1]` is `s` tokens back; `None` = before the
    /// start). An EOS predecessor, or a missing one, cuts the n-gram: it and everything older read as EOS.
    pub fn rows(&self, tok: u32, prev: &[Option<u32>]) -> Vec<u32> {
        let mut ctx = vec![tok as u64; self.ngram];
        let mut cut = false;
        for s in 1..self.ngram {
            let t = if cut { None } else { prev.get(s - 1).copied().flatten() };
            cut = cut || t.is_none_or(|t| t == self.eos);
            ctx[s] = if cut { self.eos as u64 } else { t.unwrap() as u64 };
        }
        let mut rows = vec![0u32; self.n_heads()];
        for n in 2..=self.ngram {
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.multipliers[j]);
            }
            for g in 0..self.heads_per_ngram {
                let h = (n - 2) * self.heads_per_ngram + g;
                rows[h] = (mixed % self.head_vocab[h] + self.head_offsets[h]) as u32;
            }
        }
        rows
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub conv_kernel: usize,
    /// Delta-net key/value head size.
    pub ssm_state: usize,
    /// Delta-net q/k heads.
    pub ssm_groups: usize,
    /// Delta-net value heads.
    pub ssm_heads: usize,
    pub recurrent: Vec<bool>,
    pub hc: usize,
    pub hc_rank: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    /// Indexer pool size (compress ratio) of the full-attention layers.
    pub kpool: usize,
    pub ple: Option<Ple>,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        ensure!(g.str("general.architecture")? == ARCH, "not a {ARCH} model");
        let k = |s: &str| g.usize(&format!("{ARCH}.{s}"));
        let n_layer = k("block_count")? - k("nextn_predict_layers").unwrap_or(0);
        let recurrent = g
            .arr(&format!("{ARCH}.attention.recurrent_layers"))?
            .iter()
            .take(n_layer)
            .map(|v| matches!(v, crate::gguf::Value::Bool(true)))
            .collect();
        let ratios = g.u64s(&format!("{ARCH}.attention.compress_ratios"))?;
        let kpool = ratios.iter().copied().find(|&r| r > 0).unwrap_or(0) as usize;
        ensure!(ratios.iter().all(|&r| r == 0 || r as usize == kpool), "QSA layers must share one compress ratio");
        let ple = match g.u64s(&format!("{ARCH}.ple.layers")) {
            Ok(layers) if !layers.is_empty() => {
                ensure!(layers.len() == 1, "only one PLE layer is supported");
                Some(Ple {
                    layer: layers[0] as usize,
                    ngram: k("ple.ngram_size")?,
                    heads_per_ngram: k("ple.heads_per_ngram")?,
                    conv_kernel: k("ple.conv_kernel")?,
                    eos: k("ple.eos_token_id")? as u32,
                    dim: k("embedding_length_per_layer_input")?,
                    multipliers: g.u64s(&format!("{ARCH}.ple.layer_multipliers"))?,
                    head_offsets: g.u64s(&format!("{ARCH}.ple.head_offsets"))?,
                    head_vocab: g.u64s(&format!("{ARCH}.ple.head_vocab_sizes"))?,
                })
            }
            _ => None,
        };
        let c = Self {
            n_embd: k("embedding_length")?,
            n_layer,
            n_vocab: g.arr("tokenizer.ggml.tokens")?.len(),
            n_head: k("attention.head_count")?,
            n_head_kv: k("attention.head_count_kv")?,
            head_dim: k("attention.key_length")?,
            n_rot: k("rope.dimension_count")?,
            rope_base: g.f32(&format!("{ARCH}.rope.freq_base"))?,
            eps: g.f32(&format!("{ARCH}.attention.layer_norm_rms_epsilon"))?,
            n_expert: k("expert_count")?,
            n_expert_used: k("expert_used_count")?,
            n_ff_exp: k("expert_feed_forward_length")?,
            n_ff_shexp: k("expert_shared_feed_forward_length")?,
            conv_kernel: k("ssm.conv_kernel")?,
            ssm_state: k("ssm.state_size")?,
            ssm_groups: k("ssm.group_count")?,
            ssm_heads: k("ssm.time_step_rank")?,
            recurrent,
            hc: k("hyper_connection.count")?,
            hc_rank: k("hyper_connection.low_rank")?,
            idx_heads: k("attention.indexer.head_count")?,
            idx_dim: k("attention.indexer.key_length")?,
            // QWEN4_IDX_TOP_K: a smaller budget, to test QSA selection on short sequences
            idx_top_k: match std::env::var("QWEN4_IDX_TOP_K") {
                Ok(v) => v.parse()?,
                Err(_) => k("attention.indexer.top_k")?,
            },
            kpool,
            ple,
        };
        ensure!(c.head_dim == k("attention.value_length")?, "K and V head sizes differ");
        ensure!(c.ssm_heads % c.ssm_groups == 0, "value heads must be a multiple of key heads");
        Ok(c)
    }

    /// Delta-net conv channels: q, k (groups x state) and v (heads x state).
    pub fn ssm_conv_dim(&self) -> usize {
        (2 * self.ssm_groups + self.ssm_heads) * self.ssm_state
    }

    pub fn ssm_inner(&self) -> usize {
        self.ssm_heads * self.ssm_state
    }
}

/// A hyper-connection mixer: grouped RMS norm gammas `[hc, n_embd]`, the low-rank down projection with the
/// `hc` inject rows appended (`[rank + hc, hc*n_embd]`; no inject rows for the output head), and up.
pub struct Hc {
    pub norm: Vec<f32>,
    pub down: Tensor,
    pub up: Tensor,
}

pub enum Mixer {
    /// Gated delta net.
    Linear {
        /// `[q | k | v | z]` rows.
        qkvz: Tensor,
        /// `[beta | alpha]` rows.
        beta_alpha: Tensor,
        /// `[channels, kernel]`: tap `kernel-1` weights the current token.
        conv: Vec<f32>,
        dt_bias: Vec<f32>,
        /// `-exp(A_log)` per value head.
        a: Vec<f32>,
        norm: Vec<f32>,
        out: Tensor,
    },
    /// Gated GQA attention with the QSA indexer.
    Attn {
        /// Per head: `head_dim` query rows, then `head_dim` gate rows.
        q: Tensor,
        k: Tensor,
        v: Tensor,
        o: Tensor,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        idx_q: Tensor,
        idx_k: Tensor,
        idx_q_norm: Vec<f32>,
        idx_k_norm: Vec<f32>,
    },
}

pub struct PleWeights {
    pub key: Tensor,
    pub value: Tensor,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `[hc*n_embd, kernel]`: tap `kernel-1` weights the current token.
    pub conv: Vec<f32>,
}

pub struct Layer {
    pub attn_hc: Hc,
    pub ffn_hc: Hc,
    pub mixer: Mixer,
    pub ple: Option<PleWeights>,
    /// `[n_expert, n_embd]`
    pub router: Vec<f32>,
    /// `[n_expert * n_ff_exp, n_embd]`
    pub gate_exps: Tensor,
    pub up_exps: Tensor,
    /// `[n_expert * n_embd, n_ff_exp]`
    pub down_exps: Tensor,
    pub sh_gate_inp: Vec<f32>,
    pub sh_gate: Tensor,
    pub sh_up: Tensor,
    pub sh_down: Tensor,
}

/// The multi-token-prediction block (`blk.{n_layer}`, an attention layer): its row at position p takes the
/// embedding of token p and the trunk's residual streams h at p - 1 (zero at p = 0); stream s starts as
/// `eh_proj [rms(e) enorm | rms(h_s) hnorm_s]`. After the layer, its own output mixer and the shared `output`
/// give logits for token p + 1.
pub struct Mtp {
    pub layer: Layer,
    /// `[n_embd, 2 n_embd]`
    pub eh_proj: Tensor,
    pub enorm: Vec<f32>,
    /// `[hc, n_embd]`
    pub hnorm: Vec<f32>,
    pub head_hc: Hc,
}

pub struct Weights {
    pub cfg: Config,
    pub gguf: Gguf,
    pub tok_embd: Tensor,
    pub output: Tensor,
    pub head_hc: Hc,
    pub ple_table: Option<Tensor>,
    pub layers: Vec<Layer>,
    pub mtp: Option<Mtp>,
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

/// Row `r` of a matrix as f32.
pub fn row(t: &Tensor, r: usize, out: &mut [f32]) {
    let rb = t.ty.row_bytes(t.cols());
    dequant_row(t.ty, &t.data[r * rb..(r + 1) * rb], out);
}

impl Weights {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let g = Gguf::open(path)?;
        let cfg = Config::from_gguf(&g)?;
        let layers = (0..cfg.n_layer).map(|i| load_layer(&g, &cfg, i).with_context(|| format!("layer {i}"))).collect::<Result<_>>()?;
        let t = |n: &str| g.get(n).cloned();
        let n = cfg.n_layer;
        let mtp = if g.has(&format!("blk.{n}.nextn.eh_proj.weight")) {
            let m = |s: &str| t(&format!("blk.{n}.nextn.{s}.weight"));
            Some(Mtp {
                layer: load_layer(&g, &cfg, n).context("MTP layer")?,
                eh_proj: m("eh_proj")?,
                enorm: to_f32(&m("enorm")?),
                hnorm: to_f32(&m("hnorm")?),
                head_hc: Hc { norm: to_f32(&m("hc_head_norm")?), down: m("hc_head_down")?, up: m("hc_head_up")? },
            })
        } else {
            None
        };
        Ok(Self {
            mtp,
            tok_embd: t("token_embd.weight")?,
            output: t("output.weight").or_else(|_| t("token_embd.weight"))?,
            head_hc: Hc {
                norm: to_f32(g.get("output_hc_norm.weight")?),
                down: t("output_hc_down.weight")?,
                up: t("output_hc_up.weight")?,
            },
            ple_table: if cfg.ple.is_some() {
                let t = t("per_layer_token_embd.weight")?;
                crate::gguf::Gguf::advise_random(t.data);
                Some(t)
            } else {
                None
            },
            layers,
            cfg,
            gguf: g,
        })
    }
}

fn load_layer(g: &Gguf, c: &Config, i: usize) -> Result<Layer> {
    let t = |n: &str| g.get(&format!("blk.{i}.{n}")).cloned();
    let v = |n: &str| t(n).map(|t| to_f32(&t));
    let hc = |w: &str| -> Result<Hc> {
        let down = t(&format!("hc_{w}_down_inject.weight")).context("only merged down|inject HC weights are supported")?;
        ensure!(down.rows() == c.hc_rank + c.hc && down.cols() == c.hc * c.n_embd, "hc_{w}_down_inject shape");
        Ok(Hc { norm: v(&format!("hc_{w}_norm.weight"))?, down, up: t(&format!("hc_{w}_up.weight"))? })
    };
    let mixer = if c.recurrent.get(i) == Some(&true) {
        let qkvz = t("attn_qkv_gate.weight").context("only the merged qkv|gate weight is supported")?;
        ensure!(qkvz.rows() == c.ssm_conv_dim() + c.ssm_inner(), "attn_qkv_gate shape");
        let beta_alpha = t("ssm_beta_alpha.weight").context("only the merged beta|alpha weight is supported")?;
        let conv = v("ssm_conv1d.weight")?;
        ensure!(conv.len() == c.ssm_conv_dim() * c.conv_kernel, "ssm_conv1d shape");
        Mixer::Linear {
            qkvz,
            beta_alpha,
            conv,
            dt_bias: v("ssm_dt.bias")?,
            a: v("ssm_a")?,
            norm: v("ssm_norm.weight")?,
            out: t("ssm_out.weight")?,
        }
    } else {
        let q = t("attn_q.weight")?;
        ensure!(q.rows() == 2 * c.n_head * c.head_dim, "attn_q holds q and gate");
        Mixer::Attn {
            q,
            k: t("attn_k.weight")?,
            v: t("attn_v.weight")?,
            o: t("attn_output.weight")?,
            q_norm: v("attn_q_norm.weight")?,
            k_norm: v("attn_k_norm.weight")?,
            idx_q: t("indexer.q_proj.weight")?,
            idx_k: t("indexer.k_proj.weight")?,
            idx_q_norm: v("indexer.q_norm.weight")?,
            idx_k_norm: v("indexer.k_norm.weight")?,
        }
    };
    let ple = match &c.ple {
        Some(p) if p.layer == i => {
            let conv = t("ple_conv1d.weight")?;
            ensure!(matches!(conv.ty, GgmlType::F16 | GgmlType::BF16 | GgmlType::F32), "ple_conv1d type");
            Some(PleWeights {
                key: t("ple_key.weight")?,
                value: t("ple_value.weight")?,
                norm_key: v("ple_norm_key.weight")?,
                norm_query: v("ple_norm_query.weight")?,
                norm_conv: v("ple_norm_conv.weight")?,
                conv: to_f32(&conv),
            })
        }
        _ => None,
    };
    Ok(Layer {
        attn_hc: hc("attn")?,
        ffn_hc: hc("ffn")?,
        mixer,
        ple,
        router: v("ffn_gate_inp.weight")?,
        gate_exps: t("ffn_gate_exps.weight")?,
        up_exps: t("ffn_up_exps.weight")?,
        down_exps: t("ffn_down_exps.weight")?,
        sh_gate_inp: v("ffn_gate_inp_shexp.weight")?,
        sh_gate: t("ffn_gate_shexp.weight")?,
        sh_up: t("ffn_up_shexp.weight")?,
        sh_down: t("ffn_down_shexp.weight")?,
    })
}
