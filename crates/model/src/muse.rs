//! Muse Glimmer 1.5 (`muse-glimmer`, e.g. Muse-Glimmer-1.5-30B) from a llama.cpp GGUF.
//!
//! A dense causal transformer: gated GQA with 3 local sliding-window layers followed by 1 global (NoPE) layer,
//! centered RMS norms, SwiGLU FFN, embedding RMS norm, and scaled + tanh-softcapped output logits. Matrices stay
//! quantized in the memory map; norms are f32.

use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::ggml::{GgmlType, to_f32};
use crate::gguf::{Gguf, Tensor};

const ARCH: &str = "muse-glimmer";
/// post-attention / post-FFN norm epsilon (fixed by the architecture; not in the GGUF metadata)
pub const POST_NORM_EPS: f32 = 1e-8;

#[derive(Clone, Debug)]
pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub n_ff: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub sliding_window: usize,
    /// One per layer: true = local sliding-window attention with RoPE, false = global attention without RoPE.
    pub local: Vec<bool>,
    pub logit_scale: f32,
    pub softcap: f32,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        ensure!(g.str("general.architecture")? == ARCH, "not a {ARCH} model");
        let k = |s: &str| g.usize(&format!("{ARCH}.{s}"));
        let n_layer = k("block_count")?;
        let local: Vec<bool> = g
            .arr(&format!("{ARCH}.attention.sliding_window_pattern"))?
            .iter()
            .map(|v| match v {
                crate::gguf::Value::Bool(b) => Ok(*b),
                crate::gguf::Value::Int(i) => Ok(*i != 0),
                _ => anyhow::bail!("sliding_window_pattern: not a boolean"),
            })
            .collect::<Result<_>>()?;
        ensure!(local.len() == n_layer, "sliding_window_pattern length");
        let c = Self {
            n_embd: k("embedding_length")?,
            n_layer,
            n_vocab: g.arr("tokenizer.ggml.tokens")?.len(),
            n_head: k("attention.head_count")?,
            n_head_kv: k("attention.head_count_kv")?,
            head_dim: k("attention.key_length")?,
            n_rot: k("rope.dimension_count")?,
            n_ff: k("feed_forward_length")?,
            rope_base: g.f32(&format!("{ARCH}.rope.freq_base"))?,
            eps: g.f32(&format!("{ARCH}.attention.layer_norm_rms_epsilon"))?,
            sliding_window: k("attention.sliding_window")?,
            local,
            logit_scale: g.f32(&format!("{ARCH}.logit_scale"))?,
            softcap: g.f32(&format!("{ARCH}.final_logit_softcapping"))?,
        };
        ensure!(c.head_dim == k("attention.value_length")?, "K and V head sizes differ");
        ensure!(c.n_head % c.n_head_kv == 0, "Q heads must be a multiple of KV heads");
        ensure!(c.n_rot <= c.head_dim && c.n_rot % 2 == 0, "bad rope dimension");
        Ok(c)
    }

    pub fn n_ff_padded(&self) -> usize {
        self.n_ff
    }

    pub fn kv_group(&self) -> usize {
        self.n_head / self.n_head_kv
    }
}

pub struct Layer {
    /// `[n_embd]` centered RMS norm weights (already shifted by +1 in the GGUF).
    pub attn_norm: Vec<f32>,
    pub attn_post_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_post_norm: Vec<f32>,
    /// `[n_embd, n_head * head_dim]`, q rows in GGUF interleaved (NORM) RoPE order.
    pub attn_q: Tensor,
    /// `[n_embd, n_head_kv * head_dim]`
    pub attn_k: Tensor,
    pub attn_v: Tensor,
    /// `[n_embd, n_head * head_dim]`
    pub attn_gate: Tensor,
    /// `[n_head * head_dim, n_embd]`
    pub attn_o: Tensor,
    /// `[head_dim]`: q_norm carries qk_scale_factor, k_norm is ones.
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Vec<f32>,
    /// `[n_embd, n_ff]`
    pub ffn_gate: Tensor,
    pub ffn_up: Tensor,
    /// `[n_ff, n_embd]`
    pub ffn_down: Tensor,
}

pub struct Weights {
    pub cfg: Config,
    pub gguf: Gguf,
    pub tok_embd: Tensor,
    pub output: Tensor,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Layer>,
}

impl Weights {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let g = Gguf::open(path)?;
        let cfg = Config::from_gguf(&g)?;
        let t = |n: &str| g.get(n).cloned();
        let f = |n: &str| -> Result<Vec<f32>> {
            let t = g.get(n).with_context(|| format!("tensor {n} not found"))?;
            ensure!(matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16), "{n}: expected a float vector");
            Ok(to_f32(t))
        };
        let layers = (0..cfg.n_layer)
            .map(|i| -> Result<Layer> {
                let w = |s: &str| format!("blk.{i}.{s}");
                Ok(Layer {
                    attn_norm: f(&w("attn_norm.weight"))?,
                    attn_post_norm: f(&w("post_attention_norm.weight"))?,
                    ffn_norm: f(&w("ffn_norm.weight"))?,
                    ffn_post_norm: f(&w("post_ffw_norm.weight"))?,
                    attn_q: t(&w("attn_q.weight"))?,
                    attn_k: t(&w("attn_k.weight"))?,
                    attn_v: t(&w("attn_v.weight"))?,
                    attn_gate: t(&w("attn_gate.weight"))?,
                    attn_o: t(&w("attn_output.weight"))?,
                    attn_q_norm: f(&w("attn_q_norm.weight"))?,
                    attn_k_norm: f(&w("attn_k_norm.weight"))?,
                    ffn_gate: t(&w("ffn_gate.weight"))?,
                    ffn_up: t(&w("ffn_up.weight"))?,
                    ffn_down: t(&w("ffn_down.weight"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let w = Self {
            tok_embd: t("token_embd.weight")?,
            output: t("output.weight").or_else(|_| t("token_embd.weight"))?,
            output_norm: f("output_norm.weight")?,
            layers,
            cfg,
            gguf: g,
        };
        w.validate()?;
        Ok(w)
    }

    fn validate(&self) -> Result<()> {
        let c = &self.cfg;
        let (d, hq, hkv, hd, ff) = (c.n_embd, c.n_head * c.head_dim, c.n_head_kv * c.head_dim, c.head_dim, c.n_ff);
        let shape = |t: &Tensor, cols: usize, rows: usize, name: &str| -> Result<()> {
            ensure!(t.cols() == cols && t.rows() == rows, "{name}: shape [{cols}, {rows}], got [{}, {}]", t.cols(), t.rows());
            Ok(())
        };
        shape(&self.tok_embd, d, c.n_vocab, "token_embd")?;
        shape(&self.output, d, c.n_vocab, "output")?;
        ensure!(self.output_norm.len() == d, "output_norm length");
        for (i, l) in self.layers.iter().enumerate() {
            shape(&l.attn_q, d, hq, &format!("layer {i} attn_q"))?;
            shape(&l.attn_k, d, hkv, &format!("layer {i} attn_k"))?;
            shape(&l.attn_v, d, hkv, &format!("layer {i} attn_v"))?;
            shape(&l.attn_gate, d, hq, &format!("layer {i} attn_gate"))?;
            shape(&l.attn_o, hq, d, &format!("layer {i} attn_output"))?;
            shape(&l.ffn_gate, d, ff, &format!("layer {i} ffn_gate"))?;
            shape(&l.ffn_up, d, ff, &format!("layer {i} ffn_up"))?;
            shape(&l.ffn_down, ff, d, &format!("layer {i} ffn_down"))?;
            for (n, v, len) in [
                ("attn_norm", &l.attn_norm, d),
                ("post_attention_norm", &l.attn_post_norm, d),
                ("ffn_norm", &l.ffn_norm, d),
                ("post_ffw_norm", &l.ffn_post_norm, d),
                ("attn_q_norm", &l.attn_q_norm, hd),
                ("attn_k_norm", &l.attn_k_norm, hd),
            ] {
                ensure!(v.len() == len, "layer {i} {n}: expected {len} values, got {}", v.len());
            }
        }
        Ok(())
    }
}

pub struct DraftLayer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub ffn_gate: Tensor,
    pub ffn_up: Tensor,
    pub ffn_down: Tensor,
    /// The dynamic convolutions around attention and the FFN: `[side][tap][n_embd]`, and the projection that makes
    /// `[side][tap][n_embd / 16]` more per token.
    pub conv: [(Vec<f32>, Tensor); 2],
}

/// Muse Glimmer's DFlash-2 drafter: from the target's residuals at `taps` it proposes a block of 15 tokens at once,
/// 16 candidates each, with low-rank scores that link neighbouring positions. It shares the target's embeddings and head.
pub struct Drafter {
    pub gguf: Gguf,
    /// The target layers whose input residuals it reads.
    pub taps: Vec<usize>,
    pub mask: u32,
    pub eps: f32,
    pub rope_base: f32,
    /// `[5 n_embd, n_embd]`: the tapped residuals to the drafter's context features, normed by `ctx_norm`.
    pub fc: Tensor,
    pub ctx_norm: Vec<f32>,
    pub layers: Vec<DraftLayer>,
    pub output_norm: Vec<f32>,
    pub sel_hidden: Tensor,
    pub sel_prev: Tensor,
    pub sel_next: Tensor,
}

impl Drafter {
    pub fn load(path: impl AsRef<Path>, c: &Config) -> Result<Self> {
        let g = Gguf::open(path)?;
        ensure!(g.str("general.architecture")? == "dflash", "not a DFlash drafter");
        for (k, want) in [
            ("block_count", 5), ("embedding_length", c.n_embd), ("feed_forward_length", c.n_ff), ("attention.head_count", 32),
            ("attention.head_count_kv", 8), ("attention.key_length", 128), ("attention.sliding_window", 2048), ("block_size", 16),
            ("conv_kernel_size", 2), ("conv_group_size", 16), ("selector_rank", 256), ("selector_top_k", 16),
        ] {
            let v = g.usize(&format!("dflash.{k}"))?;
            ensure!(v == want, "drafter {k} is {v}, expected {want}");
        }
        let t = |n: &str| g.get(n).cloned();
        let f = |n: &str| Ok::<_, anyhow::Error>(to_f32(g.get(n)?));
        let layers = (0..5).map(|i| {
            let w = |s: &str| format!("blk.{i}.{s}");
            Ok(DraftLayer {
                attn_norm: f(&w("attn_norm.weight"))?,
                ffn_norm: f(&w("ffn_norm.weight"))?,
                q_norm: f(&w("attn_q_norm.weight"))?,
                k_norm: f(&w("attn_k_norm.weight"))?,
                q: t(&w("attn_q.weight"))?,
                k: t(&w("attn_k.weight"))?,
                v: t(&w("attn_v.weight"))?,
                o: t(&w("attn_output.weight"))?,
                ffn_gate: t(&w("ffn_gate.weight"))?,
                ffn_up: t(&w("ffn_up.weight"))?,
                ffn_down: t(&w("ffn_down.weight"))?,
                conv: [
                    (f(&w("attn_conv_base"))?, t(&w("attn_conv_proj.weight"))?),
                    (f(&w("ffn_conv_base"))?, t(&w("ffn_conv_proj.weight"))?),
                ],
            })
        }).collect::<Result<Vec<_>>>()?;
        let d = Self {
            taps: g.u64s("dflash.target_layers")?.iter().map(|&l| l as usize).collect(),
            mask: g.u64("tokenizer.ggml.mask_token_id")? as u32,
            eps: g.f32("dflash.attention.layer_norm_rms_epsilon")?,
            rope_base: g.f32("dflash.rope.freq_base")?,
            fc: t("fc.weight")?,
            ctx_norm: f("enc.output_norm.weight")?,
            layers,
            output_norm: f("output_norm.weight")?,
            sel_hidden: t("selector_hidden.weight")?,
            sel_prev: t("selector_predecessor.weight")?,
            sel_next: t("selector_successor.weight")?,
            gguf: g,
        };
        ensure!(d.taps.len() == 5 && d.taps.iter().all(|&l| l > 0 && l < c.n_layer), "drafter taps {:?}", d.taps);
        ensure!(d.fc.cols() == 5 * c.n_embd && d.sel_prev.rows() == c.n_vocab && d.sel_next.rows() == c.n_vocab, "drafter shapes");
        Ok(d)
    }
}
