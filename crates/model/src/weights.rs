//! The Inkling 2 Mini weights, read straight from the original checkpoint.
//!
//! Dense weights are converted to f32 on load (about 1.7 GiB). Expert weights stay in their checkpoint
//! formats inside the memory map and are dequantized on use. The token embedding and the output head stay
//! bf16 in the map.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use crate::config::{Config, TextConfig};
use crate::quant::{bf16_to_f32, dequant_mxfp8_row, dequant_nvfp4_row};
use crate::safetensors::{Dtype, SafeTensors};

pub const CHECKPOINT: &str = "model-00001-of-00001.safetensors";

/// A short causal convolution on K or V: static per-channel taps, or (full-attention layers) static taps plus
/// per-token taps projected from the layer input, shared by each KV head.
pub enum KvConv {
    /// `[channels, 4]`, conv1d layout: tap 3 weights the current token.
    Static(Vec<f32>),
    /// `static_w [4, channels]` (tap index = backward distance), `proj [kv_heads * 4, hidden]`.
    Dynamic { static_w: Vec<f32>, proj: Vec<f32> },
}

/// One loop controller ("message gate").
pub struct MessageGate {
    /// `[rank, 2 * hidden]`
    pub down: Vec<f32>,
    /// `[hidden, rank]`
    pub forget: Vec<f32>,
    /// `[hidden, rank]`
    pub gain: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFormat {
    Nvfp4,
    Mxfp8,
}

/// The 128 experts of one layer, in checkpoint format. `w13` rows alternate gate/up.
pub struct Experts {
    pub format: ExpertFormat,
    pub n_experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub w13: &'static [u8],
    pub w13_scale: &'static [u8],
    pub w2: &'static [u8],
    pub w2_scale: &'static [u8],
    /// NVFP4 per-expert factor `amax / outer_scale_denominator` (empty for MXFP8).
    pub w13_factor: Vec<f32>,
    pub w2_factor: Vec<f32>,
}

impl Experts {
    fn row_bytes(&self, k: usize) -> (usize, usize) {
        match self.format {
            ExpertFormat::Nvfp4 => (k / 2, k / 16),
            ExpertFormat::Mxfp8 => (k, k / 32),
        }
    }

    fn dequant_row(&self, w: &[u8], s: &[u8], factor: f32, out: &mut [f32]) {
        match self.format {
            ExpertFormat::Nvfp4 => dequant_nvfp4_row(w, s, factor, out),
            ExpertFormat::Mxfp8 => dequant_mxfp8_row(w, s, out),
        }
    }

    /// Dequantizes `w13` of expert `e` into `out [2 * inter, hidden]`, as `[gate; up]`.
    pub fn dequant_w13(&self, e: usize, out: &mut [f32]) {
        let (k, rows) = (self.hidden, 2 * self.inter);
        assert_eq!(out.len(), rows * k);
        let (wb, sb) = self.row_bytes(k);
        let w = &self.w13[e * rows * wb..(e + 1) * rows * wb];
        let s = &self.w13_scale[e * rows * sb..(e + 1) * rows * sb];
        let f = self.w13_factor.get(e).copied().unwrap_or(1.0);
        let inter = self.inter;
        out.par_chunks_mut(k).enumerate().for_each(|(r, o)| {
            // output row r: gate rows first, then up rows; checkpoint row 2i is gate i, 2i+1 is up i
            let src = if r < inter { 2 * r } else { 2 * (r - inter) + 1 };
            self.dequant_row(&w[src * wb..(src + 1) * wb], &s[src * sb..(src + 1) * sb], f, o);
        });
    }

    /// Dequantizes `w2` (down) of expert `e` into `out [hidden, inter]`.
    pub fn dequant_w2(&self, e: usize, out: &mut [f32]) {
        let (k, rows) = (self.inter, self.hidden);
        assert_eq!(out.len(), rows * k);
        let (wb, sb) = self.row_bytes(k);
        let w = &self.w2[e * rows * wb..(e + 1) * rows * wb];
        let s = &self.w2_scale[e * rows * sb..(e + 1) * rows * sb];
        let f = self.w2_factor.get(e).copied().unwrap_or(1.0);
        out.par_chunks_mut(k).enumerate().for_each(|(r, o)| {
            self.dequant_row(&w[r * wb..(r + 1) * wb], &s[r * sb..(r + 1) * sb], f, o);
        });
    }
}

pub struct Layer {
    pub index: usize,
    pub sliding: bool,
    pub is_loop: bool,
    pub boundary: bool,
    /// Attention-residual queries for the attention input: none (layer 0), 1 (sliding) or 3 (full: Q, K, V).
    pub attn_queries: Vec<f32>,
    pub mlp_query: Vec<f32>,
    /// Sliding layers: one input norm. Full layers: Q, K and V input norms.
    pub input_norms: Vec<Vec<f32>>,
    pub mlp_norm: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wr: Vec<f32>,
    pub w_sink: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub wo: Vec<f32>,
    pub q_clip_scale: Vec<f32>,
    pub rel_clip_scale: Vec<f32>,
    /// `[d_rel, rel_extent]`
    pub rel_proj: Vec<f32>,
    pub k_conv: KvConv,
    pub v_conv: KvConv,
    /// `[hidden, 4]`
    pub attn_sconv: Vec<f32>,
    pub mlp_sconv: Vec<f32>,
    /// `[n_experts, hidden]`
    pub router: Vec<f32>,
    pub router_bias: Vec<f32>,
    /// Loop layers: message gates for Q, K, V and the MLP input.
    pub gates: Option<[MessageGate; 4]>,
    pub experts: Experts,
}

pub struct Weights {
    pub cfg: TextConfig,
    /// `[vocab, hidden]` bf16
    pub embed: &'static [u8],
    pub embed_norm: Vec<f32>,
    pub layers: Vec<Layer>,
    pub norm: Vec<f32>,
    pub output_query: Vec<f32>,
    /// `[num_loop_layers, 4, hidden]`: Q, K, V, MLP message queries of each loop layer.
    pub message_queries: Vec<f32>,
    /// `[vocab, hidden]` bf16 (padded rows past `unpadded_vocab_size` are unused)
    pub unembed: &'static [u8],
}

impl Weights {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let cfg = Config::load(dir)?.text_config;
        let st = SafeTensors::open(dir.join(CHECKPOINT))?;
        let d = cfg.hidden_size;
        let p = "model.llm.";

        let embed = st.get(&format!("{p}embed.weight"))?;
        ensure!(embed.dtype == Dtype::BF16 && embed.shape == [cfg.vocab_size, d], "embed.weight");
        let unembed = st.get(&format!("{p}unembed.weight"))?;
        ensure!(unembed.dtype == Dtype::BF16 && unembed.shape == [cfg.vocab_size, d], "unembed.weight");

        let nl = cfg.num_loop_layers();
        let mq = st.f32(&format!("{p}middle_cycle_cross_pass_queries"), &[2 * nl, d])?;
        let mkv = st.f32(&format!("{p}middle_cycle_cross_pass_kv_queries"), &[2 * nl, d])?;
        let mut message_queries = Vec::with_capacity(nl * 4 * d);
        for l in 0..nl {
            // checkpoint: queries = [q, mlp] per loop layer, kv_queries = [k, v]
            message_queries.extend_from_slice(&mq[2 * l * d..(2 * l + 1) * d]);
            message_queries.extend_from_slice(&mkv[2 * l * d..(2 * l + 2) * d]);
            message_queries.extend_from_slice(&mq[(2 * l + 1) * d..(2 * l + 2) * d]);
        }

        let layers = (0..cfg.num_hidden_layers)
            .map(|i| load_layer(&st, &cfg, i).with_context(|| format!("layer {i}")))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            embed: embed.data,
            embed_norm: st.f32(&format!("{p}embed_norm.weight"), &[d])?,
            layers,
            norm: st.f32(&format!("{p}norm.weight"), &[d])?,
            output_query: st.f32(&format!("{p}attn_res.output_query"), &[d])?,
            message_queries,
            unembed: unembed.data,
            cfg,
        })
    }

    pub fn embed_row(&self, tok: usize, out: &mut [f32]) {
        bf16_row(self.embed, tok, out);
    }

    pub fn unembed_row(&self, tok: usize, out: &mut [f32]) {
        bf16_row(self.unembed, tok, out);
    }
}

fn bf16_row(m: &[u8], row: usize, out: &mut [f32]) {
    let n = out.len();
    let b = &m[row * n * 2..(row + 1) * n * 2];
    for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) {
        *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
    }
}

fn load_layer(st: &SafeTensors, cfg: &TextConfig, i: usize) -> Result<Layer> {
    let d = cfg.hidden_size;
    let hd = cfg.head_dim;
    let (nh, nkv) = (cfg.num_attention_heads, cfg.num_key_value_heads);
    let sliding = cfg.is_sliding(i);
    let is_loop = cfg.is_loop(i);
    let p = format!("model.llm.layers.{i}.");
    let f = |name: &str, shape: &[usize]| st.f32(&format!("{p}{name}"), shape);

    let attn_queries = if i == 0 {
        Vec::new()
    } else {
        let name = format!("model.llm.attn_res.attn_queries.{}", i - 1);
        let t = st.get(&name)?;
        let n = if sliding { 1 } else { 3 };
        ensure!(t.numel() == n * d, "{name}: shape {:?}", t.shape);
        t.to_f32()
    };
    let input_norms = if sliding {
        vec![f("attn_norm.weight", &[d])?]
    } else {
        vec![f("q_input_norm.weight", &[d])?, f("k_input_norm.weight", &[d])?, f("v_input_norm.weight", &[d])?]
    };
    let kv = nkv * hd;
    let conv = |which: &str| -> Result<KvConv> {
        Ok(if sliding {
            KvConv::Static(f(&format!("attn.{which}_sconv.weight"), &[kv, 1, cfg.sconv_kernel_size])?)
        } else {
            KvConv::Dynamic {
                static_w: f(&format!("attn.{which}_sconv.static_w"), &[cfg.sconv_kernel_size, kv])?,
                proj: f(&format!("attn.{which}_sconv.weight_proj"), &[nkv * cfg.sconv_kernel_size, d])?,
            }
        })
    };
    let gates = if is_loop {
        let r = cfg.loop_config.gate_rank;
        let g = |n: &str| -> Result<MessageGate> {
            Ok(MessageGate {
                down: f(&format!("controllers.{n}.down_weight"), &[r, 2 * d])?,
                forget: f(&format!("controllers.{n}.forget_weight"), &[d, r])?,
                gain: f(&format!("controllers.{n}.gain_weight"), &[d, r])?,
            })
        };
        Some([g("attn")?, g("k")?, g("v")?, g("mlp")?])
    } else {
        None
    };

    Ok(Layer {
        index: i,
        sliding,
        is_loop,
        boundary: cfg.is_block_boundary(i),
        attn_queries,
        mlp_query: st.f32(&format!("model.llm.attn_res.mlp_queries.{i}"), &[d])?,
        input_norms,
        mlp_norm: f("mlp_norm.weight", &[d])?,
        wq: f("attn.wq_du.weight", &[nh * hd, d])?,
        wk: f("attn.wk_dv.weight", &[kv, d])?,
        wv: f("attn.wv_dv.weight", &[kv, d])?,
        wr: f("attn.wr_du.weight", &[nh * cfg.d_rel, d])?,
        w_sink: f("attn.attn_sink_proj.weight", &[nh, d])?,
        w_gate: f("attn.gate_attn.weight", &[nh * hd, d])?,
        wo: f("attn.wo_ud.weight", &[d, nh * hd])?,
        q_clip_scale: f("attn.q_l2_clip.scale", &[nh, hd])?,
        rel_clip_scale: f("attn.rel_l2_clip.scale", &[nh, cfg.d_rel])?,
        rel_proj: f("attn.rel_logits_proj.proj", &[cfg.d_rel, cfg.rel_extent])?,
        k_conv: conv("k")?,
        v_conv: conv("v")?,
        attn_sconv: f("attn_sconv.weight", &[d, 1, cfg.sconv_kernel_size])?,
        mlp_sconv: f("mlp_sconv.weight", &[d, 1, cfg.sconv_kernel_size])?,
        router: f("mlp.gate.weight", &[cfg.n_routed_experts, d])?,
        router_bias: f("mlp.gate.bias", &[cfg.n_routed_experts])?,
        gates,
        experts: load_experts(st, cfg, &p)?,
    })
}

fn load_experts(st: &SafeTensors, cfg: &TextConfig, p: &str) -> Result<Experts> {
    let (e, d, inter) = (cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size);
    let w13 = st.get(&format!("{p}mlp.experts.w13_weight"))?;
    let w2 = st.get(&format!("{p}mlp.experts.w2_weight"))?;
    let w13s = st.get(&format!("{p}mlp.experts.w13_weight_scale"))?;
    let w2s = st.get(&format!("{p}mlp.experts.w2_weight_scale"))?;
    let format = match w13.dtype {
        Dtype::U8 => ExpertFormat::Nvfp4,
        Dtype::F8E4M3 => ExpertFormat::Mxfp8,
        other => anyhow::bail!("unexpected expert dtype {other:?}"),
    };
    let (div, sdiv) = if format == ExpertFormat::Nvfp4 { (2, 16) } else { (1, 32) };
    ensure!(w13.shape == [e, 2 * inter, d / div], "w13 shape {:?}", w13.shape);
    ensure!(w2.shape == [e, d, inter / div], "w2 shape {:?}", w2.shape);
    ensure!(w13s.shape == [e, 2 * inter, d / sdiv], "w13 scale shape {:?}", w13s.shape);
    ensure!(w2s.shape == [e, d, inter / sdiv], "w2 scale shape {:?}", w2s.shape);
    let factor = |which: &str| -> Result<Vec<f32>> {
        if format == ExpertFormat::Mxfp8 {
            return Ok(Vec::new());
        }
        let amax = st.f32(&format!("{p}mlp.experts.{which}_weight_amax"), &[e])?;
        let den = st.f32(&format!("{p}mlp.experts.{which}_weight_outer_scale_denominator"), &[1])?[0];
        Ok(amax.iter().map(|a| a / den).collect())
    };
    Ok(Experts {
        format,
        n_experts: e,
        hidden: d,
        inter,
        w13: w13.data,
        w13_scale: w13s.data,
        w2: w2.data,
        w2_scale: w2s.data,
        w13_factor: factor("w13")?,
        w2_factor: factor("w2")?,
    })
}
