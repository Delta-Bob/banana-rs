//! `config.json` of the HF checkpoint, text part.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub log_scaling_n_floor: f32,
    pub log_scaling_alpha: f32,
    pub rms_norm_eps: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub local_layer_ids: Vec<usize>,
    pub sconv_kernel_size: usize,
    pub final_logit_softcapping: f32,
    pub sliding_window_size: usize,
    pub n_layers_per_attn_res_block: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub loop_config: LoopConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub text_config: TextConfig,
}

impl Config {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let p = model_dir.as_ref().join("config.json");
        let s = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
        Ok(serde_json::from_str(&s)?)
    }
}

impl TextConfig {
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    pub fn is_loop(&self, layer: usize) -> bool {
        (self.loop_config.core_start..self.loop_config.core_end).contains(&layer)
    }

    pub fn is_block_boundary(&self, layer: usize) -> bool {
        layer % self.n_layers_per_attn_res_block == 0
    }

    pub fn num_loop_layers(&self) -> usize {
        self.loop_config.core_end - self.loop_config.core_start
    }

    /// Number of layer runs per token (48 for Inkling 2 Mini).
    pub fn num_runs(&self) -> usize {
        self.num_hidden_layers + (self.loop_config.num_passes - 1) * self.num_loop_layers()
    }

    /// The physical layer and loop pass (0-based) of every layer run, in execution order.
    pub fn run_schedule(&self) -> Vec<(usize, usize)> {
        let lc = &self.loop_config;
        let mut v: Vec<(usize, usize)> = (0..lc.core_start).map(|l| (l, 0)).collect();
        for p in 0..lc.num_passes {
            v.extend((lc.core_start..lc.core_end).map(|l| (l, p)));
        }
        v.extend((lc.core_end..self.num_hidden_layers).map(|l| (l, 0)));
        v
    }

    /// `tau = 1 + alpha * ln(max((pos + 1) / n_floor, 1))`, computed in f32 like the reference.
    pub fn log_scale(&self, pos: usize) -> f32 {
        let r = ((pos + 1) as f32 / self.log_scaling_n_floor).max(1.0);
        1.0 + self.log_scaling_alpha * r.ln()
    }
}
