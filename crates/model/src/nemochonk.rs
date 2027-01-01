//! NemoChonk Nano (`nemochonk`: 95B A7B) from a llama.cpp GGUF: what each layer is. Shapes are fixed in the kernels, so
//! others are refused here; tensors are fetched by name.

use std::path::Path;

use anyhow::{Result, ensure};

use crate::gguf::{Gguf, Tensor};
use crate::ggml::to_f32;

pub const D: usize = 3072;
pub const EXPERTS: usize = 512;
/// Experts per token.
pub const USED: usize = 10;
/// Attention sees at most this many positions, chosen by the indexer.
pub const TOP: usize = 2048;

pub enum Ffn {
    None,
    Dense,
    Moe,
}

pub struct Weights {
    pub gguf: Gguf,
    /// Per layer: attention (else the delta net), and its feed-forward part.
    pub layers: Vec<(bool, Ffn)>,
}

impl Weights {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let g = Gguf::open(path)?;
        ensure!(g.str("general.architecture")? == "nemochonk", "not a nemochonk model");
        for (k, want) in [
            ("embedding_length", D), ("expert_count", EXPERTS), ("expert_used_count", USED), ("moe_latent_size", 768),
            ("attention.head_count", 16), ("attention.key_length", 256), ("attention.value_length", 256),
            ("attention.indexer.head_count", 4), ("attention.indexer.key_length", 128), ("attention.indexer.top_k", TOP),
            ("ssm.conv_kernel", 4), ("ssm.group_count", 24), ("ssm.state_size", 128), ("ssm.inner_size", 1536), ("hyper_connection.count", 3),
        ] {
            let v = g.usize(&format!("nemochonk.{k}"))?;
            ensure!(v == want, "{k} is {v}, expected {want}");
        }
        ensure!(g.str("nemochonk.router_bias_space")? == "score" && !g.meta.contains_key("nemochonk.ssm.decay_min"), "unexpected NemoChonk variant");
        let layers = (0..g.usize("nemochonk.block_count")?).map(|i| {
            let has = |s: &str| g.has(&format!("blk.{i}.{s}"));
            (!has("ssm_conv1d.weight"), if has("ffn_up_exps.weight") { Ffn::Moe } else if has("ffn_up.weight") { Ffn::Dense } else { Ffn::None })
        }).collect();
        Ok(Self { gguf: g, layers })
    }

    /// Tensor `s` of layer i.
    pub fn at(&self, i: usize, s: &str) -> Result<&Tensor> {
        self.gguf.get(&format!("blk.{i}.{s}"))
    }

    pub fn f32s(&self, i: usize, names: &[&str]) -> Result<Vec<f32>> {
        Ok(names.iter().map(|s| Ok(to_f32(self.at(i, s)?))).collect::<Result<Vec<_>>>()?.concat())
    }
}
