//! Slow float32 references of the Qwen4 and Muse Glimmer forward passes: the oracles the GPU tests
//! (`crates/engine/tests`) compare against, and the plainest statement of the models' math.

pub mod muse;
pub mod ops;
pub mod qwen4;
