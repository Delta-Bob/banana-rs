//! Slow float32 reference of the Qwen4 forward pass: the oracle the GPU tests (`crates/engine/tests`) compare
//! against, and the plainest statement of the model's math.

pub mod ops;
pub mod qwen4;
