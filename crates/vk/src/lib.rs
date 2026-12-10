//! Vulkan compute for one RDNA4 GPU (RX 9070, RADV).
//!
//! Design: one async-compute queue, buffer device addresses passed in push constants (no descriptors),
//! a persistent pipeline cache, timeline semaphores, and sparse buffers for the growing KV cache.

pub mod buffer;
pub mod cmd;
pub mod context;
pub mod pipeline;

pub use buffer::{Buffer, HostAlloc, Mem, SparseBuffer};
pub use cmd::{Cmd, Handle, HostEvent, Timeline, Timestamps};
pub use context::Context;
pub use pipeline::{Pipeline, PipelineOptions, Push};
