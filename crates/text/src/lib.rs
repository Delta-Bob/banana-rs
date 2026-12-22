//! Text side of the engine: tokenizer and chat template. The sampler, GBNF grammar engine and tool-call
//! parser land here in M7/M8.

pub mod template;
pub mod tokenizer;

pub use template::{ChatTemplate, strftime_now};
pub use tokenizer::Tokenizer;
