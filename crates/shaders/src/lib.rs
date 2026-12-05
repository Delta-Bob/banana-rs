//! SPIR-V for every compute shader in `glsl/`, as `shaders::NAME` (file stem in upper case).

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
