//! Compiles every `glsl/*.comp` to SPIR-V with glslangValidator and exposes each as a `pub const` byte slice.

use std::path::Path;
use std::process::Command;

fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    println!("cargo:rerun-if-changed=glsl");
    let mut srcs: Vec<_> = std::fs::read_dir("glsl").unwrap().map(|e| e.unwrap().path()).collect();
    srcs.sort();
    let mut consts = String::new();
    for src in srcs.iter().filter(|p| p.extension().is_some_and(|e| e == "comp")) {
        let name = src.file_stem().unwrap().to_str().unwrap();
        let spv = Path::new(&out).join(format!("{name}.spv"));
        let status = Command::new("glslangValidator")
            .args(["--target-env", "vulkan1.3", "-Os", "-Iglsl", "-o"])
            .arg(&spv)
            .arg(src)
            .status()
            .expect("glslangValidator not found: install glslang (your distro's glslang or glslang-tools package)");
        assert!(status.success(), "glslangValidator failed on {}", src.display());
        consts += &format!(
            "pub const {}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.spv\"));\n",
            name.to_uppercase()
        );
    }
    std::fs::write(Path::new(&out).join("shaders.rs"), consts).unwrap();
}
