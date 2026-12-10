//! The Hugging Face hub cache (HF_HUB_CACHE, HF_HOME/hub or ~/.cache/huggingface/hub), where models live.

use std::path::PathBuf;

pub fn cache_dir() -> Option<PathBuf> {
    std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub")))
}

/// The repo's folder in the cache (`models--org--name`).
pub fn repo_dir(repo: &str) -> Option<PathBuf> {
    Some(cache_dir()?.join(format!("models--{}", repo.replace('/', "--"))))
}

/// The snapshot refs/main names, if the repo is cached.
pub fn snapshot(repo: &str) -> Option<PathBuf> {
    let dir = repo_dir(repo)?;
    let rev = std::fs::read_to_string(dir.join("refs/main")).ok()?;
    Some(dir.join("snapshots").join(rev.trim())).filter(|s| s.is_dir())
}

/// Inkling 2 Mini's checkpoint folder, if cached.
pub fn inkling() -> Option<PathBuf> {
    snapshot("thinkingmachines/Inkling-2-Mini")
}
