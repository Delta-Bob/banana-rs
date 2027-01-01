//! The models banana runs, by name (`gsq:IQ3_XXS`), in the Hugging Face cache layout (HF_HUB_CACHE, HF_HOME/hub or
//! ~/.cache/huggingface/hub): loaded from whichever snapshot holds a build's files, else downloaded from the repo's
//! latest revision (so re-uploaded quants still load). Downloads go through curl (HF_TOKEN, HF_ENDPOINT honoured),
//! checked against the repo's SHA-256 and resumable.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

pub struct Build {
    pub name: &'static str,
    pub about: &'static str,
    repo: &'static str,
    /// Repo paths are mirrored in the snapshot. The primary file is passed to the engine.
    model: &'static str,
    /// Additional shards or a bundled drafter, required even with vision disabled.
    required: &'static [&'static str],
    mmproj: Option<&'static str>,
    /// (snapshot path, repo path) linked too: GSQ's split part 2 is the repo's shared n-gram table
    alias: Option<(&'static str, &'static str)>,
    /// a build whose MTP block drafts for this one when it is cached (never downloaded for it)
    draft: Option<&'static str>,
}

/// Every build banana has been run with (the first cached is the default). Another goes here once tested.
pub const BUILDS: &[Build] = &[
    Build {
        name: "unsloth:UD-Q4_K_M",
        about: "Unsloth Dynamic 4-bit (23.7 GB + 11.5 GB n-gram table): closer to the full model, experts partly in host memory",
        repo: "unsloth/Qwen4-35B-A3B-GGUF",
        model: "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        required: &["UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"],
        mmproj: Some("mmproj-BF16.gguf"),
        alias: None,
        draft: None,
    },
    Build {
        name: "gsq:IQ3_XXS",
        about: "ISTA-DASLab GSQ-RCO 3-bit (15.5 GB + 21.8 GB n-gram table): all experts in VRAM, fastest",
        repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        // the n-gram table in Q8_0, not the repo's BF16 one (41 GB): a 4-bit copy of it already costs only 0.4%
        // perplexity
        model: "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        required: &["ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
        mmproj: Some("mmproj-Qwen4-35B-A3B-BF16.gguf"),
        alias: Some(("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")),
        // GSQ keeps the MTP block at Q4_K, unsloth at Q5_K: with unsloth's, 75-81% of the drafts verify instead
        // of 64-71% (RX 9070, 16.8k-token prompt, reasoning xhigh), +6% decode
        draft: Some("unsloth:UD-Q4_K_M"),
    },
    Build {
        name: "muse:Q4_K",
        about: "Muse Glimmer 1.5 30B dense multimodal, INT4 Q4_K (14.6 GB + 1.9 GB drafter + 1.5 GB vision)",
        repo: "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        model: "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        required: &["dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"],
        mmproj: Some("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"),
        alias: None,
        draft: None,
    },
    Build {
        name: "nemochonk:IQ2_S",
        about: "NemoChonk Nano 95B A7B, ISTA-DASLab GSQ-RCO 2-bit (34 GB + 3.5 GB drafter + 1.8 GB vision): most experts in RAM (needs 32 GB)",
        repo: "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
        model: "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
        required: &["mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"],
        mmproj: Some("mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"),
        alias: None,
        draft: None,
    },
];

pub fn find(name: &str) -> Result<&'static Build> {
    BUILDS.iter().find(|b| b.name.eq_ignore_ascii_case(name)).ok_or_else(|| {
        let names: Vec<_> = BUILDS.iter().map(|b| b.name).collect();
        anyhow!("unknown model {name}: one of {} (or a .gguf path)", names.join(", "))
    })
}

impl Build {
    fn root(&self) -> Result<PathBuf> {
        model::hf::repo_dir(self.repo).ok_or_else(|| anyhow!("no Hugging Face cache directory (set HF_HOME)"))
    }

    /// Whether a request's model name means this build: its name, its maker's ("unsloth"), or its file name
    /// ("Qwen4-35B-A3B-UD-Q4_K_M").
    pub fn matches(&self, want: &str) -> bool {
        let file = self.model.rsplit('/').next().unwrap_or("").trim_end_matches(".gguf");
        let file = file.split("-00001-of-").next().unwrap_or(file);
        [self.name, self.name.split(':').next().unwrap_or(""), file].iter().any(|n| n.eq_ignore_ascii_case(want))
    }

    /// The build's files, without the mmproj unless `vision`.
    fn files(&self, vision: bool) -> impl Iterator<Item = &'static str> {
        std::iter::once(self.model).chain(self.required.iter().copied()).chain(self.mmproj.filter(|_| vision))
    }

    /// The first model file in a snapshot holding all the build's files (the mmproj only if `vision`; refs/main's
    /// first).
    pub fn cached(&self, vision: bool) -> Option<PathBuf> {
        let root = self.root().ok()?;
        let main = std::fs::read_to_string(root.join("refs/main")).unwrap_or_default();
        let mut snaps: Vec<PathBuf> = std::fs::read_dir(root.join("snapshots")).ok()?.flatten().map(|e| e.path()).collect();
        snaps.sort_by_key(|s| s.file_name().is_none_or(|n| n != main.trim()));
        let all = |s: &Path| self.files(vision).chain(self.alias.map(|a| a.0)).all(|f| s.join(f).exists());
        snaps.into_iter().find(|s| all(s)).map(|s| s.join(self.model))
    }

    /// The model file whose MTP block drafts for this build, if it has a `draft` build and that is cached.
    pub fn draft_from(&self) -> Option<PathBuf> {
        find(self.draft?).ok()?.cached(false)
    }

    /// The first model file, downloaded first (with the mmproj if `vision`) if no snapshot has the build.
    pub fn resolve(&self, vision: bool) -> Result<PathBuf> {
        match self.cached(vision) {
            Some(p) => Ok(p),
            None => self.download(vision),
        }
    }

    fn download(&self, vision: bool) -> Result<PathBuf> {
        let (repo, root) = (self.repo, self.root()?);
        let api = |url: String| -> Result<Value> {
            let out = curl(&["-s", "-S", &url])?;
            ensure!(out.status.success(), "{repo}: not reachable on {}", endpoint());
            Ok(serde_json::from_slice(&out.stdout)?)
        };
        let sha = api(format!("{}/api/models/{repo}/revision/main", endpoint()))?["sha"].as_str().ok_or_else(|| anyhow!("{repo}: no revision"))?.to_string();
        let tree = api(format!("{}/api/models/{repo}/tree/{sha}?recursive=true", endpoint()))?;
        let entry = |f: &str| tree.as_array().into_iter().flatten().find(|e| e["path"] == f).ok_or_else(|| anyhow!("{repo} no longer has {f}"));
        let snap = root.join("snapshots").join(&sha);
        std::fs::create_dir_all(root.join("blobs"))?;
        for f in self.files(vision) {
            let e = entry(f)?;
            let (oid, lfs) = match e["lfs"]["oid"].as_str() {
                Some(o) => (o, true),
                None => (e["oid"].as_str().ok_or_else(|| anyhow!("{f}: no oid"))?, false),
            };
            let blob = root.join("blobs").join(oid);
            if !blob.exists() {
                eprintln!("banana: downloading {repo}/{f} ({:.1} GB)", e["size"].as_u64().unwrap_or(0) as f64 / 1e9);
                let part = blob.with_extension("incomplete");
                let url = format!("{}/{repo}/resolve/{sha}/{f}", endpoint());
                ensure!(curl(&["--progress-bar", "-C", "-", "-o", part.to_str().unwrap(), &url])?.status.success(), "download of {f} failed (run again to resume)");
                if lfs {
                    let out = Command::new("sha256sum").arg(&part).output().context("sha256sum not found")?;
                    if !String::from_utf8_lossy(&out.stdout).starts_with(oid) {
                        std::fs::remove_file(&part)?;
                        bail!("{f}: checksum mismatch (removed: run again)");
                    }
                }
                std::fs::rename(&part, &blob)?;
            }
            link(&snap, f, &format!("{}blobs/{oid}", "../".repeat(f.matches('/').count() + 2)))?;
        }
        if let Some((name, target)) = self.alias {
            link(&snap, name, target)?;
        }
        std::fs::create_dir_all(root.join("refs"))?;
        std::fs::write(root.join("refs/main"), &sha)?;
        Ok(snap.join(self.model))
    }
}

fn link(snap: &Path, name: &str, target: &str) -> Result<()> {
    let l = snap.join(name);
    std::fs::create_dir_all(l.parent().unwrap())?;
    // a link to elsewhere (a build that changed files, as GSQ's BF16 n-gram table to Q8_0) is replaced
    match std::fs::read_link(&l) {
        Ok(t) if t == Path::new(target) => return Ok(()),
        Ok(_) => std::fs::remove_file(&l)?,
        Err(_) => {}
    }
    std::os::unix::fs::symlink(target, &l)?;
    Ok(())
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into())
}

/// curl with the token (if any) in a config on stdin, not on the command line.
fn curl(args: &[&str]) -> Result<std::process::Output> {
    let mut c = Command::new("curl").args(["-fL", "-K", "-"]).args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn().context("curl not found")?;
    let mut stdin = c.stdin.take().unwrap();
    if let Ok(t) = std::env::var("HF_TOKEN") {
        writeln!(stdin, "header = \"Authorization: Bearer {t}\"")?;
    }
    drop(stdin);
    Ok(c.wait_with_output()?)
}
