//! What the models' conversation caches (`muse/cache.rs`, `qwen4/park.rs`) share: the images of a context, and how much of
//! a known conversation a new prompt can keep. How its state is kept differs: Qwen4's does not only grow.

use std::sync::Arc;

use anyhow::{Result, ensure};

/// Host memory parked conversations may take (a full 262k one with 4-bit KV takes ~2.5 GB); Muse keeps the latest regardless.
pub const PARKED_BYTES: u64 = 5 << 30;
/// Fewer tokens than this are read again rather than parked.
pub const WORTH: usize = 4096;

/// An image in the context: nx x ny slots from `start` on.
#[derive(Clone)]
pub struct Image {
    /// Identifies its content.
    pub key: u64,
    pub start: usize,
    pub nx: usize,
    pub ny: usize,
    pub emb: Arc<Vec<f32>>,
}

impl Image {
    pub fn end(&self) -> usize {
        self.start + self.nx * self.ny
    }
}

/// Adds an image behind those of the context, `emb` [nx * ny][d].
pub fn add_image(images: &mut Vec<Image>, d: usize, (key, start, nx, ny): (u64, usize, usize, usize), emb: Vec<f32>) -> Result<()> {
    ensure!(emb.len() == nx * ny * d && images.last().is_none_or(|im| im.end() <= start), "bad image placement");
    images.push(Image { key, start, nx, ny, emb: Arc::new(emb) });
    Ok(())
}

/// The embedding of slot `s`, if it is an image's.
pub fn image_row(images: &[Image], d: usize, s: usize) -> Option<&[f32]> {
    let im = images.iter().find(|im| (im.start..im.end()).contains(&s))?;
    Some(&im.emb[(s - im.start) * d..(s - im.start + 1) * d])
}

/// How many tokens of a conversation a prompt can keep: up to one of the positions `ends` whose state is known.
/// `images`: the prompt's, as (first slot, content key).
pub fn reusable(tokens: &[u32], old: &[Image], ends: impl Iterator<Item = usize>, ids: &[u32], images: &[(usize, u64)]) -> usize {
    let mut common = tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
    if let Some(im) = old.iter().find(|im| !images.contains(&(im.start, im.key))) {
        common = common.min(im.start);
    }
    ends.filter(|&at| at <= common && at < ids.len()).max().unwrap_or(0)
}

/// Whether conversations that take `need` bytes of host memory in all may be parked, `parked` being there already, of at most
/// `most`, and leave programs some.
pub fn fits(need: u64, parked: usize, most: u64) -> bool {
    need <= most && mem_available().is_none_or(|m| m + parked as u64 >= need + (2 << 30))
}

/// Bytes of RAM programs can still take: the page cache included, and the pages the GPU's driver keeps from programs that
/// have ended (many GiB after a model with experts in RAM), which the kernel gives out too but leaves out of MemAvailable.
pub fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = |name: &str| s.lines().find_map(|l| l.strip_prefix(name))?.trim().trim_end_matches(" kB").parse::<u64>().ok();
    Some((kb("MemAvailable:")? + kb("GPUReclaim:").unwrap_or(0)) << 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_ends_at_a_known_state_before_any_change() {
        let im = Image { key: 7, start: 4, nx: 2, ny: 1, emb: Arc::default() };
        let old = [1, 2, 3, 4, 0, 0, 5, 6];
        let r = |ids: &[u32], images: &[(usize, u64)]| reusable(&old, std::slice::from_ref(&im), [2, 6, 8].into_iter(), ids, images);
        assert_eq!(r(&[1, 2, 3, 4, 0, 0, 5, 6, 9], &[(4, 7)]), 8); // goes on
        assert_eq!(r(&old, &[(4, 7)]), 6); // the same again: at least one token to run
        assert_eq!(r(&[1, 2, 3, 4, 0, 0, 5, 6, 9], &[(4, 8)]), 2); // another image
        assert_eq!(r(&[1, 2, 9], &[]), 2);
        assert_eq!(r(&[9], &[]), 0);
    }
}
