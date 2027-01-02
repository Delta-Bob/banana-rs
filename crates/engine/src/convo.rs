//! What the models' conversation caches (`muse/cache.rs`, `qwen4/park.rs`, `nemochonk/park.rs`) share: the images of a context, and how much of
//! a known conversation a new prompt can keep. How its state is kept differs: Qwen4's does not only grow.

use std::sync::Arc;

use anyhow::{Result, ensure};

/// Host memory parked conversations may take (a full 262k one with 4-bit KV takes ~2.5 GB); Muse keeps the latest regardless.
pub const PARKED_BYTES: u64 = 5 << 30;
/// Fewer tokens than this are read again rather than parked.
pub const WORTH: usize = 4096;
/// The end of a conversation is not worth a copy of it if it has fewer tokens.
const FEW: usize = 1024;

/// A prompt leaves a snapshot about every this many tokens.
const SNAP_EVERY: usize = 16384;

/// Whether a prompt whose last `n` tokens up to position `at` just ran should leave a snapshot: a place to go back to if a later
/// one differs after it.
pub fn snap_due(at: usize, n: usize) -> bool {
    at % SNAP_EVERY < n
}

/// Which of the snapshots at `at` (ascending) to give up: the one that the fewest tokens more would be read for, those near
/// the end counting most, as prompts mostly differ there. Never the first (the system prompt's), the last or the one at `keep`.
pub fn least(at: &[usize], keep: usize) -> Option<usize> {
    let end = *at.last()?;
    let cost = |i: usize| (at[i + 1] - at[i - 1]) as f64 / (end - at[i] + SNAP_EVERY) as f64;
    (1..at.len() - 1).filter(|&i| at[i] != keep).min_by(|&i, &j| cost(i).total_cmp(&cost(j)))
}

/// A conversation's snapshots in ordinary memory: where, and the bytes.
pub type Snaps = Vec<(usize, Vec<u8>)>;

/// Drops one of a parked conversation's snapshots, but none of the last `must`; false: it has no more than those.
pub fn shed(snaps: &mut Snaps, must: usize) -> bool {
    let Some(spare) = snaps.len().checked_sub(must).filter(|&n| n > 0) else { return false };
    let at: Vec<usize> = snaps.iter().map(|s| s.0).collect();
    snaps.remove(least(&at, usize::MAX).filter(|&i| i < spare).unwrap_or(0));
    true
}

/// Whether going back to `at` in a conversation of `len` tokens with snapshots at `snaps` loses so much that it should be kept as
/// it is, too. `keep`: others are still being written, so none may lose its end. Otherwise one that goes on from its last
/// prompt's end or later is still the same conversation: it only loses a reply, or the reasoning of one.
pub fn loses(at: usize, snaps: impl Iterator<Item = usize>, len: usize, keep: bool) -> bool {
    let prompt = snaps.filter(|&s| s < len).max().unwrap_or(len);
    at < len && (keep || at < prompt && len - at >= FEW)
}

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
    fn snapshots_stay_dense_near_the_end() {
        let mut at: Vec<usize> = Vec::new();
        for i in 1..=16 {
            if at.len() == 6 {
                at.remove(least(&at, usize::MAX).unwrap());
            }
            at.push(i * SNAP_EVERY);
        }
        assert!(at[0] == SNAP_EVERY && at[4..] == [15 * SNAP_EVERY, 16 * SNAP_EVERY], "{at:?}");
        assert!(at.windows(2).all(|w| w[1] - w[0] <= 8 * SNAP_EVERY), "{at:?}");
        assert_eq!((least(&[], 0), least(&[5], 0), least(&[5, 6], 0), least(&[5, 6, 7], 6)), (None, None, None, None));
        let mut s: Snaps = [1, 2, 3].map(|i| (i, Vec::new())).into();
        assert!(shed(&mut s, 2) && !shed(&mut s, 2) && s.len() == 2 && s[1].0 == 3);
    }

    #[test]
    fn a_reply_lost_is_no_conversation_lost() {
        let l = |at, keep| loses(at, [6000, 16000, 20000].into_iter(), 24000, keep);
        assert!(l(0, false) && l(6000, false) && l(16000, false) && !l(20000, false) && !l(24000, false));
        assert!(l(20000, true) && !l(24000, true));
        assert!(!loses(6000, [6000, 6400].into_iter(), 6900, false) && loses(0, [].into_iter(), 5000, false) && !loses(0, [].into_iter(), 0, true));
    }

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
