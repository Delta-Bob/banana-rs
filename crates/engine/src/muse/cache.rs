//! The prompt cache. The global layers' KV is append-only, so going back to an earlier position only needs the ring
//! buffers of that time: `save` keeps some (`Snap`s). A conversation another one replaces moves to host memory
//! (`Parked`), and `resume` continues whichever shares the most with a prompt.

use anyhow::{Context as _, Result};
use vk::{Buffer, Mem};

use super::{Engine, Image};

/// Snapshots per conversation (~70 MB each).
const SNAPS: usize = 16;
/// Host memory for parked conversations (a full 262k one takes ~2.5 GB); the most recent one stays regardless.
const PARKED_BYTES: u64 = 5 << 30;
/// Fewer tokens than this are read again rather than parked.
const WORTH: usize = 4096;

pub(super) struct Snap {
    pub at: usize,
    rings: Buffer,
}

pub(super) struct Parked {
    tokens: Vec<u32>,
    images: Vec<Image>,
    snaps: Vec<Snap>,
    /// The global layers' KV, one after the other.
    kv: Buffer,
}

impl Parked {
    fn bytes(&self) -> u64 {
        self.kv.size + self.snaps.iter().map(|s| s.rings.size).sum::<u64>()
    }
}

/// How many tokens of a conversation a prompt can keep: all of them, or up to a snapshot. `images`: the prompt's, as
/// (first slot, content key).
fn reusable(tokens: &[u32], old: &[Image], snaps: &[Snap], ids: &[u32], images: &[(usize, u64)]) -> usize {
    let mut common = tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
    for im in old {
        if im.start < common && !images.contains(&(im.start, im.key)) {
            common = im.start;
        }
    }
    if common == tokens.len() && common < ids.len() {
        return common;
    }
    snaps.iter().rev().map(|s| s.at).find(|&at| at <= common && at < ids.len()).unwrap_or(0)
}

/// Drops the snapshot closest to its neighbours: never the first (the system prompt's), the last or the one at `keep`.
fn thin(snaps: &mut Vec<Snap>, keep: usize) -> Snap {
    let i = (1..snaps.len() - 1).filter(|&i| snaps[i].at != keep).min_by_key(|&i| snaps[i + 1].at - snaps[i - 1].at).unwrap();
    snaps.remove(i)
}

impl Engine {
    /// Snapshots the current position.
    pub fn save(&mut self) -> Result<()> {
        self.save_keeping(0)
    }

    /// `save`, without dropping the snapshot at `keep` to make room.
    fn save_keeping(&mut self, keep: usize) -> Result<()> {
        if self.saved() == Some(self.pos) {
            return Ok(());
        }
        let rings = if self.snaps.len() < SNAPS { Buffer::new(&self.ctx, self.kv.size, Mem::Readback)? } else { thin(&mut self.snaps, keep).rings };
        self.cmd.begin(false)?;
        self.cmd.copy(&self.kv, 0, &rings, 0, rings.size).end()?;
        self.cmd.submit_wait()?;
        self.snaps.push(Snap { at: self.pos, rings });
        Ok(())
    }

    /// The last snapshot's position.
    pub fn saved(&self) -> Option<usize> {
        self.snaps.last().map(|s| s.at)
    }

    /// Goes back to the last snapshot.
    pub fn restore(&mut self) -> Result<()> {
        self.back_to(self.saved().context("nothing saved")?)
    }

    /// Goes back to the snapshot at `at` (0: to nothing), dropping what came after it.
    fn back_to(&mut self, at: usize) -> Result<()> {
        if at == 0 {
            return self.reset();
        }
        self.snaps.retain(|s| s.at <= at);
        let rings = &self.snaps.last().filter(|s| s.at == at).context("no snapshot there")?.rings;
        self.cmd.begin(false)?;
        self.cmd.copy(rings, 0, &self.kv, 0, rings.size).end()?;
        self.cmd.submit_wait()?;
        self.pos = at;
        self.tokens.truncate(at);
        self.images.retain(|im| im.start < at);
        Ok(())
    }

    /// The most tokens `resume` could keep.
    pub fn reusable(&self, ids: &[u32], images: &[(usize, u64)]) -> usize {
        self.parked.iter().map(|p| reusable(&p.tokens, &p.images, &p.snaps, ids, images))
            .fold(reusable(&self.tokens, &self.images, &self.snaps, ids, images), usize::max)
    }

    /// Makes the conversation that shares the most with a prompt the active one, cut to what they share; the prompt
    /// goes on from the returned position. The one it replaces is parked.
    pub fn resume(&mut self, ids: &[u32], images: &[(usize, u64)]) -> Result<usize> {
        let at = reusable(&self.tokens, &self.images, &self.snaps, ids, images);
        let parked = self.parked.iter().map(|p| reusable(&p.tokens, &p.images, &p.snaps, ids, images)).enumerate().max_by_key(|p| p.1);
        if let Some((i, best)) = parked.filter(|p| p.1 > at) {
            let p = self.parked.remove(i);
            self.park(0)?;
            self.unpark(p, best)?;
            return Ok(best);
        }
        if self.pos - at >= WORTH {
            self.park(at)?;
        }
        if at < self.pos {
            self.back_to(at)?;
        }
        Ok(at)
    }

    /// Copies the active conversation to host memory, if it is worth it; it can still go `back_to(at)`.
    fn park(&mut self, at: usize) -> Result<()> {
        if self.pos < WORTH {
            return Ok(());
        }
        self.save_keeping(at)?;
        let bytes = (self.pos * self.stride) as u64;
        let kv = Buffer::new(&self.ctx, bytes * self.kv_global.len() as u64, Mem::Readback)?;
        self.cmd.begin(false)?;
        for (i, b) in self.kv_global.iter().enumerate() {
            self.cmd.copy(b, 0, &kv, i as u64 * bytes, bytes);
        }
        let mut snaps = Vec::new();
        for s in self.snaps.iter().filter(|s| s.at <= at) {
            let rings = Buffer::new(&self.ctx, s.rings.size, Mem::Readback)?;
            self.cmd.copy(&s.rings, 0, &rings, 0, rings.size);
            snaps.push(Snap { at: s.at, rings });
        }
        self.cmd.end()?;
        self.cmd.submit_wait()?;
        let snaps = std::mem::replace(&mut self.snaps, snaps);
        // an older copy of the same conversation is of no more use
        self.parked.retain(|p| !self.tokens.starts_with(&p.tokens));
        self.keep(Parked { tokens: self.tokens.clone(), images: self.images.clone(), snaps, kv });
        Ok(())
    }

    /// Parks `p` as the most recent, and drops the oldest past the limit.
    fn keep(&mut self, p: Parked) {
        self.parked.push(p);
        while self.parked.len() > 1 && self.parked.iter().map(Parked::bytes).sum::<u64>() > PARKED_BYTES {
            self.parked.remove(0);
        }
    }

    /// Makes the first `at` tokens of `p` active. If that leaves much of it out, it also stays parked.
    fn unpark(&mut self, mut p: Parked, at: usize) -> Result<()> {
        let (all, bytes) = ((p.tokens.len() * self.stride) as u64, (at * self.stride) as u64);
        for b in &mut self.kv_global {
            b.ensure_resident(bytes)?;
        }
        let rings = &p.snaps.iter().find(|s| s.at == at).context("no snapshot there")?.rings;
        self.cmd.begin(false)?;
        for (i, b) in self.kv_global.iter().enumerate() {
            self.cmd.copy(&p.kv, i as u64 * all, b, 0, bytes);
        }
        self.cmd.copy(rings, 0, &self.kv, 0, rings.size).end()?;
        self.cmd.submit_wait()?;
        self.pos = at;
        self.tokens = p.tokens[..at].to_vec();
        self.images = p.images.iter().filter(|im| im.start < at).cloned().collect();
        self.snaps.clear();
        if p.tokens.len() - at >= WORTH {
            self.keep(p);
            return self.save();
        }
        p.snaps.retain(|s| s.at <= at);
        self.snaps = p.snaps;
        Ok(())
    }
}
