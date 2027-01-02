//! Conversations other ones replaced, parked in host memory. Ordinary memory, reached through a staging buffer: the
//! experts take almost all the GPU may map of it (GTT).

use anyhow::Result;
use vk::{Buffer, Cmd, Mem};

use super::{Engine, IK_RING, KV_HOT};
use crate::convo::mem_available;
use crate::convo::{Image, PARKED_BYTES, WORTH, fits, reusable};

/// Parked conversations also leave programs at least this much to take.
const SPARE: u64 = 2 << 30;
const STAGE: usize = 64 << 20;

pub(super) struct Parked {
    tokens: Vec<u32>,
    imgs: Vec<Image>,
    /// The KV pages, then with q2r each layer's 4-bit ring from position `hot` on.
    kv: Vec<u8>,
    rings: Vec<Vec<u8>>,
    hot: usize,
    /// `Engine::snap` as of the last `save` and of the end, by position.
    snaps: Vec<(usize, Vec<u8>)>,
}

impl Parked {
    fn bytes(&self) -> usize {
        self.kv.len() + self.rings.iter().chain(self.snaps.iter().map(|s| &s.1)).map(Vec::len).sum::<usize>()
    }

    /// A copy of its first `at` tokens, one of its snapshots; `kv`: their bytes.
    fn head(&self, at: usize, kv: usize) -> Self {
        Self {
            tokens: self.tokens[..at].to_vec(),
            imgs: self.imgs.iter().filter(|im| im.start < at).cloned().collect(),
            kv: self.kv[..kv].to_vec(),
            rings: self.rings.clone(),
            hot: self.hot,
            snaps: self.snaps.iter().filter(|s| s.0 <= at).cloned().collect(),
        }
    }

    fn reusable(&self, ids: &[u32], images: &[(usize, u64)]) -> usize {
        reusable(&self.tokens, &self.imgs, self.snaps.iter().map(|s| s.0), ids, images)
    }
}

impl Engine {
    /// Whether conversations of these lengths may all be parked.
    pub fn parks(&self, lens: impl Iterator<Item = usize>) -> bool {
        let rings = self.snap_keys.iter().filter(|k| k.3 == KV_HOT).count();
        let of = |n: usize| self.kv_bytes(n + 1) + (rings * n.min(IK_RING) * KV_HOT * 4) as u64 + 2 * self.snap.size;
        fits(lens.map(of).sum(), self.parked.iter().map(Parked::bytes).sum(), PARKED_BYTES)
    }

    /// Makes the conversation that shares the most with a prompt the active one, cut to what they share; the prompt
    /// goes on from the returned position. The one it replaces is parked. `keep`: others are still being written, so none
    /// may lose its end.
    pub fn resume(&mut self, ids: &[u32], images: &[(usize, u64)], keep: bool) -> Result<usize> {
        let at = reusable(&self.tokens, &self.imgs, self.snap_at.into_iter().chain([self.pos]), ids, images);
        let parked = self.parked.iter().map(|p| p.reusable(ids, images)).enumerate().max_by_key(|p| p.1);
        if let Some((i, at)) = parked.filter(|p| p.1 > at) {
            let p = &self.parked[i];
            let p = if keep && at < p.tokens.len() { p.head(at, self.kv_bytes(at + 1) as usize) } else { self.parked.remove(i) };
            self.park(p.bytes(), keep)?;
            self.unpark(p, at)?;
            return Ok(at);
        }
        if keep && at < self.pos && self.park(0, true)? {
            return self.resume(ids, images, keep);
        }
        if at == 0 {
            self.park(0, keep)?;
            self.reset()?;
        } else if at < self.pos {
            self.restore()?;
        }
        self.imgs.retain(|im| im.start < at); // (not those of a prompt that was given up)
        Ok(at)
    }

    /// Copies the active conversation to host memory, if it is worth it and fits beside `held` more bytes of parked
    /// ones; the oldest make room. Returns whether it did.
    fn park(&mut self, held: usize, short: bool) -> Result<bool> {
        if self.pos < if short { 1 } else { WORTH } {
            return Ok(false);
        }
        let kv = self.kv_bytes(self.pos + 1) as usize; // + 1: the MTP row a draft may have added
        let ring = (self.pos + 1).min(IK_RING) * KV_HOT * 4;
        let rings: Vec<u64> = self.snap_keys.iter().filter(|k| k.3 == KV_HOT).map(|k| k.0).collect();
        let need = kv + rings.len() * ring + 2 * self.snap.size as usize;
        // the n-gram table in RAM counts as available, but should stay
        let table = self.w.ple_table.as_ref().filter(|_| crate::NGRAM_RAM.load(std::sync::atomic::Ordering::Relaxed)).map_or(0, |t| t.data.len());
        let spare = SPARE + table as u64;
        while held + need + self.parked.iter().map(Parked::bytes).sum::<usize>() > PARKED_BYTES as usize
            || mem_available().is_some_and(|m| m < need as u64 + spare)
        {
            if self.parked.is_empty() {
                eprintln!("  note      no memory to keep the last conversation ({:.1} GiB): it will be read again", need as f64 / (1u64 << 30) as f64);
                return Ok(false);
            }
            self.parked.remove(0);
        }
        let stage = Buffer::new(&self.ctx, STAGE as u64, Mem::Readback)?;
        let mut snaps = Vec::new();
        if let Some(at) = self.snap_at.filter(|&at| at != self.pos) {
            snaps.push((at, self.fetch(&stage, &self.snap, 0, self.snap.size as usize)?));
        }
        self.save()?;
        snaps.push((self.pos, self.fetch(&stage, &self.snap, 0, self.snap.size as usize)?));
        self.parked.push(Parked {
            kv: self.fetch(&stage, self.cache.kv(), 0, kv)?,
            rings: rings.iter().map(|&at| self.fetch(&stage, &self.state, at, ring)).collect::<Result<_>>()?,
            hot: self.kv_hot,
            snaps,
            tokens: std::mem::take(&mut self.tokens),
            imgs: std::mem::take(&mut self.imgs),
        });
        self.reset()?;
        Ok(true)
    }

    /// Makes the first `at` tokens of `p` active.
    fn unpark(&mut self, p: Parked, at: usize) -> Result<()> {
        self.reset()?;
        let kv = self.kv_bytes(at + 1);
        self.cache.set_kv(kv)?; // (moves the experts out of there)
        let stage = Buffer::new(&self.ctx, STAGE as u64, Mem::Readback)?;
        self.put(&stage, &p.kv[..kv as usize], self.cache.kv(), 0)?;
        for (k, r) in self.snap_keys.iter().filter(|k| k.3 == KV_HOT).zip(&p.rings) {
            self.put(&stage, r, &self.state, k.0)?;
        }
        self.put(&stage, &p.snaps.iter().find(|s| s.0 == at).unwrap().1, &self.snap, 0)?;
        (self.tokens, self.imgs, self.kv_hot) = (p.tokens, p.imgs, p.hot);
        self.snap_at = Some(at);
        self.restore()?;
        self.put_rpos(0, at);
        // the snapshot is still that of the last `save`: the next turn may go on from there
        if let Some((to, s)) = p.snaps.iter().find(|s| s.0 < at) {
            self.put(&stage, s, &self.snap, 0)?;
            self.snap_at = Some(*to);
        }
        Ok(())
    }

    /// Reads n bytes of a GPU buffer from `off` on.
    fn fetch(&self, stage: &Buffer, src: &Buffer, off: u64, n: usize) -> Result<Vec<u8>> {
        let c = Cmd::new(&self.ctx)?;
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let k = STAGE.min(n - out.len());
            c.begin(false)?;
            c.copy(src, off + out.len() as u64, stage, 0, k as u64).host_barrier().end()?;
            c.submit_wait()?;
            out.extend_from_slice(&stage.bytes_mut()[..k]);
        }
        Ok(out)
    }

    /// Writes `data` to a GPU buffer from `off` on.
    fn put(&self, stage: &Buffer, data: &[u8], dst: &Buffer, off: u64) -> Result<()> {
        let c = Cmd::new(&self.ctx)?;
        for (i, d) in data.chunks(STAGE).enumerate() {
            stage.write(0, d);
            c.begin(false)?;
            c.copy(stage, 0, dst, off + (i * STAGE) as u64, d.len() as u64).end()?;
            c.submit_wait()?;
        }
        Ok(())
    }
}
