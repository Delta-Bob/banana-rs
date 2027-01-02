//! Conversations other ones replaced, parked in host memory. Ordinary memory, reached through a staging buffer: the
//! experts take almost all the GPU may map of it (GTT).

use anyhow::Result;
use vk::{Buffer, Cmd, Mem};

use super::{Engine, IK_RING, KV_HOT};
use crate::convo::mem_available;
use crate::convo::{Image, PARKED_BYTES, Snaps, WORTH, fits, least, loses, reusable, shed};

/// Parked conversations also leave programs at least this much to take.
const SPARE: u64 = 2 << 30;
const STAGE: usize = 64 << 20;
/// Earlier snapshots of a conversation, at most (~90 MB each).
const MARKS: usize = 8;
/// Of a parked one's, the last `save` and the end always stay.
const KEPT: usize = 2;

pub(super) struct Parked {
    tokens: Vec<u32>,
    imgs: Vec<Image>,
    /// The KV pages, then with q2r each layer's 4-bit ring from position `hot` on.
    kv: Vec<u8>,
    rings: Vec<Vec<u8>>,
    hot: usize,
    /// `Engine::snap` as of the marks, the last `save` and the end, by position.
    snaps: Snaps,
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
        let at = reusable(&self.tokens, &self.imgs, self.marks.iter().map(|m| m.0).chain(self.snap_at).chain([self.pos]), ids, images);
        let parked = self.parked.iter().map(|p| p.reusable(ids, images)).enumerate().max_by_key(|p| p.1);
        if let Some((i, at)) = parked.filter(|p| p.1 > at) {
            let p = &self.parked[i];
            let p = if loses(at, p.snaps.iter().map(|s| s.0), p.tokens.len(), keep) { p.head(at, self.kv_bytes(at + 1) as usize) } else { self.parked.remove(i) };
            self.park(p.bytes(), keep)?;
            self.unpark(p, at)?;
            return Ok(at);
        }
        if loses(at, self.snap_at.into_iter(), self.pos, keep) {
            // (parking makes room, but not of the place to go back to)
            let mark = self.marks.iter().position(|m| m.0 == at).map(|i| self.marks.remove(i));
            let parked = self.park(0, keep)?;
            let marks = if parked { &mut self.parked.last_mut().unwrap().snaps } else { &mut self.marks };
            marks.extend(mark.filter(|m| marks.iter().all(|s| s.0 != m.0)));
            marks.sort_by_key(|m| m.0);
            if parked {
                return self.resume(ids, images, keep);
            }
        }
        if at == 0 {
            self.reset()?;
        } else if at < self.pos {
            if self.snap_at != Some(at) {
                let mark = self.marks.iter().find(|m| m.0 == at).expect("a known place");
                self.put(&Buffer::new(&self.ctx, STAGE as u64, Mem::Readback)?, &mark.1, &self.snap, 0)?;
                self.snap_at = Some(at);
            }
            self.restore()?;
        }
        self.imgs.retain(|im| im.start < at); // (not those of a prompt that was given up)
        Ok(at)
    }

    /// `save`, and keeps the snapshot beside later ones, if there is memory. (They are small and save much reading, so they may
    /// take half of what parked conversations leave.)
    pub fn mark(&mut self) -> Result<()> {
        self.save()?;
        if self.marks.iter().any(|m| m.0 == self.pos) {
            return Ok(());
        }
        let size = self.snap.size;
        if self.marks.len() == MARKS || mem_available().is_some_and(|m| m < size + self.spare() - SPARE / 2) {
            let at: Vec<usize> = self.marks.iter().map(|m| m.0).collect();
            let Some(i) = least(&at, usize::MAX) else { return Ok(()) };
            self.marks.remove(i);
        }
        let stage = Buffer::new(&self.ctx, STAGE as u64, Mem::Readback)?;
        let snap = self.fetch(&stage, &self.snap, 0, size as usize)?;
        self.marks.push((self.pos, snap));
        Ok(())
    }

    /// Memory to leave. (The n-gram table in RAM counts as available, but should stay.)
    fn spare(&self) -> u64 {
        let table = self.w.ple_table.as_ref().filter(|_| crate::NGRAM_RAM.load(std::sync::atomic::Ordering::Relaxed)).map_or(0, |t| t.data.len());
        SPARE + table as u64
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
        let (spare, size) = (self.spare(), self.snap.size as usize);
        // (nothing is given up for what cannot fit anyway)
        let most = self.parked.iter().map(Parked::bytes).sum::<usize>() + self.marks.len() * size;
        let never = mem_available().is_some_and(|m| m + (most as u64) < need as u64 + spare);
        while held + need + self.parked.iter().map(Parked::bytes).sum::<usize>() > PARKED_BYTES as usize
            || mem_available().is_some_and(|m| m < need as u64 + spare)
        {
            if !never && (self.parked.iter_mut().any(|p| shed(&mut p.snaps, KEPT)) || shed(&mut self.marks, 0)) {
                continue;
            }
            if never || self.parked.is_empty() {
                eprintln!("  note      no memory to keep the last conversation ({:.1} GiB): it will be read again", need as f64 / (1u64 << 30) as f64);
                return Ok(false);
            }
            self.parked.remove(0);
        }
        let stage = Buffer::new(&self.ctx, STAGE as u64, Mem::Readback)?;
        // (the marks are in memory already)
        let room = PARKED_BYTES as usize - (held + need + self.parked.iter().map(Parked::bytes).sum::<usize>());
        while self.marks.len() > room / size && shed(&mut self.marks, 0) {}
        let mut snaps = std::mem::take(&mut self.marks);
        snaps.retain(|s| s.0 != self.pos && Some(s.0) != self.snap_at);
        if let Some(at) = self.snap_at.filter(|&at| at != self.pos) {
            snaps.push((at, self.fetch(&stage, &self.snap, 0, size)?));
            snaps.sort_by_key(|s| s.0);
        }
        self.save()?;
        snaps.push((self.pos, self.fetch(&stage, &self.snap, 0, size)?));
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
    fn unpark(&mut self, mut p: Parked, at: usize) -> Result<()> {
        self.reset()?;
        let kv = self.kv_bytes(at + 1);
        self.cache.set_kv(kv)?; // (moves the experts out of there)
        let stage = Buffer::new(&self.ctx, STAGE as u64, Mem::Readback)?;
        self.put(&stage, &p.kv[..kv as usize], self.cache.kv(), 0)?;
        for (k, r) in self.snap_keys.iter().filter(|k| k.3 == KV_HOT).zip(&p.rings) {
            self.put(&stage, r, &self.state, k.0)?;
        }
        self.put(&stage, &p.snaps.iter().find(|s| s.0 == at).unwrap().1, &self.snap, 0)?;
        let n = p.tokens.len();
        (self.tokens, self.imgs, self.kv_hot) = (p.tokens, p.imgs, p.hot);
        self.snap_at = Some(at);
        self.restore()?;
        self.put_rpos(0, at);
        // the snapshot is still that of the last `save`: the next turn may go on from there
        if let Some((to, s)) = p.snaps.iter().rfind(|s| s.0 < at) {
            self.put(&stage, s, &self.snap, 0)?;
            self.snap_at = Some(*to);
        }
        p.snaps.retain(|s| s.0 <= at && s.0 < n);
        while p.snaps.len() > MARKS && shed(&mut p.snaps, 1) {}
        self.marks = p.snaps;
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
