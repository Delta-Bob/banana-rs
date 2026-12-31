//! The prompt cache. The global layers' KV is append-only, so going back to an earlier position only needs the ring
//! buffers of that time (with a half-size cache, those have the newest positions of all layers): `save` keeps some
//! (`Snap`s). `resume` puts a prompt into one of the sessions: one it goes on from, or a copy of what it shares with any
//! other. A conversation another one replaces moves to host memory (`Parked`).

use anyhow::{Context as _, Result};
use vk::{Buffer, Mem};

use super::{Engine, KV_PAGE, Session};
use crate::convo::{Image, PARKED_BYTES, WORTH, reusable};

/// Snapshots per conversation (~70 MB each, ~90 with a half-size cache).
const SNAPS: usize = 16;
/// ... when RAM is short.
pub(super) const FEW_SNAPS: usize = 4;
/// Conversations of fewer tokens than this are read again rather than parked: an agent's first turns are worth it already.
const SMALL: usize = 512;

pub(super) struct Snap {
    pub at: usize,
    /// The session's then.
    cold: usize,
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

    fn reusable(&self, ids: &[u32], images: &[(usize, u64)]) -> usize {
        reusable(&self.tokens, &self.images, ends(&self.snaps, self.tokens.len()), ids, images)
    }
}

/// The positions a conversation of n tokens can go on from.
fn ends(snaps: &[Snap], n: usize) -> impl Iterator<Item = usize> {
    snaps.iter().map(|s| s.at).chain([n])
}

/// Drops the snapshot closest to its neighbours: never the first (the system prompt's), the last or the one at `keep`.
fn thin(snaps: &mut Vec<Snap>, keep: usize) -> Snap {
    let i = (1..snaps.len() - 1).filter(|&i| snaps[i].at != keep).min_by_key(|&i| snaps[i + 1].at - snaps[i - 1].at).unwrap();
    snaps.remove(i)
}

impl Session {
    /// How much of the conversation a prompt can keep.
    fn keeps(&self, ids: &[u32], images: &[(usize, u64)]) -> usize {
        reusable(&self.tokens, &self.images, ends(&self.snaps, self.tokens.len()), ids, images)
    }
}

impl Engine {
    /// Snapshots the current position.
    pub fn save(&mut self) -> Result<()> {
        self.save_keeping(0)
    }

    /// `save`, without dropping the snapshot at `keep` to make room.
    fn save_keeping(&mut self, keep: usize) -> Result<()> {
        let (at, cold) = (self.on().pos, self.on().cold);
        if self.saved() == Some(at) {
            return Ok(());
        }
        let size = self.on().rings.size;
        let n = self.on().snaps.len();
        let rings = if n < FEW_SNAPS || n < SNAPS && self.spare(self.sessions.len(), size) { Buffer::new(&self.ctx, size, Mem::Readback)? } else { thin(&mut self.on_mut().snaps, keep).rings };
        self.begin()?;
        self.cmd.copy(&self.on().rings, 0, &rings, 0, size).end()?;
        self.cmd.submit_wait()?;
        self.on_mut().snaps.push(Snap { at, cold, rings });
        Ok(())
    }

    /// Frees some RAM: the oldest parked conversation, or a snapshot of the session with the most. False: there is none to spare.
    pub(super) fn forget(&mut self) -> bool {
        if !self.parked.is_empty() {
            self.parked.remove(0);
            return true;
        }
        let s = self.sessions.iter_mut().max_by_key(|s| s.snaps.len()).filter(|s| s.snaps.len() > FEW_SNAPS);
        s.map(|s| thin(&mut s.snaps, usize::MAX)).is_some()
    }

    /// The last snapshot's position.
    pub fn saved(&self) -> Option<usize> {
        self.on().snaps.last().map(|s| s.at)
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
        self.stage.settle()?;
        self.on_mut().snaps.retain(|s| s.at <= at);
        self.begin()?;
        let s = self.on();
        let &Snap { cold, ref rings, .. } = s.snaps.last().filter(|s| s.at == at).context("no snapshot there")?;
        self.cmd.copy(rings, 0, &s.rings, 0, rings.size).end()?;
        self.cmd.submit_wait()?;
        let s = self.on_mut();
        (s.pos, s.cold) = (at, cold);
        let bytes = (self.kept(self.cur) * self.stride / 2) as u64;
        let s = self.on_mut();
        s.scan = None;
        s.tokens.truncate(at);
        s.images.retain(|im| im.start < at);
        s.global.iter_mut().try_for_each(|b| b.trim(bytes))
    }

    /// The most tokens `resume` could keep.
    pub fn reusable(&self, ids: &[u32], images: &[(usize, u64)]) -> usize {
        self.parked.iter().map(|p| p.reusable(ids, images)).chain(self.sessions.iter().map(|s| s.keeps(ids, images))).max().unwrap_or(0)
    }

    /// Makes a session not in `busy` (a bit each) the current one, with as much of a prompt as any known conversation
    /// shares with it; the prompt goes on from the returned position. What it replaces, if there cannot be another session, is
    /// parked.
    pub fn resume(&mut self, ids: &[u32], images: &[(usize, u64)], busy: u32) -> Result<usize> {
        let free = |i: &usize| busy >> i & 1 == 0;
        let mut keeps: Vec<usize> = self.sessions.iter().map(|s| s.keeps(ids, images)).collect();
        let parked = self.parked.iter().map(|p| p.reusable(ids, images)).max().filter(|&p| p > 0);
        let at = self.reusable(ids, images);
        // a session that goes on: from its last prompt's end, or losing little. What only starts like it may be another agent
        // with the same system prompt. Else the emptiest or longest unused one
        let on = |s: &Session| s.snaps.last().is_some_and(|l| at >= l.at) || s.pos - at < SMALL;
        let goes_on = (0..keeps.len()).filter(free).find(|&i| keeps[i] == at && on(&self.sessions[i]));
        // rather than replace a conversation that may go on, it gets a session of its own; small requests are not worth one
        if goes_on.is_none() && ids.len() >= SMALL && (0..keeps.len()).filter(free).all(|i| self.sessions[i].pos >= SMALL) && self.add_session()? {
            keeps.push(0);
        }
        let i = goes_on.or_else(|| (0..keeps.len()).filter(free).min_by_key(|&i| (self.sessions[i].pos >= SMALL, self.sessions[i].used)));
        let i = i.context("every session is busy")?;
        self.select(i);
        if goes_on.is_none() && self.on().pos - keeps[i] >= SMALL {
            self.park(keeps[i])?;
        }
        if keeps[i] == at {
            if at < self.on().pos {
                self.back_to(at)?;
            }
        } else if parked == Some(at) {
            // `park` may have dropped it
            let Some(p) = self.parked.iter().rposition(|p| p.reusable(ids, images) == at) else { self.reset()?; return Ok(0) };
            let p = self.parked.remove(p);
            self.unpark(p, at)?;
        } else {
            let from = keeps.iter().position(|&k| k == at).unwrap();
            self.fork(from, at)?;
        }
        // those of a prompt that was not read to its end
        self.on_mut().images.retain(|im| im.start < at);
        Ok(at)
    }

    /// Tokens in the sessions' caches, what they share counted once.
    pub fn held(&self) -> usize {
        let common = |a: &Session, b: &Session| (a.global[0].common(&b.global[0]) as usize / (self.stride / 2)).min(a.pos).min(b.pos);
        self.sessions.iter().enumerate().map(|(i, s)| s.pos - self.sessions[..i].iter().map(|o| common(s, o)).max().unwrap_or(0)).sum()
    }

    /// Parks sessions not in `busy`, the longest unused first, until the pool has room for `more` tokens, and for `prompt`
    /// (images, tokens that will come from a session) beyond what a session knows of it. False: there is none.
    pub fn make_way(&mut self, more: usize, prompt: Option<(&[u32], &[(usize, u64)], usize)>, busy: u32) -> Result<bool> {
        loop {
            let keeps: Vec<usize> = self.sessions.iter().map(|s| prompt.map_or(0, |(ids, images, _)| s.keeps(ids, images))).collect();
            let known = keeps.iter().copied().max().unwrap();
            if self.held() + more + prompt.map_or(0, |(ids, _, coming)| ids.len() - known.max(coming)) <= self.pool {
                return Ok(true);
            }
            let idle = (0..keeps.len()).filter(|&i| busy >> i & 1 == 0 && self.sessions[i].pos > 0);
            let Some(i) = idle.min_by_key(|&i| (known > 0 && keeps[i] == known, self.sessions[i].used)) else { return Ok(false) };
            self.select(i);
            self.park(self.on().pos)?;
            self.reset()?;
        }
    }

    /// Copies to the current session what another one has read by now of a prompt without images, if that is more than its
    /// own start of it. Returns where the prompt goes on.
    pub fn catch_up(&mut self, ids: &[u32]) -> Result<usize> {
        let (at, from) = self.sessions.iter().enumerate().map(|(i, s)| (s.keeps(ids, &[]), i)).max().unwrap();
        if at > self.on().pos {
            self.fork(from, at)?;
        }
        Ok(self.on().pos)
    }

    /// Makes the first `at` tokens of session `from` the current one's too. They share the caches' whole pages.
    fn fork(&mut self, from: usize, at: usize) -> Result<()> {
        self.reset()?;
        let cur = self.cur;
        let a = &self.sessions[from];
        let cold = a.snaps.iter().find(|s| s.at == at).map_or(a.cold, |s| s.cold);
        let s = self.on_mut();
        (s.pos, s.cold) = (at, cold);
        let bytes = (self.kept(cur) * self.stride / 2) as u64;
        let [a, b] = self.sessions.get_disjoint_mut([from, cur]).unwrap();
        a.global.iter().zip(&mut b.global).try_for_each(|(x, y)| y.share(x, bytes))?;
        self.make_room(cur, self.kept(cur))?;
        self.begin()?;
        let (a, b) = (&self.sessions[from], self.on());
        let whole = bytes / KV_PAGE * KV_PAGE;
        if whole < bytes {
            a.global.iter().zip(&b.global).for_each(|(x, y)| { self.cmd.copy(x, whole, y, whole, bytes - whole); });
        }
        let rings = a.snaps.iter().find(|s| s.at == at).map_or(&a.rings, |s| &s.rings);
        self.cmd.copy(rings, 0, &b.rings, 0, rings.size).end()?;
        self.cmd.submit_wait()?;
        let (tokens, images) = (a.tokens[..at].to_vec(), a.images.iter().filter(|im| im.start < at).cloned().collect());
        let s = self.on_mut();
        (s.tokens, s.images) = (tokens, images);
        self.save()
    }

    /// Copies the current conversation to host memory, if it is worth it; it can still go `back_to(at)`.
    fn park(&mut self, at: usize) -> Result<()> {
        if self.on().pos < SMALL {
            return Ok(());
        }
        self.save_keeping(at)?;
        let bytes = (self.kept(self.cur) * self.stride / 2) as u64;
        let s = self.on();
        let need = bytes * s.global.len() as u64 + s.snaps.len() as u64 * s.rings.size;
        while !self.spare(self.sessions.len(), need) {
            if self.parked.is_empty() {
                return Ok(());
            }
            self.parked.remove(0);
        }
        self.begin()?;
        let s = self.on();
        let kv = Buffer::new(&self.ctx, (bytes * s.global.len() as u64).max(4), Mem::Readback)?;
        for (i, b) in s.global.iter().enumerate().filter(|_| bytes > 0) {
            self.cmd.copy(b, 0, &kv, i as u64 * bytes, bytes);
        }
        let mut snaps = Vec::new();
        for s in s.snaps.iter().filter(|s| s.at <= at) {
            let rings = Buffer::new(&self.ctx, s.rings.size, Mem::Readback)?;
            self.cmd.copy(&s.rings, 0, &rings, 0, rings.size);
            snaps.push(Snap { at: s.at, cold: s.cold, rings });
        }
        self.cmd.end()?;
        self.cmd.submit_wait()?;
        let s = self.on_mut();
        let snaps = std::mem::replace(&mut s.snaps, snaps);
        let p = Parked { tokens: s.tokens.clone(), images: s.images.clone(), snaps, kv };
        // an older copy of the same conversation is of no more use
        self.parked.retain(|q| !p.tokens.starts_with(&q.tokens));
        self.keep(p);
        Ok(())
    }

    /// Parks `p` as the most recent, and drops the oldest past the limit.
    fn keep(&mut self, p: Parked) {
        self.parked.push(p);
        while self.parked.len() > 1 && self.parked.iter().map(Parked::bytes).sum::<u64>() > PARKED_BYTES {
            self.parked.remove(0);
        }
    }

    /// Makes the first `at` tokens of `p` the current conversation. If that leaves much of it out, it also stays parked.
    fn unpark(&mut self, mut p: Parked, at: usize) -> Result<()> {
        self.reset()?;
        let &Snap { cold, ref rings, .. } = p.snaps.iter().find(|s| s.at == at).context("no snapshot there")?;
        let all = p.kv.size / self.on().global.len() as u64;
        let s = self.on_mut();
        (s.pos, s.cold) = (at, cold);
        let kept = self.kept(self.cur);
        let bytes = (kept * self.stride / 2) as u64;
        self.make_room(self.cur, kept)?;
        self.begin()?;
        let s = self.on();
        for (i, b) in s.global.iter().enumerate().filter(|_| bytes > 0) {
            self.cmd.copy(&p.kv, i as u64 * all, b, 0, bytes);
        }
        self.cmd.copy(rings, 0, &s.rings, 0, rings.size).end()?;
        self.cmd.submit_wait()?;
        let s = self.on_mut();
        s.tokens = p.tokens[..at].to_vec();
        s.images = p.images.iter().filter(|im| im.start < at).cloned().collect();
        s.snaps.clear();
        s.global.iter_mut().try_for_each(|b| b.trim(bytes))?;
        if p.tokens.len() - at >= WORTH {
            self.keep(p);
            return self.save();
        }
        p.snaps.retain(|s| s.at <= at);
        self.on_mut().snaps = p.snaps;
        Ok(())
    }
}
