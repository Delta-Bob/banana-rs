//! Conversations other ones replaced, parked in host memory (ordinary memory: the experts take almost all the GPU may map).

use super::*;
use crate::convo::{Snaps, WORTH, fits, loses, mem_available, reusable, shed};

/// What parked conversations may take (a full 262k one with q4r KV: 1.3 GiB), and what they leave to other programs.
const PARKED: usize = 2 << 30;
const LEFT: usize = 2 << 30;
const STAGE: usize = 64 << 20;
/// The latest snapshots that always go along, beside the state at the end; the others if there is room.
const KEPT: usize = 2;

pub(super) struct Parked {
    tokens: Vec<u32>,
    images: Vec<Image>,
    /// The KV pages.
    kv: Vec<u8>,
    /// q2r: its ring, and where it begins.
    ring: Vec<u8>,
    hot: usize,
    /// `Engine::snaps`, and the state at the end, if that is no snapshot.
    snaps: Snaps,
    end: bool,
}

impl Parked {
    fn bytes(&self) -> usize {
        self.kv.len() + self.ring.len() + self.snaps.iter().map(|s| s.1.len()).sum::<usize>()
    }

    /// A copy of its first `at` tokens, one of its snapshots; `kv`: their bytes.
    fn head(&self, at: usize, kv: usize) -> Self {
        Self {
            tokens: self.tokens[..at].to_vec(),
            images: self.images.iter().filter(|im| im.start < at).cloned().collect(),
            kv: self.kv[..kv].to_vec(),
            ring: self.ring.clone(),
            hot: self.hot,
            snaps: self.snaps.iter().filter(|s| s.0 <= at).cloned().collect(),
            end: false,
        }
    }
}

impl Engine {
    /// Makes the conversation that shares the most with the prompt `ids` with `images` (first slot, content key) the active one,
    /// cut to what they share; returns how many tokens. One that loses much by it is parked first; with `keep`, which means that
    /// others are still being written, one that loses anything.
    pub fn resume(&mut self, ids: &[u32], images: &[(usize, u64)], keep: bool) -> Result<usize> {
        let len = self.tokens.len();
        let here = reusable(&self.tokens, &self.images, self.snaps.iter().map(|s| s.0).chain([len]), ids, images);
        let there = |p: &Parked| reusable(&p.tokens, &p.images, p.snaps.iter().map(|s| s.0), ids, images);
        let best = self.parked.iter().map(there).enumerate().max_by_key(|p| p.1).filter(|p| p.1 > here);
        let back = best.map(|(i, at)| {
            let p = &self.parked[i];
            (if loses(at, p.snaps.iter().map(|s| s.0), p.tokens.len(), keep) { p.head(at, self.kv_bytes(at)) } else { self.parked.remove(i) }, at)
        });
        if back.is_some() || loses(here, self.snaps.iter().map(|s| s.0), len, keep) {
            if let Err(e) = self.park(back.as_ref().map_or(0, |b| b.0.bytes()), keep) {
                eprintln!("  note      the last conversation is not kept: {e:#}");
            }
        }
        match back {
            Some((p, at)) => self.unpark(p, at),
            None => self.keep(ids, images),
        }
    }

    fn kv_bytes(&self, n: usize) -> usize {
        n.div_ceil(256) * self.pg as usize * 4096
    }

    fn ring(&self) -> usize {
        if self.kvf == KV_Q2R { self.bufs[4].size as usize } else { 0 }
    }

    /// Whether conversations of these lengths may all be parked.
    pub fn parks(&self, lens: impl Iterator<Item = usize>) -> bool {
        let of = |n: usize| self.kv_bytes(n) as u64 + self.ring() as u64 + (KEPT + 1) as u64 * self.bufs[1].size;
        fits(lens.map(of).sum(), self.parked.iter().map(Parked::bytes).sum(), PARKED as u64)
    }

    /// Copies the active conversation to host memory, if it is worth it and there is room beside `held` more bytes of parked
    /// ones; the oldest make room.
    fn park(&mut self, held: usize, short: bool) -> Result<()> {
        if self.tokens.len() < if short { 1 } else { WORTH } {
            return Ok(());
        }
        let whole = self.catch_up()?;
        self.settle()?;
        let n = self.tokens.len();
        let kv = self.kv_bytes(n);
        let state = self.bufs[1].size as usize;
        let need = kv + self.ring() + (KEPT + 1) * state;
        let free = || mem_available().is_none_or(|m| m as usize >= need + LEFT);
        while need <= PARKED && !self.parked.is_empty() && (held + need + self.parked.iter().map(Parked::bytes).sum::<usize>() > PARKED || !free()) {
            if !self.parked.iter_mut().any(|p| shed(&mut p.snaps, KEPT + 1)) {
                self.parked.remove(0);
            }
        }
        if need > PARKED || !free() {
            eprintln!("  note      no memory to keep the last conversation ({:.1} GiB): it will be read again", need as f64 / (1u64 << 30) as f64);
            return Ok(());
        }
        let stage = Buffer::new(&self.ctx, STAGE as u64, Mem::Readback)?;
        let room = (PARKED - (held + need + self.parked.iter().map(Parked::bytes).sum::<usize>()).min(PARKED))
            .min(mem_available().map_or(0, |m| (m as usize).saturating_sub(need + LEFT)));
        let mut take: Snaps = self.snaps.iter().map(|s| (s.0, Vec::new())).collect();
        while take.len() > KEPT + room / state && shed(&mut take, KEPT) {}
        let mut snaps = Vec::new();
        for (at, b) in self.snaps.iter().filter(|s| take.iter().any(|t| t.0 == s.0)) {
            snaps.push((*at, self.fetch(&stage, b, state)?));
        }
        let end = whole && snaps.last().is_none_or(|s| s.0 < n);
        if end {
            self.keep_tails()?;
            snaps.push((n, self.fetch(&stage, &self.bufs[1], state)?));
        }
        let kv = self.fetch(&stage, &self.x.buf, kv)?;
        let ring = self.fetch(&stage, &self.bufs[4], self.ring())?;
        let images = self.images.iter().filter(|im| im.start < n).cloned().collect();
        self.parked.push(Parked { tokens: self.tokens.clone(), images, kv, ring, hot: self.hot, snaps, end });
        Ok(())
    }

    /// Makes the first `at` tokens of `p` active, `at` one of its snapshots.
    fn unpark(&mut self, p: Parked, at: usize) -> Result<usize> {
        self.reset()?;
        let kv = self.kv_bytes(at);
        self.x.set_kv(kv as u64); // (moves the experts out of there)
        self.x.buf.write(0, &p.kv[..kv]);
        if !p.ring.is_empty() {
            let b = Buffer::new(&self.ctx, p.ring.len() as u64, Mem::Upload)?;
            b.write(0, &p.ring);
            self.copy_state(&b, &self.bufs[4])?;
            self.hot = p.hot;
        }
        for (to, state) in p.snaps.into_iter().filter(|s| s.0 <= at) {
            let b = Buffer::new(&self.ctx, state.len() as u64, Mem::Upload)?;
            b.write(0, &state);
            if to == at {
                self.go_back(&b, at)?;
            }
            // (taking turns must not push out the snapshots that the next prompt may go on from)
            if !(p.end && to == p.tokens.len()) {
                self.snaps.push((to, b));
            }
        }
        (self.tokens, self.images, self.begun, self.mtp_at) = (p.tokens, p.images, at - 1, at);
        self.tokens.truncate(at);
        self.images.retain(|im| im.start < at);
        Ok(at)
    }

    /// After a `rewind`: puts the states before the tokens it took back in their place.
    fn settle(&mut self) -> Result<()> {
        if self.back == 0 {
            return Ok(());
        }
        let [_, live, scratch, mid, _] = &self.bufs;
        let c = &self.cmds[0];
        c.begin(false)?.transfer_barrier();
        for l in &self.layers {
            if let Mixer::Delta { state, mid: from, .. } = &l.mixer {
                c.copy(mid, from - mid.addr + ((self.back - 1) * STATE) as u64, live, state - live.addr, STATE as u64);
            }
        }
        let last = self.s.hidden - scratch.addr + ((self.tokens.len() - 1 - self.begun) * 2 * D) as u64;
        c.copy(scratch, last, live, live.size - 2 * D as u64, 2 * D as u64).transfer_barrier().end()?;
        c.submit_wait()?;
        self.back = 0;
        Ok(())
    }

    /// Reads the first n bytes of a GPU buffer.
    fn fetch(&self, stage: &Buffer, src: &Buffer, n: usize) -> Result<Vec<u8>> {
        let c = &self.cmds[0];
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let k = STAGE.min(n - out.len());
            c.begin(false)?.transfer_barrier().copy(src, out.len() as u64, stage, 0, k as u64).host_barrier().end()?;
            c.submit_wait()?;
            out.extend_from_slice(&stage.bytes_mut()[..k]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two conversations that take turns get the bits that each gets alone, and read no more; a prompt that was stopped goes on where
    /// it was. Set NEMOCHONK_GGUF, and NEMOCHONK_MTP for its block's.
    #[test]
    fn conversations_take_turns() -> Result<()> {
        take_turns("q4r")
    }

    /// (the prompts are longer than the ring)
    #[test]
    fn conversations_take_turns_q2r() -> Result<()> {
        take_turns("q2r")
    }

    fn take_turns(kv: &str) -> Result<()> {
        let Ok(path) = std::env::var("NEMOCHONK_GGUF") else { return Ok(()) };
        let tok = text::Tokenizer::from_gguf(&Gguf::open(&path)?)?;
        let ids = tok.encode(concat!(include_str!("../nemochonk.rs"), include_str!("experts.rs"), include_str!("long.rs")), false);
        let ids: Vec<u32> = ids.into_iter().cycle().take(44000).collect();
        let mtp = std::env::var_os("NEMOCHONK_MTP");
        let mut e = Engine::load_with(path, 262144, kv, mtp.as_ref().map(|p| p.as_ref()))?;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        eprintln!("  {:.1} GiB of RAM left", gib(mem_available().unwrap_or(0)));
        // where it goes on, and the logits as the prompt and a reply go in, with drafts of which the last is wrong
        // (by token: the drafts' are of the common ones and those of the context, in the order they came)
        type Scores = std::collections::HashMap<u32, u32>;
        let drafts = |(l, ids): (&[f32], &[u32])| ids.iter().zip(l).map(|(&id, l)| (id, l.to_bits())).collect::<Scores>();
        let turn = |e: &mut Engine, prompt: &[u32], reply: &[u32]| -> Result<(usize, Vec<Scores>)> {
            let (vocab, bits) = (e.vocab, |l: &[f32]| (0..).zip(l).map(|(id, l)| (id, l.to_bits())).collect::<Scores>());
            let at = e.resume(prompt, &[], false)?;
            let (most, last) = prompt.split_at(prompt.len() - 1);
            e.prefill(&most[at..])?;
            e.save()?;
            let mut out = vec![bits(&e.prefill(last)?)];
            for r in reply.chunks_exact(2) {
                if e.has_mtp() {
                    out.push(drafts(e.draft(&[r[0]])?));
                    assert!(prompt.iter().all(|t| out[out.len() - 1].contains_key(t)), "drafts know the context's tokens");
                }
                out.push(bits(&e.verify_view(&[r[0], 7])?[..vocab]));
                e.rewind(1);
                if e.has_mtp() {
                    out.push(drafts(e.draft(&[r[1]])?));
                }
                out.push(bits(&e.verify_view(&[r[1], 7])?[..vocab]));
                e.rewind(1);
            }
            Ok((at, out))
        };
        // of each: a prompt and a reply, the next turn, and one that has lost the last reply
        let equal = |a: &[Scores], b: &[Scores]| a.iter().zip(b).map(|(a, b)| {
            let both: Vec<_> = a.iter().filter_map(|(id, l)| Some((l, b.get(id)?))).collect();
            both.len() > a.len() / 2 && both.iter().all(|(a, b)| a == b)
        }).collect::<Vec<bool>>();
        let (a, b) = ids.split_at(24000);
        let turns = |t: &[u32]| [(t[..18000].to_vec(), t[18000..18008].to_vec()), (t[..18500].to_vec(), t[18500..18506].to_vec()), ([&t[..18499], &t[19000..19400]].concat(), t[19400..19402].to_vec())];
        let (a, b) = (turns(a), turns(&b[..20000]));
        let mut alone = Vec::new();
        for t in [&a, &b] {
            e.reset()?;
            for (prompt, reply) in t {
                alone.push(turn(&mut e, prompt, reply)?);
            }
            assert!(e.parked.is_empty(), "turns of one conversation");
        }
        e.reset()?;
        for i in 0..3 {
            for (k, t) in [&a, &b].into_iter().enumerate() {
                let start = std::time::Instant::now();
                let (at, out) = turn(&mut e, &t[i].0, &t[i].1)?;
                let (at0, out0) = &alone[3 * k + i];
                eprintln!("  turn {i} of {k}: from {at} (alone {at0}), {:.2} s", start.elapsed().as_secs_f64());
                let same = equal(&out, out0);
                assert!(at == *at0 && same.iter().all(|&s| s), "turn {i} of {k}: {same:?}");
            }
        }
        eprintln!("  parked: {:.2} GiB, {:.1} GiB of RAM left", gib(e.parked.iter().map(Parked::bytes).sum::<usize>() as u64), gib(mem_available().unwrap_or(0)));
        // (a stop, and the other conversation between)
        let prompt = [&b[2].0[..], &a[0].0].concat();
        e.reset()?;
        e.parked.clear();
        let whole = turn(&mut e, &prompt, &[])?;
        e.reset()?;
        let mut read = 0;
        assert!(e.prefill_with(&prompt[..prompt.len() - 1], &mut |n| { read = n; false })?.is_empty());
        assert!(read < prompt.len() / 2 && e.tokens.len() == read, "stopped at {read}");
        turn(&mut e, &a[0].0, &a[0].1)?;
        let (at, out) = turn(&mut e, &prompt, &[])?;
        assert!(at == read && equal(&out, &whole.1) == [true], "after a stop at {read}: from {at}");
        Ok(())
    }
}
