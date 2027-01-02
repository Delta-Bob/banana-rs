//! Conversations other ones replaced, parked in host memory (ordinary memory: the experts take almost all the GPU may map).

use super::*;
use crate::convo::{WORTH, mem_available, reusable};

/// What parked conversations may take (a full 262k one with q4r KV: 1.3 GiB), and what they leave to other programs.
const PARKED: usize = 2 << 30;
const LEFT: usize = 2 << 30;
const STAGE: usize = 64 << 20;
/// The latest snapshots that go along, beside the state at the end.
const KEPT: usize = 2;

pub(super) struct Parked {
    tokens: Vec<u32>,
    images: Vec<Image>,
    /// The KV pages.
    kv: Vec<u8>,
    /// `Engine::snaps`
    snaps: Vec<(usize, Vec<u8>)>,
}

impl Parked {
    fn bytes(&self) -> usize {
        self.kv.len() + self.snaps.iter().map(|s| s.1.len()).sum::<usize>()
    }
}

impl Engine {
    /// Makes the conversation that shares the most with the prompt `ids` with `images` (first slot, content key) the active one,
    /// cut to what they share; returns how many tokens. One that loses much by it is parked first.
    pub fn resume(&mut self, ids: &[u32], images: &[(usize, u64)]) -> Result<usize> {
        let len = self.tokens.len();
        let here = reusable(&self.tokens, &self.images, self.snaps.iter().map(|s| s.0).chain([len]), ids, images);
        let there = |p: &Parked| reusable(&p.tokens, &p.images, p.snaps.iter().map(|s| s.0), ids, images);
        let best = self.parked.iter().map(there).enumerate().max_by_key(|p| p.1).filter(|p| p.1 > here);
        let back = best.map(|(i, at)| (self.parked.remove(i), at));
        // (a turn that only loses its end, its reasoning for one, is still the same conversation)
        if back.is_some() || here < len / 2 {
            if let Err(e) = self.park(back.as_ref().map_or(0, |b| b.0.bytes())) {
                eprintln!("  note      the last conversation is not kept: {e:#}");
            }
        }
        match back {
            Some((p, at)) => self.unpark(p, at),
            None => self.keep(ids, images),
        }
    }

    /// Copies the active conversation to host memory, if it is worth it and there is room beside `held` more bytes of parked
    /// ones; the oldest make room.
    fn park(&mut self, held: usize) -> Result<()> {
        if self.tokens.len() < WORTH {
            return Ok(());
        }
        let whole = self.catch_up()?;
        self.settle()?;
        let n = self.tokens.len();
        let kv = n.div_ceil(256) * self.pg as usize * 4096;
        let state = self.bufs[1].size as usize;
        let need = kv + (KEPT + 1) * state;
        let free = || mem_available().is_none_or(|m| m as usize >= need + LEFT);
        while need <= PARKED && !self.parked.is_empty() && (held + need + self.parked.iter().map(Parked::bytes).sum::<usize>() > PARKED || !free()) {
            self.parked.remove(0);
        }
        if need > PARKED || !free() {
            eprintln!("  note      no memory to keep the last conversation ({:.1} GiB): it will be read again", need as f64 / (1u64 << 30) as f64);
            return Ok(());
        }
        let stage = Buffer::new(&self.ctx, STAGE as u64, Mem::Readback)?;
        let mut snaps = Vec::new();
        for (at, b) in &self.snaps[self.snaps.len().saturating_sub(KEPT)..] {
            snaps.push((*at, self.fetch(&stage, b, state)?));
        }
        if whole && snaps.last().is_none_or(|s| s.0 < n) {
            snaps.push((n, self.fetch(&stage, &self.bufs[1], state)?));
        }
        let kv = self.fetch(&stage, &self.x.buf, kv)?;
        let images = self.images.iter().filter(|im| im.start < n).cloned().collect();
        self.parked.push(Parked { tokens: self.tokens.clone(), images, kv, snaps });
        Ok(())
    }

    /// Makes the first `at` tokens of `p` active, `at` one of its snapshots.
    fn unpark(&mut self, p: Parked, at: usize) -> Result<usize> {
        self.reset()?;
        let kv = at.div_ceil(256) * self.pg as usize * 4096;
        self.x.set_kv(kv as u64); // (moves the experts out of there)
        self.x.buf.write(0, &p.kv[..kv]);
        for (to, state) in p.snaps.into_iter().filter(|s| s.0 <= at) {
            let b = Buffer::new(&self.ctx, state.len() as u64, Mem::Upload)?;
            b.write(0, &state);
            self.snaps.push((to, b));
        }
        self.copy_state(&self.snaps[self.snaps.len() - 1].1, &self.bufs[1])?;
        (self.tokens, self.images, self.mtp_at) = (p.tokens, p.images, at);
        self.tokens.truncate(at);
        self.images.retain(|im| im.start < at);
        Ok(at)
    }

    /// After a `rewind`: puts the states before the tokens it took back in their place.
    fn settle(&mut self) -> Result<()> {
        if self.back == 0 {
            return Ok(());
        }
        let [_, live, scratch, mid] = &self.bufs;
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
        let Ok(path) = std::env::var("NEMOCHONK_GGUF") else { return Ok(()) };
        let tok = text::Tokenizer::from_gguf(&Gguf::open(&path)?)?;
        let ids = tok.encode(concat!(include_str!("../nemochonk.rs"), include_str!("experts.rs"), include_str!("long.rs")), false);
        let ids: Vec<u32> = ids.into_iter().cycle().take(44000).collect();
        let mtp = std::env::var_os("NEMOCHONK_MTP");
        let mut e = Engine::load_with(path, 262144, "q4r", mtp.as_ref().map(|p| p.as_ref()))?;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        eprintln!("  {:.1} GiB of RAM left", gib(mem_available().unwrap_or(0)));
        // where it goes on, and the logits as the prompt and a reply go in, with drafts of which the last is wrong
        // (by token: the drafts' are of the common ones and those of the context, in the order they came)
        type Scores = std::collections::HashMap<u32, u32>;
        let drafts = |(l, ids): (&[f32], &[u32])| ids.iter().zip(l).map(|(&id, l)| (id, l.to_bits())).collect::<Scores>();
        let turn = |e: &mut Engine, prompt: &[u32], reply: &[u32]| -> Result<(usize, Vec<Scores>)> {
            let (vocab, bits) = (e.vocab, |l: &[f32]| (0..).zip(l).map(|(id, l)| (id, l.to_bits())).collect::<Scores>());
            let at = e.resume(prompt, &[])?;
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
