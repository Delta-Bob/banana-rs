//! Where the experts are: the most used in slots in VRAM, which is all the GPU reads, the others in slots in RAM (`ram`). A
//! missing one is copied straight into a VRAM slot (it is mapped: ~24 GB/s, 0.1 ms each), in place of the least used.
//! Slots also use the part of the KV cache that the context has not reached.
//!
//! VRAM and RAM together have room for all of them and some twice. Those next to leave VRAM are copied back to RAM ahead of
//! time (`tend`), in place of second copies of those that will stay longest; so leaving takes no time, and the file is read
//! only once. Only if too little RAM is free do the least used stay in the file.
//!
//! In a step of a few tokens each layer's router also runs a layer early (`foresee`): half of what is missing is then there in time.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Release}};
use std::time::Instant;

use anyhow::{Result, ensure};
use model::ggml::GgmlType;
use model::gguf::{Gguf, Tensor};
use model::nemochonk::{EXPERTS, USED};
use rayon::prelude::*;
use vk::{Buffer, Context, HostEvent, Mem};

use super::FEW;
use crate::Rec;
use crate::cache::{load_profile, save_profile};
use crate::convo::mem_available;
use crate::lin::gpu_row_bytes;
use super::ram::{Load, Move, Part, Ram, to_gpu};

/// Of the usage scores, per token: those that are saved, and the recent ones. The expert with the least recent + LONG x
/// saved score leaves VRAM first: a fifth fewer misses than with either alone (traces at 8k and 131k).
const DECAY: f32 = 0.995;
const RECENT: f32 = 0.98;
const LONG: f32 = 0.05;
const PIECE: usize = 256 << 10;
/// RAM for second copies, a quarter of it if there is no more, and what is left to others.
const TWICE: usize = 1 << 30;
const RAM_SPARE: usize = 2 << 30;
/// Experts on their way back to RAM at once, ahead of time.
const SAVES: usize = 32;
/// Added to the score of an expert that has no copy in RAM, when choosing which leaves.
const ALONE: f32 = 1e6;
/// Of the guess of what a layer will choose, the surest per token that are brought in ahead, and at most how many in all.
const SURE: usize = 10;
const AHEAD: usize = 20;
const NONE: u32 = u32::MAX;

/// The usage scores' file: another with the MTP block.
fn profile(layers: usize) -> &'static str {
    if layers > 28 { "nemochonk-mtp.profile" } else { "nemochonk.profile" }
}

/// Where layer li's routes are in a step of a few tokens.
pub fn route_at(li: usize) -> usize {
    4 * USED * FEW * li
}

/// And where the guess of them is.
pub fn guess_at(li: usize) -> usize {
    route_at(li + 32)
}

/// Threads that spin while steps follow each other, and sleep a few milliseconds after the last job.
struct Pool {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct Shared {
    /// The current batch, (its number << 32) | (its next job << 16) | its jobs, and how many of them are done.
    state: AtomicU64,
    done: AtomicUsize,
    /// Its `&&(dyn Fn(usize) + Sync)`
    f: AtomicUsize,
    quit: AtomicBool,
}

impl Shared {
    /// Does jobs of the current batch until none is left.
    fn work(&self) {
        let mut s = self.state.load(Acquire);
        while (s >> 16 & 0xffff) < (s & 0xffff) {
            let f = self.f.load(Acquire);
            match self.state.compare_exchange_weak(s, s + (1 << 16), AcqRel, Acquire) {
                Ok(_) => {
                    // SAFETY: `run` waits for this job, so its closure is alive; f was read while the batch was the current one
                    unsafe { (*(f as *const &(dyn Fn(usize) + Sync)))((s >> 16 & 0xffff) as usize) };
                    self.done.fetch_add(1, AcqRel);
                    s = self.state.load(Acquire);
                }
                Err(now) => s = now,
            }
        }
    }
}

impl Pool {
    fn new(n: usize) -> Self {
        let shared = Arc::new(Shared::default());
        let threads = (0..n).map(|_| {
            let s = shared.clone();
            std::thread::spawn(move || {
                let (mut last, mut seen) = (Instant::now(), 0);
                while !s.quit.load(Acquire) {
                    let batch = s.state.load(Acquire) >> 32;
                    if batch != seen {
                        (last, seen) = (Instant::now(), batch);
                        s.work();
                    } else if last.elapsed().as_millis() > 5 {
                        std::thread::park();
                        last = Instant::now();
                    } else {
                        (0..32).for_each(|_| std::hint::spin_loop());
                    }
                }
            })
        }).collect();
        Self { shared, threads }
    }

    fn wake(&self) {
        self.threads.iter().for_each(|t| t.thread().unpark());
    }

    /// f(0) .. f(n - 1), on this thread too.
    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        assert!(n < 1 << 16);
        if n == 0 {
            return;
        }
        let s = &self.shared;
        s.done.store(0, Release);
        s.f.store(&f as *const _ as usize, Release);
        s.state.store((s.state.load(Acquire) >> 32).wrapping_add(1) << 32 | n as u64, Release);
        s.work();
        while s.done.load(Acquire) < n {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Release);
        self.wake();
        self.threads.drain(..).for_each(|t| drop(t.join()));
    }
}

/// A MoE layer's experts.
pub struct Layer {
    pub up: Tensor,
    pub down: Tensor,
    /// Bytes of the up matrix (the down matrix is behind it), and of both.
    pub down_off: usize,
    size: usize,
    class: usize,
    /// Each expert's slot in VRAM, and in RAM (which may still be on its way there).
    slot: Vec<u32>,
    home: Vec<u32>,
}

/// A slot in RAM. `busy`: a thread is writing to it.
struct Home {
    owner: Option<(usize, usize)>,
    busy: bool,
}

/// A fetch, and which of its parts are an expert's up matrix and its down matrix.
#[derive(Clone, Copy)]
struct Fetch {
    k: usize,
    up: usize,
    down: usize,
}

/// Experts of a long prompt that run together: where in VRAM each is and its assignments, how many in all, and the part of lent VRAM they pass through.
#[derive(Default)]
pub struct Group {
    pub experts: Vec<(u64, Vec<u32>)>,
    pub rows: usize,
    pub part: Option<usize>,
}

impl Group {
    fn add(&mut self, at: u64, rows: Vec<u32>) {
        self.rows += rows.len();
        self.experts.push((at, rows));
    }
}

/// An expert to bring for a group, and where in VRAM.
pub struct Passing {
    group: usize,
    e: usize,
    to: u64,
}

struct Slot {
    off: u64,
    class: usize,
    owner: Option<(usize, usize)>,
    /// The last round that used it.
    round: u64,
    /// Being copied to RAM: it stays until then.
    saving: bool,
    /// About to be given up: a copy in RAM is not a second one.
    leaving: bool,
    /// The copy engine is filling it, or was (`Ram::landed`).
    fetch: Option<Fetch>,
}

pub struct Experts {
    pub layers: Vec<Layer>,
    slots: Vec<Slot>,
    /// Those with a `fetch`.
    flying: Vec<usize>,
    ram: Ram,
    homes: Vec<Home>,
    /// Per class: its part of `homes`.
    class_homes: Vec<std::ops::Range<usize>>,
    /// How many VRAM slots are `saving`.
    saving: usize,
    /// There is less RAM than the experts need.
    short: bool,
    /// At most a tenth less.
    pub(super) streams: bool,
    scores: Vec<Vec<f32>>,
    recent: Vec<Vec<f32>>,
    /// KV bytes in use: slots below are not usable.
    kv_used: u64,
    pub buf: Arc<Buffer>,
    /// Addresses of the experts [layer][512].
    pub table: Buffer,
    pub round: u64,
    /// Copies for the steps of a few tokens, where waking rayon's threads would take as long as the copy.
    pool: Pool,
    round_few: bool,
    pub uses: u64,
    pub misses: u64,
    /// Of the misses, those read from the file, and the experts copied back to RAM.
    pub from_file: u64,
    pub saves: u64,
}

impl Layer {
    /// Expert e in the mapped file.
    fn bytes(&self, e: usize) -> [&'static [u8]; 2] {
        [&self.up, &self.down].map(|t| {
            let n = t.data.len() / EXPERTS;
            &t.data[e * n..(e + 1) * n]
        })
    }
}

impl Experts {
    /// `buf`: KV (up to `kv_max` bytes), then slots. `pairs`: every MoE layer's up and down experts.
    pub fn new(ctx: &Arc<Context>, buf: Arc<Buffer>, kv_max: u64, pairs: Vec<(Tensor, Tensor)>) -> Result<Self> {
        let bytes = |t: &Tensor| gpu_row_bytes(t.ty, t.cols()) * t.rows() / EXPERTS;
        let mut layers: Vec<Layer> = pairs.into_iter().map(|(up, down)| {
            let down_off = bytes(&up).next_multiple_of(256);
            Layer { size: (down_off + bytes(&down)).next_multiple_of(256), up, down, down_off, class: 0, slot: vec![NONE; EXPERTS], home: vec![NONE; EXPERTS] }
        }).collect();
        // Layers of about the same size share slots.
        let mut order: Vec<usize> = (0..layers.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(layers[i].size));
        let mut classes: Vec<(usize, usize)> = Vec::new(); // slot size, layers
        for i in order {
            if classes.last().is_none_or(|c| layers[i].size * 100 < c.0 * 92) {
                classes.push((layers[i].size, 0));
            }
            classes.last_mut().unwrap().1 += 1;
            layers[i].class = classes.len() - 1;
        }
        // From the end down, always one for the class with the fewest per layer: so each keeps its share as the KV grows.
        let (mut slots, mut end, mut n) = (Vec::new(), buf.size, vec![0; classes.len()]);
        loop {
            let c = (0..classes.len()).min_by_key(|&c| (n[c] * 1000) / classes[c].1).unwrap();
            let Some(off) = end.checked_sub(classes[c].0 as u64) else { break };
            slots.push(Slot { off, class: c, owner: None, round: 0, saving: false, leaving: false, fetch: None });
            n[c] += 1;
            end = off;
        }
        // RAM for those that VRAM has no slot for once the KV cache is full, and for second copies.
        let with = |twice: usize| -> Vec<usize> {
            classes.iter().enumerate().map(|(c, &(size, layers))| {
                let all = layers * EXPERTS;
                let vram = slots.iter().filter(|s| s.class == c && s.off >= kv_max).count();
                (all - vram.min(all) + (twice / classes.len()).div_ceil(size)).min(all)
            }).collect()
        };
        let bytes = |n: &[usize]| n.iter().zip(&classes).map(|(n, c)| n * c.0).sum::<usize>();
        let room = (mem_available().unwrap_or(0) as usize).saturating_sub(RAM_SPARE);
        let mut want = (1..=4).rev().map(|k| with(TWICE / 4 * k)).find(|w| bytes(w) <= room).unwrap_or_else(|| with(TWICE / 4));
        let need = bytes(&want);
        let (short, streams) = (need > room, need / 10 * 9 <= room);
        if short {
            want.iter_mut().for_each(|n| *n = (*n as f64 * room as f64 / need as f64) as usize);
            let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
            eprintln!("  note      the experts need {:.1} GiB of RAM and there are {:.1}: the least used are read from disk again and again, which is slow", gib(need), gib(room));
        }
        // The driver's memory first, the same share of it for every class.
        let (mut homes, mut class_homes, mut sizes) = (Vec::new(), Vec::new(), Vec::new());
        for (&n, c) in want.iter().zip(&classes) {
            class_homes.push(homes.len()..homes.len() + n);
            sizes.extend((0..n).map(|i| (i as f32 / n as f32, homes.len() + i, c.0)));
            homes.extend((0..n).map(|_| Home { owner: None, busy: false }));
        }
        sizes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let sizes: Vec<_> = sizes.into_iter().map(|s| (s.1, s.2)).collect();
        let ram = Ram::new(ctx, buf.clone(), &sizes, classes[0].0)?;
        let table = Buffer::new(ctx, (layers.len() * EXPERTS * 8) as u64, Mem::Rebar)?;
        let scores = load_profile(profile(layers.len()), layers.len(), EXPERTS);
        let recent = vec![vec![0.0; EXPERTS]; layers.len()];
        let mut me = Self { layers, slots, flying: Vec::new(), ram, homes, class_homes, saving: 0, short, streams, scores, recent, kv_used: 0, buf, table, round: 2, pool: Pool::new(5), round_few: false, uses: 0, misses: 0, from_file: 0, saves: 0 };
        me.fill_best()?;
        Ok(me)
    }

    /// Starts with the most used.
    fn fill_best(&mut self) -> Result<()> {
        for i in 0..self.layers.len() {
            let c = self.layers[i].class;
            let n = self.slots.iter().filter(|s| s.class == c && s.off >= self.kv_used).count() / self.layers.iter().filter(|l| l.class == c).count();
            let mut best: Vec<usize> = (0..EXPERTS).collect();
            best.sort_by(|&a, &b| self.scores[i][b].total_cmp(&self.scores[i][a]));
            best.truncate(n);
            self.round += 2;
            while self.place(i, &best)? < best.len() {
                self.round += 2;
            }
        }
        (self.misses, self.from_file) = (0, 0);
        Ok(())
    }

    /// Reads the experts that are not in VRAM into RAM, the most used first, and second copies of those that will leave VRAM
    /// first. All of them before the first step: after it the file is not needed. (Not in `new`: the memory is to be free by then.)
    pub fn load(&mut self) {
        let mut loads = Vec::new();
        for (c, homes) in self.class_homes.iter().enumerate() {
            let mut all: Vec<(bool, f32, usize, usize)> = Vec::new();
            for (i, l) in self.layers.iter().enumerate().filter(|(_, l)| l.class == c) {
                all.extend((0..EXPERTS).map(|e| (l.slot[e] != NONE, self.scores[i][e], i, e)));
            }
            all.sort_by(|a, b| a.0.cmp(&b.0).then(if a.0 { a.1.total_cmp(&b.1) } else { b.1.total_cmp(&a.1) }));
            for (n, (_, _, i, e)) in all.into_iter().enumerate() {
                let l = &mut self.layers[i];
                let Some(h) = homes.clone().nth(n) else {
                    l.bytes(e).into_iter().for_each(Gguf::release);
                    continue;
                };
                l.home[e] = h as u32;
                (self.homes[h].owner, self.homes[h].busy) = (Some((i, e)), true);
                let [up, down] = l.bytes(e);
                loads.push(Load { slot: h, parts: [(l.up.ty, up, 0), (l.down.ty, down, l.down_off)] });
            }
        }
        loads.sort_by_key(|l| l.parts[0].1.as_ptr()); // (as they are in the file)
        self.ram.load(loads);
        while self.homes.iter().any(|h| h.busy) {
            let m = self.ram.wait();
            self.arrived(m);
        }
    }

    /// Whether there is RAM for `n` bytes more, before `load`.
    pub fn room(&self, n: usize) -> bool {
        !self.short && mem_available().unwrap_or(0) as usize > RAM_SPARE + self.ram.untouched() + n
    }

    /// How much an expert is worth in VRAM.
    fn score(&self, l: usize, e: usize) -> f32 {
        self.recent[l][e] + LONG * self.scores[l][e]
    }

    /// Whether slot `s` can be filled at once: the GPU does not use it, and its expert has a copy in RAM.
    fn is_spare(&self, s: usize) -> bool {
        let s = &self.slots[s];
        s.off >= self.kv_used && s.round + 2 <= self.round && !s.saving && s.fetch.is_none() && s.owner.is_none_or(|(l, e)| self.layers[l].home[e] != NONE)
    }

    /// The `n` slots of a class that are worth least, the least first, of those that can be filled at once and are not of
    /// layer li's experts `need`.
    fn spare(&self, class: usize, n: usize, li: usize, need: &[usize]) -> Vec<usize> {
        let mut best: Vec<(f32, usize)> = Vec::with_capacity(n + 1);
        for (i, s) in self.slots.iter().enumerate() {
            if n == 0 || s.class != class || !self.is_spare(i) {
                continue;
            }
            let score = s.owner.map_or(-1.0, |(l, e)| self.score(l, e));
            if best.len() == n && score >= best[n - 1].0 || s.owner.is_some_and(|(l, e)| l == li && need.contains(&e)) {
                continue;
            }
            best.truncate(n - 1);
            best.insert(best.partition_point(|b| b.0 <= score), (score, i));
        }
        best.into_iter().map(|b| b.1).collect()
    }

    /// A copy to RAM is done, or failed.
    fn arrived(&mut self, (h, ok): (usize, bool)) {
        let home = &mut self.homes[h];
        home.busy = false;
        let (l, e) = home.owner.unwrap();
        if !ok {
            home.owner = None;
            self.layers[l].home[e] = NONE;
        }
        if let Some(s) = self.slots.get_mut(self.layers[l].slot[e] as usize) && s.saving {
            s.saving = false;
            self.saving -= 1;
        }
    }

    /// Takes note of the copies that are done.
    fn settle(&mut self) {
        while let Some(m) = self.ram.poll() {
            self.arrived(m);
        }
        self.settle_fetches();
    }

    /// Starts to copy the expert in VRAM slot `s` to RAM: in place of the second copy of the one that will stay in VRAM
    /// longest (`ahead`: only if that is longer than this one), else, if RAM is short, of one that is worth less.
    fn save(&mut self, s: usize, ahead: bool) -> bool {
        let (l, e) = self.slots[s].owner.unwrap();
        let score = self.score(l, e);
        let mut best: Option<(f32, usize)> = None;
        for h in self.class_homes[self.slots[s].class].clone() {
            let home = &self.homes[h];
            if home.busy {
                continue;
            }
            let Some((ol, oe)) = home.owner else {
                best = Some((f32::MAX, h));
                break;
            };
            let other = self.score(ol, oe);
            let rank = if let Some(o) = self.slots.get(self.layers[ol].slot[oe] as usize) {
                if o.leaving || o.fetch.is_some() || ahead && other <= score { continue }
                ALONE + other
            } else if self.short && other < score {
                -other
            } else {
                continue;
            };
            if best.is_none_or(|b| rank > b.0) {
                best = Some((rank, h));
            }
        }
        let Some((_, h)) = best else { return false };
        if let Some((l, e)) = self.homes[h].owner.replace((l, e)) {
            self.layers[l].home[e] = NONE;
        }
        self.homes[h].busy = true;
        self.layers[l].home[e] = h as u32;
        self.slots[s].saving = true;
        self.saving += 1;
        self.saves += 1;
        self.ram.save(Move { slot: h, from: self.slots[s].off, size: self.layers[l].size });
        true
    }

    /// Waits for the fetch into slot `s`, or for all.
    fn land(&mut self, s: Option<usize>) {
        while self.flying.iter().any(|&f| s.is_none_or(|s| s == f)) {
            self.settle_fetches();
        }
    }

    /// Takes note of the fetches that are done.
    fn settle_fetches(&mut self) {
        let (ram, slots) = (&self.ram, &self.slots);
        let (done, on): (Vec<usize>, Vec<usize>) = self.flying.iter().partition(|&&s| slots[s].fetch.is_some_and(|f| ram.landed(f.k, f.down)));
        self.flying = on;
        // (a fetch is forgotten once all of its experts are there)
        let done: Vec<usize> = done.into_iter().filter_map(|s| self.slots[s].fetch.take()).map(|f| f.k).collect();
        done.into_iter().filter(|&k| !self.flying.iter().any(|&s| self.slots[s].fetch.is_some_and(|f| f.k == k))).for_each(|k| self.ram.forget(k));
    }

    /// `save` now, if need be once there is a place that a thread is done with.
    fn save_now(&mut self, s: usize) -> bool {
        while !self.save(s, false) {
            if !self.homes[self.class_homes[self.slots[s].class].clone()].iter().any(|h| h.busy) {
                // (the copies that are being read are not taken)
                if self.flying.is_empty() {
                    return false;
                }
                self.land(None);
                continue;
            }
            let m = self.ram.wait();
            self.arrived(m);
        }
        true
    }

    /// Between steps: has those that will leave VRAM next copied to RAM, in the background.
    pub fn tend(&mut self) {
        self.settle();
        for c in 0..self.class_homes.len() {
            let mut all: Vec<(f32, usize)> = self.slots.iter().enumerate().filter(|(_, s)| s.class == c && s.off >= self.kv_used)
                .filter_map(|(i, s)| s.owner.map(|(l, e)| (self.score(l, e), i))).collect();
            // as many as there are second copies, less some for those that must go now
            let twice = self.homes[self.class_homes[c].clone()].iter().filter(|h| h.owner.is_none_or(|(l, e)| self.has(l, e))).count();
            let n = (twice * 3 / 4).min(all.len());
            if n == 0 {
                continue;
            }
            if n < all.len() {
                all.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0));
                all.truncate(n);
            }
            all.retain(|&(_, i)| self.slots[i].owner.is_some_and(|(l, e)| self.layers[l].home[e] == NONE));
            all.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, i) in all {
                if self.saving >= SAVES * (c + 1) / self.class_homes.len() || !self.save(i, true) {
                    break;
                }
            }
        }
    }

    pub fn has(&self, li: usize, e: usize) -> bool {
        self.layers[li].slot[e] != NONE
    }

    /// Slots in the first `used` bytes of the KV cache are given up.
    pub fn set_kv(&mut self, used: u64) {
        self.settle();
        self.land(None);
        let gone: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].off < used && self.slots[i].owner.is_some()).collect();
        gone.iter().for_each(|&i| self.slots[i].leaving = true);
        for &i in &gone {
            let (l, e) = self.slots[i].owner.unwrap();
            if self.layers[l].home[e] == NONE {
                self.save_now(i);
            }
        }
        while gone.iter().any(|&i| self.slots[i].saving) {
            let m = self.ram.wait();
            self.arrived(m);
        }
        self.kv_used = used;
        for i in gone {
            self.slots[i].leaving = false;
            let (l, e) = self.slots[i].owner.take().unwrap();
            self.layers[l].slot[e] = NONE;
        }
    }

    /// The offset of `bytes` behind the KV cache in use, from slots given up for it: free until the next step.
    pub fn lend(&mut self, bytes: u64) -> Result<u64> {
        let off = self.kv_used;
        ensure!(off + bytes <= self.buf.size, "too little VRAM for the image");
        self.set_kv(off + bytes);
        self.kv_used = off;
        Ok(off)
    }

    /// Whether long prompts can have experts pass through lent VRAM: almost all that are not in VRAM are in RAM. (A few may come
    /// from the file, but the GPU must not wait for them for seconds.)
    pub fn streams(&self) -> bool {
        self.streams
    }

    /// Lends `bytes` behind a KV cache of `kv` bytes, until `passed`; returns their offset.
    pub fn pass(&mut self, kv: u64, bytes: u64) -> Result<u64> {
        ensure!(kv + bytes <= self.buf.size, "too little VRAM for the prompt");
        self.set_kv(kv + bytes);
        while self.homes.iter().any(|h| h.busy) {
            let m = self.ram.wait();
            self.arrived(m);
        }
        Ok(kv)
    }

    pub fn passed(&mut self, kv: u64) {
        self.kv_used = kv;
    }

    /// In which batches the experts that layer li chose (`ids` [t][10]) run, and what has to be brought for it: first those in
    /// VRAM, then the others, each batch of them in the next of `parts` parts of `room` bytes from offset `at` on.
    pub fn plan(&mut self, li: usize, ids: &[u32], at: u64, room: usize, parts: usize, most: usize) -> (Vec<Group>, Vec<Passing>) {
        self.observe(li, ids);
        let mut rows = vec![Vec::new(); EXPERTS];
        ids.iter().enumerate().for_each(|(a, &e)| rows[e as usize].push(a as u32));
        let used = rows.into_iter().enumerate().filter(|(_, r)| !r.is_empty());
        let (there, missing): (Vec<_>, Vec<_>) = used.partition(|(e, _)| self.has(li, *e));
        let (mut groups, mut passing): (Vec<Group>, Vec<Passing>) = (Vec::new(), Vec::new());
        let size = self.layers[li].size;
        for (e, r) in there {
            let at = self.buf.addr + self.slots[self.layers[li].slot[e] as usize].off;
            if groups.last().is_none_or(|g| g.rows + r.len() > most) {
                groups.push(Group::default());
            }
            groups.last_mut().unwrap().add(at, r);
        }
        let first = groups.len();
        for (e, r) in missing {
            if groups.len() == first || groups.last().is_some_and(|g| g.rows + r.len() > most || (g.experts.len() + 1) * size > room) {
                groups.push(Group { part: Some((groups.len() - first) % parts), ..Group::default() });
            }
            let (group, g) = (groups.len() - 1, groups.last_mut().unwrap());
            let to = at + (g.part.unwrap() * room + g.experts.len() * size) as u64;
            passing.push(Passing { group, e, to });
            g.add(self.buf.addr + to, r);
        }
        self.misses += passing.len() as u64;
        (groups, passing)
    }

    /// Brings what `plan` listed while the GPU runs the groups: sets `there` of a group once its experts are, and fills a part
    /// again after the GPU has set `done` of the group that had it.
    pub fn bring(&mut self, li: usize, passing: &[Passing], parts: usize, there: &[HostEvent], done: &[HostEvent]) -> Result<()> {
        let groups: Vec<&[Passing]> = passing.chunk_by(|a, b| a.group == b.group).collect();
        let (mut sent, mut set) = (0, 0);
        let mut flying: Vec<Vec<(usize, usize)>> = Vec::new();
        let size = self.layers[li].size;
        while set < groups.len() {
            if sent < groups.len() && (sent < parts || done[groups[sent - parts][0].group].is_set()?) {
                let (fast, slow): (Vec<&Passing>, Vec<&Passing>) = groups[sent].iter().partition(|p| {
                    let h = self.layers[li].home[p.e] as usize;
                    h < self.homes.len() && self.ram.fetchable(h)
                });
                let mut on = Vec::new();
                let mut own = slow;
                // (both copy engines, in turn)
                for (i, c) in fast.chunks(8).enumerate() {
                    let parts: Vec<Part> = c.iter().map(|p| Part { slot: self.layers[li].home[p.e] as usize, at: 0, to: p.to, size }).collect();
                    match self.ram.fetch(&parts, i % 2 == 0)? {
                        Some(k) => on.push((k, parts.len() - 1)),
                        None => own.extend(c),
                    }
                }
                let (l, ram, base) = (&self.layers[li], &self.ram, self.buf.ptr() as usize);
                let from: Vec<(usize, usize, Option<&[u8]>)> = own.iter().map(|p| {
                    (p.e, base + p.to as usize, (l.home[p.e] != NONE).then(|| ram.bytes(l.home[p.e] as usize, size)))
                }).collect();
                from.into_par_iter().for_each(|(e, dst, b)| {
                    // SAFETY: lent VRAM, which the GPU is done with, a place for each expert
                    unsafe {
                        if let Some(b) = b {
                            std::ptr::copy_nonoverlapping(b.as_ptr(), dst as *mut u8, size);
                        } else {
                            let [up, down] = l.bytes(e);
                            to_gpu(l.up.ty, up, dst as *mut u8);
                            to_gpu(l.down.ty, down, (dst + l.down_off) as *mut u8);
                        }
                    }
                });
                flying.push(on);
                sent += 1;
            }
            if set < sent && flying[set].iter().all(|&(k, i)| self.ram.landed(k, i)) {
                flying[set].iter().for_each(|f| self.ram.forget(f.0));
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                there[groups[set][0].group].set()?;
                set += 1;
            }
            std::hint::spin_loop();
        }
        Ok(())
    }

    /// Brings the first of `need` into VRAM for this round, as many as there is room for; returns how many. The
    /// slots of this round and the one before are not touched: the GPU may be reading them. Fewer than there is room for if
    /// too many had to be copied to RAM first, but for a step of a few tokens: there some may still be on their way.
    pub fn place(&mut self, li: usize, need: &[usize]) -> Result<usize> {
        let class = self.layers[li].class;
        let missing = need.iter().filter(|&&e| !self.has(li, e)).count();
        // the least used, the least last; those needed now are not among them
        let mut free: Vec<(f32, usize)> = Vec::new();
        self.settle();
        loop {
            if missing == 0 {
                break;
            }
            free.clear();
            for (i, s) in self.slots.iter().enumerate() {
                if s.class != class || s.off < self.kv_used || s.round + 2 > self.round || s.saving || s.fetch.is_some() {
                    continue;
                }
                let score = s.owner.map_or(-1.0, |(l, e)| self.score(l, e) + if self.layers[l].home[e] == NONE { ALONE } else { 0.0 });
                if free.len() == missing && score >= free[0].0 || s.owner.is_some_and(|(l, e)| l == li && need.contains(&e)) {
                    continue;
                }
                if free.len() == missing {
                    free.remove(0);
                }
                let at = free.partition_point(|f| f.0 > score);
                free.insert(at, (score, i));
            }
            if free.len() == missing || self.saving == 0 {
                break;
            }
            let m = self.ram.wait();
            self.arrived(m);
        }
        // Those with no copy in RAM go there now.
        free.iter().for_each(|f| self.slots[f.1].leaving = true);
        let alone = free.partition_point(|f| f.0 >= ALONE);
        let mut kept = 0; // of them, those that RAM has no room for
        for k in (0..alone).rev() {
            if !self.save_now(free[k].1) {
                kept = k + 1;
                break;
            }
        }
        while free[kept..alone].iter().any(|f| self.slots[f.1].saving) {
            let m = self.ram.wait();
            self.arrived(m);
        }
        free.iter().for_each(|f| self.slots[f.1].leaving = false);
        if !self.short && !self.round_few && kept < free.len() {
            free.drain(..kept);
        }
        let (mut jobs, mut sent, mut own, mut done, mut new) = (Vec::new(), Vec::new(), Vec::new(), 0, 0);
        for &e in need {
            let mut s = self.layers[li].slot[e];
            if s == NONE {
                let Some((_, i)) = free.pop() else { break };
                if let Some((l, e)) = self.slots[i].owner.replace((li, e)) {
                    self.layers[l].slot[e] = NONE;
                }
                s = i as u32;
                self.layers[li].slot[e] = s;
                self.table.write((li * EXPERTS + e) * 8, &[self.buf.addr + self.slots[i].off]);
                let (l, off) = (&self.layers[li], self.slots[i].off as usize);
                new += 1;
                self.slots[i].round = self.round;
                done += 1;
                if self.homes.get(l.home[e] as usize).is_some_and(|h| !h.busy) {
                    // (the copy engine is twice as fast)
                    let fetch = self.round_few && self.ram.fetchable(l.home[e] as usize);
                    if fetch { &mut sent } else { &mut own }.push((i, (l.home[e] as usize, off as u64, l.size)));
                    continue;
                }
                self.from_file += 1;
                l.bytes(e).into_iter().for_each(Gguf::will_need);
                for (t, at) in [(&l.up, 0), (&l.down, l.down_off)] {
                    let n = t.data.len() / EXPERTS;
                    // whole blocks (IQ3_S ones grow by 2 bytes, see `gpu_rows`)
                    let (b, g) = (t.ty.block_bytes(), gpu_row_bytes(t.ty, t.ty.block_len()));
                    let step = PIECE / b * b;
                    jobs.extend((0..n).step_by(step).map(|o| {
                        (Some(t.ty), &t.data[e * n + o..e * n + (o + step).min(n)], off + at + o / b * g)
                    }));
                }
                continue;
            }
            self.slots[s as usize].round = self.round;
            done += 1;
        }
        self.misses += new as u64;
        if !sent.is_empty() {
            // all up matrices first: the GPU starts with those
            let down = self.layers[li].down_off;
            let ups = sent.iter().map(|&(_, (slot, to, _))| Part { slot, at: 0, to, size: down });
            let downs = sent.iter().map(|&(_, (slot, to, n))| Part { slot, at: down, to: to + down as u64, size: n - down });
            let parts: Vec<Part> = ups.chain(downs).collect();
            match self.ram.fetch(&parts, true)? {
                Some(k) => for (j, &(i, _)) in sent.iter().enumerate() {
                    self.slots[i].fetch = Some(Fetch { k, up: j, down: sent.len() + j });
                    self.flying.push(i);
                },
                None => own.append(&mut sent),
            }
        }
        for (_, (h, off, n)) in own {
            jobs.extend(self.ram.bytes(h, n).chunks(PIECE).enumerate().map(|(k, b)| (None, b, off as usize + k * PIECE)));
        }
        let base = self.buf.ptr() as usize;
        let copy = |(ty, src, at): (Option<GgmlType>, &[u8], usize)| {
            let dst = (base + at) as *mut u8;
            // SAFETY: the slots are disjoint, inside the mapped buffer, and not in use by the GPU
            unsafe {
                match ty {
                    Some(ty) => to_gpu(ty, src, dst),
                    None => std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()),
                }
            }
        };
        if self.round_few {
            self.pool.run(jobs.len(), &|i| copy(jobs[i]));
        } else {
            jobs.into_par_iter().for_each(copy);
        }
        // those that the copy engine brings, now or since `foresee`
        for &e in if self.round_few { &[] } else { &need[..done] } {
            self.land(Some(self.layers[li].slot[e] as usize));
        }
        Ok(done)
    }

    /// Ends the command buffer that chose layer li's experts for `tn` tokens, and has `record(self, k, rows by expert)` put
    /// the use of them into the next one, k, once they are in VRAM; in several if they do not fit at once.
    #[allow(clippy::too_many_arguments)]
    pub fn fetch<P>(
        &mut self, li: usize, tn: usize, r: &Rec<'_, P>, routed: &[HostEvent; 2], routes: &Buffer, waits: &mut [f64; 2],
        mut record: impl FnMut(&Self, usize, &[(usize, Vec<u32>)]) -> Result<()>,
    ) -> Result<()> {
        let t = Instant::now();
        r.cmd().end()?;
        r.cmd().submit()?;
        while !routed[r.cur.get()].is_set()? {
            std::hint::spin_loop();
        }
        waits[0] += t.elapsed().as_secs_f64();
        let ids: Vec<u32> = routes.read(0, tn * USED);
        ensure!(ids.iter().all(|&e| e < EXPERTS as u32), "bad expert ids");
        self.observe(li, &ids);
        let mut rows = vec![Vec::new(); EXPERTS];
        ids.iter().enumerate().for_each(|(a, &e)| rows[e as usize].push(a as u32));
        let mut need: Vec<(usize, Vec<u32>)> = rows.into_iter().enumerate().filter(|(_, r)| !r.is_empty()).collect();
        need.sort_by_key(|(e, _)| !self.has(li, *e)); // those that are there first
        while !need.is_empty() {
            // the buffer to record into, and with it the round before the last, are done
            let k = r.cur.get() ^ 1;
            r.cmds[k].wait()?;
            self.round += 1;
            let t = Instant::now();
            let ids: Vec<usize> = need.iter().map(|n| n.0).collect();
            let mut n = self.place(li, &ids)?;
            if n == 0 {
                r.cmd().wait()?;
                self.round += 1;
                n = self.place(li, &ids)?;
                ensure!(n > 0, "no room for the experts");
            }
            waits[1] += t.elapsed().as_secs_f64();
            r.cur.set(k);
            routed[k].reset()?;
            r.cmd().begin(false)?.barrier();
            record(self, k, &need[..n])?;
            need.drain(..n);
            if !need.is_empty() {
                r.cmd().end()?;
                r.cmd().submit()?;
            }
        }
        Ok(())
    }

    /// Whether a step of `tn` tokens has written a layer's choices at `at`: they were u32::MAX before.
    pub fn chosen(routes: &Buffer, at: usize, tn: usize) -> bool {
        // SAFETY: inside the mapped buffer, and aligned
        (0..tn * USED).all(|i| unsafe { (routes.ptr().add(at) as *const u32).add(i).read_volatile() } != u32::MAX)
    }

    /// Before `serve`s: the copying threads take a moment to wake.
    pub fn wake(&self) {
        self.pool.wake();
    }

    /// For a step of a few tokens that is running already: brings in the experts that layer li chose (`routes`: its part),
    /// while the GPU does the mixer.
    pub fn serve(&mut self, li: usize, tn: usize, events: &[[HostEvent; 2]], routes: &Buffer, waits: &mut [f64; 2]) -> Result<()> {
        let t = Instant::now();
        while !Self::chosen(routes, route_at(li), tn) {
            std::hint::spin_loop();
        }
        let t1 = Instant::now();
        let mut ids: Vec<u32> = routes.read(route_at(li), tn * USED);
        ensure!(ids.iter().all(|&e| e < EXPERTS as u32), "bad expert ids");
        self.observe(li, &ids);
        ids.sort_unstable();
        ids.dedup();
        // (the GPU is done with the layers before)
        self.round += 2;
        let ids: Vec<usize> = ids.into_iter().map(|e| e as usize).collect();
        self.round_few = true;
        let n = self.place(li, &ids);
        self.round_few = false;
        ensure!(n? == ids.len(), "no room for the experts");
        // the GPU starts once the up matrices are there
        for &e in &ids {
            if let Some(f) = self.slots[self.layers[li].slot[e] as usize].fetch {
                while !self.ram.landed(f.k, f.up) {
                    std::hint::spin_loop();
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        events[li][0].set()?;
        ids.iter().for_each(|&e| self.land(Some(self.layers[li].slot[e] as usize)));
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        events[li][1].set()?;
        *waits = [waits[0] + (t1 - t).as_secs_f64(), waits[1] + t1.elapsed().as_secs_f64()];
        // (28 trunk layers; the MTP block's is alone)
        if li + 1 < 28 && events.len() > li + 1 {
            self.foresee(li + 1, tn, routes)?;
        }
        Ok(())
    }

    /// After layer li's `serve`, while the GPU works on it: brings in the experts that the next layer will likely choose
    /// (its router's picks from the streams as they are now, its logits corrected by how far off they were lately: 76% are
    /// right, without that 70%), until it has chosen. Only in place of those
    /// with a copy in RAM: nothing here waits.
    pub fn foresee(&mut self, li: usize, tn: usize, routes: &Buffer) -> Result<()> {
        while !Self::chosen(routes, guess_at(li), tn) {
            if Self::chosen(routes, route_at(li), tn) {
                return Ok(());
            }
            std::hint::spin_loop();
        }
        let ids: Vec<u32> = routes.read(guess_at(li), tn * USED);
        ensure!(ids.iter().all(|&e| e < EXPERTS as u32), "bad expert ids");
        self.settle();
        let (class, size) = (self.layers[li].class, self.layers[li].size);
        let (mut sent, mut own) = (Vec::new(), Vec::new());
        // (the slots of the layer that runs now stay, and those filled here until their layer has run)
        self.round += 1;
        // the surest of every token first
        let mut want: Vec<usize> = Vec::new();
        for e in (0..SURE).flat_map(|k| (0..tn).map(move |t| t * USED + k)).map(|i| ids[i] as usize) {
            let h = self.layers[li].home[e] as usize;
            if want.len() < AHEAD && !self.has(li, e) && self.homes.get(h).is_some_and(|h| !h.busy) && !want.contains(&e) {
                want.push(e);
            }
        }
        let keep: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
        let spare = self.spare(class, want.len(), li, &keep);
        for (&e, &i) in want.iter().zip(&spare) {
            let h = self.layers[li].home[e] as usize;
            let engine = self.ram.fetchable(h);
            if !engine && Self::chosen(routes, route_at(li), tn) {
                break;
            }
            if let Some((l, o)) = self.slots[i].owner.replace((li, e)) {
                self.layers[l].slot[o] = NONE;
            }
            self.slots[i].round = self.round;
            self.layers[li].slot[e] = i as u32;
            let off = self.slots[i].off;
            self.table.write((li * EXPERTS + e) * 8, &[self.buf.addr + off]);
            if engine { &mut sent } else { &mut own }.push((i, (h, off, size)));
        }
        if !sent.is_empty() {
            let down = self.layers[li].down_off;
            let parts: Vec<Part> = sent.iter().flat_map(|&(_, (slot, to, n))| {
                [(0, down), (down, n - down)].map(|(at, size)| Part { slot, at, to: to + at as u64, size })
            }).collect();
            match self.ram.fetch(&parts, false)? {
                Some(k) => for (j, &(i, _)) in sent.iter().enumerate() {
                    self.slots[i].fetch = Some(Fetch { k, up: 2 * j, down: 2 * j + 1 });
                    self.flying.push(i);
                },
                None => own.append(&mut sent),
            }
        }
        for (_, (h, off, _)) in own {
            let (b, dst) = (self.ram.bytes(h, size), self.buf.ptr() as usize + off as usize);
            // SAFETY: the slot is inside the mapped buffer, the chunks are disjoint, and the GPU does not read it before `ready`
            self.pool.run(b.len().div_ceil(PIECE), &|k| unsafe {
                let b = &b[k * PIECE..((k + 1) * PIECE).min(b.len())];
                std::ptr::copy_nonoverlapping(b.as_ptr(), (dst + k * PIECE) as *mut u8, b.len());
            });
        }
        Ok(())
    }

    /// Counts the picks of a layer [t][10] (of the last tokens, if there are many).
    pub fn observe(&mut self, li: usize, ids: &[u32]) {
        let ids = &ids[ids.len().saturating_sub(256 * USED)..];
        self.uses += ids.len() as u64;
        for (s, decay) in [(&mut self.scores[li], DECAY), (&mut self.recent[li], RECENT)] {
            let f = decay.powi((ids.len() / USED) as i32);
            s.iter_mut().for_each(|s| *s *= f);
            ids.iter().for_each(|&e| s[e as usize] += 1.0);
        }
    }

    pub fn save_profile(&self) {
        save_profile(profile(self.layers.len()), &self.scores);
    }
}
