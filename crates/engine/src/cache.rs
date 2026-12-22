//! VRAM cache for the outer layers' experts (which otherwise live in RAM and are read over PCIe).
//!
//! An expert is reached through its layer's address table, so caching one is: copy its blob into a VRAM
//! slot, then point its table entry there. Kernels decode the same bytes the same way wherever they live,
//! so placement changes speed only, never results. Usage scores decay per token and persist across runs.
//!
//! Layers whose blobs have the same slot size share a class (`fmt`). Slots come from a dedicated cache buffer
//! and from unused KV pages (`set_kv`). As the context grows into a slot, its expert goes back to host memory.
//! Prefill borrows a contiguous region as scratch (`borrow`, `give_back`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use vk::{Buffer, Cmd, Context, Mem, Pipeline, PipelineOptions, Push};

const DECAY: f32 = 0.995;
const SWAPS_PER_TOKEN: usize = 16;
const SAVE_EVERY: usize = 512; // tokens between profile saves (a server is usually killed, never dropped)
const MARGIN: f32 = 0.5; // a swap must win by this much decayed usage (hysteresis)

/// One outer layer: its experts in host memory the GPU reads over PCIe.
pub struct OuterLayer {
    pub run: usize,
    /// slot class: layers of a class have blobs of at most its slot size
    pub fmt: usize,
    #[allow(dead_code)] // owns the experts' host memory
    pub ram: Buffer,
    pub blob: u64,
    /// each expert's address in `ram`; None: it lives in VRAM for good (never cached, always a hit)
    pub home: Vec<Option<u64>>,
    /// host pointer to the layer's address table, one entry per expert (in mapped VRAM)
    pub table: *mut u64,
}

struct Slot {
    fmt: usize,
    /// buffer: own[fmt], or the KV buffer; offset in it
    kv: bool,
    off: u64,
    addr: u64,
    owner: Option<(usize, usize)>, // (outer layer index, expert)
    usable: bool,
}

pub struct ExpertCache {
    /// shader copy host -> VRAM (about 5x the copy engine's speed from host memory)
    copy: Pipeline,
    /// swaps in flight on `cmd`, on the second queue: they run alongside the next decode (which does not read
    /// their slots: nothing points there until `finish`). Started after the kernels that read
    /// the evicted experts have finished.
    pending: Option<Vec<(usize, usize, usize)>>,
    cmd: Cmd,
    layers: Vec<OuterLayer>,
    own: Option<Buffer>,
    kv: Option<Buffer>,
    /// slot size per class
    size: Vec<u64>,
    slots: Vec<Slot>,
    n_experts: usize,
    profile: Option<PathBuf>,
    /// tokens observed since the profile was last saved
    unsaved: usize,
    slot_of: Vec<Vec<Option<usize>>>,
    /// decayed usage per layer run (all runs, so the profile survives a change of which layers are outer)
    scores: Vec<Vec<f32>>,
    run_to_layer: Vec<Option<usize>>,
    pub hits: u64,
    pub uses: u64,
    /// KV bytes in use; the region lent to prefill (address, bytes)
    kv_used: u64,
    lent: Option<(u64, u64)>,
}

/// `~/.cache/banana/<name>`, where usage scores persist between runs.
fn profile_path(name: &str) -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/banana").join(name))
}

/// Usage scores [run][expert] from the profile file `name` (zeros if there is none, or of another shape).
pub fn load_profile(name: &str, n_runs: usize, n_experts: usize) -> Vec<Vec<f32>> {
    let mut scores = vec![vec![0f32; n_experts]; n_runs];
    if let Some(b) = profile_path(name).and_then(|p| std::fs::read(p).ok())
        && b.len() == 4 * n_runs * n_experts
    {
        for (s, row) in scores.iter_mut().zip(b.chunks_exact(4 * n_experts)) {
            for (v, c) in s.iter_mut().zip(row.chunks_exact(4)) {
                *v = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
    }
    scores
}

/// Replaces the profile file whole, so being killed half way leaves the old one.
fn write_profile(p: &Path, b: &[u8]) {
    let tmp = p.with_extension("tmp");
    let _ = std::fs::create_dir_all(p.parent().unwrap());
    let _ = std::fs::write(&tmp, b).and_then(|()| std::fs::rename(&tmp, p));
}

impl ExpertCache {
    /// Divides the dedicated cache and unused KV space according to each class's host weight bytes.
    /// Fills the available slots using the expert scores from the profile file `name`.
    pub fn new(ctx: &Arc<Context>, layers: Vec<OuterLayer>, n_runs: usize, own: u64, kv: Option<Buffer>, n_experts: usize, name: &str) -> Result<Self> {
        let n_fmt = layers.iter().map(|l| l.fmt + 1).max().unwrap_or(0);
        let size: Vec<u64> = (0..n_fmt).map(|f| layers.iter().filter(|l| l.fmt == f).map(|l| l.blob).max().unwrap_or(1)).collect();
        let mut class_bytes = vec![0; n_fmt];
        for layer in &layers {
            class_bytes[layer.fmt] += size[layer.fmt] * layer.home.iter().flatten().count() as u64;
        }
        let total = class_bytes.iter().sum::<u64>().max(1);
        let share = |bytes: u64, weight: u64| (bytes as u128 * weight as u128 / total as u128) as u64;
        let counts: Vec<_> = size.iter().zip(&class_bytes).map(|(&size, &bytes)| share(own, bytes) / size).collect();
        let own_bytes = counts.iter().zip(&size).map(|(count, size)| count * size).sum::<u64>();
        let own = (own_bytes > 0).then(|| Buffer::with_priority(ctx, own_bytes, Mem::Device, 0.8)).transpose()?;
        let mut slots = Vec::new();
        if let Some(buffer) = &own {
            let mut off = 0;
            for (fmt, &count) in counts.iter().enumerate() {
                for _ in 0..count {
                    slots.push(Slot { fmt, kv: false, off, addr: buffer.addr + off, owner: None, usable: true });
                    off += size[fmt];
                }
            }
        }
        if let Some(b) = kv.as_ref().filter(|_| n_fmt > 0) {
            // Interleave classes so each retains a share as the context grows into the buffer.
            // Carry the rounding remainder into the next stripe to avoid wasting KV space.
            let mut end = b.size;
            let min_slot = *size.iter().min().unwrap();
            while end >= min_slot {
                let bytes = end.min(256 << 20);
                let before = end;
                for (fmt, &weight) in class_bytes.iter().enumerate() {
                    let count = share(bytes, weight) / size[fmt];
                    for _ in 0..count {
                        end -= size[fmt];
                        slots.push(Slot { fmt, kv: true, off: end, addr: b.addr + end, owner: None, usable: true });
                    }
                }
                if end == before {
                    break;
                }
            }
        }
        let mut run_to_layer = vec![None; n_runs];
        for (i, l) in layers.iter().enumerate() {
            run_to_layer[l.run] = Some(i);
        }
        let scores = load_profile(name, n_runs, n_experts);
        let profile = profile_path(name);
        let mut me = Self {
            pending: None,
            cmd: Cmd::new2(ctx)?,
            copy: Pipeline::new(ctx, "blob_copy", shaders::BLOB_COPY, &PipelineOptions { subgroup_size: Some(32), ..Default::default() })?,
            slot_of: vec![vec![None; n_experts]; layers.len()],
            layers,
            own,
            kv,
            size,
            slots,
            n_experts,
            profile,
            unsaved: 0,
            scores,
            run_to_layer,
            hits: 0,
            uses: 0,
            kv_used: 0,
            lent: None,
        };
        me.fill()?;
        Ok(me)
    }

    fn score(&self, (i, e): (usize, usize)) -> f32 {
        self.scores[self.layers[i].run][e]
    }

    /// Uncached experts of class f, hottest first.
    fn hot(&self, f: usize) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = (0..self.layers.len())
            .filter(|&i| self.layers[i].fmt == f)
            .flat_map(|i| (0..self.n_experts).map(move |e| (i, e)))
            .filter(|&(i, e)| self.layers[i].home[e].is_some() && self.slot_of[i][e].is_none())
            .collect();
        v.sort_by(|&a, &b| self.score(b).total_cmp(&self.score(a)).then(a.1.cmp(&b.1)));
        v
    }

    /// Puts the hottest uncached experts into the empty usable slots.
    fn fill(&mut self) -> Result<()> {
        let mut moves = Vec::new();
        for f in 0..self.size.len() {
            let empty = (0..self.slots.len()).filter(|&s| {
                let sl = &self.slots[s];
                sl.fmt == f && sl.usable && sl.owner.is_none()
            });
            moves.extend(empty.zip(self.hot(f)).map(|(s, (i, e))| (s, i, e)));
        }
        self.apply(&moves)
    }

    /// Sends slot s's expert back to host memory.
    fn evict(&mut self, s: usize) {
        if let Some((i, e)) = self.slots[s].owner.take() {
            let l = &self.layers[i];
            unsafe { l.table.add(e).write_volatile(l.home[e].unwrap()) };
            self.slot_of[i][e] = None;
        }
    }

    /// Makes the slots in the KV in use or in the lent region unusable (their experts go back to host memory),
    /// the others usable, and fills the free ones.
    fn update(&mut self) -> Result<()> {
        self.finish()?;
        for s in 0..self.slots.len() {
            let (a, b) = (self.slots[s].addr, self.slots[s].addr + self.size[self.slots[s].fmt]);
            let in_kv = self.slots[s].kv && self.slots[s].off < self.kv_used;
            let in_lent = self.lent.is_some_and(|(la, lb)| a < la + lb && la < b);
            self.slots[s].usable = !in_kv && !in_lent;
            if !self.slots[s].usable {
                self.evict(s);
            }
        }
        self.fill()
    }

    /// The KV buffer's first `used` bytes are (about to be) in use: no expert may stay there.
    pub fn set_kv(&mut self, used: u64) -> Result<()> {
        if used == self.kv_used {
            return Ok(());
        }
        self.kv_used = used;
        self.update()
    }

    /// Lends `bytes` of VRAM to prefill, with the KV in use growing to `used` bytes: the end of the KV buffer when
    /// that leaves room, else the end of the cache buffer; None if neither is big enough.
    pub fn borrow(&mut self, bytes: u64, used: u64) -> Result<Option<u64>> {
        assert!(self.lent.is_none());
        let at = match (&self.kv, &self.own) {
            (Some(k), _) if k.size >= used + bytes => k.addr + k.size - bytes,
            (_, Some(b)) if b.size >= bytes => b.addr + b.size - bytes,
            _ => return Ok(None),
        };
        self.lent = Some((at, bytes));
        self.kv_used = used;
        self.update()?;
        Ok(Some(at))
    }

    /// Lend scratch that remains valid as the primary sequence grows into its KV buffer.
    pub fn borrow_own(&mut self, bytes: u64) -> Result<Option<u64>> {
        assert!(self.lent.is_none());
        let Some(buffer) = self.own.as_ref().filter(|b| b.size >= bytes) else {
            return Ok(None);
        };
        let at = buffer.addr + buffer.size - bytes;
        self.lent = Some((at, bytes));
        self.update()?;
        Ok(Some(at))
    }

    /// Takes the lent region back (the KV now `used` bytes) and refills the free slots.
    pub fn give_back(&mut self, used: u64) -> Result<()> {
        self.lent = None;
        self.kv_used = used;
        self.update()
    }

    pub(crate) fn kv_buffer(&self) -> &Buffer {
        self.kv.as_ref().expect("Qwen4 KV buffer")
    }

    pub fn cached_bytes(&self) -> u64 {
        self.slots.iter().filter(|s| s.usable).map(|s| self.size[s.fmt]).sum()
    }

    /// Consider every sequence's routes before choosing which experts to swap into VRAM.
    pub fn observe_batch(&mut self, ids: &[u32], width: usize) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let busy = self.pending.is_some() && !self.cmd.done();
        if !busy {
            self.finish()?;
        }
        let count = ids.len() / width;
        let decay = DECAY.powi(count as i32);
        for s in &mut self.scores {
            s.iter_mut().for_each(|v| *v *= decay);
        }
        self.unsaved += count;
        if self.unsaved >= SAVE_EVERY
            && let Some(p) = self.profile.clone()
        {
            self.unsaved = 0;
            let b = self.profile_bytes();
            std::thread::spawn(move || write_profile(&p, &b)); // (a slow disk must not hold up decode)
        }
        let mut cand = Vec::new();
        for (token, routes) in ids.chunks_exact(width).enumerate() {
            let weight = DECAY.powi((count - 1 - token) as i32);
            for (run, chunk) in routes.chunks_exact(8).enumerate() {
                let layer = self.run_to_layer[run];
                for &e in chunk {
                    let e = e as usize;
                    self.scores[run][e] += weight;
                    if let Some(i) = layer {
                        self.uses += 1;
                        if self.layers[i].home[e].is_none() || self.slot_of[i][e].is_some() {
                            self.hits += 1;
                        } else if !busy {
                            cand.push((i, e));
                        }
                    }
                }
            }
        }
        if cand.is_empty() {
            return Ok(());
        }
        cand.sort_by(|&a, &b| self.score(b).total_cmp(&self.score(a)).then_with(|| a.cmp(&b)));
        cand.dedup();
        cand.truncate(SWAPS_PER_TOKEN);
        let mut moves = Vec::new();
        for f in 0..self.size.len() {
            let mine: Vec<(usize, usize)> = cand.iter().copied().filter(|&(i, _)| self.layers[i].fmt == f).collect();
            if mine.is_empty() {
                continue;
            }
            let sc = |s: usize| self.slots[s].owner.map_or(f32::NEG_INFINITY, |o| self.score(o));
            let mut cold: Vec<(f32, usize)> =
                (0..self.slots.len()).filter(|&s| self.slots[s].fmt == f && self.slots[s].usable).map(|s| (sc(s), s)).collect();
            let k = mine.len().min(cold.len());
            if k == 0 {
                continue;
            }
            if k < cold.len() {
                cold.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
            }
            cold.truncate(k);
            cold.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (&(i, e), &(c, s)) in mine.iter().zip(&cold) {
                if self.score((i, e)) > c + MARGIN {
                    moves.push((s, i, e));
                }
            }
        }
        self.apply(&moves)
    }

    /// Puts expert (i, e) into slot s for each move (s, i, e): unmaps the evicted experts and starts the copies
    /// (they run alongside the next decode, which reads those experts from host memory); `finish` maps them.
    fn apply(&mut self, moves: &[(usize, usize, usize)]) -> Result<()> {
        self.finish()?;
        if moves.is_empty() {
            return Ok(());
        }
        for &(s, _, _) in moves {
            self.evict(s);
        }
        let cmd = &self.cmd;
        cmd.begin(false)?;
        for &(s, i, e) in moves {
            let (l, sl) = (&self.layers[i], &self.slots[s]);
            let push = Push::new().u64(l.home[e].unwrap()).u64(sl.addr).u64(l.blob);
            cmd.dispatch(&self.copy, [l.blob.div_ceil(65536) as u32, 1, 1], &push.0);
        }
        cmd.barrier().end()?;
        cmd.submit(&[], &[])?;
        self.pending = Some(moves.to_vec());
        Ok(())
    }

    /// Waits for the swaps in flight and points their experts' table entries at their slots.
    pub fn finish(&mut self) -> Result<()> {
        let Some(moves) = self.pending.take() else { return Ok(()) };
        self.cmd.wait()?;
        for &(s, i, e) in &moves {
            self.slots[s].owner = Some((i, e));
            let l = &self.layers[i];
            unsafe { l.table.add(e).write_volatile(self.slots[s].addr) };
            self.slot_of[i][e] = Some(s);
        }
        Ok(())
    }

    pub fn save_profile(&self) {
        if let Some(p) = &self.profile {
            write_profile(p, &self.profile_bytes());
        }
    }

    fn profile_bytes(&self) -> Vec<u8> {
        self.scores.iter().flatten().flat_map(|v| v.to_le_bytes()).collect()
    }
}
