//! Cold experts: the ones that fit neither in VRAM nor under the GPU's host-memory limit (GTT, which the kernel
//! caps at about half of RAM by default). They stay in the mapped GGUF: page cache, or the SSD behind it. That
//! memory is pageable and needs no GTT. The CPU copies the ones a pass needs into a small GTT ring the GPU reads,
//! and points their table entries there. Kernels read the same bytes wherever they live, so this changes speed
//! only, never results.
//!
//! Decode: after a cold layer's router, the GPU sets `gpu` and waits for `cpu`. The CPU reads the layer's routes,
//! stages the routed cold experts the ring does not already hold, and sets `cpu`. Every earlier layer has finished
//! by then, so any slot not claimed for this layer can be reused (least recently used first).
//!
//! That wait is inside the submission, so it must stay short (see the job timeout below). Staging copies from
//! the page cache; should a missing expert's pages not be in RAM (an SSD read: no bound on how long it takes
//! under memory pressure), or the submission already be `DEADLINE` old, the CPU aborts the pass instead: it
//! clears the predicate every later dispatch of the pass is conditional on (`skip`), releases the GPU, and once
//! the pass is over stages the layer with no deadline. The engine then submits the rest of the step, recorded to
//! start at that layer's routed experts (`Served::Abort`); the layers before it are complete.
//!
//! Prefill: a chunk routes to nearly every expert, so a cold layer's cold experts are staged whole, alternating
//! between the ring's two halves. The chunk's commands are cut before each cold layer's routed experts; the host
//! submits the part that starts there once it has staged them. The GPU sets `gpu` once the layer is done, which
//! frees its half for the cold layer after next.
//!
//! The kernel kills a compute submission that runs about 2 s (amdgpu's job timeout: a queue reset, and the
//! submission still reports success). Waiting on `cpu` counts as running, so only decode waits on the host, for
//! a few routed experts; a prefill layer's staging can take that long when its experts come from the SSD.

use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use model::gguf::Tensor;
use vk::{Buffer, HostEvent};

use super::{D, gpu_row_bytes, gpu_rows};

/// The longest the CPU waits for the GPU to reach a doorbell before giving up (and releasing the GPU).
const TIMEOUT: Duration = Duration::from_secs(60);

/// A decode submission older than this aborts at its next cold layer that must stage (amdgpu kills one that runs
/// about 2 s; `vkprobe --job-timeout`).
pub const DEADLINE: Duration = Duration::from_millis(500);

/// How a decode submission's cold layers were served.
pub enum Served {
    Done,
    /// The pass was aborted at cold layer i (every dispatch after its doorbell skipped); `stage_layer(i)` and
    /// the rest of the step from its routed experts are left to do.
    Abort(usize),
}

pub struct ColdLayer {
    /// the layer's index among the trunk's (its routes' row)
    pub run: usize,
    /// host pointer to the layer's address table (in mapped VRAM)
    pub table: *mut u64,
    /// the cold experts, in expert order
    pub experts: Vec<usize>,
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
    /// set by the GPU: decode, the layer's routes are written; prefill, the layer is done
    pub gpu: Arc<HostEvent>,
    /// set by the CPU (decode): the layer's routed cold experts are staged and its table points at them
    pub cpu: Arc<HostEvent>,
}

// SAFETY: `table` points into a mapped VRAM buffer that outlives the engine's tier; only the tier writes the
// entries of its cold experts, and only while the GPU waits on `cpu` for that layer (or has finished with it).
unsafe impl Send for ColdLayer {}
unsafe impl Sync for ColdLayer {}

pub struct ColdTier {
    layers: Vec<ColdLayer>,
    /// the decode passes' predicate (VRAM, a u32): 1, or 0 to skip the rest of an aborted pass
    skip: Arc<Buffer>,
    cold: Vec<Vec<bool>>,
    ring: Buffer,
    /// bytes per slot (the largest cold blob)
    slot: u64,
    /// slots per prefill half: the most cold experts of any layer
    half: usize,
    ff: usize,
    owner: Vec<Option<(usize, usize)>>,
    at: Vec<Vec<Option<usize>>>,
    used: Vec<u64>,
    tick: u64,
    /// cold-expert routes seen and of those, the ones staged from the mapped file (decode only)
    pub uses: u64,
    pub staged: u64,
    passes: u64,
    /// decode passes aborted (an expert to read from the SSD, or past the deadline)
    pub aborts: u64,
    /// BANANA_COLD_ABORT (tests): every decode miss aborts the pass
    force_abort: bool,
    /// staging's own threads: the global pool's block on SSD reads of the next chunk's PLE rows, which would
    /// hold up the copies the GPU is waiting for
    pool: rayon::ThreadPool,
}

/// Bytes of GTT ring the cold experts `counts` (per layer) of at most `slot` bytes each need.
pub fn ring_bytes(counts: impl Iterator<Item = usize>, slot: u64) -> u64 {
    2 * counts.max().unwrap_or(0) as u64 * slot
}

impl ColdTier {
    pub fn new(layers: Vec<ColdLayer>, ring: Buffer, skip: Arc<Buffer>, slot: u64, n_experts: usize, ff: usize) -> Self {
        skip.write(0, &[1u32, 0]);
        let half = layers.iter().map(|l| l.experts.len()).max().unwrap_or(0);
        assert!(ring.size >= 2 * half as u64 * slot, "cold ring too small");
        let cold = layers.iter().map(|l| {
            let mut c = vec![false; n_experts];
            l.experts.iter().for_each(|&e| c[e] = true);
            c
        }).collect();
        let n_slots = 2 * half;
        // until a pass stages them, cold experts point at the ring (never read: only routed experts are)
        for l in &layers {
            for &e in &l.experts {
                unsafe { l.table.add(e).write_volatile(ring.addr) };
            }
        }
        Self {
            at: layers.iter().map(|_| vec![None; n_experts]).collect(),
            layers,
            skip,
            cold,
            ring,
            slot,
            half,
            ff,
            owner: vec![None; n_slots],
            used: vec![0; n_slots],
            tick: 0,
            uses: 0,
            staged: 0,
            passes: 0,
            aborts: 0,
            force_abort: std::env::var_os("BANANA_COLD_ABORT").is_some(),
            pool: rayon::ThreadPoolBuilder::new().build().expect("cold staging threads"),
        }
    }

    /// The trunk layer index of cold layer i.
    pub fn run(&self, i: usize) -> usize {
        self.layers[i].run
    }

    /// Whether expert e of cold layer i is in RAM (its pages in the page cache), so staging it is a copy.
    fn resident(&self, i: usize, e: usize) -> bool {
        let l = &self.layers[i];
        [(&l.gate, self.ff), (&l.up, self.ff), (&l.down, D)].into_iter().all(|(t, rows)| {
            let rb = t.ty.row_bytes(t.cols());
            let data = &t.data[e * rows * rb..(e + 1) * rows * rb];
            let page = 4096;
            let start = data.as_ptr() as usize / page * page;
            let len = data.as_ptr() as usize + data.len() - start;
            let mut vec = vec![0u8; len.div_ceil(page)];
            // SAFETY: a query on pages of a live mapping
            let r = unsafe { libc::mincore(start as *mut libc::c_void, len, vec.as_mut_ptr()) };
            r == 0 && vec.iter().all(|&v| v & 1 != 0)
        })
    }

    pub fn ring_bytes(&self) -> u64 {
        self.ring.size
    }

    pub fn cold_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.experts.len() as u64 * self.blob(l)).sum()
    }

    fn blob(&self, l: &ColdLayer) -> u64 {
        (2 * self.ff * gpu_row_bytes(l.gate.ty, D) + D * gpu_row_bytes(l.down.ty, self.ff)) as u64
    }

    /// Asks the kernel to read the cold experts' pages of the mapped file in the background (after the load's
    /// `release_except` has paged them out): the first passes then copy them from RAM, not the SSD. They stay
    /// ordinary page cache, which the kernel may evict again under memory pressure.
    pub fn prefetch(&self) {
        let page = 4096;
        let advise = |t: &Tensor, rows: usize, e: usize| {
            let rb = t.ty.row_bytes(t.cols());
            let data = &t.data[e * rows * rb..(e + 1) * rows * rb];
            let start = data.as_ptr() as usize / page * page;
            let len = data.as_ptr() as usize + data.len() - start;
            // SAFETY: an advice on pages of a live read-only mapping; it changes no contents
            unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_WILLNEED) };
        };
        for l in &self.layers {
            for &e in &l.experts {
                advise(&l.gate, self.ff, e);
                advise(&l.up, self.ff, e);
                advise(&l.down, D, e);
            }
        }
    }

    /// Copies expert e of cold layer i into slot s and points its table entry there.
    fn stage(&self, i: usize, e: usize, s: usize) {
        let l = &self.layers[i];
        let ff = self.ff;
        let mut v = Vec::with_capacity(self.slot as usize);
        gpu_rows(&l.gate, e * ff, ff, &mut v);
        gpu_rows(&l.up, e * ff, ff, &mut v);
        gpu_rows(&l.down, e * D, D, &mut v);
        assert!(v.len() as u64 <= self.slot);
        let off = s as u64 * self.slot;
        // SAFETY: slot s is inside the mapped ring, no other thread writes it, and the GPU reads it only after
        // `cpu` is set
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), self.ring.ptr().add(off as usize), v.len());
            l.table.add(e).write_volatile(self.ring.addr + off);
        }
    }

    fn give(&mut self, i: usize, e: usize, s: usize) {
        if let Some((oi, oe)) = self.owner[s].take() {
            self.at[oi][oe] = None;
        }
        self.owner[s] = Some((i, e));
        self.at[i][e] = Some(s);
        self.used[s] = self.tick;
    }

    /// Sets every layer's `cpu` event, so a GPU waiting on one can always go on (after an error).
    fn release(&self) {
        for l in &self.layers {
            let _ = l.cpu.set();
        }
    }

    /// Serves a decode submission's cold layers from cold layer `from` on (`rows` tokens; their routes at
    /// `routes`, [row][n_runs][8] u32); `since`: when it was submitted.
    pub fn decode(&mut self, routes: &Buffer, n_runs: usize, rows: usize, from: usize, since: Instant) -> Result<Served> {
        let r = self.decode_inner(routes, n_runs, rows, from, since);
        if r.is_err() {
            self.release();
        }
        r
    }

    /// The routed cold experts of cold layer i the ring lacks, after pointing the table at those it holds.
    fn misses(&mut self, i: usize, routes: &Buffer, n_runs: usize, rows: usize) -> Vec<usize> {
        self.tick += 1;
        let run = self.layers[i].run;
        let mut want: Vec<usize> = (0..rows)
            .flat_map(|t| routes.read::<u32>(4 * (t * n_runs + run) * 8, 8))
            .map(|e| e as usize)
            .filter(|&e| self.cold[i].get(e).copied().unwrap_or(false))
            .collect();
        self.uses += want.len() as u64;
        want.sort_unstable();
        want.dedup();
        let mut miss = Vec::new();
        for &e in &want {
            match self.at[i][e] {
                Some(s) => {
                    self.used[s] = self.tick;
                    unsafe { self.layers[i].table.add(e).write_volatile(self.ring.addr + s as u64 * self.slot) };
                }
                None => miss.push(e),
            }
        }
        miss
    }

    /// Stages `miss` (cold experts of cold layer i) into the least recently used slots not used this tick.
    fn stage_misses(&mut self, i: usize, miss: &[usize]) {
        use rayon::prelude::*;
        if miss.is_empty() {
            return;
        }
        let mut free: Vec<usize> = (0..self.owner.len()).filter(|&s| self.used[s] != self.tick).collect();
        free.sort_by_key(|&s| (self.owner[s].is_some(), self.used[s]));
        let moves: Vec<(usize, usize)> = miss.iter().copied().zip(free).collect();
        assert_eq!(moves.len(), miss.len(), "cold ring has no free slot");
        for &(e, s) in &moves {
            self.give(i, e, s);
        }
        self.staged += moves.len() as u64;
        let me = &*self;
        me.pool.install(|| moves.par_iter().for_each(|&(e, s)| me.stage(i, e, s)));
        fence(Ordering::SeqCst); // the write-combined ring and table writes land before the GPU goes on
    }

    /// After `Served::Abort(i)`, once the aborted pass is over (no GPU work in flight): stages cold layer i's
    /// routed experts with no deadline and re-arms the predicate. The rest of the step may then be submitted.
    pub fn stage_layer(&mut self, i: usize, routes: &Buffer, n_runs: usize, rows: usize) -> Result<()> {
        self.reset()?;
        // (the aborted pass counted these routes already)
        let uses = self.uses;
        let miss = self.misses(i, routes, n_runs, rows);
        self.uses = uses;
        self.stage_misses(i, &miss);
        self.skip.write(0, &[1u32]);
        let _ = self.skip.read::<u32>(0, 1); // (the write through the BAR has landed)
        Ok(())
    }

    fn decode_inner(&mut self, routes: &Buffer, n_runs: usize, rows: usize, from: usize, since: Instant) -> Result<Served> {
        if from == 0 {
            self.passes += 1;
        }
        for i in from..self.layers.len() {
            wait(&self.layers[i].gpu)?;
            let miss = self.misses(i, routes, n_runs, rows);
            if !miss.is_empty() && (self.force_abort || since.elapsed() > DEADLINE || !miss.iter().all(|&e| self.resident(i, e))) {
                // abort: every later dispatch of the pass is skipped, every later doorbell released
                unsafe { std::ptr::write_volatile(self.skip.ptr() as *mut u32, 0) };
                let _ = unsafe { std::ptr::read_volatile(self.skip.ptr() as *const u32) }; // (landed in VRAM)
                fence(Ordering::SeqCst);
                for l in &self.layers[i..] {
                    l.cpu.set()?;
                }
                self.aborts += 1;
                return Ok(Served::Abort(i));
            }
            self.stage_misses(i, &miss);
            self.layers[i].cpu.set()?;
        }
        Ok(Served::Done)
    }

    /// Serves one prefill chunk: stages every cold layer's cold experts, a layer ahead of the GPU, calling
    /// `submit(i)` once cold layer i's are in place (it submits the command buffers that run them; the GPU never
    /// waits on the host inside a submission).
    pub fn prefill(&mut self, submit: impl FnMut(usize) -> Result<()>) -> Result<()> {
        let r = self.prefill_inner(submit);
        if r.is_err() {
            self.release();
        }
        r
    }

    fn prefill_inner(&mut self, mut submit: impl FnMut(usize) -> Result<()>) -> Result<()> {
        use rayon::prelude::*;
        let trace = std::env::var_os("BANANA_COLD_TRACE").is_some();
        let (t0, mut waited) = (Instant::now(), Duration::ZERO);
        for i in 0..self.layers.len() {
            if i >= 2 {
                let w = Instant::now();
                wait(&self.layers[i - 2].gpu).with_context(|| {
                    format!(
                        "prefill: staging cold layer {i} of {} (layer {}), waiting for layer {} to finish; doorbells set: gpu {:?}, cpu {:?}",
                        self.layers.len(),
                        self.layers[i].run,
                        self.layers[i - 2].run,
                        self.layers.iter().map(|l| l.gpu.is_set().unwrap_or(false) as u8).collect::<Vec<_>>(),
                        self.layers.iter().map(|l| l.cpu.is_set().unwrap_or(false) as u8).collect::<Vec<_>>()
                    )
                })?;
                waited += w.elapsed();
            }
            self.tick += 1;
            let base = (i % 2) * self.half;
            let moves: Vec<(usize, usize)> = self.layers[i].experts.iter().enumerate().map(|(j, &e)| (e, base + j)).collect();
            for &(e, s) in &moves {
                self.give(i, e, s);
            }
            let me = &*self;
            me.pool.install(|| moves.par_iter().for_each(|&(e, s)| me.stage(i, e, s)));
            fence(Ordering::SeqCst);
            submit(i)?;
        }
        if trace {
            let gb = self.cold_bytes() as f64 / 1e9;
            let busy = (t0.elapsed() - waited).as_secs_f64();
            eprintln!("  cold prefill: {gb:.2} GB staged in {:.0} ms ({:.1} GB/s), {:.0} ms waiting on the GPU", busy * 1e3, gb / busy, waited.as_secs_f64() * 1e3);
        }
        Ok(())
    }

    /// Clears every doorbell once no submitted command waits on one.
    pub fn reset(&self) -> Result<()> {
        for l in &self.layers {
            l.gpu.reset()?;
            l.cpu.reset()?;
        }
        Ok(())
    }
}

impl Drop for ColdTier {
    fn drop(&mut self) {
        if std::env::var_os("BANANA_COLD_TRACE").is_some() && self.uses > 0 {
            eprintln!(
                "  cold decode: {} cold-expert routes, {} staged from the mapped file ({:.1}%), {} decode passes, {} aborted",
                self.uses,
                self.staged,
                100.0 * self.staged as f64 / self.uses as f64,
                self.passes,
                self.aborts
            );
        }
    }
}

fn wait(ev: &HostEvent) -> Result<()> {
    let t0 = Instant::now();
    while !ev.is_set()? {
        if t0.elapsed() > TIMEOUT {
            bail!("cold experts: the GPU did not reach a doorbell in {} s", TIMEOUT.as_secs());
        }
        std::hint::spin_loop();
    }
    Ok(())
}
