//! The experts' home in RAM: memory of our own, which Linux does not drop to read again from disk as it does the page cache.
//! Threads fill it from the file once, and bring back the experts that are to leave VRAM (`Move`).
//!
//! Most of it is the driver's (`GTT`): from there the copy engine brings experts into VRAM on its own (`fetch`), twice as fast
//! as the CPU. (Not all: the driver maps at most 18 GiB here. Nor imported memory: every submission then takes 16 ms.)

use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::{AcqRel, Acquire, Release}};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use model::ggml::GgmlType;
use model::gguf::Gguf;
use vk::{Buffer, Cmd, Context, Mem};

use crate::lin::mxfp4;

/// Experts per command buffer of the copy engine.
const BATCH: usize = 1; // (a fetch waits for those before it)
/// How long a save lets fetches go first.
const YIELD: Duration = Duration::from_micros(300);
/// Memory of the driver's, in buffers of a GiB.
const GTT: usize = 17;
const CHUNK: usize = 1 << 30;
const LOADERS: usize = 4;
/// Fetches at once per queue, and parts of a fetch, at most.
const FETCHES: usize = 32;
const PARTS: usize = 128;

/// Rows of a tensor in the file, as the kernels read them.
///
/// # Safety
/// `dst` has room for them, and nothing else uses it.
pub unsafe fn to_gpu(ty: GgmlType, src: &[u8], mut dst: *mut u8) {
    unsafe {
        match ty {
            GgmlType::MXFP4 => src.chunks_exact(136).enumerate().for_each(|(i, b)| std::ptr::copy_nonoverlapping(mxfp4(b).as_ptr(), dst.add(136 * i), 136)),
            GgmlType::IQ3S => for b in src.chunks_exact(110) {
                let mut o = [0u8; 112];
                o[..108].copy_from_slice(&b[2..]);
                o[108..110].copy_from_slice(&b[..2]);
                std::ptr::copy_nonoverlapping(o.as_ptr(), dst, 112);
                dst = dst.add(112);
            },
            _ => std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()),
        }
    }
}

/// Anonymous memory, filled as it is first written.
struct Map {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: plain memory; `Experts` sees to it that a slot has one user
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

impl Map {
    fn new(len: usize) -> Result<Self> {
        let len = len.max(4096);
        // SAFETY: a new mapping. Large pages, and locked if the user's limits allow that (else it may go to swap)
        unsafe {
            let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0);
            ensure!(p != libc::MAP_FAILED, "no memory for the experts");
            libc::madvise(p, len, libc::MADV_HUGEPAGE);
            libc::mlock2(p, len, libc::MLOCK_ONFAULT);
            Ok(Self { ptr: p as *mut u8, len })
        }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: ours, and its last user is gone
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
    }
}

/// Where a RAM slot is; `gtt`: also as a buffer and an offset there.
#[derive(Clone, Copy)]
struct Place {
    ptr: usize,
    len: usize,
    gtt: Option<(usize, u64)>,
}

/// An expert to bring into RAM slot `slot`.
pub struct Move {
    pub slot: usize,
    /// In VRAM: its offset and bytes.
    pub from: u64,
    pub size: usize,
}

/// The same from the file: its matrices and where in the slot they go.
pub struct Load {
    pub slot: usize,
    pub parts: [(GgmlType, &'static [u8], usize); 2],
}

/// Bytes for a fetch to copy: from `at` in RAM slot `slot` to `to` in VRAM.
pub struct Part {
    pub slot: usize,
    pub at: usize,
    pub to: u64,
    pub size: usize,
}

/// The RAM and the threads that write to it.
pub struct Ram {
    /// The copies into VRAM, and whether each is on its way.
    fetches: Vec<(Cmd, bool)>,
    /// Per part of each, a u32 that the copy engine sets once it is there. (A fence says so 20 us later, and only for all.)
    marks: Buffer,
    vram: Arc<Buffer>,
    places: Arc<Vec<Place>>,
    gtt: Vec<Buffer>,
    map: Arc<Map>,
    /// The two copy engines' queues: the first is for what the GPU waits for, the second for the rest. That has two users; and
    /// it may be the first one too (`Context::dma2`), so there is one lock for both then.
    queues: [Arc<Mutex<()>>; 2],
    /// Fetches on their way.
    flying: Arc<AtomicUsize>,
    quit: Arc<AtomicBool>,
    saves: Option<Sender<Move>>,
    /// (slot, whether it was filled)
    done: Receiver<(usize, bool)>,
    tell: Sender<(usize, bool)>,
    threads: Vec<JoinHandle<()>>,
}

impl Ram {
    /// `sizes`: of the slots, those that should be the driver's first; `vram`: where the experts go and are saved from, each of
    /// up to `max` bytes.
    pub fn new(ctx: &Arc<Context>, vram: Arc<Buffer>, sizes: &[(usize, usize)], max: usize) -> Result<Self> {
        let mut places = vec![Place { ptr: 0, len: 0, gtt: None }; sizes.len()];
        let (mut gtt, mut end, mut rest, mut full): (Vec<Buffer>, _, _, _) = (Vec::new(), CHUNK, 0, false);
        for &(h, len) in sizes {
            if !full && end + len > CHUNK {
                match Buffer::new(ctx, CHUNK as u64, Mem::Readback) {
                    Ok(b) if gtt.len() < GTT => gtt.push(b),
                    _ => full = true,
                }
                end = 0;
            }
            places[h] = if full {
                rest += len;
                Place { ptr: rest - len, len, gtt: None }
            } else {
                end += len;
                Place { ptr: gtt[gtt.len() - 1].ptr() as usize + end - len, len, gtt: Some((gtt.len() - 1, (end - len) as u64)) }
            };
        }
        let map = Arc::new(Map::new(rest)?);
        places.iter_mut().filter(|p| p.gtt.is_none()).for_each(|p| p.ptr += map.ptr as usize);
        let (places, queue) = (Arc::new(places), Arc::new(Mutex::new(())));
        let queues = [if ctx.dma2 == ctx.dma.0 { queue.clone() } else { Arc::default() }, queue.clone()];
        let (saves, jobs) = channel::<Move>();
        let (tell, done) = channel();
        let halves = [0, 1].map(|_| Ok::<_, anyhow::Error>((Cmd::dma2(ctx)?, Buffer::new(ctx, (BATCH * max) as u64, Mem::Readback)?)));
        let [a, b] = halves;
        let flying = Arc::new(AtomicUsize::new(0));
        let (halves, v, p, q, f, t) = ([a?, b?], vram.clone(), places.clone(), queue.clone(), flying.clone(), tell.clone());
        let saver = std::thread::spawn(move || save(&halves, &v, max, &p, (&q, &f), &jobs, &t));
        let fetches = (0..2 * FETCHES).map(|i| Ok((if i < FETCHES { Cmd::dma(ctx)? } else { Cmd::dma2(ctx)? }, false))).collect::<Result<_>>()?;
        let marks = Buffer::new(ctx, (2 * FETCHES * PARTS * 4) as u64, Mem::Readback)?;
        Ok(Self { fetches, marks, vram, places, gtt, map, queues, flying, quit: Arc::default(), saves: Some(saves), done, tell, threads: vec![saver] })
    }

    /// The first n bytes of slot h.
    pub fn bytes(&self, h: usize, n: usize) -> &[u8] {
        let p = self.places[h];
        assert!(n <= p.len);
        // SAFETY: inside the slot; `Experts` reads only slots that nothing writes to
        unsafe { std::slice::from_raw_parts(p.ptr as *const u8, n) }
    }

    /// Bytes that are not the driver's, and so not taken before they are written.
    pub fn untouched(&self) -> usize {
        self.map.len
    }

    /// Whether `fetch` takes slot h.
    pub fn fetchable(&self, h: usize) -> bool {
        self.places[h].gtt.is_some()
    }

    /// Has the copy engine bring `parts` into VRAM, in order (`urgent`: the GPU waits for them). The number to ask for with
    /// `landed`; None: all are in use.
    pub fn fetch(&mut self, parts: &[Part], urgent: bool) -> Result<Option<usize>> {
        let free = |f: &(Cmd, bool)| !f.1 && f.0.done();
        let mut queue = if urgent { 0..FETCHES } else { FETCHES..2 * FETCHES };
        let Some(k) = queue.find(|&k| parts.len() <= PARTS && free(&self.fetches[k])) else { return Ok(None) };
        self.marks.write(k * PARTS * 4, &[0u32; PARTS]);
        let cmd = &self.fetches[k].0;
        cmd.begin(false)?;
        for (i, p) in parts.iter().enumerate() {
            let (b, off) = self.places[p.slot].gtt.unwrap();
            let off = off + p.at as u64;
            // (outside a buffer the GPU faults, and the kernel resets it)
            assert!(p.at + p.size <= self.places[p.slot].len && off + p.size as u64 <= self.gtt[b].size && p.to + p.size as u64 <= self.vram.size);
            cmd.copy(&self.gtt[b], off, &*self.vram, p.to, p.size as u64).transfer_barrier();
            cmd.fill(&self.marks, ((k * PARTS + i) * 4) as u64, 4, 1).transfer_barrier();
        }
        cmd.end()?;
        self.flying.fetch_add(1, AcqRel);
        let _one = self.queues[k / FETCHES].lock().unwrap();
        cmd.submit()?;
        self.fetches[k].1 = true;
        Ok(Some(k))
    }

    /// Whether part i of fetch k is there. (The fence too: after a GPU reset there is no mark, and nobody is to wait for ever.)
    pub fn landed(&self, k: usize, i: usize) -> bool {
        assert!(i < PARTS);
        // SAFETY: inside the mapped buffer, and aligned
        let there = unsafe { (self.marks.ptr() as *const u32).add(k * PARTS + i).read_volatile() } != 0;
        std::sync::atomic::fence(Acquire);
        there || self.fetches[k].0.done()
    }

    /// All of fetch k is there and nobody asks for it any more.
    pub fn forget(&mut self, k: usize) {
        if std::mem::take(&mut self.fetches[k].1) {
            self.flying.fetch_sub(1, AcqRel);
        }
    }

    pub fn save(&self, m: Move) {
        assert!(m.size <= self.places[m.slot].len);
        let slot = m.slot;
        if self.saves.as_ref().unwrap().send(m).is_err() {
            let _ = self.tell.send((slot, false)); // (its thread is gone)
        }
    }

    /// Starts to read `loads`, in order.
    pub fn load(&mut self, loads: Vec<Load>) {
        let work = Arc::new((loads, AtomicUsize::new(0)));
        for _ in 0..LOADERS {
            let (work, places, quit, tell) = (work.clone(), self.places.clone(), self.quit.clone(), self.tell.clone());
            self.threads.push(std::thread::spawn(move || {
                while let Some(l) = work.0.get(work.1.fetch_add(1, AcqRel)).filter(|_| !quit.load(Acquire)) {
                    for &(ty, src, to) in &l.parts {
                        Gguf::populate(src);
                        let p = places[l.slot];
                        assert!(to + src.len() <= p.len);
                        // SAFETY: the slot is this load's until it is told of
                        unsafe { to_gpu(ty, src, (p.ptr + to) as *mut u8) };
                        Gguf::release(src);
                    }
                    let _ = tell.send((l.slot, true));
                }
            }));
        }
    }

    /// A slot that was written, if there is one yet.
    pub fn poll(&self) -> Option<(usize, bool)> {
        self.done.try_recv().ok()
    }

    /// Waits for one: there must be some on their way.
    pub fn wait(&self) -> (usize, bool) {
        self.done.recv().unwrap() // (`tell` is alive)
    }
}

impl Drop for Ram {
    fn drop(&mut self) {
        self.quit.store(true, Release);
        self.saves = None;
        self.threads.drain(..).for_each(|t| drop(t.join()));
    }
}

/// From VRAM to memory the CPU reads fast, and from there to the slots: one half does the first while the other does the second.
fn save(halves: &[(Cmd, Buffer); 2], vram: &Buffer, max: usize, places: &[Place], (queue, flying): (&Mutex<()>, &AtomicUsize), jobs: &Receiver<Move>, tell: &Sender<(usize, bool)>) {
    let (mut before, mut k): (Vec<Move>, usize) = (Vec::new(), 0);
    loop {
        let mut batch: Vec<Move> = Vec::new();
        if before.is_empty() {
            let Ok(m) = jobs.recv() else { return };
            batch.push(m);
        }
        batch.extend(jobs.try_iter().take(BATCH - batch.len()));
        let (cmd, buf) = &halves[k];
        let start = || -> Result<()> {
            cmd.begin(false)?;
            for (i, m) in batch.iter().enumerate() {
                cmd.copy(vram, m.from, buf, (i * max) as u64, m.size as u64);
            }
            cmd.end()?;
            let t = Instant::now();
            while flying.load(Acquire) > 0 && t.elapsed() < YIELD {
                std::thread::sleep(Duration::from_micros(10));
            }
            let _one = queue.lock().unwrap();
            cmd.submit()
        };
        if !batch.is_empty() && start().is_err() {
            for m in batch.drain(..) {
                let _ = tell.send((m.slot, false));
            }
        }
        let (cmd, buf) = &halves[k ^ 1];
        let ok = before.is_empty() || cmd.wait().is_ok();
        for (i, m) in before.iter().enumerate() {
            if ok {
                // SAFETY: the GPU is done with this half, and the slot is this job's until it is told of
                unsafe { std::ptr::copy_nonoverlapping(buf.ptr().add(i * max), places[m.slot].ptr as *mut u8, m.size) };
            }
            let _ = tell.send((m.slot, ok));
        }
        before = batch;
        k ^= 1;
    }
}
