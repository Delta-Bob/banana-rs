//! Room for more KV than fits in VRAM. The global layers' caches keep what does not fit in system RAM. V goes first: attention
//! reads the little it wants of it there. It needs all of K, which the GPU's DMA engine copies to VRAM, session by session and
//! layer by layer, ahead of the attention that reads it: PCIe has the time of a whole step for that, as weights are most of a
//! step's work. The copies go through a ring; the CPU, which has nothing else to do, passes the word between the queues
//! (`HostEvent`s). What sessions share is copied once.

use std::sync::Arc;

use anyhow::Result;
use vk::{Buffer, Cmd, Context, HostEvent, Mem, SparseBuffer};

use super::cache::FEW_SNAPS;
use super::draft::block;
use super::{Engine, KV_PAGE, ROWS, Session};
use crate::blocks::Keys;
use crate::convo::mem_available;

/// VRAM left to the desktop, and for the scratch that images take.
const SPARE: u64 = 192 << 20;
/// RAM left to everything else when sessions are added.
const RAM_SPARE: u64 = 2 << 30;
/// Sessions' shares of a layer that the ring holds: the attention of a layer takes them faster than PCIe brings them.
const RING: u64 = 4;
/// Fewer positions than this stay in system RAM: attention reads them there.
const FEW: usize = 256;

/// Positions `from` to `to` of a session's cache, copied once per layer for all sessions of the step up to the `last`.
struct Share {
    session: usize,
    from: usize,
    to: usize,
    last: usize,
}

/// Where a session finds its positions from `from` on: up to `mid` in the first of these shares, then in the second.
struct Need {
    session: usize,
    from: usize,
    mid: usize,
    shares: [Option<usize>; 2],
}

/// What a step needs.
#[derive(Default)]
struct Plan {
    needs: Vec<Need>,
    shares: Vec<Share>,
}

impl Plan {
    /// The first session, by its place in `needs`, that reads share `c`.
    fn first(&self, c: usize) -> usize {
        self.needs.iter().position(|n| n.shares.contains(&Some(c))).unwrap()
    }

    /// The same, every session with a copy of its own.
    fn alone(&self) -> Self {
        let needs = self.needs.iter().enumerate().map(|(k, n)| Need { session: n.session, from: n.from, mid: n.from, shares: [None, Some(k)] }).collect();
        let to = |n: &Need| n.shares[1].map_or(n.mid, |c| self.shares[c].to);
        Self { needs, shares: self.needs.iter().enumerate().map(|(k, n)| Share { session: n.session, from: n.from, to: to(n), last: k }).collect() }
    }

    /// Positions to copy per layer.
    fn len(&self) -> usize {
        self.shares.iter().map(|s| s.to - s.from).sum()
    }
}

pub(super) struct Stage {
    ring: Option<Buffer>,
    plan: Plan,
    /// Per copy (a layer's shares, then the next layer's): where it goes in the ring, how many copies before it have to be
    /// read by then, and that it is there, that it has been read.
    at: Vec<(u64, usize)>,
    copies: Vec<Cmd>,
    ready: Vec<HostEvent>,
    used: Vec<HostEvent>,
    /// How many of the copies have begun, are done, and have been read, up to the first that has not.
    begun: usize,
    done: usize,
    read: usize,
    layers: usize,
    /// Bytes of a session's K in a layer, at most.
    share: u64,
    /// VRAM for what sessions have, the ring included, and how much of it their global caches may take (tests).
    pool: u64,
    cap: u64,
}

impl Stage {
    /// For sessions of `layers` global layers, whose K take up to `kv` bytes each; `grow` makes room for one.
    pub fn new(ctx: &Arc<Context>, layers: usize, kv: u64) -> Result<Self> {
        let free = ctx.memory_budget().iter().filter(|h| h.2).map(|h| h.0.saturating_sub(h.1)).max().unwrap_or(0).saturating_sub(SPARE);
        Ok(Self {
            ring: None,
            plan: Plan::default(),
            at: Vec::new(),
            copies: Vec::new(),
            ready: Vec::new(),
            used: Vec::new(),
            begun: 0,
            done: 0,
            read: 0,
            layers,
            share: kv / layers as u64,
            pool: free,
            cap: std::env::var("MUSE_KV_VRAM").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX),
        })
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    /// Says so if there is not the memory for `kv` bytes of K and V.
    pub fn check(&self, kv: u64) {
        let ram = mem_available().map_or(u64::MAX, |m| m.saturating_sub(RAM_SPARE));
        if kv > self.pool.saturating_add(ram) {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            eprintln!("  note      the context pool can grow to {:.1} GiB, and only {:.1} GiB of VRAM and RAM are free: use a smaller -c", gib(kv), gib(self.pool + ram));
        }
    }

    /// What the ring takes from the pool when there is another session.
    fn ring_to_come(&self) -> u64 {
        if self.ring.is_some() { 0 } else { RING * (self.share + KV_PAGE) }
    }

    /// Gets ready for another session. One alone needs the ring only if its K does not fit.
    pub fn grow(&mut self, ctx: &Arc<Context>) -> Result<()> {
        if self.ring.is_none() && (!self.copies.is_empty() || self.share * self.layers as u64 > self.pool.min(self.cap)) {
            let bytes = self.ring_to_come();
            self.ring = Some(Buffer::new(ctx, bytes, Mem::Device)?);
            self.pool = self.pool.saturating_sub(bytes);
        }
        for _ in 0..self.layers {
            self.copies.push(Cmd::dma(ctx)?);
            self.ready.push(HostEvent::new(ctx)?);
            self.used.push(HostEvent::new(ctx)?);
        }
        Ok(())
    }

    /// Lays out `plan`'s copies and begins with them.
    fn start(&mut self, plan: Plan, layers: usize, sessions: &[Session], stride: usize) -> Result<()> {
        self.plan = plan;
        self.at.clear();
        (self.begun, self.done, self.read) = (0, 0, 0);
        let Some(ring) = self.ring.as_ref().filter(|_| !self.plan.shares.is_empty()) else { return Ok(()) };
        // as if the ring went on forever
        let (mut end, mut starts) = (0u64, Vec::new());
        for _ in 0..layers {
            for s in &self.plan.shares {
                let bytes = (((s.to - s.from) * stride) as u64).next_multiple_of(256);
                assert!(bytes <= ring.size);
                if end % ring.size + bytes > ring.size {
                    end = end.next_multiple_of(ring.size);
                }
                starts.push(end);
                let before = starts.partition_point(|&s| s + ring.size < end + bytes);
                // attention waits for a layer's copies in turn: none may wait for one that is read after it
                let n = self.plan.shares.len();
                if (self.at.len() / n * n..before).any(|c| self.plan.shares[c % n].last >= self.plan.first(self.at.len() % n)) {
                    let alone = self.plan.alone();
                    return self.start(alone, layers, sessions, stride);
                }
                self.at.push((end % ring.size, before));
                end += bytes;
            }
        }
        self.ready.iter().chain(&self.used).try_for_each(HostEvent::reset)?;
        self.pump(sessions, stride)
    }

    /// Begins the copies there is room for, and tells of those that are done.
    fn pump(&mut self, sessions: &[Session], stride: usize) -> Result<()> {
        while let Some(&(at, before)) = self.at.get(self.begun) {
            while self.read < before && self.used[self.read].is_set()? {
                self.read += 1;
            }
            if self.read < before {
                break;
            }
            let (n, cmd) = (self.plan.shares.len(), &self.copies[self.begun]);
            let s = &self.plan.shares[self.begun % n];
            cmd.begin(false)?;
            cmd.copy(&sessions[s.session].global[self.begun / n], (s.from * stride) as u64, self.ring.as_ref().unwrap(), at, ((s.to - s.from) * stride) as u64).end()?;
            cmd.submit()?;
            self.begun += 1;
        }
        while self.done < self.begun && self.copies[self.done].done() {
            self.ready[self.done].set()?;
            self.done += 1;
        }
        Ok(())
    }

    /// Waits for `cmd`, submitted with the first `layers` global layers of a step or more of them, and sees to their copies.
    pub fn wait_for(&mut self, cmd: &Cmd, layers: usize, sessions: &[Session], stride: usize) -> Result<()> {
        while self.done < layers.saturating_mul(self.plan.shares.len()).min(self.at.len()) {
            self.pump(sessions, stride)?;
            std::thread::sleep(std::time::Duration::from_micros(10));
        }
        cmd.wait()
    }

    /// Waits for copies that no step used: before a cache changes.
    pub fn settle(&mut self) -> Result<()> {
        self.spend();
        self.copies.iter().try_for_each(Cmd::wait)
    }

    /// The step that the plan was for is over.
    pub fn spend(&mut self) {
        self.plan = Plan::default();
        self.at.clear();
    }

    /// Records attention `attend` of global layer `g` of session `i`, whose K is at `at` and V at `values`: after its copies,
    /// which then make room.
    pub fn read(&self, cmd: &Cmd, i: usize, g: usize, (at, values): (u64, u64), stride: usize, attend: impl FnOnce(&Keys)) {
        let Some(k) = self.plan.needs.iter().position(|n| n.session == i) else { return attend(&Keys::All { at, from: 0, staged: [(0, 0); 2], values }) };
        let (n, all) = (&self.plan.needs[k], self.plan.shares.len());
        let [first, rest] = n.shares.map(|c| c.map(|c| {
            cmd.wait_host(&self.ready[g * all + c]);
            (self.ring.as_ref().unwrap().addr + self.at[g * all + c].0, &self.plan.shares[c])
        }));
        let first = first.map_or((0, n.from), |(at, s)| (at + ((n.from - s.from) * stride) as u64, n.mid));
        attend(&Keys::All { at, from: n.from, staged: [first, rest.map_or((0, first.1), |(at, s)| (at, s.to))], values });
        for c in (0..all).filter(|&c| self.plan.shares[c].last == k) {
            cmd.set_host(&self.used[g * all + c]);
        }
    }
}

impl Engine {
    /// Whether there is VRAM for `kv` more bytes of the global caches, and `other` ones.
    fn fits(&self, kv: u64, other: u64) -> bool {
        let used: u64 = self.sessions.iter().flat_map(|s| &s.global).map(|b| b.vram()).sum();
        used + kv + other <= self.stage.pool && used + kv <= self.stage.cap
    }

    /// Moves V to system RAM until that `fits`; `keys`: then K too. False: it cannot.
    fn free_up(&mut self, kv: u64, other: u64, keys: bool) -> Result<bool> {
        let layers = self.stage.layers;
        while !self.fits(kv, other) {
            // from the session that has the most
            let most = |first: usize| {
                let has = |i: usize| self.sessions[i].global[first].tail(usize::MAX).len();
                (0..self.sessions.len()).map(|i| (has(i), i, first)).max().filter(|m| m.0 > 0)
            };
            let Some((_, i, first)) = most(layers).or_else(|| if keys { most(0) } else { None }) else { return Ok(false) };
            self.spill(i, first)?;
        }
        Ok(true)
    }

    /// Moves the last page in VRAM of session `i`'s K (`first` = 0) or V (the number of layers) to system RAM, in each layer.
    fn spill(&mut self, i: usize, first: usize) -> Result<()> {
        self.stage.settle()?;
        let n = self.stage.layers;
        let mut to = SparseBuffer::new(&self.ctx, n as u64 * KV_PAGE, KV_PAGE)?;
        to.ensure_in(n as u64 * KV_PAGE, true)?;
        self.cmd.begin(false)?;
        let mut pairs = Vec::with_capacity(n);
        for (g, b) in self.sessions[i].global[first..first + n].iter().enumerate() {
            let at = b.tail(1)[0];
            self.cmd.copy(b, at as u64 * KV_PAGE, &to, g as u64 * KV_PAGE, KV_PAGE);
            pairs.push((b.page_at(at), to.page_at(g)));
        }
        self.cmd.end()?;
        self.cmd.submit_wait()?;
        // sessions that share them, too
        self.sessions.iter_mut().flat_map(|s| &mut s.global).try_for_each(|b| b.replace(&pairs))
    }

    /// How many sessions there can be at once, by the memory that is free now.
    pub fn seats(&self) -> usize {
        let (mut n, mut pool, mut ring, mut host) = (self.sessions.len(), self.stage.pool, self.stage.ring_to_come(), 0);
        while let Some(mem) = self.place(n, pool, ring, host) {
            pool -= ring;
            if mem == Mem::Device { pool -= self.own() } else { host += self.own() }
            (n, ring) = (n + 1, 0);
        }
        n
    }

    /// What a session takes whatever its context.
    fn own(&self) -> u64 {
        self.on().rings.size + self.on().mass.size
    }

    /// Where the rings of a session beside `n` go: to system RAM when `pool` of VRAM has no room, which costs its steps some time
    /// on PCIe. None: there may be no more, or not all could still fill the context pool. `host`: RAM that is as good as taken.
    fn place(&self, n: usize, pool: u64, ring: u64, host: u64) -> Option<Mem> {
        let pages = (n as u64 + 1) * 2 * self.stage.layers as u64 * KV_PAGE;
        let (mem, host) = if pages + self.own() + ring <= pool.min(self.stage.cap) { (Mem::Device, host) } else { (Mem::Upload, host + self.own()) };
        let snaps: usize = (0..=n).map(|i| FEW_SNAPS.saturating_sub(self.sessions.get(i).map_or(0, |s| s.snaps.len()))).sum();
        let need = self.to_come() + snaps as u64 * self.on().rings.size + host;
        (n < self.most && ring <= pool && self.ram() >= need).then_some(mem)
    }

    /// What the context pool can still grow by.
    pub(super) fn to_come(&self) -> u64 {
        let has: u64 = self.sessions.iter().flat_map(|s| &s.global).map(|b| b.bound().0).sum();
        ((self.pool * self.stride * self.stage.layers) as u64).saturating_sub(has)
    }

    /// System RAM that is free, and that the GPU may use.
    pub(super) fn ram(&self) -> u64 {
        let gpu = self.ctx.memory_budget().iter().filter(|h| !h.2).map(|h| h.0.saturating_sub(h.1)).max().unwrap_or(u64::MAX);
        mem_available().map_or(u64::MAX, |m| m.saturating_sub(RAM_SPARE)).min(gpu)
    }

    /// Makes another session, if there may be one more and memory for it.
    pub fn add_session(&mut self) -> Result<bool> {
        let (n, layers, own, ring) = (self.sessions.len(), self.stage.layers, self.own(), self.stage.ring_to_come());
        let Some(mem) = self.place(n, self.stage.pool, ring, 0) else { return Ok(false) };
        let vram = if mem == Mem::Device { own } else { 0 };
        if !self.free_up(if vram > 0 { 2 * layers as u64 * KV_PAGE } else { 0 }, vram + ring, true)? {
            return Ok(false);
        }
        self.stage.settle()?;
        self.stage.grow(&self.ctx)?;
        self.stage.pool -= vram;
        self.sessions.push(Session::new(&self.ctx, layers, self.max_ctx, self.stride, self.on().rings.size, mem)?);
        self.make_room(n, 1)?;
        Ok(true)
    }

    /// `add_session` for a request that would have to wait: what is only kept in case it is of use again makes room.
    pub fn insist(&mut self) -> Result<bool> {
        while !self.add_session()? {
            if self.sessions.len() >= self.most || self.stage.ring_to_come() > self.stage.pool || !self.forget() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// About how many tokens of the context pool VRAM has room for; what comes after them goes to system RAM.
    pub fn in_vram(&self) -> usize {
        let layers = self.stage.layers as u64;
        // half of a session's last pages is empty
        let room = self.stage.pool.min(self.stage.cap).saturating_sub(self.sessions.len() as u64 * layers * KV_PAGE);
        ((room / (self.stride as u64 * layers)) as usize).min(self.pool)
    }

    /// Gives the global caches of session `i` room for the first `n` positions, in VRAM as long as there is some, and memory
    /// of its own where it writes next.
    pub(super) fn make_room(&mut self, i: usize, n: usize) -> Result<()> {
        let (bytes, end) = ((n * self.stride / 2) as u64, (self.kept(i) * self.stride / 2) as u64);
        let whole = end / KV_PAGE * KV_PAGE;
        let own = if self.sessions[i].global[0].shared(end) {
            // the page it is in the middle of goes through a buffer
            self.stage.settle()?;
            let part = (end - whole).max(4);
            let s = &self.sessions[i];
            let tmp = Buffer::new(&self.ctx, part * s.global.len() as u64, Mem::Readback)?;
            self.cmd.begin(false)?;
            s.global.iter().enumerate().for_each(|(g, b)| { self.cmd.copy(b, whole, &tmp, g as u64 * part, part); });
            self.cmd.end()?;
            self.cmd.submit_wait()?;
            self.sessions[i].global.iter_mut().try_for_each(|b| b.trim(whole))?;
            Some((tmp, part))
        } else {
            None
        };
        let layers = self.sessions[i].global.len() / 2;
        for first in [0, layers] {
            loop {
                let (have, vram) = self.sessions[i].global[first].bound();
                if have >= bytes {
                    break;
                }
                // K, and the first page of V, which every token of a prompt looks at, are worth another page of V
                let need = layers as u64 * KV_PAGE;
                let host = vram < have || !(self.fits(need, 0) || (first == 0 || have == 0) && self.free_up(need, 0, false)?);
                self.sessions[i].global[first..first + layers].iter_mut().try_for_each(|b| b.ensure_in(have + KV_PAGE, host))?;
            }
        }
        if let Some((tmp, part)) = own {
            self.cmd.begin(false)?;
            self.sessions[i].global.iter().enumerate().for_each(|(g, b)| { self.cmd.copy(&tmp, g as u64 * part, b, whole, part); });
            self.cmd.end()?;
            self.cmd.submit_wait()?;
        }
        Ok(())
    }

    /// What a step of `sessions` needs from system RAM.
    fn plan(&self, sessions: &[usize]) -> Plan {
        let mut p = Plan::default();
        // a half-size cache keeps positions by 4
        let (stride, by) = (self.stride / 2, if self.half.is_some() { 4 } else { 1 });
        let whole = |bytes: u64| bytes as usize / stride / by * by;
        for &i in sessions {
            // the last step's rows may yet move (`accept`)
            let s = &self.sessions[i];
            if s.scan.is_some_and(|c| c.steps > 0 && c.steps < super::SCAN_EVERY) {
                continue;   // no scan
            }
            let to = self.moves.iter().find(|m| m.0 == i).map_or(self.kept(i), |m| m.1.min(self.kept(i)));
            let from = whole(s.global[0].bound().1);
            if from + FEW >= to {
                continue;
            }
            // the longest run it shares with one before it; the rest is its own
            let k = p.needs.len();
            let common = |c: &Share| whole(s.global[0].common(&self.sessions[c.session].global[0])).min(c.to).min(to);
            let first = (0..p.shares.len()).filter(|&c| p.shares[c].from <= from).max_by_key(|&c| common(&p.shares[c])).filter(|&c| common(&p.shares[c]) > from + FEW);
            let mid = first.map_or(from, |c| common(&p.shares[c]));
            if let Some(c) = first {
                p.shares[c].last = k;
            }
            let rest = (mid < to).then(|| {
                p.shares.push(Share { session: i, from: mid, to, last: k });
                p.shares.len() - 1
            });
            p.needs.push(Need { session: i, from, mid, shares: [first, rest] });
        }
        p
    }

    /// About how long a round of `rows` tokens per session takes (ms, on an RX 9070): drafting, the weights by rows in all,
    /// attention by context and rows; and at least what PCIe needs.
    pub fn round_ms(&self, rows: &[(usize, usize)]) -> f32 {
        const WEIGHTS: [f32; ROWS / 16] = [27.3, 29.7, 31.7, 37.0];
        let attention: f32 = rows.iter().map(|&(i, n)| self.sessions[i].pos as f32 * 1e-6 * (8.0 + 0.1 * n as f32)).sum();
        let spilled = self.plan(&rows.iter().map(|r| r.0).collect::<Vec<_>>()).len() * self.stride / 2 * self.sessions[0].global.len() / 2;
        let all: usize = rows.iter().map(|r| r.1).sum();
        let step = 3.9 * rows.len().div_ceil(ROWS / block(rows.len())) as f32 + 0.7 * rows.len() as f32 + WEIGHTS[all.div_ceil(16) - 1] + attention;
        step.max(5.5 + spilled as f32 / 51e6)
    }

    /// Starts to bring to VRAM what the next step of `sessions` needs from system RAM. `run` does it if nobody has; a caller
    /// with something to do before, like drafting, can save that time.
    pub fn stage(&mut self, sessions: &[usize]) -> Result<()> {
        self.stage.settle()?;
        let plan = self.plan(sessions);
        self.stage.start(plan, self.sessions[0].global.len() / 2, &self.sessions, self.stride / 2)
    }

    /// `stage`, unless that was done for a step of `sessions`.
    pub(super) fn staged(&mut self, sessions: &[usize]) -> Result<()> {
        let plan = self.plan(sessions).needs;
        let same = plan.len() == self.stage.plan.needs.len() && plan.iter().zip(&self.stage.plan.needs).all(|(a, b)| a.session == b.session);
        if same { Ok(()) } else { self.stage(sessions) }
    }
}
