//! Room for more KV than fits in VRAM. The global layers' caches keep what does not fit in system RAM. V goes first: attention
//! reads the little it wants of it there. It needs all of K, which the GPU's DMA engine copies to VRAM, session by session and
//! layer by layer, ahead of the attention that reads it: PCIe has the time of a whole step for that, as weights are most of a
//! step's work. The copies go through a ring; the CPU, which has nothing else to do, passes the word between the queues
//! (`HostEvent`s). What sessions share is copied once.

use std::sync::Arc;

use anyhow::Result;
use vk::{Buffer, Cmd, Context, HostEvent, Mem};

use super::{Engine, KV_PAGE, ROWS, Session};
use crate::blocks::Keys;

/// VRAM left to the desktop, and for the scratch that images take.
const SPARE: u64 = 192 << 20;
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
    /// How much of K may be in VRAM, and of each session's V.
    vram: u64,
    values: u64,
}

impl Stage {
    /// For `n` sessions of `layers` global layers each, which keep up to `kv` bytes of K in all, and as much V.
    pub fn new(ctx: &Arc<Context>, n: usize, layers: usize, kv: u64) -> Result<Self> {
        let free = ctx.memory_budget().iter().filter(|h| h.2).map(|h| h.0.saturating_sub(h.1)).max().unwrap_or(0).saturating_sub(SPARE);
        let free = std::env::var("MUSE_KV_VRAM").ok().and_then(|v| v.parse::<u64>().ok()).map_or(free, |v| v.min(free));
        // the first page of V, which every token of a prompt looks at, stays
        let (l, page) = (layers as u64, KV_PAGE);
        let values = (kv / n as u64).min((free.saturating_sub(kv) / n as u64).max(l * page));
        let free = free.saturating_sub(n as u64 * values);
        // a layer's share is at most a whole cache, or all that is not in VRAM
        let share = |vram: u64| (kv / (n as u64 * l)).min((kv - vram) / l) + page;
        let vram = if kv <= free { kv } else { free.saturating_sub(RING * share(0)).max((free * l).saturating_sub(RING * (kv + l * page)) / (l - RING)) };
        let events = || (0..n * layers).map(|_| HostEvent::new(ctx)).collect::<Result<_>>();
        Ok(Self {
            ring: if vram < kv { Some(Buffer::new(ctx, RING * share(vram), Mem::Device)?) } else { None },
            plan: Plan::default(),
            at: Vec::new(),
            copies: (0..n * layers).map(|_| Cmd::dma(ctx)).collect::<Result<_>>()?,
            ready: events()?,
            used: events()?,
            begun: 0,
            done: 0,
            read: 0,
            vram,
            values,
        })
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
    /// Gives the global caches of session `i` room for `n` positions, in VRAM as long as there is some, and memory of its own
    /// where it writes next.
    pub(super) fn make_room(&mut self, i: usize, n: usize) -> Result<()> {
        let (bytes, end) = ((n * self.stride / 2) as u64, (self.sessions[i].pos * self.stride / 2) as u64);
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
                let used = |s: &Session| s.global[first].vram() * layers as u64;
                let (used, most) = if first == 0 { (self.sessions.iter().map(used).sum(), self.stage.vram) } else { (used(&self.sessions[i]), self.stage.values) };
                let host = vram < have || used + layers as u64 * KV_PAGE > most;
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
        for &i in sessions {
            // the last step's rows may yet move (`accept`)
            let s = &self.sessions[i];
            if s.scan.is_some_and(|c| c.steps > 0 && c.steps < super::SCAN_EVERY) {
                continue;   // no scan
            }
            let to = self.moves.iter().find(|m| m.0 == i).map_or(s.pos, |m| m.1);
            let from = s.global[0].bound().1 as usize / (self.stride / 2);
            if from + FEW >= to {
                continue;
            }
            // the longest run it shares with one before it; the rest is its own
            let k = p.needs.len();
            let common = |c: &Share| (s.global[0].common(&self.sessions[c.session].global[0]) as usize / (self.stride / 2)).min(c.to).min(to);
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
        let step = 3.9 + 0.7 * rows.len() as f32 + WEIGHTS[all.div_ceil(16) - 1] + attention;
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
