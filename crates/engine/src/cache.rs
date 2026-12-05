//! VRAM cache for the outer layers' experts (which otherwise live in RAM and are read over PCIe).
//!
//! An expert is reached through its layer's address table, so caching one is: copy its blob into a VRAM
//! slot, then point its table entry there. Kernels decode the same bytes the same way wherever they live,
//! so placement changes speed only, never results. Usage scores decay per token and persist across runs.
//! Prefill borrows the tail of a pool as scratch and gives it back refilled (`borrow`, `give_back`).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use vk::{Buffer, Cmd, Context, Mem};

const DECAY: f32 = 0.995;
const SWAPS_PER_ROUND: usize = 4;
const ROUND_TOKENS: u64 = 16;
const MARGIN: f32 = 1.0; // a swap must win by this much decayed usage (hysteresis)

/// One outer layer: its experts in host memory the GPU reads over PCIe.
pub struct OuterLayer {
    pub run: usize,
    /// pool index: layers whose expert blobs have the same size share a pool
    pub fmt: usize,
    pub ram: Buffer,
    pub blob: u64,
    /// host pointer to the layer's address table, one entry per expert (in mapped VRAM)
    pub table: *mut u64,
}

struct Pool {
    buf: Option<Buffer>,
    slot: u64,
    owner: Vec<Option<(usize, usize)>>, // (outer layer index, expert)
}

pub struct ExpertCache {
    ctx: Arc<Context>,
    layers: Vec<OuterLayer>,
    pools: Vec<Pool>, // by fmt
    n_experts: usize,
    profile: Option<PathBuf>,
    slot_of: Vec<Vec<Option<usize>>>,
    /// decayed usage per layer run (all runs, so the profile survives a change of which layers are outer)
    scores: Vec<Vec<f32>>,
    run_to_layer: Vec<Option<usize>>,
    pub hits: u64,
    pub uses: u64,
    tokens: u64,
    /// (pool, slots) lent out at the tail of a pool
    lent: Option<(usize, usize)>,
}

/// `~/.cache/banana/<name>`, where usage scores persist between runs.
fn profile_path(name: &str) -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/banana").join(name))
}

impl ExpertCache {
    /// Builds pools from `budget` bytes of VRAM (split by each format's share of the total) and fills them
    /// with the experts that were used most in earlier runs (kept in the profile file `name`).
    pub fn new(
        ctx: &Arc<Context>,
        layers: Vec<OuterLayer>,
        n_runs: usize,
        budget: u64,
        n_experts: usize,
        name: &str,
    ) -> Result<Self> {
        let ne = n_experts as u64;
        let total: u64 = layers.iter().map(|l| l.blob * ne).sum();
        let pool = |fmt: usize| -> Result<Pool> {
            let ls: Vec<&OuterLayer> = layers.iter().filter(|l| l.fmt == fmt).collect();
            let blob = ls.first().map_or(1, |l| l.blob);
            let mine = (blob * ne * ls.len() as u64) as u128;
            let slots = ((budget as u128 * mine / total.max(1) as u128) as u64 / blob) as usize;
            let buf = (slots > 0).then(|| Buffer::with_priority(ctx, slots as u64 * blob, Mem::Device, 0.8)).transpose()?;
            Ok(Pool { buf, slot: blob, owner: vec![None; slots] })
        };
        let n_pools = layers.iter().map(|l| l.fmt + 1).max().unwrap_or(0);
        let pools = (0..n_pools).map(pool).collect::<Result<Vec<_>>>()?;
        let mut run_to_layer = vec![None; n_runs];
        for (i, l) in layers.iter().enumerate() {
            run_to_layer[l.run] = Some(i);
        }
        let mut scores = vec![vec![0f32; n_experts]; n_runs];
        let profile = profile_path(name);
        if let Some(b) = profile.as_ref().and_then(|p| std::fs::read(p).ok()) {
            let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            // per run; or (older files) per outer layer
            let rows: Option<Vec<usize>> = if v.len() == n_runs * n_experts {
                Some((0..n_runs).collect())
            } else if v.len() == layers.len() * n_experts {
                Some(layers.iter().map(|l| l.run).collect())
            } else {
                None
            };
            for (r, row) in rows.into_iter().flatten().zip(v.chunks_exact(n_experts)) {
                scores[r].copy_from_slice(row);
            }
        }
        let mut me = Self {
            ctx: ctx.clone(),
            slot_of: vec![vec![None; n_experts]; layers.len()],
            layers,
            pools,
            n_experts,
            profile,
            scores,
            run_to_layer,
            hits: 0,
            uses: 0,
            tokens: 0,
            lent: None,
        };
        me.fill()?;
        Ok(me)
    }

    /// Puts the hottest uncached experts into the empty slots (hottest first; ties spread across layers).
    fn fill(&mut self) -> Result<()> {
        let mut moves = Vec::new();
        let ne = self.n_experts;
        for fmt in 0..self.pools.len() {
            let mut cand: Vec<(usize, usize)> = (0..self.layers.len())
                .filter(|&i| self.layers[i].fmt == fmt)
                .flat_map(|i| (0..ne).map(move |e| (i, e)))
                .filter(|&(i, e)| self.slot_of[i][e].is_none())
                .collect();
            let sc = |(i, e): (usize, usize)| self.scores[self.layers[i].run][e];
            cand.sort_by(|&a, &b| sc(b).total_cmp(&sc(a)).then(a.1.cmp(&b.1)));
            let empty = (0..self.pools[fmt].owner.len()).filter(|&s| self.pools[fmt].owner[s].is_none());
            moves.extend(empty.zip(cand).map(|(slot, (i, e))| (fmt, slot, i, e)));
        }
        self.apply(&moves)
    }

    /// Lends `bytes` of VRAM from the tail of the largest pool (its experts go back to host memory), or None if
    /// that pool is too small.
    pub fn borrow(&mut self, bytes: u64) -> Option<u64> {
        assert!(self.lent.is_none());
        let fmt = (0..self.pools.len()).max_by_key(|&f| self.pools[f].owner.len() as u64 * self.pools[f].slot)?;
        let p = &self.pools[fmt];
        let (len, n) = (p.owner.len(), bytes.div_ceil(p.slot) as usize);
        if p.buf.is_none() || n > len {
            return None;
        }
        for s in len - n..len {
            if let Some((i, e)) = self.pools[fmt].owner[s].take() {
                let l = &self.layers[i];
                unsafe { l.table.add(e).write_volatile(l.ram.addr + e as u64 * l.blob) };
                self.slot_of[i][e] = None;
            }
        }
        self.lent = Some((fmt, n));
        Some(self.borrow_addr())
    }

    /// Device address of the lent region.
    pub fn borrow_addr(&self) -> u64 {
        let (fmt, n) = self.lent.expect("nothing lent");
        let p = &self.pools[fmt];
        p.buf.as_ref().unwrap().addr + (p.owner.len() - n) as u64 * p.slot
    }

    /// Takes the lent slots back and refills them.
    pub fn give_back(&mut self) -> Result<()> {
        self.lent = None;
        self.fill()
    }

    pub fn cached_bytes(&self) -> u64 {
        self.pools.iter().map(|p| p.owner.len() as u64 * p.slot).sum()
    }

    /// Records one token's routing (`ids` = 8 expert ids per layer run); every ROUND_TOKENS tokens, swaps in hotter experts.
    pub fn observe(&mut self, ids: &[u32]) -> Result<()> {
        for s in self.scores.iter_mut() {
            s.iter_mut().for_each(|v| *v *= DECAY);
        }
        for (run, chunk) in ids.chunks_exact(8).enumerate() {
            for &e in chunk {
                self.scores[run][e as usize] += 1.0;
            }
            let Some(i) = self.run_to_layer[run] else { continue };
            for &e in chunk {
                self.uses += 1;
                self.hits += self.slot_of[i][e as usize].is_some() as u64;
            }
        }
        self.tokens += 1;
        if self.tokens % ROUND_TOKENS == 0 { self.rebalance() } else { Ok(()) }
    }

    fn rebalance(&mut self) -> Result<()> {
        let mut moves = Vec::new();
        let ne = self.n_experts;
        for fmt in 0..self.pools.len() {
            let pool = &self.pools[fmt];
            if pool.owner.is_empty() {
                continue;
            }
            let mut hot: Vec<(usize, usize)> = (0..self.layers.len())
                .filter(|&i| self.layers[i].fmt == fmt)
                .flat_map(|i| (0..ne).map(move |e| (i, e)))
                .filter(|&(i, e)| self.slot_of[i][e].is_none())
                .collect();
            let sc = |(i, e): (usize, usize)| self.scores[self.layers[i].run][e];
            hot.sort_by(|&a, &b| sc(b).total_cmp(&sc(a)));
            let score = |s: usize| pool.owner[s].map_or(f32::NEG_INFINITY, sc);
            let lent = self.lent.filter(|l| l.0 == fmt).map_or(0, |l| l.1);
            let mut cold: Vec<usize> = (0..pool.owner.len() - lent).collect();
            cold.sort_by(|&a, &b| score(a).total_cmp(&score(b)));
            for (&(i, e), &slot) in hot.iter().zip(&cold).take(SWAPS_PER_ROUND) {
                if sc((i, e)) > score(slot) + MARGIN {
                    moves.push((fmt, slot, i, e));
                }
            }
        }
        self.apply(&moves)
    }

    /// Puts expert (i, e) into `slot` of pool `fmt` for each move: unmap evicted experts, copy, remap.
    fn apply(&mut self, moves: &[(usize, usize, usize, usize)]) -> Result<()> {
        if moves.is_empty() {
            return Ok(());
        }
        let cmd = Cmd::new(&self.ctx)?;
        cmd.begin(false)?;
        for &(fmt, slot, i, e) in moves {
            if let Some((oi, oe)) = self.pools[fmt].owner[slot] {
                let l = &self.layers[oi];
                unsafe { l.table.add(oe).write_volatile(l.ram.addr + oe as u64 * l.blob) };
                self.slot_of[oi][oe] = None;
            }
            let (l, p) = (&self.layers[i], &self.pools[fmt]);
            cmd.copy(&l.ram, e as u64 * l.blob, p.buf.as_ref().unwrap(), slot as u64 * p.slot, l.blob);
        }
        cmd.transfer_barrier().end()?;
        cmd.submit_wait()?;
        for &(fmt, slot, i, e) in moves {
            let p = &mut self.pools[fmt];
            p.owner[slot] = Some((i, e));
            let l = &self.layers[i];
            unsafe { l.table.add(e).write_volatile(p.buf.as_ref().unwrap().addr + slot as u64 * p.slot) };
            self.slot_of[i][e] = Some(slot);
        }
        Ok(())
    }

    pub fn save_profile(&self) {
        let Some(p) = &self.profile else { return };
        let b: Vec<u8> = self.scores.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        let _ = std::fs::write(p, b);
    }
}
