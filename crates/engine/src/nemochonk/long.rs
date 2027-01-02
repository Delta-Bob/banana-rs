//! Reads long prompts: a layer does up to LONG tokens before the next one starts, in parts of CHUNK tokens, so that an expert
//! is brought in once for all of them. Those that are not in VRAM only pass through a part of it that `Experts` lends: none
//! leaves for them, and nothing is copied back to RAM. A layer's router reads the streams before its mixer, so the copies
//! run while the GPU is at that.

use super::*;

/// Tokens that go through a layer together.
const LONG: usize = 8 * CHUNK;
/// VRAM for passing experts: PARTS times what goes in at once.
const PARTS: usize = 3;
const PART: usize = 64 << 20;
/// Assignments (a token's use of an expert) per batch of experts: what there is room for between their two matrices.
const ROWS: usize = USED * CHUNK;
const BATCHES: usize = 48;
/// Bytes of a batch's tiles.
const TILED: usize = 16 * (1 + EXPERTS + ROWS / 256);

/// What stays from one part of a layer to the next, per token in f32s: the streams, the inputs of the mixer or MLP and of the
/// router, the latent, the routes and the experts' outputs.
const KEPT: [usize; 6] = [3 * D, D / 2, D / 2, LATENT / 2, 2 * USED, USED * LATENT / 2];

/// Kept between long prompts.
pub struct Long {
    /// Params [LONG / CHUNK][64], then embeddings.
    input: Buffer,
    /// Of a layer's batches: assignments u32 [LONG][10], then tiles.
    lists: [Buffer; 2],
    routes: Buffer,
    cmds: Vec<Cmd>,
    routed: HostEvent,
    /// Per batch: its experts are there; the GPU is done with them.
    there: Vec<HostEvent>,
    done: Vec<HostEvent>,
}

impl Long {
    fn new(ctx: &Arc<Context>) -> Result<Self> {
        let events = || (0..BATCHES).map(|_| HostEvent::new(ctx)).collect::<Result<Vec<_>>>();
        let lists = || Buffer::new(ctx, (LONG * USED * 4 + BATCHES * TILED) as u64, Mem::Rebar);
        Ok(Self {
            input: Buffer::new(ctx, (LONG / CHUNK * 256 + LONG * D * 4) as u64, Mem::Upload)?,
            lists: [lists()?, lists()?],
            routes: Buffer::new(ctx, (LONG * USED * 4) as u64, Mem::Readback)?,
            cmds: (0..6).map(|_| Cmd::new(ctx)).collect::<Result<_>>()?,
            routed: HostEvent::new(ctx)?,
            there: events()?,
            done: events()?,
        })
    }
}

/// Experts of a batch that are unpacked together: a few, so that the GPU's cache holds their weights.
const TOGETHER: usize = 6;

/// Experts that run together: where their lists are, for each TOGETHER of them where these are and which tiles they have, and
/// which passing part of VRAM they need.
struct Batch {
    list: usize,
    few: Vec<(Vec<u64>, std::ops::Range<usize>)>,
    part: Option<usize>,
}

impl Engine {
    pub(super) fn advance_long(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize) -> bool) -> Result<bool> {
        let long = match self.long.take() {
            Some(l) => l,
            None => Long::new(&self.ctx)?,
        };
        let t = tokens.len().min(LONG).next_multiple_of(CHUNK);
        let kv = ((self.tokens.len() + tokens.len()).div_ceil(256) * self.pg as usize * 4096) as u64;
        let kept = 4 * KEPT.iter().sum::<usize>() * t;
        let at = self.x.pass(kv, (kept + PARTS * PART + SHELF + t * (LATENT + LATENT / 64)) as u64)?;
        let mut done = 0;
        let mut result = Ok(true);
        for c in tokens.chunks(LONG) {
            done += c.len();
            result = self.run_long(&long, at, t, c, done == tokens.len()).and_then(|()| {
                self.tokens.extend_from_slice(c);
                if done < tokens.len() && convo::snap_due(self.tokens.len(), c.len()) {
                    self.save()?;
                }
                Ok(progress(done))
            });
            if !matches!(result, Ok(true)) {
                break;
            }
        }
        self.x.passed(kv);
        self.long = Some(long);
        result
    }

    /// Runs up to `t` tokens, with `logits` of the last. `at`: where the lent VRAM is.
    fn run_long(&mut self, long: &Long, at: u64, t: usize, toks: &[u32], logits: bool) -> Result<()> {
        let (pos0, n) = (self.tokens.len(), toks.len());
        let heads = LONG / CHUNK * 256;
        for j in 0..n.div_ceil(CHUNK) {
            self.hot = hot_from(self.hot, (pos0 + (j + 1) * CHUNK).min(pos0 + n));
            long.input.write(j * 256, &[(pos0 + j * CHUNK) as u32, 0, self.hot as u32]);
        }
        // SAFETY: mapped, and the GPU is idle
        self.embed(toks, pos0, unsafe { std::slice::from_raw_parts_mut(long.input.ptr().add(heads) as *mut f32, n * D) })?;
        let base = self.x.buf.addr + at;
        let mut ends = [0u64; 7];
        KEPT.iter().enumerate().for_each(|(i, k)| ends[i + 1] = ends[i] + (4 * k * t) as u64);
        let outs = base + ends[5];
        let pass = at + ends[6];
        let r = Rec { cmds: &long.cmds, cur: Default::default(), p: &self.p, prof: self.prof.as_ref(), labels: Default::default(), tn: n };
        let shelf = Shelf::new(base + ends[6] + (PARTS * PART) as u64, true);
        let steps: Vec<(Step, u64)> = (0..n.div_ceil(CHUNK)).map(|j| {
            let of = |i: usize| base + ends[i] + (4 * KEPT[i] * CHUNK * j) as u64;
            let s = Scratch { streams: of(0), x: of(1), short: of(2), latent: of(3), wts: of(4), ..self.s };
            let back = if j == 0 { self.back } else { 0 };
            let tn = CHUNK.min(n - j * CHUNK);
            (Step { r: &r, p: &self.p, s, tn, pos0: pos0 + j * CHUNK, few: false, back, params: long.input.addr + 256 * j as u64, pg: self.pg, kvf: self.kvf, shelf: &shelf },
                long.input.addr + (heads + 4 * D * CHUNK * j) as u64)
        }).collect();
        let hidden = |i: usize| self.s.hidden + (i * 2 * D) as u64;
        let before = self.bufs[1].addr + self.bufs[1].size - 2 * D as u64;
        let keep = |from: u64| r.go("ring", &self.p.copy, [(D / 512) as u32, 1, 1], Push::new().u64(from).u64(before).u32(D as u32 / 2), true);
        let next = || -> Result<()> {
            r.cmd().end()?;
            r.cmd().submit()?;
            r.cur.set((r.cur.get() + 1) % long.cmds.len());
            r.cmd().wait()?;
            r.cmd().begin(false)?.barrier();
            Ok(())
        };
        r.cmd().begin(false)?.barrier();
        if let Some(ts) = &self.prof {
            r.cmd().reset_timestamps(ts).timestamp(ts, 0);
        }
        if self.back > 0 {
            keep(hidden(pos0 - 1 - self.begun));
        }
        steps.iter().for_each(|(st, emb)| st.mix(0, &self.start, *emb, st.s.x));
        for (i, l) in self.layers.iter().enumerate() {
            let last = i + 1 == self.layers.len();
            shelf.clear();
            if let Mlp::Moe { router, bias, .. } = &l.mlp {
                long.routed.reset()?;
                for (j, (st, _)) in steps.iter().enumerate() {
                    let s = &st.s;
                    let to = long.routes.addr + (4 * USED * CHUNK * j) as u64;
                    st.gemm("router", router, s.short, s.y2, EXPERTS + LATENT, 0, true);
                    let push = Push::new().u64(s.y2).u64(to).u64(*bias).u64(s.wts).u64(s.latent).f32(EPS).u32((USED * CHUNK) as u32).u64(0).u64(0);
                    r.go("route", &self.p.ops[ROUTE], [st.tn as u32, 1, 1], push, true);
                }
                r.cmd().host_barrier().set_host(&long.routed);
                next()?;
            }
            for (st, emb) in &steps {
                let s = &st.s;
                st.mixer(l, false);
                st.mix(1, &l.mix[0], s.y, if last && matches!(l.mlp, Mlp::None) { s.hidden } else { s.x });
                // (without experts a part goes on alone)
                if let Mlp::Dense([up, down]) = &l.mlp {
                    st.gemm("ffn", up, s.x, s.big, up.n(), RELU2, true);
                    st.gemm("ffn", down, s.big, s.y, D, 0, true);
                    st.mix(1, &l.mix[1], s.y, if last { s.hidden } else { s.x });
                }
                if last && !matches!(l.mlp, Mlp::Moe { .. }) {
                    self.end_part(st, *emb, &keep);
                }
            }
            let Mlp::Moe { li, shared: [up, down], norm, up: latent_up, .. } = &l.mlp else { continue };
            next()?;
            let li = *li;
            let t0 = std::time::Instant::now();
            while !long.routed.is_set()? {
                std::hint::spin_loop();
            }
            self.waits[0] += t0.elapsed().as_secs_f64();
            // SAFETY: mapped, and written
            let ids = unsafe { std::slice::from_raw_parts(long.routes.ptr() as *const u32, n * USED) };
            ensure!(ids.iter().all(|&e| e < EXPERTS as u32), "bad expert ids");
            let (batches, passing) = self.x.plan(li, ids, pass, PART, PARTS, ROWS);
            ensure!(batches.len() <= BATCHES, "too many batches of experts");
            // what the GPU reads of them
            let lists = &long.lists[i & 1];
            let mut todo = Vec::new();
            let mut at = 0;
            for (b, batch) in batches.iter().enumerate() {
                let (from, mut tiles, mut few) = (at, Vec::new(), Vec::new());
                for (i, (w, rows)) in batch.experts.iter().enumerate() {
                    if i % TOGETHER == 0 {
                        few.push((Vec::new(), tiles.len() / 4..0));
                    }
                    let f: &mut (Vec<u64>, std::ops::Range<usize>) = few.last_mut().unwrap();
                    f.0.push(*w);
                    for (k, c) in rows.chunks(256).enumerate() {
                        tiles.extend([(i % TOGETHER) as u32, (at - from + 256 * k) as u32, c.len() as u32, 0]);
                    }
                    lists.write(4 * at, rows);
                    f.1.end = tiles.len() / 4;
                    at += rows.len();
                }
                lists.write(LONG * USED * 4 + b * TILED, &tiles);
                todo.push(Batch { list: 4 * from, few, part: batch.part });
                long.there[b].reset()?;
                long.done[b].reset()?;
            }
            let (e, lin) = (&self.x.layers[li], &self.p.lin);
            // the latent and what is between an expert's matrices, in int8
            let a8 = shelf.at + SHELF as u64;
            let latent = Input { f16: steps[0].0.s.latent, a8, scales: a8 + (t * LATENT) as u64 };
            let act = Input { f16: 0, a8: self.s.big, scales: self.s.big + (ROWS * FF) as u64 };
            r.op("experts up", lin.to_i8_rows(latent, LATENT, n), true);
            shelf.clear();
            let part = |t: &model::ggml::GgmlType, off: usize, n: usize| Ok::<_, anyhow::Error>(Part { fmt: Fmt::Gguf(ty_id(*t)?), w: off as u64, h: 0, n, r0: 0 });
            let parts = [part(&e.up.ty, 0, FF)?, part(&e.down.ty, e.down_off, LATENT)?];
            let half = LATENT * FF + LATENT * FF / 64;
            for (b, batch) in todo.iter().enumerate() {
                if batch.part.is_some() {
                    r.cmd().wait_host(&long.there[b]);
                }
                let (list, tiles) = (lists.addr + batch.list as u64, lists.addr + (LONG * USED * 4 + b * TILED) as u64);
                let place = |g: usize| shelf.at + (g % 3 * TOGETHER * 2 * half) as u64;
                // while some are unpacked, those before them go up and those before these down
                for g in 0..batch.few.len() + 2 {
                    for (up, g) in [(false, g.checked_sub(2)), (true, g.checked_sub(1))] {
                        let Some((g, f)) = g.and_then(|g| Some((g, batch.few.get(g)?))) else { continue };
                        let tiles = (tiles + 16 * f.1.start as u64, f.1.len());
                        let op = if up {
                            lin.experts_i8(true, (place(g), 2 * half), (FF, LATENT), latent, act.a8, act.scales, list, tiles)
                        } else {
                            lin.experts_i8(false, (place(g) + half as u64, 2 * half), (LATENT, FF), act, outs, 0, list, tiles)
                        };
                        r.op(if up { "experts up" } else { "experts down" }, op, false);
                    }
                    for (i, w) in batch.few.get(g).iter().flat_map(|f| &f.0).enumerate() {
                        for (part, k, to) in [(&parts[0], LATENT, 0), (&parts[1], FF, half)] {
                            let part = Part { w: w + part.w, ..part.clone() };
                            r.op("experts unpack", lin.unpack(&part, k, place(g) + (i * 2 * half + to) as u64), false);
                        }
                    }
                    r.cmd().barrier();
                }
                if batch.part.is_some() {
                    r.cmd().set_host(&long.done[b]);
                }
            }
            for (j, (st, emb)) in steps.iter().enumerate() {
                let s = &st.s;
                let shared = s.big;
                st.gemm("shared", up, s.x, shared, FF, RELU2, true);
                st.gemm("shared", down, shared, s.y, D, 0, true);
                st.ops("experts sum", MERGE, [st.tn as u32, 1, 1], [outs + (2 * LATENT * USED * CHUNK * j) as u64, s.latent, *norm, s.wts, 0], EPS);
                st.gemm("latent up", latent_up, s.latent, s.y2, D, 0, true);
                st.mix(2, &l.mix[1], s.y, if last { s.hidden } else { s.x });
                if last {
                    self.end_part(st, *emb, &keep);
                }
            }
            r.cmd().end()?;
            r.cmd().submit()?;
            let t0 = std::time::Instant::now();
            let brought = self.x.bring(li, &passing, PARTS, &long.there, &long.done);
            if brought.is_err() {
                long.there.iter().try_for_each(|e| e.set())?; // (the GPU must not wait for ever)
            }
            brought?;
            self.waits[1] += t0.elapsed().as_secs_f64();
            r.cur.set((r.cur.get() + 1) % long.cmds.len());
            r.cmd().wait()?;
            r.cmd().begin(false)?.barrier();
        }
        if logits {
            let st = &steps[steps.len() - 1].0;
            let x = hidden(st.tn - 1);
            match &self.signs {
                Some(signs) => signs.score(&self.p.lin, &self.head, x, 1, self.s.big, self.logits.addr).into_iter().for_each(|op| r.op("output", op, true)),
                _ => self.p.lin.few(&self.head, x, 1, self.logits.addr, self.head.n(), 0).for_each(|op| r.op("output", op, true)),
            }
        }
        r.cmd().host_barrier().end()?;
        r.cmd().submit()?;
        r.cmds.iter().try_for_each(|c| c.wait())?;
        let begun = steps[steps.len() - 1].0.pos0;
        drop(steps);
        self.labels = r.labels.take();
        (self.back, self.begun, self.mtp_at) = (0, begun, pos0 + n);
        Ok(())
    }

    /// The MTP block's KV rows for a part whose outputs the last layer has just left, and the last of these for the next part.
    fn end_part(&self, st: &Step, emb: u64, keep: &dyn Fn(u64)) {
        let hidden = |i: usize| self.s.hidden + (i * 2 * D) as u64;
        if let Some(m) = &self.mtp {
            let s = &st.s;
            let before = self.bufs[1].addr + self.bufs[1].size - 2 * D as u64;
            st.ops("mtp input", MTP_IN, [st.tn as u32, 1, 1], [emb, s.big, m.norms, before, hidden(0)], EPS);
            st.gemm("mtp input", &m.proj, s.big, s.y, D, 0, true);
            st.mix(0, &m.start, s.y, s.x);
            st.mixer(&m.layer, true);
        }
        keep(hidden(st.tn - 1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt read at once leaves the bits that reading it CHUNK tokens at a time does: the logits, and the states and KV that later
    /// tokens read. (But for a last chunk of up to FEW tokens, which has the decode kernels.) And about the probabilities of `run`, for
    /// too little RAM, whose experts are not in int8. There the MTP block's may jump at single tokens, by rounding alone, so its drafts must
    /// be as good: as sure of the text, and mostly the same. Set NEMOCHONK_GGUF, and NEMOCHONK_MTP for these.
    #[test]
    fn long_prompts_match_chunks() -> Result<()> {
        let Ok(path) = std::env::var("NEMOCHONK_GGUF") else { return Ok(()) };
        let tok = text::Tokenizer::from_gguf(&Gguf::open(&path)?)?;
        // (a text that stays: how far rounding moves single tokens depends on it)
        let text = tok.encode(include_str!("../../tests/long_prompt.txt"), false);
        const CTX: usize = 262144;
        let ids: Vec<u32> = text.into_iter().cycle().take(CTX).collect();
        let mtp = std::env::var_os("NEMOCHONK_MTP");
        let mut e = Engine::load_with(path, CTX, "q4r", mtp.as_ref().map(|p| p.as_ref()))?;
        ensure!(e.x.streams(), "too little free RAM: long prompts are read in chunks");
        let logp = |l: &[f32]| {
            let max = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
            let z = max + l.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
            l.iter().map(|&l| l as f64 - z).collect::<Vec<_>>()
        };
        let best = |l: &[f64]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j])).unwrap();
        // per way: each draft's best token and its loss on the text's
        let mut drafts: [Vec<(u32, f64)>; 3] = Default::default();
        // (a part and a bit from the start; less than one after a few tokens; one that ends with a whole chunk; and with few tokens)
        for (before, n) in [(0, LONG + CHUNK + 700), (100, 2 * CHUNK + FEW + 1), (300, 2 * CHUNK), (0, 2 * CHUNK + 1), (100, 2 * CHUNK + FEW)] {
            let (first, prompt) = ids[..before + n].split_at(before);
            let mut all = Vec::new();
            for (way, step) in [CHUNK, n, CHUNK].into_iter().enumerate() {
                e.x.streams = way > 0;
                e.reset()?;
                e.long = None;
                e.prefill(first)?;
                let mut out = Vec::new();
                for c in prompt.chunks(step) {
                    out = vec![logp(&e.prefill(c)?)];
                }
                assert_eq!(e.long.is_some(), way > 0, "the path");
                for t in ids[before + n..][..17].windows(2) {
                    if e.has_mtp() {
                        let (l, of) = e.draft(&t[..1])?;
                        let l = logp(l);
                        drafts[way].push((of[best(&l)], of.iter().position(|&o| o == t[1]).map_or(20.0, |i| -l[i])));
                    }
                    out.push(logp(e.verify_view(&t[..1])?));
                }
                all.push(out);
            }
            if !(1..=FEW).contains(&(n % CHUNK)) {
                assert!(all[1] == all[2], "{n} tokens after {before}: other bits in chunks");
            }
            let kl: Vec<f64> = all[0].iter().zip(&all[1]).map(|(a, b)| a.iter().zip(b).map(|(a, b)| a.exp() * (a - b)).sum()).collect();
            let same = all[0].iter().zip(&all[1]).filter(|(a, b)| best(a) == best(b)).count();
            let mean = kl.iter().sum::<f64>() / kl.len() as f64;
            eprintln!("  {n} tokens after {before}: KL {mean:.4}, at most {:.4}, same best token {same} of {}", kl.iter().cloned().fold(0.0, f64::max), kl.len());
            assert!(mean < 0.02 && same + 2 >= kl.len(), "{n} tokens after {before}");
        }
        if e.has_mtp() {
            let n = drafts[0].len();
            let loss = drafts.each_ref().map(|d| d.iter().map(|d| d.1).sum::<f64>() / n as f64);
            let same = drafts[0].iter().zip(&drafts[1]).filter(|(a, b)| a.0 == b.0).count();
            eprintln!("  drafts: loss {loss:.4?}, same best token {same} of {n}");
            assert!(loss[1] < loss[0] + 0.15 && same * 100 >= n * 85, "worse drafts");
        }
        Ok(())
    }
}
