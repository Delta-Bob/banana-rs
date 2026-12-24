//! Muse's generations, several at once: each `Run` has a session of the engine, prompts go in a chunk at a time, and a
//! `round` drafts, verifies and samples for all of them together. The rounds' cost is mostly reading the weights once.

use std::time::Instant;

use anyhow::{Context as _, Result};
use engine::muse::draft::BLOCK;
use engine::muse::{self, NT, Part, ROWS};
use rayon::prelude::*;

use super::parser::Parser;
use super::sampling::{dice, initial_seed, sample_capped};
use super::{Done, Engine, Ev, Finish, Gen, Model, Sampling};
use crate::repeats::Repeats;

pub struct Run {
    pub id: usize,
    pub session: usize,
    /// The prompt; `at` tokens of it are in the session, of which `cached` came from the prompt cache.
    ids: Vec<u32>,
    at: usize,
    cached: usize,
    /// Where other prompts part from this one: worth a snapshot.
    shared: Vec<usize>,
    /// Another run (its id) that is reading what this prompt starts with, up to here.
    after: Option<(usize, usize)>,
    parser: Parser,
    sampling: Sampling,
    /// Of the sampling's `dice`.
    seed: u64,
    seen: Repeats,
    /// The last token, which the next round runs first.
    last: u32,
    max: usize,
    generated: usize,
    start: Instant,
    prompt_ms: f64,
    first: Instant,
    beat: Instant,
}

impl Run {
    /// Prompt tokens to go before it can decode.
    pub fn left(&self) -> usize {
        self.ids.len() - 1 - self.at
    }

    /// Whether its prompt should wait for one of `runs`.
    pub fn waits<'a>(&self, mut runs: impl Iterator<Item = &'a Run>) -> bool {
        self.after.is_some_and(|(id, to)| runs.any(|r| r.id == id && r.at < to))
    }

    fn done(&self, finish: Finish) -> Done {
        let gen_ms = if self.generated > 0 { self.first.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        Done { finish, prompt: self.ids.len(), cached: self.cached, generated: self.generated, prompt_ms: self.prompt_ms, gen_ms }
    }

    /// It ends here because its client is gone.
    pub fn stopped(&self) -> Done {
        self.done(Finish::Stop)
    }

    /// Now and then a sign of life; false: the client is gone.
    pub fn alive(&mut self, out: &mut dyn FnMut(Ev) -> bool) -> bool {
        if self.beat.elapsed().as_secs() < 2 {
            return true;
        }
        self.beat = Instant::now();
        out(Ev::Wait)
    }
}

/// Fewer tokens than this are read again rather than shared.
const WORTH: usize = 1024;

/// Flattens the drafter's scores, which are overconfident, and the weight of the sampling's dice beside them: those that make
/// the sampled tokens likeliest.
const DRAFT_BETA: f32 = 0.8;
const DICE: f32 = 0.5;

/// The drafts of a session, best first: tokens and parents, parents before children.
struct Tree {
    toks: Vec<u32>,
    parents: Vec<usize>,
    paths: Vec<Vec<u32>>,
    /// Likely next nodes: probability, parent, token.
    open: Vec<(f32, usize, u32)>,
    /// A long copy instead of the drafter's proposals: a chain.
    copy: Vec<u32>,
    max: usize,
}

impl Tree {
    fn new(run: &Run, room: usize) -> Self {
        let max = NT.min(room).min(run.max - run.generated).max(1);
        let copy = run.seen.copy(max - 1);
        let copy = if copy.len() >= BLOCK - 1 { copy } else { Vec::new() }; // sure enough to save the drafter's time
        Self { toks: vec![run.last], parents: vec![0], paths: vec![Vec::new()], open: Vec::new(), copy, max }
    }

    /// Finds what may follow the newest node, of probability `p`.
    fn expand(&mut self, e: &engine::muse::Engine, run: &Run, p: f32) {
        if self.max == 1 {
            return;   // nothing was drafted for it
        }
        let node = self.toks.len() - 1;
        if !self.copy.is_empty() {
            if let Some(&t) = self.copy.get(node) {
                self.open.push((p * 0.98, node, t));
            }
            return;
        }
        let path = &self.paths[node];
        if path.len() >= BLOCK - 1 || !e.has_drafter() {
            return;
        }
        let (ids, scores) = e.draft_scores(run.session, path.len(), self.toks[node]);
        let m = scores.iter().cloned().fold(f32::MIN, f32::max);
        let temp = run.sampling.temp;
        let mut next = scores.map(|s| (s - m) * DRAFT_BETA / if temp > 0.0 { temp } else { 1.0 });
        if temp > 0.0 {
            // the sampling's dice are known: which token do they favour?
            let at = run.generated + path.len();
            ids.iter().zip(&mut next).for_each(|(&id, s)| *s += DICE * dice(run.seed, at, id));
        }
        let m = next.iter().cloned().fold(f32::MIN, f32::max);
        next.iter_mut().for_each(|s| *s = (*s - m).exp());
        let copy = run.seen.after(path);
        let z = p * (1.0 - copy.map_or(0.0, |c| c.1)) / next.iter().sum::<f32>();
        next.iter_mut().for_each(|q| *q *= z);
        if let Some((t, q)) = copy {
            match ids.iter().position(|&id| id == t) {
                Some(i) => next[i] += p * q,
                None => self.open.push((p * q, node, t)),
            }
        }
        self.open.extend(ids.iter().zip(next).map(|(&id, q)| (q, node, id)));
    }

    /// The likeliest next node, if there is room for one.
    fn best(&self) -> Option<(f32, usize)> {
        if self.toks.len() >= self.max {
            return None;
        }
        (0..self.open.len()).map(|i| (self.open[i].0, i)).max_by(|a, b| a.0.total_cmp(&b.0))
    }

    fn add(&mut self, i: usize) -> f32 {
        let (p, parent, id) = self.open.swap_remove(i);
        self.paths.push([&self.paths[parent][..], &[id]].concat());
        self.toks.push(id);
        self.parents.push(parent);
        p
    }

    /// Drops the nodes after the first `n`.
    fn cut(&mut self, n: usize) {
        self.toks.truncate(n);
        self.parents.truncate(n);
    }

    fn part(&self, session: usize) -> Part<'_> {
        Part { session, toks: &self.toks, parents: muse::Tree::new(&self.parents) }
    }
}

/// Grows all trees from one budget, always by the likeliest token of any, to the size that gives the most tokens for its time.
fn grow(e: &engine::muse::Engine, runs: &[&mut Run], trees: &mut [Tree]) {
    trees.par_iter_mut().zip(runs).for_each(|(t, r)| t.expand(e, r, 1.0));
    let mut gain = trees.len() as f32;
    let mut best = (0.0, Vec::new());
    for rows in trees.len().. {
        let next = trees.iter().enumerate().filter_map(|(k, t)| t.best().map(|(p, i)| (p, i, k))).max_by(|a, b| a.0.total_cmp(&b.0)).filter(|_| rows < ROWS);
        // the weights' time goes by 16 rows
        if rows % 16 == 0 || next.is_none() {
            let sizes: Vec<_> = runs.iter().zip(trees.iter()).map(|(r, t)| (r.session, t.toks.len())).collect();
            let rate = gain / e.round_ms(&sizes);
            if rate > best.0 {
                best = (rate, sizes);
            }
        }
        let Some((p, i, k)) = next else { break };
        gain += trees[k].add(i);
        trees[k].expand(e, runs[k], p);
    }
    trees.iter_mut().zip(best.1).for_each(|(t, (_, n))| t.cut(n));
}

impl Model {
    /// Muse's engine: this file is about no other.
    fn muse(&mut self) -> &mut engine::muse::Engine {
        match &mut self.e { Engine::Muse(e, _) => e, _ => unreachable!("runs are Muse's") }
    }

    /// Whether it works in `Run`s; else only `generate`.
    pub fn runs(&self) -> bool {
        matches!(self.e, Engine::Muse(..))
    }

    /// Whether there is room for a `Run` beside `n` others.
    pub fn admits(&mut self, n: usize) -> Result<bool> {
        Ok(n == 0 || self.runs() && (n < self.muse().sessions() || self.muse().add_session()?))
    }

    /// Starts a generation in a session that none of `runs` has.
    pub fn start(&mut self, g: &Gen, id: usize, runs: &mut [&mut Run]) -> Result<Run> {
        let start = Instant::now();
        let (ids, thinking, at) = self.prepare_prompt(g, runs.iter().fold(0, |b, r| b | 1 << r.session))?;
        let n = ids.len();
        let eot = self.muse.context("Muse's tokens")?.eot;
        // the system prompt's end
        let shared = ids.iter().position(|&t| t == eot).map(|i| i + 1).filter(|&i| i >= at + WORTH && i < n - 1).into_iter().collect();
        // agents that start together often share much of their prompts: only one needs to read it
        let common = |r: &Run| r.ids.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(r.ids.len() - 1).min(n - 1);
        let most = runs.iter_mut().filter(|r| r.left() > 0 && g.images.is_empty()).map(|r| (common(r), r)).max_by_key(|x| x.0);
        let after = most.filter(|(to, r)| *to >= at + WORTH && *to >= r.at).map(|(to, r)| {
            r.shared.push(to);
            (r.id, to)
        });
        let mut seen = Repeats::new(&ids[..n - 1]);
        seen.extend(&ids[n - 1..]);
        Ok(Run {
            id,
            after,
            session: self.muse().current(),
            last: ids[n - 1],
            at,
            cached: at,
            shared,
            parser: Parser::new(thinking, &g.stop, &g.tools, self.muse),
            sampling: g.sampling,
            seed: initial_seed(g.sampling),
            seen,
            max: g.max_tokens.unwrap_or(usize::MAX),
            generated: 0,
            start,
            prompt_ms: 0.0,
            first: start,
            beat: start,
            ids,
        })
    }

    /// Runs the next chunk of a prompt.
    pub fn prefill(&mut self, r: &mut Run) -> Result<()> {
        let e = self.muse();
        e.select(r.session);
        if r.after.take().is_some() {
            r.at = e.catch_up(&r.ids)?;
            r.cached = r.at;
            if r.left() == 0 {
                return Ok(());
            }
        }
        let end = r.shared.iter().copied().filter(|&s| s > r.at).chain([r.ids.len() - 1, r.at + e.chunk]).min().unwrap();
        e.prefill_chunk(&r.ids[r.at..end])?;
        r.at = end;
        if r.shared.contains(&end) || r.left() == 0 {
            e.save()?;
        }
        Ok(())
    }

    /// One step of all `runs`, their prompts in: some tokens each. `out` gets the events of the run at an index, false: its
    /// client is gone. Returns those that are done.
    pub fn round(&mut self, runs: &mut [&mut Run], out: &mut dyn FnMut(usize, Ev) -> bool) -> Result<Vec<(usize, Done)>> {
        let (spec, eos) = (self.spec, self.eos.clone());
        for (i, r) in runs.iter_mut().enumerate().filter(|(_, r)| r.prompt_ms == 0.0) {
            r.prompt_ms = r.start.elapsed().as_secs_f64() * 1e3;
            r.first = Instant::now();
            out(i, Ev::Start { prompt: r.ids.len(), cached: r.cached });
        }
        let e = self.muse();
        e.exact = runs.len() == 1;
        let mut trees: Vec<Tree> = runs.iter().map(|r| { e.select(r.session); Tree::new(r, e.room()) }).collect();
        e.stage(&runs.iter().map(|r| r.session).collect::<Vec<_>>())?;
        if spec {
            let lasts: Vec<_> = runs.iter().zip(&trees).filter(|(_, t)| t.copy.is_empty() && t.max > 1).map(|(r, _)| (r.session, r.last)).collect();
            if !lasts.is_empty() {
                e.draft_all(&lasts)?;
            }
            grow(e, runs, &mut trees);
        }
        let parts: Vec<Part> = runs.iter().zip(&trees).map(|(r, t)| t.part(r.session)).collect();
        e.verify_all(&parts)?;
        // every token is sampled from the model's own distribution; the trees only decide how far a round gets
        let ee = &*e;
        let news: Vec<(usize, Vec<u32>)> = runs.par_iter_mut().zip(&trees).map(|(r, t)| {
            let (mut node, mut new) = (0, Vec::new());
            loop {
                let x = sample_capped(ee.raw_row(r.session, node), |v| ee.cap(v), &r.sampling, |t| dice(r.seed, r.generated + new.len(), t));
                new.push(x);
                match (node + 1..t.toks.len()).find(|&c| t.parents[c] == node && t.toks[c] == x) {
                    Some(c) if !eos.contains(&x) => node = c,
                    _ => return (node, new),
                }
            }
        }).collect();
        let mut done = Vec::new();
        for (i, (r, (node, new))) in runs.iter_mut().zip(news).enumerate() {
            self.muse().select(r.session);
            self.muse().accept(node)?;
            let room = self.muse().room();
            r.seen.extend(&new);
            r.last = *new.last().unwrap();
            let out = &mut |ev| out(i, ev);
            let mut finish = None;
            for t in new {
                r.generated += 1;
                finish = if eos.contains(&t) {
                    Some(r.parser.end(out).unwrap_or(Finish::Stop))
                } else if let Some(f) = r.parser.push(&self.tok, t, out) {
                    Some(f)
                } else if !r.parser.alive() {
                    Some(Finish::Stop)
                } else if r.generated >= r.max || room == 0 {
                    r.parser.end(out);
                    Some(Finish::Length)
                } else {
                    None
                };
                if finish.is_some() {
                    break;
                }
            }
            if finish.is_none() && !r.alive(out) {
                finish = Some(Finish::Stop);
            }
            done.extend(finish.map(|f| (i, r.done(f))));
        }
        Ok(done)
    }
}
