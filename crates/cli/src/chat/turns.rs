//! Qwen4's and NemoChonk's `Run`s: the engine has one conversation at a time, so they take turns in it while the others wait
//! in host memory. Each step drafts some tokens (the MTP block, and copies from the conversation) and verifies them.

use std::cell::Cell;
use std::time::{Duration, Instant};

use anyhow::Result;

use super::choose::Drawn;
use super::sampling::{Distribution, uniform};
use super::{Clients, Done, Engine, Ev, Id, Model, Run};

/// A turn lasts this long if others wait, or so many times what it cost to get at it.
const TURN: Duration = Duration::from_secs(1);
const WORTH: u32 = 10;
/// Tokens that a conversation may grow by before it has to be looked at again whether all of them fit.
const ROOM: usize = 4096;

/// Whose conversation the engine has.
pub(super) struct Turn {
    id: Option<Id>,
    since: Instant,
    cost: Duration,
    /// Turns so far.
    n: u64,
    /// With BANANA_PROFILE: the time of its drafts and verifies.
    spent: Option<[Duration; 2]>,
}

impl Default for Turn {
    fn default() -> Self {
        Self { id: None, since: Instant::now(), cost: Duration::ZERO, n: 0, spent: std::env::var_os("BANANA_PROFILE").map(|_| Default::default()) }
    }
}

impl Turn {
    fn over(&self) -> bool {
        self.since.elapsed() >= TURN.max(self.cost * WORTH)
    }

    fn timed<T>(&mut self, what: usize, f: impl FnOnce() -> T) -> T {
        let start = self.spent.map(|_| Instant::now());
        let out = f();
        if let (Some(spent), Some(start)) = (&mut self.spent, start) {
            spent[what] += start.elapsed();
        }
        out
    }
}

impl Model {
    /// Whether conversations of these lengths have room in host memory, to take turns.
    pub(super) fn holds(&self, lens: impl Iterator<Item = usize>) -> bool {
        self.e.parks(lens.map(|n| (n + ROOM).min(self.ctx)))
    }

    /// Goes on with one of `runs`: reads its prompt until the turn is over, or makes one step. `live`: how many runs there are.
    pub(super) fn turn(&mut self, runs: &mut [&mut Run], live: usize, clients: &mut dyn Clients) -> Result<Vec<(Id, Result<Done>)>> {
        let here = runs.iter().position(|r| Some(r.id) == self.turn.id);
        let next = |not: Option<usize>| (0..runs.len()).filter(|&i| Some(i) != not).min_by_key(|&i| (runs[i].served, runs[i].id));
        let i = match here {
            Some(i) if !self.turn.over() => i,
            here => next(here).or(here).expect("no run to go on with"),
        };
        let r = &mut *runs[i];
        if here != Some(i) {
            self.take_turn(r, live > 1)?;
        } else if self.turn.over() {
            self.turn.since = Instant::now(); // nobody else wanted it
        }
        if r.left() > 0 {
            return Ok(self.read_on(r, live, clients)?.map(|d| (r.id, Ok(d))).into_iter().collect());
        }
        if r.generated == 0 {
            self.e.save()?;
            r.first = Instant::now();
            clients.event(r.id, Ev::Start { prompt: r.prompt, cached: r.cached.unwrap_or(0) });
        }
        let new = match self.step(r)? {
            Ok(new) => new,
            Err(e) => {
                self.turn.id = None;
                return Ok(vec![(r.id, Err(e))]); // (only its own)
            }
        };
        r.fresh = new.iter().map(|d| d.token).collect();
        if let Some(seen) = &mut r.seen {
            seen.extend(&r.fresh);
        }
        r.p.ids.extend(&r.fresh);
        r.at = r.p.ids.len() - 1;
        let n = new.len();
        let id = r.id;
        let (finish, sent) = r.take(new, self.e.room(), &self.tok, &self.eos, &mut |ev| clients.event(id, ev));
        let Some(finish) = finish else { return Ok(Vec::new()) };
        // (the engine keeps only what was sent, so that the next turn finds it: all but the last of them have run)
        if let Engine::NemoChonk(e, _) = &mut self.e && sent + 1 < n {
            e.rewind(n - sent - 1);
        }
        self.turn.id = None;
        self.profile(r)?;
        Ok(vec![(r.id, Ok(r.done(finish)))])
    }

    /// Makes the conversation of `r` the engine's; with `keep` it must not harm the others.
    fn take_turn(&mut self, r: &mut Run, keep: bool) -> Result<()> {
        let start = Instant::now();
        self.turn.id = None;
        r.at = self.e.resume(&r.p.ids, &r.p.images, 0, keep)?;
        r.cached.get_or_insert(r.at);
        r.fresh = r.p.ids[r.p.ids.len() - 1..].to_vec();
        self.turn.n += 1;
        r.served = self.turn.n;
        (self.turn.id, self.turn.since, self.turn.cost) = (Some(r.id), Instant::now(), start.elapsed());
        Ok(())
    }

    /// Reads the prompt of `r` up to its last token, or as far as its turn goes. Returns what it was if its client has gone.
    fn read_on(&mut self, r: &mut Run, live: usize, clients: &mut dyn Clients) -> Result<Option<Done>> {
        let (start, from, end) = (Instant::now(), r.at, r.p.ids.len() - 1);
        let (read, ms) = (r.read, r.prompt_ms);
        self.bring_images(&r.p, from, end)?;
        let ids = r.p.ids[from..end].to_vec();
        let shared = self.shared(&r.p.ids, from);
        let (alive, going, done) = (Cell::new(true), Cell::new(true), Cell::new(0));
        let turn = &self.turn;
        let mut progress = |n: usize| {
            (r.at, r.read) = (from + n, read + n);
            if r.generated == 0 {
                r.prompt_ms = ms + start.elapsed().as_secs_f64() * 1e3;
            }
            alive.set(clients.event(r.id, Ev::Progress(r.doing(std::iter::empty()), r.counts())));
            going.set(alive.get() && !(turn.over() && (live > 1 || clients.waiting())));
            done.set(n);
            going.get()
        };
        progress(0);
        going.set(alive.get());
        while going.get() && done.get() < ids.len() {
            let at = done.get();
            let to = shared.map(|s| s - from).filter(|&to| to > at).unwrap_or(ids.len());
            self.e.prefill_with(&ids[at..to], &mut |n| progress(at + n))?;
            if done.get() == to && to < ids.len() {
                self.e.mark()?; // (for conversations with the same system prompt)
            }
        }
        if !alive.get() {
            self.turn.id = None;
            return Ok(Some(r.stopped()));
        }
        Ok(None)
    }

    /// The next tokens of `r`, whose conversation the engine has. The inner error is the request's own.
    fn step(&mut self, r: &mut Run) -> Result<Result<Vec<Drawn>>> {
        let Self { e, turn, spec, .. } = self;
        let s = r.chooser.sampling;
        let x = r.fresh[r.fresh.len() - 1];
        macro_rules! own { ($e:expr) => { match $e { Ok(v) => v, Err(e) => return Ok(Err(e)) } } }
        if !*spec || e.room() < 2 {
            let l = e.verify_view(&[x])?;
            let t = Distribution::new(&own!(r.chooser.scores(l)), &s).draw(&mut r.rng);
            return Ok(r.chooser.take(t, l).map(|d| vec![d]));
        }
        let most = e.copies().min(e.room() - 1);
        let copy = r.seen.as_ref().map_or(Vec::new(), |s| s.copy(e.copies()));
        let mut drafts: Vec<(u32, Distribution)> = Vec::new();
        if !copy.is_empty() && copy.len() == most {
            // (in the middle of a long copy: surer than the drafter, and sooner)
            turn.timed(0, || e.skip_draft(&r.fresh))?;
            drafts.extend(copy.into_iter().map(|d| (d, Distribution::only(d))));
        } else {
            let vocab = e.vocab();
            // (and how sure it is of its token, whatever the sampling)
            let guess = |scores: Vec<f32>, ids: Option<&[u32]>, rng: &mut u64| {
                let all = ids.map(|_| scores.clone());
                let proposal = Distribution::from_draft((scores, ids), vocab, &s);
                let d = proposal.draw(rng);
                let sure = all.zip(ids).and_then(|(l, ids)| Some(engine::nemochonk::sure(&l, ids.iter().position(|&t| t == d)?)));
                (d, proposal, sure.unwrap_or(0.0))
            };
            let (scores, ids) = turn.timed(0, || e.draft(&r.fresh))?;
            let (d, proposal, sure) = guess(own!(r.chooser.offer(scores, ids)), ids, &mut r.rng);
            drafts.push((d, proposal));
            let follow = |drafts: &mut Vec<(u32, Distribution)>| if let Some(seen) = &r.seen {
                let mut path: Vec<u32> = drafts.iter().map(|d| d.0).collect();
                seen.follow(&mut path, most);
                drafts.extend(path[drafts.len()..].iter().map(|&d| (d, Distribution::only(d))));
            };
            follow(&mut drafts);
            if drafts.len() == 1 && most > 1 && let Some((scores, ids)) = turn.timed(0, || e.draft_next(d, r.fresh.len(), sure))? {
                let (d, proposal, then) = guess(scores, ids, &mut r.rng);
                if sure * then >= engine::nemochonk::SECOND[1] {
                    drafts.push((d, proposal));
                    follow(&mut drafts);
                }
            }
        }
        let tokens: Vec<u32> = [x].into_iter().chain(drafts.iter().map(|d| d.0)).collect();
        let logits = turn.timed(1, || e.verify_view(&tokens))?;
        let mut rows = logits.chunks(logits.len() / tokens.len());
        r.drafted += drafts.len();
        let (mut new, mut taken) = (Vec::new(), 0);
        for (d, proposal) in &drafts {
            let l = rows.next().unwrap();
            let target = Distribution::new(&own!(r.chooser.scores(l)), &s);
            let (offered, wanted) = (proposal.probability(*d), target.probability(*d));
            let draw = uniform(&mut r.rng);
            let good = wanted >= offered || draw * offered < wanted;
            let t = if good { *d } else { target.residual(proposal).draw(&mut r.rng) };
            new.push(own!(r.chooser.take(t, l)));
            if !good {
                break;
            }
            taken += 1;
        }
        r.accepted += taken;
        if taken == drafts.len() {
            let l = rows.next().unwrap();
            let t = Distribution::new(&own!(r.chooser.scores(l)), &s).draw(&mut r.rng);
            new.push(own!(r.chooser.take(t, l)));
        } else {
            e.rewind(drafts.len() - taken);
        }
        Ok(Ok(new))
    }

    /// With BANANA_PROFILE: what the steps of `r` took.
    fn profile(&mut self, r: &Run) -> Result<()> {
        let Some([draft, verify]) = self.turn.spent.replace(Default::default()).filter(|_| std::env::var_os("BANANA_PROFILE").is_some()) else {
            self.turn.spent = None;
            return Ok(());
        };
        let (kernels, hits) = match &self.e {
            Engine::Qwen4(e, _) => (e.profile(false)?, e.cache_hit_rate()),
            Engine::NemoChonk(e, _) => (e.profile()?, e.cache_hit_rate()),
            Engine::Muse(..) => return Ok(()),
        };
        let per = |d: Duration| d.as_secs_f64() * 1e3 / r.drafted.max(1) as f64;
        eprintln!("  decode profile: {}/{} drafts accepted, expert cache {:.1}% hits, draft {:.2} ms and verify {:.2} ms per draft, final verify GPU ms {kernels:?}",
            r.accepted, r.drafted, 100.0 * hits, per(draft), per(verify));
        Ok(())
    }
}
