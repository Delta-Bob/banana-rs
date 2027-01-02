//! What a request asks of the sampling beyond `Sampling`: penalties for repetition, a grammar, and the probabilities of what
//! was drawn.

use std::borrow::Cow;
use std::collections::HashMap;

use anyhow::{Result, anyhow, ensure};
use llguidance::Matcher;
use llguidance::toktrie::SimpleVob;

use super::sampling::candidates;
use super::{Gen, Sampling};

/// OpenAI's: taken from the logits of tokens that the answer has, the first for each time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Penalty {
    pub frequency: f32,
    pub presence: f32,
}

/// A token of the answer, and of `top` others in its place, with their log-probabilities before any sampling.
#[derive(Clone, Debug, PartialEq)]
pub struct Prob<T = Vec<u8>> {
    pub token: T,
    pub logprob: f32,
    pub top: Vec<(T, f32)>,
}

/// A token that was chosen.
pub(super) struct Drawn {
    pub token: u32,
    pub prob: Option<Prob<u32>>,
}

/// Of one answer.
pub(super) struct Chooser {
    pub sampling: Sampling,
    penalty: Penalty,
    seen: HashMap<u32, u32>,
    grammar: Option<Matcher>,
    /// What it allows now, once asked.
    mask: Option<SimpleVob>,
    logprobs: Option<usize>,
}

impl Chooser {
    pub fn new(g: &Gen, grammar: Option<Matcher>) -> Self {
        Self { sampling: g.sampling, penalty: g.penalty, seen: HashMap::new(), grammar, mask: None, logprobs: g.logprobs }
    }

    /// Whether the best token of the model's own scores is all it takes, without sampling.
    pub fn greedy(&self) -> bool {
        self.sampling.temp <= 0.0 && self.plain()
    }

    /// Whether the model's scores stay as they are, and nobody asks for them.
    pub fn plain(&self) -> bool {
        self.keeps() && self.logprobs.is_none()
    }

    fn keeps(&self) -> bool {
        self.grammar.is_none() && self.penalty == Penalty::default()
    }

    /// The scores to sample the next token from.
    pub fn scores<'a>(&mut self, l: &'a [f32]) -> Result<Cow<'a, [f32]>> {
        if self.keeps() {
            return Ok(l.into());
        }
        let mut l = l.to_vec();
        self.seen.iter().for_each(|(&t, &n)| l[t as usize] -= self.cost(n));
        if let Some(mask) = self.allowed()? {
            let mut words = mask.as_slice().iter().copied().chain(std::iter::repeat(0));
            for (l, w) in l.chunks_mut(32).zip(&mut words).filter(|(_, w)| *w != !0) {
                l.iter_mut().enumerate().filter(|(i, _)| w >> i & 1 == 0).for_each(|(_, v)| *v = f32::NEG_INFINITY);
            }
            ensure!(l.iter().any(|&v| v > f32::NEG_INFINITY), "no token continues the JSON or tool call that was asked for");
        }
        Ok(l.into())
    }

    fn cost(&self, n: u32) -> f32 {
        self.penalty.frequency * n as f32 + self.penalty.presence
    }

    fn allowed(&mut self) -> Result<Option<&SimpleVob>> {
        if let (Some(g), None) = (&mut self.grammar, &self.mask) {
            self.mask = Some(g.compute_mask_or_eos().map_err(|e| anyhow!("the JSON or tool call that was asked for: {e:#}"))?);
        }
        Ok(self.mask.as_ref())
    }

    /// A drafter's scores for the next token, of `ids` or all tokens, likewise: it would propose what cannot be otherwise.
    pub fn offer(&mut self, mut scores: Vec<f32>, ids: Option<&[u32]>) -> Result<Vec<f32>> {
        if self.keeps() {
            return Ok(scores);
        }
        let id = |i: usize| ids.map_or(i as u32, |ids| ids[i]);
        if self.penalty != Penalty::default() {
            scores.iter_mut().enumerate().for_each(|(i, v)| if let Some(&n) = self.seen.get(&id(i)) { *v -= self.cost(n) });
        }
        if let Some(mask) = self.allowed()? {
            let ok: Vec<bool> = (0..scores.len()).map(|i| (id(i) as usize) < mask.len() && mask.is_allowed(id(i))).collect();
            if ok.contains(&true) { // (else it knows none of them)
                scores.iter_mut().zip(ok).filter(|(_, ok)| !ok).for_each(|(v, _)| *v = f32::NEG_INFINITY);
            }
        }
        Ok(scores)
    }

    /// `token` is the next one; `l`: the model's scores for it.
    pub fn take(&mut self, token: u32, l: &[f32]) -> Result<Drawn> {
        if self.penalty != Penalty::default() {
            *self.seen.entry(token).or_default() += 1;
        }
        if let Some(g) = self.grammar.as_mut().filter(|g| !g.is_stopped()) {
            self.mask = None;
            g.consume_token(token).map_err(|e| anyhow!("the JSON or tool call that was asked for: {e:#}"))?;
        }
        let prob = self.logprobs.map(|n| {
            let max = l.iter().copied().fold(f32::MIN, f32::max);
            let all = max + l.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
            let p = |t: u32| (l[t as usize] - all).max(-9999.0);
            let top = if n > 0 { candidates(l, n) } else { Vec::new() };
            Prob { token, logprob: p(token), top: top.into_iter().map(|t| (t, p(t))).collect() }
        });
        Ok(Drawn { token, prob })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalties_count_and_probabilities_do_not_change() {
        let g = Gen { penalty: Penalty { frequency: 0.5, presence: 1.0 }, logprobs: Some(2), ..Gen::default() };
        let mut c = Chooser::new(&g, None);
        let l = [1.0, 3.0, 2.0];
        assert_eq!(*c.scores(&l).unwrap(), l);
        let d = c.take(1, &l).unwrap().prob.unwrap();
        let p = |v: f32| v - (1f32.exp() + 3f32.exp() + 2f32.exp()).ln();
        assert!((d.logprob - p(3.0)).abs() < 1e-5 && (d.top[1].1 - p(2.0)).abs() < 1e-5);
        assert_eq!(d.top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 2]);
        c.take(1, &l).unwrap();
        assert_eq!(*c.scores(&l).unwrap(), [1.0, 1.0, 2.0]);
        assert_eq!(c.offer(vec![2.0, 3.0], Some(&[2, 1])).unwrap(), [2.0, 1.0]);
        assert!(!c.plain() && Chooser::new(&Gen::default(), None).plain());
    }
}
