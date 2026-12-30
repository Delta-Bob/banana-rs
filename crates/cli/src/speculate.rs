//! Greedy lookahead from exact token sequences in the prompt and generated text.

use std::collections::HashMap;

use anyhow::Result;
use engine::qwen4::{Engine, NT};

// With little lookup history, use MTP for the first draft.
const SHORT_HISTORY: usize = 16_384;

/// Continuations of 8-token sequences seen once or always followed by the same token (4-gram lookups were
/// accepted too rarely to pay for their verify width).
pub struct Lookahead {
    long: HashMap<[u32; 8], Option<u32>>,
    suffix: Vec<u32>,
    short_history: bool,
}

impl Lookahead {
    pub fn new(prompt: &[u32]) -> Self {
        let mut table = Self { long: HashMap::new(), suffix: Vec::new(), short_history: prompt.len() < SHORT_HISTORY };
        table.observe(prompt);
        table
    }

    fn observe(&mut self, tokens: &[u32]) {
        for &id in tokens {
            if let Some(key) = suffix(&self.suffix) {
                learn(&mut self.long, key, id);
                self.suffix.remove(0);
            }
            self.suffix.push(id);
        }
    }

    fn continuation(&self, history: &[u32]) -> Option<u32> {
        self.long.get(&suffix(history)?).copied().flatten()
    }

    /// Verify up to `limit` tokens beginning with the most recently emitted token. Also returns how many were drafts.
    pub fn step(&mut self, engine: &mut Engine, emitted: &[u32], limit: usize) -> Result<(Vec<u32>, usize)> {
        self.observe(emitted);
        let limit = limit.min(NT).min(engine.room());
        let mut candidate = vec![*emitted.last().unwrap()];
        if limit >= 2 {
            let mut history = self.suffix.clone();
            let lookup = if self.short_history || limit < 3 {
                None
            } else if let Some(first) = self.continuation(&history) {
                history.push(first);
                let known_pair = self.continuation(&history).is_some();
                history.pop();
                known_pair.then_some(first)
            } else {
                None
            };
            // The MTP block needs its KV rows even when the lookahead comes from history.
            let first = if let Some(first) = lookup {
                engine.draft_history(emitted)?;
                first
            } else {
                engine.draft(emitted)?
            };
            candidate.push(first);
            history.push(first);
            while candidate.len() < limit {
                let Some(id) = self.continuation(&history) else { break };
                candidate.push(id);
                history.push(id);
            }
        }
        let verified = engine.verify_top(&candidate)?;
        let drafted = candidate.len() - 1;
        let accepted = verified
            .iter()
            .zip(&candidate[1..])
            .take_while(|(a, b)| a == b)
            .count();
        engine.rewind(candidate.len() - accepted - 1);
        // Emit the matched drafts followed by the token selected by the verifier.
        candidate.truncate(accepted + 1);
        candidate.remove(0);
        candidate.push(verified[accepted]);
        Ok((candidate, drafted))
    }
}

fn suffix<const N: usize>(tokens: &[u32]) -> Option<[u32; N]> {
    tokens.get(tokens.len().checked_sub(N)?..)?.try_into().ok()
}

fn learn<const N: usize>(table: &mut HashMap<[u32; N], Option<u32>>, key: [u32; N], id: u32) {
    table
        .entry(key)
        .and_modify(|previous| {
            if *previous != Some(id) {
                *previous = None;
            }
        })
        .or_insert(Some(id));
}
