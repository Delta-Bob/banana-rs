//! Prompt lookup, for the drafts of every model.

use std::collections::HashMap;

/// Where the last few tokens stood before in a conversation, to copy on from there. In the middle of a long copy that is all
/// the drafts (`copy`). Otherwise it goes on from the guesses of the model's drafter (`follow`), or weighs in on Muse's tree of
/// them (`after`).
pub struct Repeats {
    tokens: Vec<u32>,
    /// for each length of `MATCH`, the token after the last such run, by the run's hash
    next: [HashMap<u64, u32>; MATCH.len()],
    /// how many of the last tokens in a row the longest match foretold
    run: usize,
}

/// Tokens in a row foretold by the longest match that make a long copy.
const COPYING: usize = 12;
/// Tokens that match, longest first, and how likely the token that came next then comes again.
const MATCH: [(usize, f32); 3] = [(16, 0.9), (8, 0.7), (5, 0.4)];
/// A copy this likely pays for a wider step.
const FOLLOW: f32 = 0.7;

impl Repeats {
    pub fn new(tokens: &[u32]) -> Self {
        let mut r = Self { tokens: Vec::with_capacity(tokens.len()), next: MATCH.map(|_| HashMap::with_capacity(tokens.len())), run: 0 };
        r.extend(tokens);
        r
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            for (k, (map, (n, _))) in self.next.iter_mut().zip(MATCH).enumerate() {
                if let Some(i) = self.tokens.len().checked_sub(n) {
                    let known = map.insert(hash(self.tokens[i..].iter()), t);
                    if k == 0 {
                        self.run = if known == Some(t) { self.run + 1 } else { 0 };
                    }
                }
            }
            self.tokens.push(t);
        }
    }

    /// In the middle of a long copy: how it goes on, up to `n` tokens.
    pub fn copy(&self, n: usize) -> Vec<u32> {
        let mut path = Vec::new();
        while self.run >= COPYING && path.len() < n && let Some((t, p)) = self.after(&path) && p == MATCH[0].1 {
            path.push(t);
        }
        path
    }

    /// Goes on from the drafts `path`, up to `n` tokens in all, as long as enough tokens match.
    pub fn follow(&self, path: &mut Vec<u32>, n: usize) {
        while path.len() < n && let Some((t, p)) = self.after(path) && p >= FOLLOW {
            path.push(t);
        }
    }

    /// The token that followed the longest known end of the conversation + `path`, and its probability.
    pub fn after(&self, path: &[u32]) -> Option<(u32, f32)> {
        let all = self.tokens.len() + path.len();
        self.next.iter().zip(MATCH).find_map(|(map, (n, p))| {
            let skip = all.checked_sub(n)?;
            let run = self.tokens[skip.min(self.tokens.len())..].iter().chain(&path[skip.saturating_sub(self.tokens.len())..]);
            map.get(&hash(run)).map(|&t| (t, p))
        })
    }
}

fn hash<'a>(tokens: impl Iterator<Item = &'a u32>) -> u64 {
    tokens.fold(0, |h: u64, &t| (h ^ t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29))
}

#[test]
fn repeats_copy_from_the_last_match() {
    let text: Vec<u32> = (0..40).chain([99, 98]).chain(3..12).collect();
    let r = Repeats::new(&text);
    assert_eq!(r.after(&[]), Some((12, 0.7)));
    assert_eq!(r.after(&[12, 13, 14, 15, 16, 17, 18]), Some((19, 0.9)));
    assert_eq!(r.after(&[50]), None);
    assert_eq!(r.after(&[50, 30, 31, 32, 33, 34]), Some((35, 0.4)));
    assert!(r.copy(9).is_empty());
    let follow = |mut path: Vec<u32>, n| { r.follow(&mut path, n); path };
    assert_eq!(follow(vec![12], 3), [12, 13, 14]);
    assert_eq!(follow(vec![50], 3), [50]);
    let copying = Repeats::new(&(0..40).chain(0..30).collect::<Vec<_>>());
    assert_eq!(copying.copy(4), [30, 31, 32, 33]);
}
