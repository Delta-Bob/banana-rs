//! Seeded sampling and speculative decoding distributions. Candidate ordering matters for reproducibility.

/// candidates kept for sampling when top_k is 0 (llama.cpp keeps all; the rest have no mass that matters)
const MAX_CANDIDATES: usize = 1000;

#[derive(Clone, Copy)]
pub struct Sampling {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: Option<u64>,
}

impl Sampling {
    /// How many of `n` tokens stay candidates.
    fn kept(&self, n: usize) -> usize {
        match self.top_k {
            _ if self.temp <= 0.0 => 1, // the best
            0 => MAX_CANDIDATES,
            k => k.min(MAX_CANDIDATES),
        }.min(n)
    }
}

pub(super) fn initial_seed(sampling: Sampling) -> u64 {
    sampling.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64)) | 1
}

/// llama.cpp's default chain for the samplers we take: top-k, top-p, min-p, then temperature.
pub(super) fn sample(l: &[f32], s: &Sampling, rng: &mut u64) -> u32 {
    if s.temp <= 0.0 {
        return l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    }
    Distribution::new(l, s).draw(rng)
}

/// Dice thrown before the logits are known: Gumbel noise of its own for each token of the `i`th place in a text. The token of
/// the largest log-probability + noise is a sample of the distribution, and a drafter that knows the noise can guess which.
pub(super) fn dice(seed: u64, i: usize, token: u32) -> f32 {
    let mut h = seed.wrapping_add((i as u64) << 32 | token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for (shift, m) in [(30, 0xBF58_476D_1CE4_E5B9), (27, 0x94D0_49BB_1331_11EB)] {
        h = (h ^ h >> shift).wrapping_mul(m);
    }
    let u = ((h ^ h >> 31) >> 12) as f64 + 0.5;
    -(-(u / (1u64 << 52) as f64).ln()).ln() as f32
}

/// A sample, by `dice`, of logits that still have to go through `cap`, which keeps their order: only the candidates do.
pub(super) fn sample_capped(raw: &[f32], cap: impl Fn(f32) -> f32, s: &Sampling, dice: impl Fn(u32) -> f32) -> u32 {
    if s.temp <= 0.0 {
        return candidates(raw, 1)[0];
    }
    let ix = candidates(raw, s.kept(raw.len()));
    let l: Vec<f32> = ix.iter().map(|&i| cap(raw[i as usize])).collect();
    Distribution::from_ranked(&l, s, &(0..ix.len() as u32).collect::<Vec<_>>(), |i| ix[i as usize]).pick(dice)
}

fn select_candidates(logits: &[f32], k: usize) -> Vec<u32> {
    let mut indices: Vec<u32> = (0..logits.len() as u32).collect();
    let compare = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
    indices.select_nth_unstable_by(k - 1, compare);
    indices.truncate(k);
    indices.sort_by(compare);
    indices
}

// f32::total_cmp expressed as an unsigned integer key (including signed zeros and NaNs).
fn logit_rank(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 { !bits } else { bits ^ 0x8000_0000 }
}

type LogitHeap = std::collections::BinaryHeap<std::cmp::Reverse<(u32, u32)>>;

#[inline]
fn add_candidate(top: &mut LogitHeap, threshold: &mut u32, tied: &mut bool, value: u32, i: u32) {
    if value > *threshold {
        *top.peek_mut().unwrap() = std::cmp::Reverse((value, i));
        let next = top.peek().unwrap().0.0;
        *tied = next == *threshold;
        *threshold = next;
    } else if value == *threshold {
        *tied = true;
    }
}

/// SIMD only rejects lanes strictly below a snapshot of the threshold. The heap threshold can only
/// increase, so processing the selected lanes in vocabulary order gives the same ties and ordering.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn scan_candidates_avx2(logits: &[f32], k: usize, top: &mut LogitHeap, threshold: &mut u32, tied: &mut bool) {
    use std::arch::x86_64::*;
    let mut chunks = logits[k..].chunks_exact(8);
    for (j, chunk) in chunks.by_ref().enumerate() {
        // SAFETY: each chunk contains exactly 8 f32 values, and the load does not require alignment.
        let x = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
        let b = _mm256_castps_si256(x);
        let sign = _mm256_srli_epi32::<1>(_mm256_srai_epi32::<31>(b));
        let rank = _mm256_xor_si256(b, sign); // signed form of logit_rank
        let th = _mm256_set1_epi32((*threshold ^ 0x8000_0000) as i32);
        let lt = _mm256_cmpgt_epi32(th, rank);
        let mut in_range = !_mm256_movemask_ps(_mm256_castsi256_ps(lt)) as u32 & 0xff;
        while in_range != 0 {
            let bit = in_range.trailing_zeros() as usize;
            in_range &= in_range - 1;
            add_candidate(top, threshold, tied, logit_rank(chunk[bit]), (k + 8 * j + bit) as u32);
        }
    }
    let remainder = chunks.remainder();
    for (i, &value) in remainder.iter().enumerate() {
        add_candidate(top, threshold, tied, logit_rank(value), (logits.len() - remainder.len() + i) as u32);
    }
}

/// The usual small top-k can reject most of the vocabulary against one retained threshold.
/// Return None whenever ties could affect a seeded sample.
fn distinct_heap_candidates(logits: &[f32], k: usize) -> Option<Vec<u32>> {
    use std::cmp::Reverse;
    let mut top = LogitHeap::from(logits[..k].iter().enumerate()
        .map(|(i, &value)| Reverse((logit_rank(value), i as u32))).collect::<Vec<_>>());
    let mut threshold = top.peek().unwrap().0.0;
    let mut tied = false;
    #[cfg(target_arch = "x86_64")]
    let vectorized = if logits.len() >= 4096 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature check above guards the AVX2 implementation.
        unsafe { scan_candidates_avx2(logits, k, &mut top, &mut threshold, &mut tied) };
        true
    } else { false };
    #[cfg(not(target_arch = "x86_64"))]
    let vectorized = false;
    if !vectorized {
        for (i, &value) in logits.iter().enumerate().skip(k) {
            add_candidate(&mut top, &mut threshold, &mut tied, logit_rank(value), i as u32);
        }
    }
    let ranked = top.into_sorted_vec();
    if tied || ranked.windows(2).any(|p| p[0].0.0 == p[1].0.0) {
        None
    } else {
        Some(ranked.into_iter().map(|Reverse((_, i))| i).collect())
    }
}

fn heap_candidates(logits: &[f32], k: usize) -> Vec<u32> {
    distinct_heap_candidates(logits, k).unwrap_or_else(|| select_candidates(logits, k))
}

/// The `k` largest logits, best first.
fn candidates(l: &[f32], k: usize) -> Vec<u32> {
    if k <= 64 && l.len() >= 4096 { heap_candidates(l, k) } else { select_candidates(l, k) }
}

pub(super) struct Distribution {
    tokens: Vec<u32>,
    weights: Vec<f32>,
    total: f32,
}

impl Distribution {
    pub(super) fn new(l: &[f32], s: &Sampling) -> Self {
        Self::from_ranked(l, s, &candidates(l, s.kept(l.len())), |i| i)
    }

    /// Sure of `token`.
    pub(super) fn only(token: u32) -> Self {
        Self { tokens: vec![token], weights: vec![1.0], total: 1.0 }
    }

    /// A drafter can return scores for the full vocabulary or a subset with explicit token IDs.
    pub(super) fn from_draft((scores, ids): (Vec<f32>, Option<&[u32]>), vocab: usize, s: &Sampling) -> Self {
        match ids {
            Some(tokens) => Self::with_draft_ids(&scores, tokens, vocab, s),
            None => Self::new(&scores, s),
        }
    }

    fn with_draft_ids(scores: &[f32], tokens: &[u32], vocab: usize, s: &Sampling) -> Self {
        let k = if s.temp <= 0.0 { 1 } else { s.top_k };
        // If there are ties or any omitted (-inf) entry could win, let the original selector see the
        // full vocabulary in its original order. This also handles other top-k settings unchanged.
        if (1..=64).contains(&k) && k <= scores.len()
            && let Some(ix) = distinct_heap_candidates(scores, k)
            && logit_rank(scores[ix[k - 1] as usize]) > logit_rank(f32::NEG_INFINITY)
        {
            return Self::from_ranked(scores, s, &ix, |i| tokens[i as usize]);
        }
        let mut dense = vec![f32::NEG_INFINITY; vocab];
        for (&token, &score) in tokens.iter().zip(scores) {
            dense[token as usize] = score;
        }
        Self::new(&dense, s)
    }

    fn from_ranked(l: &[f32], s: &Sampling, ix: &[u32], token: impl Fn(u32) -> u32) -> Self {
        if s.temp <= 0.0 {
            return Self::only(token(ix[0]));
        }
        let m = l[ix[0] as usize];
        let p: Vec<f32> = ix.iter().map(|&i| (l[i as usize] - m).exp()).collect();
        let z: f32 = p.iter().sum();
        let mut keep = ix.len();
        let mut cum = 0.0;
        for (i, q) in p.iter().enumerate() {
            cum += q / z;
            if cum >= s.top_p {
                keep = i + 1;
                break;
            }
        }
        keep = keep.min(p.iter().take_while(|&&q| q >= s.min_p * p[0]).count().max(1));
        let weights: Vec<f32> = ix[..keep].iter().map(|&i| ((l[i as usize] - m) / s.temp).exp()).collect();
        let total = weights.iter().sum();
        Self { tokens: ix[..keep].iter().copied().map(token).collect(), weights, total }
    }

    pub(super) fn probability(&self, token: u32) -> f32 {
        self.tokens.iter().position(|&id| id == token)
            .map_or(0.0, |index| self.weights[index] / self.total)
    }

    // After rejection, the residual restores the target probability mass that neither
    // distribution could assign to an accepted proposal.
    pub(super) fn residual(&self, proposal: &Self) -> Self {
        let weights: Vec<_> = self.tokens.iter().zip(&self.weights).map(|(&token, &weight)| {
            (weight / self.total - proposal.probability(token)).max(0.0)
        }).collect();
        let total = weights.iter().sum();
        Self { tokens: self.tokens.clone(), weights, total }
    }

    fn pick(&self, dice: impl Fn(u32) -> f32) -> u32 {
        let of = |(&t, w): (&u32, &f32)| (w.ln() + dice(t), t);
        self.tokens.iter().zip(&self.weights).map(of).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1
    }

    pub(super) fn draw(&self, rng: &mut u64) -> u32 {
        let u = uniform(rng) * self.total;
        let mut cumulative = 0.0;
        for (&token, &weight) in self.tokens.iter().zip(&self.weights) {
            cumulative += weight;
            if u < cumulative {
                return token;
            }
        }
        *self.tokens.last().unwrap()
    }
}

pub(super) fn uniform(rng: &mut u64) -> f32 {
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    (rng.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u64 << 24) as f32
}

#[cfg(test)]
mod tests {
    use super::{Distribution, Sampling, heap_candidates, select_candidates};

    #[test]
    fn temperature_zero_is_the_best_token() {
        let s = Sampling { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.005, seed: None };
        let target = Distribution::new(&[0.5, 3.0, 2.9, -1.0], &s);
        let right = Distribution::from_draft((vec![1.0, 4.0], Some(&[3, 1])), 4, &s);
        let wrong = Distribution::from_draft((vec![1.0, 4.0], Some(&[3, 2])), 4, &s);
        let mut rng = 1;
        for _ in 0..100 {
            assert_eq!((target.draw(&mut rng), right.draw(&mut rng), wrong.draw(&mut rng)), (1, 1, 2));
            assert_eq!(target.residual(&wrong).draw(&mut rng), 1);
        }
        assert_eq!((target.probability(1), target.probability(2)), (1.0, 0.0));
    }

    #[test]
    fn speculative_acceptance_and_residual_recover_target_mass() {
        let target = Distribution { tokens: vec![5, 9, 12], weights: vec![3.0, 3.0, 2.0], total: 8.0 };
        let proposal = Distribution { tokens: vec![5, 9, 21], weights: vec![2.0, 4.0, 2.0], total: 8.0 };
        let residual = target.residual(&proposal);
        for token in [5, 9, 12, 21] {
            let accepted = target.probability(token).min(proposal.probability(token));
            assert_eq!(accepted + residual.total * residual.probability(token), target.probability(token));
        }
    }

    #[test]
    fn capping_candidates_samples_like_capping_all() {
        let (mut rng, cap) = (99, |v: f32| 30.0 * (v * 0.2 / 30.0).tanh());
        let raw: Vec<f32> = (0..5000).map(|_| super::uniform(&mut rng) * 60.0 - 20.0).collect();
        let capped: Vec<f32> = raw.iter().map(|&v| cap(v)).collect();
        for (temp, top_k) in [(0.0, 64), (1.0, 64), (0.7, 0), (1.0, 3)] {
            let s = super::Sampling { temp, top_k, top_p: 0.95, min_p: 0.0, seed: None };
            for i in 0..200 {
                let dice = |t| super::dice(rng, i, t);
                let want = if temp > 0.0 { Distribution::new(&capped, &s).pick(dice) } else { super::sample(&capped, &s, &mut 1) };
                assert_eq!(want, super::sample_capped(&raw, cap, &s, dice));
            }
        }
    }

    #[test]
    fn dice_sample_the_distribution() {
        let d = Distribution { tokens: vec![5, 9, 12, 200_000], weights: vec![3.0, 1.0, 0.5, 0.01], total: 4.51 };
        for seed in [1, 3, 0xbadc0ffee] {
            let n = 200_000;
            let mut seen = [0; 4];
            (0..n).for_each(|i| seen[d.tokens.iter().position(|&t| t == d.pick(|t| super::dice(seed, i, t))).unwrap()] += 1);
            for (&t, k) in d.tokens.iter().zip(seen) {
                let p = d.probability(t);
                let off = (k as f32 / n as f32 - p) / (p * (1.0 - p) / n as f32).sqrt();
                assert!(off.abs() < 4.5, "token {t}: {k} of {n}, {off} sigma off {p}");
            }
        }
    }

    #[test]
    fn vectorized_scan_keeps_original_total_order() {
        let mut rng = 1234567;
        for tail in 0..16 {
            let mut vals = (0..4096 + tail).map(|_| super::uniform(&mut rng) * 20.0 - 11.0).collect::<Vec<_>>();
            vals[3..9].copy_from_slice(&[f32::NAN, -f32::NAN, -0.0, 0.0, f32::NEG_INFINITY, f32::INFINITY]);
            for k in [1, 2, 7, 20, 63, 64] {
                assert_eq!(heap_candidates(&vals, k), select_candidates(&vals, k));
            }
            vals[4090..].fill(4.5);
            assert_eq!(heap_candidates(&vals, 20), select_candidates(&vals, 20));
        }
    }

    #[test]
    fn packed_draft_ids_preserve_choices_and_weights() {
        let tokens = [19, 42, 6, 15, 100, 63, 31, 10];
        for scores in [[1.0, 2.5, 9.0, 10., 3.5, 2.6, 2.2, 0.3],
                       [1.0, 1.0, 9.0, 10., 3.5, 2.6, 2.2, f32::NEG_INFINITY]] {
            let mut dense = vec![f32::NEG_INFINITY; 128];
            for (&token, &score) in tokens.iter().zip(&scores) { dense[token as usize] = score; }
            for top_k in 0..=9 {
                let s = super::Sampling { temp: 1.0, top_k, top_p: 0.95, min_p: 0.0, seed: None };
                let actual = Distribution::with_draft_ids(&scores, &tokens, dense.len(), &s);
                let expected = Distribution::new(&dense, &s);
                assert_eq!(actual.tokens, expected.tokens);
                assert_eq!(actual.weights, expected.weights);
                assert_eq!(actual.total, expected.total);
            }
        }
    }

    #[test]
    fn packed_draft_matches_dense_on_large_shuffled_vocabulary() {
        let vocab = 248320;
        let tokens: Vec<_> = (0..32768u32).map(|i| (i * 7919) % vocab as u32).collect();
        let mut rng = 0xbadc0ffee;
        let mut scores: Vec<_> = tokens.iter().map(|_| super::uniform(&mut rng) * 5.0 - 2.5).collect();
        for tied in [false, true] {
            if tied {
                scores[4095..4120].fill(7.0);
            }
            let mut dense = vec![f32::NEG_INFINITY; vocab];
            for (&token, &score) in tokens.iter().zip(&scores) {
                dense[token as usize] = score;
            }
            for top_k in [1, 20, 64, 65, 0] {
                let s = super::Sampling { temp: 0.8, top_k, top_p: 0.95, min_p: 0.01, seed: Some(19) };
                let actual = Distribution::with_draft_ids(&scores, &tokens, vocab, &s);
                let expected = Distribution::new(&dense, &s);
                assert_eq!(actual.tokens, expected.tokens);
                assert_eq!(actual.weights, expected.weights);
                assert_eq!(actual.total, expected.total);
                let (mut a, mut b) = (19, 19);
                for _ in 0..40 {
                    assert_eq!(actual.draw(&mut a), expected.draw(&mut b));
                }
            }
        }
    }

    #[test]
    fn heap_selection_keeps_seeded_order_even_with_ties() {
        let mixed = [f32::NEG_INFINITY, -2.0, -0.0, 0.0, 7.0, 3.0, 7.0, -1.0, 4.0, 5.0];
        for scores in [&mixed[..], &[0.0, -1.0, -2.0, 0.0, 9.0, -0.0][..]] {
            for k in 1..=scores.len() {
                assert_eq!(heap_candidates(scores, k), select_candidates(scores, k));
            }
        }
    }
}
