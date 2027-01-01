//! Byte-level BPE tokenizer: GPT-2 byte-level token strings and merges from the GGUF metadata; a token's rank is
//! the index of the merge that makes it.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use fancy_regex::Regex;

/// Qwen3.5 / Qwen4 pre-tokenizer.
const QWEN35_PRETOK: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Generic o200k-style (GPT-4o / Muse Glimmer) pre-tokenizer.
const O200K_PRETOK: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Mistral's from Tekken v5 on: digits in groups of 3 from the right.
const TEKKEN_NUM3_PRETOK: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    /// Merge priority of a multi-byte token (lower merges first).
    ranks: HashMap<Vec<u8>, u32>,
    ids: HashMap<Vec<u8>, u32>,
    tokens: Vec<Vec<u8>>,
    specials: HashMap<String, u32>,
    special_by_id: HashMap<u32, String>,
    /// Special token strings, longest first, for splitting text.
    special_list: Vec<(String, u32)>,
    pretok: Regex,
}

impl Tokenizer {
    pub fn from_gguf(g: &model::gguf::Gguf) -> Result<Self> {
        ensure!(g.str("tokenizer.ggml.model")? == "gpt2", "only byte-level BPE vocabularies are supported");
        let pattern = match g.str("tokenizer.ggml.pre")? {
            "qwen35" | "qwen4" => QWEN35_PRETOK,
            "inkling2" | "o200k" => O200K_PRETOK,
            "tekken-num3" => TEKKEN_NUM3_PRETOK,
            other => anyhow::bail!("unknown pre-tokenizer {other}"),
        };
        // GPT-2's printable stand-ins for bytes
        let mut unbyte = HashMap::new();
        let mut n = 0u32;
        for b in 0..=255u8 {
            let printable = (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
            let c = if printable {
                char::from(b)
            } else {
                n += 1;
                char::from_u32(255 + n).unwrap()
            };
            unbyte.insert(c, b);
        }
        let to_bytes = |s: &str| -> Option<Vec<u8>> { s.chars().map(|c| unbyte.get(&c).copied()).collect() };

        let types = g.u64s("tokenizer.ggml.token_type")?;
        let (mut ids, mut tokens, mut specials) = (HashMap::new(), Vec::new(), HashMap::new());
        for (i, (s, ty)) in g.strs("tokenizer.ggml.tokens")?.into_iter().zip(types).enumerate() {
            // 1 normal, 3 control, 4 user defined, 5 unused
            if ty == 5 {
                tokens.push(Vec::new());
            } else if ty == 3 || ty == 4 {
                specials.insert(s.to_string(), i as u32);
                tokens.push(s.as_bytes().to_vec());
            } else {
                let b = to_bytes(s).with_context(|| format!("token {i} is not byte-level"))?;
                ids.entry(b.clone()).or_insert(i as u32);
                tokens.push(b);
            }
        }
        let mut ranks = HashMap::new();
        for (r, m) in g.strs("tokenizer.ggml.merges")?.into_iter().enumerate() {
            let (a, b) = m.split_once(' ').context("bad merge")?;
            let mut t = to_bytes(a).context("bad merge")?;
            t.extend(to_bytes(b).context("bad merge")?);
            ranks.entry(t).or_insert(r as u32);
        }
        let special_by_id = specials.iter().map(|(s, &i)| (i, s.clone())).collect();
        let mut special_list: Vec<(String, u32)> = specials.iter().map(|(s, &i)| (s.clone(), i)).collect();
        special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
        Ok(Self { ranks, ids, tokens, specials, special_by_id, special_list, pretok: Regex::new(pattern)? })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len().max(self.specials.values().map(|&i| i as usize + 1).max().unwrap_or(0))
    }

    pub fn special(&self, s: &str) -> Option<u32> {
        self.specials.get(s).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_by_id.contains_key(&id)
    }

    /// Encodes text. With `parse_special`, special token strings in the text become their ids (as HF does
    /// for added tokens); without it they are encoded as plain text.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !parse_special {
            self.encode_ordinary(text, &mut out);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            match self.find_special(rest) {
                Some((at, s, id)) => {
                    self.encode_ordinary(&rest[..at], &mut out);
                    out.push(id);
                    rest = &rest[at + s.len()..];
                }
                None => {
                    self.encode_ordinary(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn find_special<'a>(&'a self, text: &str) -> Option<(usize, &'a str, u32)> {
        let mut best: Option<(usize, &str, u32)> = None;
        let mut from = 0;
        while let Some(i) = text[from..].find(['<', '[']) {
            let at = from + i;
            for (s, id) in &self.special_list {
                if text[at..].starts_with(s.as_str()) {
                    best = Some((at, s, *id));
                    break;
                }
            }
            if best.is_some() {
                break;
            }
            from = at + 1;
        }
        best
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        let mut last = 0;
        for m in self.pretok.find_iter(text) {
            let m = match m {
                Ok(m) => m,
                Err(_) => break,
            };
            if m.start() > last {
                self.bpe(text[last..m.start()].as_bytes(), out);
            }
            self.bpe(m.as_str().as_bytes(), out);
            last = m.end();
        }
        if last < text.len() {
            self.bpe(text[last..].as_bytes(), out);
        }
    }

    /// Merges the lowest-ranked adjacent pair until no pair is a token.
    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&id) = self.ids.get(piece) {
            out.push(id);
            return;
        }
        // boundaries of the current parts
        let mut b: Vec<usize> = (0..=piece.len()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..b.len().saturating_sub(2) {
                if let Some(&r) = self.ranks.get(&piece[b[i]..b[i + 2]])
                    && best.is_none_or(|(br, _)| r < br)
                {
                    best = Some((r, i));
                }
            }
            match best {
                Some((_, i)) => {
                    b.remove(i + 1);
                }
                None => break,
            }
        }
        for w in b.windows(2) {
            out.push(self.ids[&piece[w[0]..w[1]]]);
        }
    }

    /// The bytes of one token (special tokens give their text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        if let Some(s) = self.special_by_id.get(&id) {
            return s.as_bytes().to_vec();
        }
        self.tokens.get(id as usize).cloned().unwrap_or_default()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
