//! Each model interprets its own control tokens. Both stream UTF-8, stops and tool events the same way.

mod muse;
pub(super) mod nemochonk;
pub(super) mod qwen4;

use serde_json::Value;

use super::{Ev, Finish, Markup, MuseTokens, Prob};

enum Format {
    Qwen4(qwen4::Qwen),
    Muse(muse::MuseParser),
    NemoChonk(nemochonk::Nemo),
}

pub(super) struct Parser {
    format: Format,
    stream: Stream,
}

impl Parser {
    pub(super) fn new(thinking: bool, stop: &[String], tools: &[Value], markup: Markup) -> Self {
        let format = match markup {
            Markup::Muse(ids) => Format::Muse(muse::MuseParser::new(ids)),
            Markup::NemoChonk => Format::NemoChonk(Default::default()),
            Markup::Qwen4 => Format::Qwen4(qwen4::Qwen::new(thinking)),
        };
        Self { format, stream: Stream::new(stop, tools) }
    }

    pub(super) fn alive(&self) -> bool {
        self.stream.alive
    }

    /// `prob`: the token's, if the answer's text is to have them.
    pub(super) fn push(&mut self, tok: &text::Tokenizer, t: u32, prob: Option<Prob>, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        self.stream.fresh.extend(prob);
        let (bytes, special) = (tok.token_bytes(t), tok.is_special(t));
        let end = match &mut self.format {
            Format::Qwen4(p) => p.push(t, &bytes, special, &mut self.stream, out),
            Format::Muse(p) => p.push(t, &bytes, special, &mut self.stream, out),
            Format::NemoChonk(p) => p.push(t, &bytes, special, &mut self.stream, out),
        };
        if self.stream.bytes.is_empty() {
            self.stream.fresh.clear(); // it was no text, or is among `probs`
        }
        end
    }

    pub(super) fn end(&mut self, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        match &mut self.format {
            Format::Qwen4(p) => p.end(&mut self.stream, out),
            Format::Muse(p) => p.end(&mut self.stream, out),
            Format::NemoChonk(p) => p.end(&mut self.stream, out),
        }
        self.stream.tools_called.then_some(Finish::Tools)
    }
}

#[derive(Clone, Copy)]
enum Channel {
    Text,
    QwenThink,
    MuseThink,
}

struct Stream {
    bytes: Vec<u8>,
    held: String,
    /// Of the tokens whose text has yet to go out; and of those whose bytes are still `bytes`.
    probs: Vec<Prob>,
    fresh: Vec<Prob>,
    stop: Vec<String>,
    keep: usize,
    tools: Vec<Value>,
    tools_called: bool,
    alive: bool,
}

impl Stream {
    fn new(stop: &[String], tools: &[Value]) -> Self {
        let keep = stop.iter().map(|s| s.len().saturating_sub(1)).max().unwrap_or(0);
        Self { bytes: Vec::new(), held: String::new(), probs: Vec::new(), fresh: Vec::new(), stop: stop.to_vec(), keep, tools: tools.to_vec(), tools_called: false, alive: true }
    }

    /// Keep incomplete UTF-8 for the next token. Replace malformed bytes immediately.
    fn decode(&mut self) -> Option<String> {
        let n = match std::str::from_utf8(&self.bytes) {
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            _ => self.bytes.len(),
        };
        if n == 0 {
            return None;
        }
        let s = String::from_utf8_lossy(&self.bytes[..n]).into_owned();
        self.bytes.drain(..n);
        Some(s)
    }

    fn text(&mut self, s: &str, channel: Channel, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        if s.is_empty() {
            return None;
        }
        self.held += s;
        if let Channel::Text = channel {
            self.probs.append(&mut self.fresh);
        }
        if let Some((i, st)) = self.stop.iter().filter_map(|st| self.held.find(st.as_str()).map(|i| (i, st))).min_by_key(|x| x.0) {
            let st = st.clone();
            self.held.truncate(i);
            self.flush(channel, out);
            return Some(Finish::StopSeq(st));
        }
        // Hold back enough bytes for a stop spanning two or more tokens.
        let mut cut = self.held.len().saturating_sub(self.keep);
        while !self.held.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut > 0 {
            let rest = self.held.split_off(cut);
            let s = std::mem::replace(&mut self.held, rest);
            self.emit(s, channel, out);
        }
        None
    }

    fn flush(&mut self, channel: Channel, out: &mut dyn FnMut(Ev) -> bool) {
        let mut s = std::mem::take(&mut self.held);
        if matches!(channel, Channel::QwenThink) {
            s.truncate(s.trim_end().len());
        }
        self.emit(s, channel, out);
    }

    fn emit(&mut self, s: String, channel: Channel, out: &mut dyn FnMut(Ev) -> bool) {
        if !s.is_empty() {
            self.alive &= out(match channel {
                Channel::Text => Ev::Text(s, std::mem::take(&mut self.probs)),
                Channel::QwenThink | Channel::MuseThink => Ev::Think(s),
            });
        }
    }

    fn tool(&mut self, name: String, args: Value, out: &mut dyn FnMut(Ev) -> bool) {
        self.tools_called = true;
        self.alive &= out(Ev::Tool { name, args });
    }

    /// A tool call, read by `parse`. If it is malformed or was cut off it is text, rather than lost.
    fn call(&mut self, raw: String, call: Option<(String, Value)>, out: &mut dyn FnMut(Ev) -> bool) {
        match call {
            Some((name, args)) => self.tool(name, args, out),
            None if raw.trim().is_empty() => {}
            None => self.emit(raw, Channel::Text, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_utf8_and_overlapping_stops() {
        let stops = ["END".to_string(), "EN".to_string()];
        let mut stream = Stream::new(&stops, &[]);
        let mut text = String::new();
        let mut out = |ev| {
            let Ev::Text(s, _) = ev else { panic!() };
            text += &s;
            true
        };
        for bytes in [b"ok\xe2".as_slice(), b"\x82", b"\xacE"] {
            stream.bytes.extend(bytes);
            if let Some(s) = stream.decode() {
                assert_eq!(stream.text(&s, Channel::Text, &mut out), None);
            }
        }
        assert_eq!(stream.text("NDmore", Channel::Text, &mut out), Some(Finish::StopSeq("END".into())));
        assert_eq!(text, "ok€");
    }

    #[test]
    fn probabilities_go_out_with_their_text() {
        let prob = |t: &[u8]| Prob { token: t.to_vec(), logprob: -1.0, top: Vec::new() };
        let mut p = Parser::new(true, &[], &[], Markup::Qwen4);
        let mut got = Vec::new();
        let mut out = |ev| {
            if let Ev::Text(s, probs) = ev {
                got.push((s, probs.into_iter().map(|p| p.token).collect::<Vec<_>>()));
            }
            true
        };
        for (t, bytes) in [(1, &b"hm"[..]), (qwen4::THINK_END, b""), (1, b"a"), (1, b"\xe2\x82"), (1, b"\xac")] {
            p.stream.fresh.push(prob(bytes));
            let Format::Qwen4(q) = &mut p.format else { unreachable!() };
            q.push(t, bytes, t != 1, &mut p.stream, &mut out);
            if p.stream.bytes.is_empty() {
                p.stream.fresh.clear();
            }
        }
        assert_eq!(got, [("a".to_string(), vec![b"a".to_vec()]), ("€".to_string(), vec![b"\xe2\x82".to_vec(), b"\xac".to_vec()])]);
    }

    #[test]
    fn only_qwen_trims_pending_reasoning_at_a_stop() {
        let stops = ["STOP".to_string()];
        for (channel, expected) in [(Channel::QwenThink, "x"), (Channel::MuseThink, "x  ")] {
            let mut stream = Stream::new(&stops, &[]);
            let mut answer = String::new();
            let mut out = |ev| {
                let Ev::Think(s) = ev else { panic!() };
                answer += &s;
                false
            };
            assert_eq!(stream.text("x  STOP", channel, &mut out), Some(Finish::StopSeq("STOP".into())));
            assert_eq!(answer, expected);
            assert!(!stream.alive);
        }
    }
}
