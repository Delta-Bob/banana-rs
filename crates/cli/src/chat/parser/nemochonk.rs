//! NemoChonk's markup: [THINK]reasoning[/THINK]text[TOOL_CALLS]name[ARGS]{json}, all in special tokens.

use super::{Channel, Ev, Finish, Stream, Value};

const TOOL: u32 = 9;
const ARGS: u32 = 32;
const THINK: u32 = 34;
const THINK_END: u32 = 35;

#[derive(Default)]
pub(super) struct Nemo {
    thinking: bool,
    /// A tool call so far: its name, and its arguments once they begin.
    call: Option<(String, Option<String>)>,
}

impl Nemo {
    fn channel(&self) -> Channel {
        if self.thinking { Channel::QwenThink } else { Channel::Text }
    }

    pub(super) fn push(&mut self, tok: &text::Tokenizer, t: u32, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        self.push_raw(t, &tok.token_bytes(t), tok.is_special(t), stream, out)
    }

    /// Processes one token given its id, bytes and whether the tokenizer calls it special.
    fn push_raw(&mut self, t: u32, bytes: &[u8], special: bool, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        match t {
            THINK | THINK_END | TOOL => {
                self.end(stream, out);
                self.thinking = t == THINK;
                self.call = (t == TOOL).then(Default::default);
            }
            ARGS => if let Some((_, args)) = &mut self.call {
                *args = Some(String::new());
            },
            _ if special => {}
            _ => {
                stream.bytes.extend(bytes);
                let s = stream.decode()?;
                match &mut self.call {
                    Some((name, args)) => args.as_mut().unwrap_or(name).push_str(&s),
                    None => return stream.text(&s, self.channel(), out),
                }
            }
        }
        None
    }

    /// Sends what is held back, and the call: as text if it is malformed or was cut off, rather than dropping it.
    pub(super) fn end(&mut self, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) {
        stream.flush(self.channel(), out);
        let Some((name, args)) = self.call.take() else { return };
        let json = args.as_deref().map(|a| serde_json::from_str(if a.trim().is_empty() { "{}" } else { a }));
        if let Some(Ok(args @ Value::Object(_))) = json && !name.trim().is_empty() {
            stream.tool(name.trim().to_string(), args, out);
        } else {
            stream.emit(name + &args.unwrap_or_default(), Channel::Text, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a model's output becomes, and whether it called a tool; None: a special token that means nothing here.
    fn parse(parts: &[(u32, Option<&str>)]) -> (Vec<(&'static str, String)>, bool) {
        let (mut p, mut stream, mut evs) = (Nemo::default(), Stream::new(&[], &[]), Vec::new());
        let mut out = |ev| {
            evs.push(match ev {
                Ev::Think(s) => ("think", s),
                Ev::Text(s) => ("text", s),
                Ev::Tool { name, args } => ("tool", format!("{name} {args}")),
                _ => unreachable!(),
            });
            true
        };
        for &(t, text) in parts {
            assert!(p.push_raw(t, text.unwrap_or("[X]").as_bytes(), text.is_none(), &mut stream, &mut out).is_none());
        }
        p.end(&mut stream, &mut out);
        (evs, stream.tools_called)
    }
    const fn t(s: &str) -> (u32, Option<&str>) {
        (1000, Some(s))
    }
    const fn sp(t: u32) -> (u32, Option<&'static str>) {
        (t, None)
    }

    #[test]
    fn reasoning_text_and_parallel_calls() {
        let (evs, called) = parse(&[
            sp(THINK), t("hm \n"), sp(THINK_END), t("Hi"), sp(5), t("!"),
            sp(TOOL), t("re"), t("ad"), sp(ARGS), t("{\"a\":"), t("1}"), sp(TOOL), t("now"), sp(ARGS),
        ]);
        let want = [("think", "hm \n"), ("text", "Hi"), ("text", "!"), ("tool", "read {\"a\":1}"), ("tool", "now {}")].map(|w| (w.0, w.1.to_string()));
        assert_eq!((evs, called), (want.to_vec(), true));
    }

    #[test]
    fn malformed_calls_are_visible_text() {
        for (parts, want) in [
            (&[sp(TOOL), t("read"), sp(ARGS), t("{\"a\": oops}")][..], "read{\"a\": oops}"),
            (&[sp(TOOL), t("read"), sp(ARGS), t("{\"a\": \"cut o")], "read{\"a\": \"cut o"),
            (&[sp(TOOL), t("read"), sp(ARGS), t("[1]")], "read[1]"),
            (&[sp(TOOL), sp(ARGS), t("{}")], "{}"),
            (&[sp(TOOL), t("rea")], "rea"),
        ] {
            assert_eq!(parse(parts), (vec![("text", want.to_string())], false));
        }
        // the calls around it still count
        let (evs, called) = parse(&[sp(TOOL), t("a"), sp(ARGS), t("{"), sp(TOOL), t("b"), sp(ARGS), t("{}")]);
        assert_eq!((evs, called), (vec![("text", "a{".to_string()), ("tool", "b {}".to_string())], true));
    }
}
