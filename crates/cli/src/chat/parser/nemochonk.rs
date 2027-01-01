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
        match t {
            THINK | THINK_END | TOOL => {
                self.end(stream, out);
                self.thinking = t == THINK;
                self.call = (t == TOOL).then(Default::default);
            }
            ARGS => if let Some((_, args)) = &mut self.call {
                *args = Some(String::new());
            },
            _ if tok.is_special(t) => {}
            _ => {
                stream.bytes.extend(tok.token_bytes(t));
                let s = stream.decode()?;
                match &mut self.call {
                    Some((name, args)) => args.as_mut().unwrap_or(name).push_str(&s),
                    None => return stream.text(&s, self.channel(), out),
                }
            }
        }
        None
    }

    /// Sends what is held back, and a call that is complete.
    pub(super) fn end(&mut self, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) {
        stream.flush(self.channel(), out);
        if let Some((name, Some(args))) = self.call.take()
            && let Ok(args @ Value::Object(_)) = serde_json::from_str(if args.trim().is_empty() { "{}" } else { &args })
        {
            stream.tool(name.trim().to_string(), args, out);
        }
    }
}
