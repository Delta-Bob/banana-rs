//! Qwen4 reasoning and function-call markup.

use super::{Channel, Ev, Finish, Stream, Value};

const THINK: u32 = 248068;
pub(in crate::chat) const THINK_END: u32 = 248069;
pub(in crate::chat) const TOOL: u32 = 248058;
pub(in crate::chat) const TOOL_END: u32 = 248059;

#[derive(PartialEq)]
enum Mode {
    Think,
    Text,
    Tool,
}

pub(super) struct Qwen {
    mode: Mode,
    tool: String,
    started: bool,
}

impl Qwen {
    pub(super) fn new(thinking: bool) -> Self {
        Self { mode: if thinking { Mode::Think } else { Mode::Text }, tool: String::new(), started: false }
    }

    fn channel(&self) -> Channel {
        if self.mode == Mode::Think { Channel::QwenThink } else { Channel::Text }
    }

    /// Processes one token given its id, bytes and whether the tokenizer calls it special.
    pub(super) fn push(&mut self, t: u32, bytes: &[u8], special: bool, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        match t {
            THINK_END if self.mode == Mode::Think => {
                stream.flush(self.channel(), out);
                self.mode = Mode::Text;
                self.started = false;
            }
            TOOL if self.mode != Mode::Tool => {
                stream.flush(self.channel(), out);
                self.mode = Mode::Tool;
                self.tool.clear();
            }
            TOOL_END if self.mode == Mode::Tool => {
                self.call(true, stream, out);
            }
            THINK | THINK_END | TOOL | TOOL_END => {}
            _ if special => {}
            _ => {
                stream.bytes.extend(bytes);
                let s = stream.decode()?;
                if self.mode == Mode::Tool {
                    self.tool += &s;
                } else {
                    let s = if self.started { &s } else { s.trim_start() };
                    self.started |= !s.is_empty();
                    return stream.text(s, self.channel(), out);
                }
            }
        }
        None
    }

    /// Sends what is held back, and the call.
    pub(super) fn end(&mut self, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) {
        stream.flush(self.channel(), out);
        if self.mode == Mode::Tool {
            self.call(false, stream, out);
        }
    }

    /// `closed`: it is whole even without its last line.
    fn call(&mut self, closed: bool, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) {
        let raw = std::mem::take(&mut self.tool);
        let call = parse_tool(&raw, &stream.tools).filter(|_| closed || raw.trim_end().ends_with("</function>"));
        stream.call(raw, call, out);
        self.mode = Mode::Text;
    }
}

/// `<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>` -> (NAME, {P: VALUE}); values are JSON
/// unless the tool's schema says the parameter is a string.
fn parse_tool(s: &str, tools: &[Value]) -> Option<(String, Value)> {
    let s = s.trim().strip_prefix("<function=")?;
    let (name, mut rest) = s.split_once('>')?;
    let name = name.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let schema = tools.iter().find(|t| t["function"]["name"] == name.as_str()).map(|t| &t["function"]["parameters"]["properties"]);
    let mut args = serde_json::Map::new();
    while let Some(i) = rest.find("<parameter=") {
        let (p, after) = rest[i + 11..].split_once('>')?;
        let end = after.find("</parameter>")?;
        let v = after[..end].strip_prefix('\n').unwrap_or(&after[..end]);
        let v = v.strip_suffix('\n').unwrap_or(v);
        let is_str = schema.map(|s| &s[p.trim()]["type"]).is_some_and(|t| t == "string");
        let val = if is_str { Value::from(v) } else { serde_json::from_str(v).unwrap_or_else(|_| Value::from(v)) };
        args.insert(p.trim().to_string(), val);
        rest = &after[end + 12..];
    }
    Some((name, Value::Object(args)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tool_argument_types_follow_schema() {
        let tools = [json!({"function":{"name":"lookup","parameters":{"properties":{"id":{"type":"string"}}}}})];
        let body = "<function=lookup>\n<parameter=id>\n123\n</parameter>\n<parameter=n>42</parameter></function>";
        assert_eq!(parse_tool(body, &tools), Some(("lookup".into(), json!({"id":"123","n":42}))));
    }

    #[test]
    fn malformed_calls_are_visible_text() {
        let good = "\n<function=f>\n</function>\n";
        for (body, closed) in [("\n<function=f>\n<parameter=a>\nx\n</function>\n", true), ("{\"name\": \"f\"}", true), ("\n<function=f>\n<parameter=a>\ncut o", false), ("\n<function>\n</function>\n", true)] {
            let (mut p, mut stream, mut text, mut calls) = (Qwen::new(false), Stream::new(&[], &[]), String::new(), 0);
            let mut out = |ev| {
                match ev {
                    Ev::Text(s, _) => text += &s,
                    Ev::Tool { .. } => calls += 1,
                    _ => unreachable!(),
                }
                true
            };
            for (t, s) in [(TOOL, ""), (1, good), (TOOL_END, ""), (TOOL, ""), (1, body)].into_iter().chain(closed.then_some((TOOL_END, ""))) {
                assert!(p.push(t, s.as_bytes(), t != 1, &mut stream, &mut out).is_none());
            }
            p.end(&mut stream, &mut out);
            assert_eq!((text.as_str(), calls), (body, 1));
        }
    }
}
