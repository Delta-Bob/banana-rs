//! Qwen4 reasoning and function-call markup.

use super::{Channel, Ev, Finish, Stream, Value};

const THINK: u32 = 248068;
const THINK_END: u32 = 248069;
const TOOL: u32 = 248058;
const TOOL_END: u32 = 248059;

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

    pub(super) fn push(&mut self, tok: &text::Tokenizer, t: u32, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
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
                if let Some((name, args)) = parse_tool(&self.tool, &stream.tools) {
                    stream.tool(name, args, out);
                }
                self.mode = Mode::Text;
            }
            THINK | THINK_END | TOOL | TOOL_END => {}
            _ if tok.is_special(t) => {}
            _ => {
                stream.bytes.extend(tok.token_bytes(t));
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

    pub(super) fn end(&self, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) {
        stream.flush(self.channel(), out);
    }
}

/// `<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>` -> (NAME, {P: VALUE}); values are JSON
/// unless the tool's schema says the parameter is a string.
fn parse_tool(s: &str, tools: &[Value]) -> Option<(String, Value)> {
    let s = s.trim().strip_prefix("<function=")?;
    let (name, mut rest) = s.split_once('>')?;
    let name = name.trim().to_string();
    let schema = tools.iter().find(|t| t["function"]["name"] == name.as_str()).map(|t| &t["function"]["parameters"]["properties"]);
    let mut args = serde_json::Map::new();
    while let Some(i) = rest.find("<parameter=") {
        let (p, after) = rest[i + 11..].split_once('>')?;
        let end = after.find("</parameter>").unwrap_or(after.len());
        let v = after[..end].strip_prefix('\n').unwrap_or(&after[..end]);
        let v = v.strip_suffix('\n').unwrap_or(v);
        let is_str = schema.map(|s| &s[p.trim()]["type"]).is_some_and(|t| t == "string");
        let val = if is_str { Value::from(v) } else { serde_json::from_str(v).unwrap_or_else(|_| Value::from(v)) };
        args.insert(p.trim().to_string(), val);
        rest = &after[(end + 12).min(after.len())..];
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
}
