use super::{Channel, Ev, Finish, MuseTokens, Stream, Value};

#[derive(PartialEq)]
enum MuseMode {
    Between,
    Header { after_start: bool },
    Think,
    Text,
    Tool(String),
}

/// Muse Glimmer message stream parser:
/// `<|start|>assistant to=self<|message|>...<|eom|>` (reasoning),
/// `to=commentary`/`to=user` (text), `to=<tool><|message|><atem:function_calls>...` (one call per message).
pub(super) struct MuseParser {
    ids: MuseTokens,
    mode: MuseMode,
    hdr: Vec<u8>,
    tool: Vec<u8>,
}

impl MuseParser {
    pub(super) fn new(ids: MuseTokens) -> Self {
        Self { ids, mode: MuseMode::Header { after_start: false }, hdr: Vec::new(), tool: Vec::new() }
    }

    fn channel(&self) -> Channel {
        if self.mode == MuseMode::Think { Channel::MuseThink } else { Channel::Text }
    }

    fn flush_content(&mut self, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) {
        match self.mode {
            MuseMode::Think | MuseMode::Text => {
                stream.flush(self.channel(), out);
            }
            MuseMode::Tool(_) => self.finish_tool(stream, out),
            MuseMode::Header { .. } | MuseMode::Between => {
                let raw = std::mem::take(&mut self.hdr);
                if !raw.is_empty() {
                    let s = String::from_utf8_lossy(&raw).trim_start().to_string();
                    self.mode = MuseMode::Text;
                    stream.emit(s, Channel::Text, out);
                }
            }
        }
    }

    fn finish_tool(&mut self, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) {
        let body = String::from_utf8_lossy(&self.tool).into_owned();
        self.tool.clear();
        let MuseMode::Tool(recipient) = &self.mode else { return };
        if let Some((name, args)) = parse_atem(&body, recipient, &stream.tools) {
            stream.tool(name, args, out);
        } else if !body.trim().is_empty() {
            // Malformed tool markup: keep it as visible text rather than dropping it.
            stream.emit(body, Channel::Text, out);
        }
    }

    pub(super) fn push(&mut self, tok: &text::Tokenizer, t: u32, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        let bytes = tok.token_bytes(t);
        let special = tok.is_special(t);
        self.push_raw(t, &bytes, special, stream, out)
    }

    /// Processes one token given its id, bytes and whether the tokenizer calls it special.
    fn push_raw(&mut self, t: u32, bytes: &[u8], special: bool, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        let ids = self.ids;
        if t == ids.start {
            match self.mode {
                MuseMode::Between | MuseMode::Header { .. } => {
                    self.mode = MuseMode::Header { after_start: true };
                    self.hdr.clear();
                }
                MuseMode::Think | MuseMode::Text | MuseMode::Tool(_) => self.raw_content(bytes, stream),
            }
            return self.drain_content_bytes(stream, out);
        }
        if t == ids.message {
            if matches!(self.mode, MuseMode::Header { .. } | MuseMode::Between) {
                let after_start = matches!(self.mode, MuseMode::Header { after_start: true });
                let raw = String::from_utf8_lossy(&self.hdr).into_owned();
                self.hdr.clear();
                if let Some(recipient) = parse_muse_header(&raw, after_start) {
                    stream.bytes.clear();
                    stream.held.clear();
                    self.tool.clear();
                    self.mode = match recipient.as_str() {
                        "self" => MuseMode::Think,
                        "user" | "commentary" => MuseMode::Text,
                        _ => MuseMode::Tool(recipient),
                    };
                } else {
                    self.mode = MuseMode::Text;
                    return stream.text(raw.trim_start(), Channel::Text, out);
                }
            } else {
                self.raw_content(bytes, stream);
                return self.drain_content_bytes(stream, out);
            }
            return None;
        }
        if t == ids.eom || t == ids.eot {
            self.flush_content(stream, out);
            if t == ids.eot {
                return Some(Finish::Stop);
            }
            self.mode = MuseMode::Between;
            self.hdr.clear();
            stream.bytes.clear();
            return None;
        }
        if special {
            return None;
        }
        match &mut self.mode {
            MuseMode::Between => {
                self.mode = MuseMode::Header { after_start: true };
                self.hdr.extend(bytes);
                None
            }
            MuseMode::Header { .. } => {
                self.hdr.extend(bytes);
                None
            }
            MuseMode::Tool(_) => {
                self.tool.extend(bytes);
                None
            }
            MuseMode::Think | MuseMode::Text => {
                stream.bytes.extend(bytes);
                self.drain_content_bytes(stream, out)
            }
        }
    }

    fn raw_content(&mut self, bytes: &[u8], stream: &mut Stream) {
        // A special token seen inside message content is literal content.
        match self.mode {
            MuseMode::Tool(_) => self.tool.extend_from_slice(bytes),
            _ => stream.bytes.extend_from_slice(bytes),
        }
    }

    fn drain_content_bytes(&mut self, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        if !matches!(self.mode, MuseMode::Think | MuseMode::Text) {
            return None;
        }
        let s = stream.decode()?;
        stream.text(&s, self.channel(), out)
    }

    pub(super) fn end(&mut self, stream: &mut Stream, out: &mut dyn FnMut(Ev) -> bool) {
        self.drain_content_bytes(stream, out);
        self.flush_content(stream, out);
    }
}

fn parse_muse_header(raw: &str, after_start: bool) -> Option<String> {
    let s = raw.trim_start();
    let s = if after_start { s.strip_prefix("assistant")?.trim_start() } else { s };
    let rec = s.strip_prefix("to=")?;
    let rec = rec.trim();
    (!rec.is_empty()).then(|| rec.to_string())
}

/// `<atem:function_calls><atem:invoke name="NAME"><atem:parameter name="P">VALUE</atem:parameter>...</atem:invoke></atem:function_calls>`
/// -> (NAME, {P: VALUE}); values are JSON unless the tool's schema says the parameter is a string.
fn parse_atem(s: &str, fallback: &str, tools: &[Value]) -> Option<(String, Value)> {
    let invoke = s.find("<atem:invoke")? + "<atem:invoke".len();
    let rest = &s[invoke..];
    let tag_end = rest.find('>')?;
    let head = &rest[..tag_end];
    let name = head.find("name=\"").and_then(|i| head[i + 6..].split_once('"')).map(|(n, _)| n.to_string())
        .filter(|n| !n.is_empty()).unwrap_or_else(|| fallback.to_string());
    if name.is_empty() {
        return None;
    }
    let schema = tools.iter().find(|t| t["function"]["name"] == name.as_str()).map(|t| &t["function"]["parameters"]["properties"]);
    let mut args = serde_json::Map::new();
    let mut rest = &rest[tag_end + 1..];
    while let Some(i) = rest.find("<atem:parameter") {
        let tag = &rest[i..];
        let open_end = tag.find('>')?;
        let open = &tag[..open_end];
        let pstart = open.find("name=\"")? + 6;
        let (pname, _) = open[pstart..].split_once('"')?;
        let after = &tag[open_end + 1..];
        let end = after.find("</atem:parameter>")?;
        let v = &after[..end];
        let is_str = schema.map(|s| &s[pname.trim()]["type"]).is_some_and(|t| t == "string");
        let val = if is_str { Value::from(v) } else { serde_json::from_str(v.trim()).unwrap_or_else(|_| Value::from(v)) };
        args.insert(pname.trim().to_string(), val);
        rest = &after[end + "</atem:parameter>".len()..];
    }
    Some((name, Value::Object(args)))
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::Markup;
    use super::super::{Format, Parser};
    use serde_json::{Value, json};

    const IDS: MuseTokens = MuseTokens { eom: 10, eot: 11, start: 12, message: 13 };

    fn new_parser(tools: &[Value]) -> Parser {
        Parser::new(true, &[], tools, Markup::Muse(IDS))
    }
    fn ev_detail(ev: Ev) -> (String, String) {
        match ev {
            Ev::Start { .. } | Ev::Wait | Ev::Progress(..) => ("start".into(), String::new()),
            Ev::Think(s) => ("think".into(), s),
            Ev::Text(s) => ("text".into(), s),
            Ev::Tool { name, args } => ("tool".into(), format!("{name}:{args}")),
        }
    }
    fn run(p: &mut Parser, evs: &mut Vec<(String, String)>, parts: &[&str]) -> Option<Finish> {
        for part in parts {
            let tok = match *part { "S" => Some(IDS.start), "M" => Some(IDS.message), "E" => Some(IDS.eom), "T" => Some(IDS.eot), _ => None };
            let bytes = if tok.is_some() { &b""[..] } else { part.as_bytes() };
            let special = tok.is_some();
            let t = tok.unwrap_or(99);
            let Format::Muse(m) = &mut p.format else { unreachable!() };
            let f = m.push_raw(t, bytes, special, &mut p.stream, &mut |ev| {
                evs.push(ev_detail(ev));
                true
            });
            if f.is_some() {
                return f;
            }
        }
        None
    }
    fn finish(p: &mut Parser, evs: &mut Vec<(String, String)>) -> Option<Finish> {
        p.end(&mut |ev| {
            evs.push(ev_detail(ev));
            true
        })
    }

    #[test]
    fn muse_plain_answer_and_reasoning() {
        let mut p = new_parser(&[]);
        let mut evs = Vec::new();
        assert!(run(&mut p, &mut evs, &[" to=user", "M", "Hello, world!"]).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(fin, None);
        assert_eq!(evs, vec![("text".into(), "Hello, world!".into())]);

        let mut p = new_parser(&[]);
        let mut evs = Vec::new();
        assert!(run(&mut p, &mut evs, &[" to=self", "M", "think", "E", "S", "assistant to=user", "M", "Hi!"]).is_none());
        finish(&mut p, &mut evs);
        assert_eq!(evs, vec![("think".into(), "think".into()), ("text".into(), "Hi!".into())]);

        let mut p = new_parser(&[]);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=commentary", "M", "working"]);
        finish(&mut p, &mut evs);
        assert_eq!(evs, vec![("text".into(), "working".into())]);
    }

    #[test]
    fn muse_tool_calls_and_parallel_and_inform_then_act() {
        let tools = vec![json!({"type": "function", "function": {"name": "special_function",
            "parameters": {"type": "object", "properties": {"arg1": {"type": "number"}}}}}),
            json!({"type": "function", "function": {"name": "special_function_with_opt",
            "parameters": {"type": "object", "properties": {"arg1": {"type": "string"}, "arg2": {"type": "number"}}}}})];
        let call = "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut p = new_parser(&tools);
        let mut evs = Vec::new();
        assert!(run(&mut p, &mut evs, &[" to=special_function", "M", call]).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs, vec![("tool".into(), "special_function:{\"arg1\":1}".into())]);
        assert_eq!(fin, Some(Finish::Tools));

        let call2 = "<atem:function_calls>\n<atem:invoke name=\"special_function_with_opt\">\n<atem:parameter name=\"arg1\">x</atem:parameter>\n<atem:parameter name=\"arg2\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut p = new_parser(&tools);
        let mut evs = Vec::new();
        let parts = [" to=special_function", "M", call, "E", "S", "assistant to=special_function_with_opt", "M", call2];
        assert!(run(&mut p, &mut evs, &parts).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs, vec![
            ("tool".into(), "special_function:{\"arg1\":1}".into()),
            ("tool".into(), "special_function_with_opt:{\"arg1\":\"x\",\"arg2\":2}".into()),
        ]);
        assert_eq!(fin, Some(Finish::Tools));

        let mut p = new_parser(&tools);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=user", "M", "Hello!", "E", "S", "assistant to=special_function", "M", call]);
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs[0], ("text".into(), "Hello!".into()));
        assert_eq!(evs[1].0, "tool");
        assert_eq!(fin, Some(Finish::Tools));
    }

    #[test]
    fn muse_markup_in_content_stays_content() {
        let tools = vec![json!({"type": "function", "function": {"name": "special_function",
            "parameters": {"type": "object", "properties": {"arg1": {"type": "number"}}}}})];
        let call = "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut p = new_parser(&tools);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=user", "M", "You invoke it like this:\n", call]);
        let fin = finish(&mut p, &mut evs);
        assert!(evs.iter().all(|(k, _)| k == "text"));
        let text: String = evs.iter().map(|(_, v)| v.as_str()).collect();
        assert_eq!(text, format!("You invoke it like this:\n{call}"));
        assert_eq!(fin, None);

        let mut p = new_parser(&tools);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=self", "M", &format!("I could use {call} here"), "E", "S", "assistant to=user", "M", "Hello!"]);
        finish(&mut p, &mut evs);
        let think: String = evs.iter().filter(|(k, _)| k == "think").map(|(_, v)| v.as_str()).collect();
        let text: String = evs.iter().filter(|(k, _)| k == "text").map(|(_, v)| v.as_str()).collect();
        assert_eq!(think, format!("I could use {call} here"));
        assert_eq!(text, "Hello!");
    }

    #[test]
    fn muse_commentary_then_tool_and_required_tool_and_eot() {
        let tools = vec![json!({"type": "function", "function": {"name": "special_function",
            "parameters": {"type": "object", "properties": {"arg1": {"type": "number"}}}}})];
        let call = "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

        // Commentary announces the work, then the tool call follows without <|eot|>
        let mut p = new_parser(&tools);
        let mut evs = Vec::new();
        let parts = [" to=commentary", "M", "Let me look that up.", "E", "S", "assistant to=special_function", "M", call];
        assert!(run(&mut p, &mut evs, &parts).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs, vec![
            ("text".into(), "Let me look that up.".into()),
            ("tool".into(), "special_function:{\"arg1\":1}".into()),
        ]);
        assert_eq!(fin, Some(Finish::Tools));

        // Reasoning followed by a required tool call
        let mut p = new_parser(&tools);
        let mut evs = Vec::new();
        let parts = [" to=self", "M", "I'm\nthinking", "E", "S", "assistant to=special_function", "M", call];
        assert!(run(&mut p, &mut evs, &parts).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs, vec![
            ("think".into(), "I'm\nthinking".into()),
            ("tool".into(), "special_function:{\"arg1\":1}".into()),
        ]);
        assert_eq!(fin, Some(Finish::Tools));

        // A final answer ends at <|eot|>; structured JSON stays content
        let mut p = new_parser(&[]);
        let mut evs = Vec::new();
        let parts = [" to=user", "M", "{\"amount\": 123.45, \"date\": \"2025-12-03\"}", "T"];
        let fin = run(&mut p, &mut evs, &parts);
        assert_eq!(fin, Some(Finish::Stop));
        let text: String = evs.iter().filter(|(k, _)| k == "text").map(|(_, v)| v.as_str()).collect();
        assert_eq!(text, "{\"amount\": 123.45, \"date\": \"2025-12-03\"}");
    }

    #[test]
    fn muse_malformed_tool_markup_is_visible_text() {
        let tools = vec![json!({"type": "function", "function": {"name": "fn",
            "parameters": {"type": "object", "properties": {}}}})];
        let mut p = new_parser(&tools);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=fn", "M", "not a valid call", "E", "S", "assistant to=user", "M", "Hi!"]);
        let fin = finish(&mut p, &mut evs);
        assert_eq!(fin, None);
        assert_eq!(evs, vec![
            ("text".into(), "not a valid call".into()),
            ("text".into(), "Hi!".into()),
        ]);
    }

    #[test]
    fn muse_header_split_across_tokens_and_parse_atem_args() {
        let tools = vec![json!({"type": "function", "function": {"name": "fn",
            "parameters": {"type": "object", "properties": {"s": {"type": "string"}, "n": {"type": "number"}, "obj": {"type": "object"}}}}})];
        let body = "<atem:function_calls><atem:invoke name=\"fn\"><atem:parameter name=\"s\"> hi there </atem:parameter><atem:parameter name=\"n\"> 42 </atem:parameter><atem:parameter name=\"obj\">{\"a\":1}</atem:parameter></atem:invoke></atem:function_calls>";
        let (name, args) = parse_atem(body, "fn", &tools).unwrap();
        assert_eq!(name, "fn");
        assert_eq!(args, json!({"s": " hi there ", "n": 42, "obj": {"a": 1}}));
        let mut p = new_parser(&tools);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=us", "er", "M", "ok"]);
        finish(&mut p, &mut evs);
        assert_eq!(evs, vec![("text".into(), "ok".into())]);
    }

}
