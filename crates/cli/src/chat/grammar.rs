//! What an answer may look like when a request wants JSON or a tool call: a grammar (llguidance's Lark) of the model's own
//! markup, reasoning included, that the sampling keeps to.

use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow, ensure};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
use serde_json::{Value, json};

use super::parser::{nemochonk, qwen4};
use super::{Gen, Markup, MuseTokens};

/// Which tools an answer has to call.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Calls {
    /// The model chooses.
    #[default]
    Free,
    Any,
    One(String),
}

/// Compiles grammars for a model's tokens; made for the first request that needs one.
#[derive(Default)]
pub(super) struct Grammars(OnceLock<ParserFactory>);

impl Grammars {
    /// What keeps an answer to what `g` asks for, if that is anything. `thinking`: the prompt ends in open reasoning.
    pub fn matcher(&self, g: &Gen, markup: Markup, thinking: bool, tok: &text::Tokenizer, eos: &[u32]) -> Result<Option<Matcher>> {
        let Some(grammar) = lark(g, markup, thinking)? else { return Ok(None) };
        let of = if self.0.get().is_none() { Some(factory(tok, eos)?) } else { None };
        let factory = self.0.get_or_init(|| of.unwrap());
        let parser = factory.create_parser(TopLevelGrammar::from_lark(grammar)).map_err(|e| {
            let e = format!("{e:#}");
            anyhow!("this JSON schema cannot be enforced: {}", e.lines().next().unwrap_or(""))
        })?;
        Ok(Some(Matcher::new(Ok(parser))))
    }
}

fn factory(tok: &text::Tokenizer, eos: &[u32]) -> Result<ParserFactory> {
    let words: Vec<Vec<u8>> = (0..tok.vocab_size() as u32).map(|t| {
        let b = tok.token_bytes(t);
        if tok.is_special(t) { [&[TokTrie::SPECIAL_TOKEN_MARKER], &b[..]].concat() } else { b }
    }).collect();
    let trie = TokTrie::from(&TokRxInfo::new(words.len() as u32, eos[0]), &words).with_eos_tokens(eos);
    let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
    let mut f = ParserFactory::new_simple(&env)?;
    f.quiet().limits_mut().verbose_errors = false;
    Ok(f)
}

/// Text in quotes.
fn quoted(s: &str) -> String {
    Value::from(s).to_string()
}

/// A JSON value of a schema. Models that have nothing more to say may go on with blanks for ever: only so many.
fn json_of(schema: &Value, lenient: bool) -> Result<String> {
    let mut schema = match schema {
        Value::Object(_) => schema.clone(),
        Value::Bool(true) | Value::Null => json!({}),
        _ => return Err(anyhow!("a JSON schema must be an object")),
    };
    schema["x-guidance"] = json!({"whitespace_pattern": r"[\x20\x0A\x0D\x09]{1,64}", "lenient": lenient});
    Ok(format!("%json {schema}"))
}

/// How a call's arguments look that are not one JSON object: each between `open` of its name and `close`, strings as they are.
fn arguments(rules: &mut Vec<String>, tool: usize, schema: &Value, open: impl Fn(&str) -> String, close: &str) -> Result<String> {
    let mut all = String::new();
    let required = |name: &str| schema["required"].as_array().is_some_and(|r| r.iter().any(|v| v == name));
    for (i, (name, of)) in schema["properties"].as_object().into_iter().flatten().enumerate() {
        let rule = format!("arg_{tool}_{i}");
        let texts = of["enum"].as_array().and_then(|e| e.iter().map(Value::as_str).collect::<Option<Vec<_>>>());
        let value = match texts {
            _ if of["type"] != "string" => {
                let mut of = if of.is_object() { of.clone() } else { json!({}) };
                // (what its references are to)
                for defs in ["$defs", "definitions"] {
                    if let Some(d) = schema.get(defs) {
                        of[defs] = d.clone();
                    }
                }
                rules.push(format!("{rule}_json: {}", json_of(&of, true)?));
                format!("{rule}_json {}", quoted(close))
            }
            Some(texts) => format!("({}) {}", texts.into_iter().map(quoted).collect::<Vec<_>>().join(" | "), quoted(close)),
            None => {
                rules.push(format!("{rule}_text[lazy]: /(?s:.*)/ {}", quoted(close)));
                format!("{rule}_text")
            }
        };
        rules.push(format!("{rule}: {} {value}", quoted(&open(name))));
        all += &if required(name) { format!(" {rule}") } else { format!(" {rule}?") };
    }
    Ok(all)
}

fn lark(g: &Gen, markup: Markup, thinking: bool) -> Result<Option<String>> {
    if g.format.is_none() && g.calls == Calls::Free {
        return Ok(None);
    }
    ensure!(g.calls == Calls::Free || !g.tools.is_empty(), "tool_choice asks for a tool, but there are none");
    let tools: Vec<&Value> = g.tools.iter().map(|t| &t["function"]).filter(|t| !matches!(&g.calls, Calls::One(n) if t["name"] != n.as_str())).collect();
    if let Calls::One(name) = &g.calls {
        ensure!(!tools.is_empty(), "tool_choice: there is no tool {name}");
    }
    let id = |t: u32| format!("<[{t}]>");
    let mut rules = vec!["think: /(?s:.*)/".to_string(), "blank: /[ \\n]{1,8}/".to_string()];
    // each call on its own, and how a further one is joined to it
    let mut calls = Vec::new();
    for (i, t) in tools.iter().enumerate() {
        let name = t["name"].as_str().ok_or_else(|| anyhow!("a tool without a name"))?;
        let schema = &t["parameters"];
        let call = match markup {
            Markup::Qwen4 => {
                let args = arguments(&mut rules, i, schema, |p| format!("<parameter={p}>\n"), "\n</parameter>\n")?;
                format!("{} {}{args} {} {}", id(qwen4::TOOL), quoted(&format!("\n<function={name}>\n")), quoted("</function>\n"), id(qwen4::TOOL_END))
            }
            Markup::NemoChonk => {
                let schema = if schema.is_object() { schema.clone() } else { json!({"type": "object"}) };
                rules.push(format!("args_{i}: {}", json_of(&schema, true)?));
                format!("{} {} {} args_{i}", id(nemochonk::TOOL), quoted(name), id(nemochonk::ARGS))
            }
            Markup::Muse(MuseTokens { message, .. }) => {
                let args = arguments(&mut rules, i, schema, |p| format!("<atem:parameter name=\"{p}\">"), "</atem:parameter>\n")?;
                let (open, close) = (format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n"), "</atem:invoke>\n</atem:function_calls>");
                format!("{} {} {}{args} {}", quoted(&format!(" to={name}")), id(message), quoted(&open), quoted(close))
            }
        };
        rules.push(format!("call_{i}: {call}"));
        calls.push(format!("call_{i}"));
    }
    let mut answers = Vec::new();
    if let Some(schema) = g.format.as_ref().filter(|_| g.calls == Calls::Free) {
        rules.push(format!("json: {}", json_of(schema, false)?));
        answers.push(match markup {
            Markup::Muse(MuseTokens { message, .. }) => format!("{} {} json", quoted(" to=user"), id(message)),
            _ => "json".into(),
        });
    }
    if !calls.is_empty() {
        rules.push(format!("call: {}", calls.join(" | ")));
        answers.push(match markup {
            _ if !g.parallel => "call".into(),
            Markup::Muse(MuseTokens { eom, start, .. }) => format!("call ({} {} \"assistant\" call)*", id(eom), id(start)),
            Markup::Qwen4 => "call (blank? call)*".into(),
            Markup::NemoChonk => "call+".into(),
        });
    }
    rules.push(format!("answer: {}", answers.join(" | ")));
    let start = match markup {
        Markup::Qwen4 if thinking => format!("think {} blank? answer", id(qwen4::THINK_END)),
        Markup::Qwen4 => "blank? answer".into(),
        Markup::NemoChonk => format!("({} think {})? answer", id(nemochonk::THINK), id(nemochonk::THINK_END)),
        Markup::Muse(MuseTokens { eom, start, message, .. }) => format!("({} {} think {} {} \"assistant\")* answer", quoted(" to=self"), id(message), id(eom), id(start)),
    };
    rules.push(format!("start: {start}"));
    Ok(Some(rules.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MUSE: MuseTokens = MuseTokens { eom: 256, eot: 257, start: 258, message: 259 };

    /// Bytes as tokens, then special ones at the numbers the models have them, and an end.
    struct Tokens {
        f: ParserFactory,
        special: Vec<u32>,
        eos: u32,
    }

    impl Tokens {
        fn new() -> Self {
            let special = vec![qwen4::THINK_END, qwen4::TOOL, qwen4::TOOL_END, 256, 257, 258, 259, 261, 262, 263, 264];
            let eos = 260;
            let n = *special.iter().max().unwrap() + 1;
            let words: Vec<Vec<u8>> = (0..n).map(|t| match t {
                0..256 => vec![t as u8],
                _ if t == eos || special.contains(&t) => format!("\u{1}<s{t}>").into_bytes().into_iter().map(|b| if b == 1 { 0xff } else { b }).collect(),
                _ => Vec::new(),
            }).collect();
            let trie = TokTrie::from(&TokRxInfo::new(n, eos), &words);
            let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
            let mut f = ParserFactory::new_simple(&env).unwrap();
            f.quiet();
            Self { f, special, eos }
        }

        /// How much of `text`, where `{{id}}` is a special token, the grammar takes, and whether it may end there.
        fn takes(&self, grammar: &str, text: &str) -> (bool, bool) {
            let parser = self.f.create_parser(TopLevelGrammar::from_lark(grammar.to_string())).unwrap_or_else(|e| panic!("{e:#}\n{grammar}"));
            let mut m = Matcher::new(Ok(parser));
            let mut ids = Vec::new();
            for (i, part) in text.split("{{").enumerate() {
                let rest = if i == 0 { part } else {
                    let (id, rest) = part.split_once("}}").unwrap();
                    ids.push(id.parse().unwrap());
                    assert!(self.special.contains(ids.last().unwrap()));
                    rest
                };
                ids.extend(rest.bytes().map(|b| b as u32));
            }
            for &t in &ids {
                if m.is_stopped() || !m.compute_mask().unwrap().is_allowed(t) {
                    return (false, false);
                }
                m.consume_token(t).unwrap();
            }
            (true, m.is_stopped() || m.compute_mask().unwrap().is_allowed(self.eos))
        }
    }

    fn gen_of(format: Option<Value>, calls: Calls, tools: Vec<Value>) -> Gen {
        Gen { format, calls, tools, ..Gen::default() }
    }

    #[test]
    fn answers_keep_to_a_schema_after_any_reasoning() {
        let t = Tokens::new();
        let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}, "s": {"type": "string"}}, "required": ["n"], "additionalProperties": false});
        let g = gen_of(Some(schema), Calls::Free, vec![]);
        let (end, tool) = (qwen4::THINK_END, qwen4::TOOL);
        let of = |markup, thinking| lark(&g, markup, thinking).unwrap().unwrap();
        let qwen = of(Markup::Qwen4, true);
        for (text, want) in [
            (format!("so {{\"x\" <think>{{{{{end}}}}}{{\"n\": 1}}"), (true, true)),
            (format!("{{{{{end}}}}}\n\n{{\"n\":-12, \"s\": \"a\\n\"}}"), (true, true)),
            (format!("{{{{{end}}}}}{{\"n\": 1"), (true, false)),
            (format!("{{{{{end}}}}}{{\"n\": \"1\""), (false, false)),
            (format!("{{{{{end}}}}}{{\"s\": \"1\"}}"), (false, false)),
            (format!("{{{{{end}}}}}Sure"), (false, false)),
            (format!("{{{{{end}}}}}{{{{{tool}}}}}"), (false, false)),
            ("still at it".into(), (true, false)),
        ] {
            assert_eq!(t.takes(&qwen, &text), want, "{text}");
        }
        assert_eq!(t.takes(&of(Markup::Qwen4, false), "{\"n\": 1}"), (true, true));
        let muse = of(Markup::Muse(MUSE), true);
        assert_eq!(t.takes(&muse, " to=self{{259}}hm{{256}}{{258}}assistant to=user{{259}}{\"n\": 1}"), (true, true));
        assert_eq!(t.takes(&muse, " to=user{{259}}{\"n\": 1}"), (true, true));
        assert_eq!(t.takes(&muse, " to=commentary"), (false, false));
    }

    #[test]
    fn wanted_calls_are_whole_calls() {
        let t = Tokens::new();
        let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "mode": {"type": "string", "enum": ["r", "w"]}, "at": {"$ref": "#/$defs/at"}}, "required": ["path"],
            "$defs": {"at": {"type": "array", "items": {"type": "integer"}}}}}});
        let tools = || vec![tool("read"), tool("stat"), json!({"type": "function", "function": {"name": "now"}})];
        let any = gen_of(None, Calls::Any, tools());
        let (end, open, close) = (qwen4::THINK_END, qwen4::TOOL, qwen4::TOOL_END);
        let qwen = lark(&any, Markup::Qwen4, true).unwrap().unwrap();
        let call = |body: &str| format!("x{{{{{end}}}}}{{{{{open}}}}}\n{body}</function>\n{{{{{close}}}}}");
        for (body, want) in [
            ("<function=read>\n<parameter=path>\na <b>\n</param\n</parameter>\n", true),
            ("<function=stat>\n<parameter=path>\n\n</parameter>\n<parameter=mode>\nw\n</parameter>\n<parameter=at>\n[1, 2]\n</parameter>\n", true),
            ("<function=now>\n", true),
            ("<function=read>\n", false),
            ("<function=read>\n<parameter=path>\na\n</parameter>\n<parameter=mode>\nx\n</parameter>\n", false),
            ("<function=read>\n<parameter=path>\na\n</parameter>\n<parameter=at>\n[\"1\"]\n</parameter>\n", false),
            ("<function=other>\n", false),
        ] {
            assert_eq!(t.takes(&qwen, &call(body)), (want, want), "{body}");
        }
        let two = format!("{}{{{{{open}}}}}\n<function=now>\n</function>\n{{{{{close}}}}}", call("<function=now>\n"));
        assert_eq!(t.takes(&qwen, &two), (true, true));
        let single = Gen { parallel: false, ..gen_of(None, Calls::Any, tools()) };
        assert!(!t.takes(&lark(&single, Markup::Qwen4, true).unwrap().unwrap(), &two).0);
        assert_eq!(t.takes(&qwen, &format!("x{{{{{end}}}}}Hello")), (false, false));

        let one = gen_of(None, Calls::One("stat".into()), tools());
        let muse = lark(&one, Markup::Muse(MUSE), true).unwrap().unwrap();
        let body = |name: &str| format!(" to={name}{{{{259}}}}<atem:function_calls>\n<atem:invoke name=\"{name}\">\n<atem:parameter name=\"path\">a\nb</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
        assert_eq!(t.takes(&muse, &body("stat")), (true, true));
        assert_eq!(t.takes(&muse, &format!("{}{{{{256}}}}{{{{258}}}}assistant{}", body("stat"), body("stat"))), (true, true));
        assert!(!t.takes(&muse, &body("read")).0);

        for (calls, tools) in [(Calls::One("gone".into()), tools()), (Calls::Any, vec![])] {
            assert!(lark(&gen_of(None, calls, tools), Markup::Qwen4, true).is_err());
        }
        assert!(lark(&gen_of(None, Calls::Free, tools()), Markup::Qwen4, true).unwrap().is_none());
        // either, if a schema is for the answer and the model may call
        let both = lark(&gen_of(Some(json!({"type": "object"})), Calls::Free, tools()), Markup::Qwen4, false).unwrap().unwrap();
        assert_eq!(t.takes(&both, "{\"a\": [1, {}]}"), (true, true));
        assert_eq!(t.takes(&both, &format!("{{{{{open}}}}}\n<function=now>\n</function>\n{{{{{close}}}}}")), (true, true));
    }

    #[test]
    fn nemochonk_calls() {
        // (its special tokens are among the bytes here, so only that the grammar compiles)
        let t = Tokens::new();
        let tools = vec![json!({"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"a": {"type": "integer", "unknown": 1}}}}})];
        let g = lark(&gen_of(None, Calls::Any, tools), Markup::NemoChonk, true).unwrap().unwrap();
        t.f.create_parser(TopLevelGrammar::from_lark(g)).unwrap();
    }
}
