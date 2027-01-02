//! The OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs: requests to `Gen`, events to JSON
//! responses or SSE streams.

use std::io::Write;

use anyhow::{Result, anyhow, bail};
use base64::Engine as _;
use serde_json::{Map, Value, json};

use crate::chat::{Calls, Done, Ev, Finish, Gen, Media, Model, Penalty, Prob, Sampling, TOO_LONG};
use crate::video;

#[derive(Clone, Copy, PartialEq)]
pub enum Api {
    OpenAi,
    Anthropic,
}

/// The file of a data URL or a path. `what` it should be.
fn file_bytes(url: &str, what: &str) -> Result<Vec<u8>> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (_, data) = rest.split_once(',').ok_or_else(|| anyhow!("bad data URL"))?;
        return Ok(base64::engine::general_purpose::STANDARD.decode(data.trim())?);
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        bail!("{what} URLs are not fetched: send the {what} as a base64 data URL");
    }
    Ok(std::fs::read(url.strip_prefix("file://").unwrap_or(url))?)
}

/// The file in the `source` of an Anthropic part.
fn source_bytes(src: &Value, what: &str) -> Result<Vec<u8>> {
    match src["type"].as_str() {
        Some("base64") => Ok(base64::engine::general_purpose::STANDARD.decode(src["data"].as_str().unwrap_or("").trim())?),
        _ => file_bytes(src["url"].as_str().ok_or_else(|| anyhow!("{what} without data"))?, what),
    }
}

/// The file of a video part: `video_url` as vLLM has it, `input_video` like OpenAI's `input_audio`, `video` like Anthropic's
/// `image`. None: it is something else.
fn video_bytes(p: &Value) -> Option<Result<Vec<u8>>> {
    let url = |v: &Value| file_bytes(v["url"].as_str().or(v.as_str()).ok_or_else(|| anyhow!("video without url"))?, "video");
    Some(match p["type"].as_str()? {
        "video_url" => url(&p["video_url"]),
        "input_video" => match p["input_video"]["data"].as_str() {
            Some(d) => base64::engine::general_purpose::STANDARD.decode(d.trim()).map_err(Into::into),
            None => url(&p["input_video"]),
        },
        "video" => source_bytes(&p["source"], "video"),
        _ => return None,
    })
}

/// Decodes a request's videos, for `parse` to find them done: it runs where all requests wait for it. Errors are `parse`'s to
/// tell.
pub fn decode_videos(b: &Value) {
    let parts = |c: &Value| c.as_array().cloned().unwrap_or_default();
    for p in b["messages"].as_array().into_iter().flatten().flat_map(|m| m["content"].as_array()).flatten() {
        let inner = if p["type"] == "tool_result" { parts(&p["content"]) } else { Vec::new() };
        for p in std::iter::once(p).chain(&inner) {
            if let Some(Ok(file)) = video_bytes(p) {
                let _ = video::load(&file);
            }
        }
    }
}

/// Template content from API content: text parts stay, images and videos become {"type": "image"} and {"type": "video"}, and
/// go to `media`.
fn content(c: &Value, media: &mut Vec<Media>) -> Result<Value> {
    let Some(parts) = c.as_array() else { return Ok(c.clone()) };
    let mut out = Vec::new();
    for p in parts {
        match p["type"].as_str() {
            Some("text") | Some("input_text") => out.push(json!({"type": "text", "text": p["text"]})),
            Some("image_url") => {
                let u = p["image_url"]["url"].as_str().or(p["image_url"].as_str()).ok_or_else(|| anyhow!("image_url without url"))?;
                media.push(Media::Image(file_bytes(u, "image")?));
                out.push(json!({"type": "image"}));
            }
            Some("image") => {
                media.push(Media::Image(source_bytes(&p["source"], "image")?));
                out.push(json!({"type": "image"}));
            }
            Some("video_url" | "input_video" | "video") => {
                media.push(Media::Video(video::load(&video_bytes(p).unwrap()?)?));
                out.push(json!({"type": "video"}));
            }
            Some(t) => bail!("unsupported content part {t}"),
            None => out.push(p.clone()),
        }
    }
    Ok(Value::from(out))
}

fn text_of(c: &Value) -> String {
    match c {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|b| b["text"].as_str()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    }
}

fn sampling(b: &Value, d: Sampling) -> Sampling {
    let f = |k: &str, d: f32| b[k].as_f64().map_or(d, |v| v as f32);
    Sampling {
        temp: f("temperature", d.temp),
        top_k: b["top_k"].as_u64().map_or(d.top_k, |v| v as usize),
        top_p: f("top_p", d.top_p),
        min_p: f("min_p", d.min_p),
        seed: b["seed"].as_u64(),
    }
}

fn stops(v: &Value) -> Vec<String> {
    match v {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(|s| s.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    }
}

/// The JSON schema of the answer: `response_format`, or Anthropic's `output_config.format`.
fn format(f: &Value) -> Result<Option<Value>> {
    let schema = match f["type"].as_str() {
        None | Some("text") => return Ok(None),
        Some("json_object") => f.get("schema").cloned().unwrap_or_else(|| json!({"type": "object"})),
        Some("json_schema") => f.pointer("/json_schema/schema").or(f.get("schema")).cloned().ok_or_else(|| anyhow!("json_schema without a schema"))?,
        Some(t) => bail!("unsupported response format {t}"),
    };
    Ok(Some(schema))
}

/// The tools that an answer must call, as OpenAI's `tool_choice` or Anthropic's has it.
fn calls(c: &Value) -> Result<Calls> {
    Ok(match c.as_str().or(c["type"].as_str()) {
        None | Some("auto" | "none") => Calls::Free,
        Some("required" | "any") => Calls::Any,
        Some("function" | "tool") => Calls::One(c.pointer("/function/name").or(c.get("name")).and_then(Value::as_str).ok_or_else(|| anyhow!("tool_choice without a name"))?.into()),
        Some(t) => bail!("unsupported tool_choice {t}"),
    })
}

/// A number of a request in `range`.
fn within(b: &Value, key: &str, default: f64, range: std::ops::RangeInclusive<f64>) -> Result<f64> {
    let v = match &b[key] { Value::Null => default, v => v.as_f64().ok_or_else(|| anyhow!("{key} must be a number"))? };
    anyhow::ensure!(range.contains(&v), "{key} must be between {} and {}", range.start(), range.end());
    Ok(v)
}

/// What the request asks of the answer itself, but for its tools.
fn answer(api: Api, b: &Value, g: &mut Gen) -> Result<()> {
    g.calls = calls(&b["tool_choice"])?;
    if api == Api::Anthropic {
        g.format = format(if b["output_config"]["format"].is_object() { &b["output_config"]["format"] } else { &b["output_format"] })?;
        g.parallel = b["tool_choice"]["disable_parallel_tool_use"] != true;
        return Ok(());
    }
    g.format = format(&b["response_format"])?;
    g.parallel = b["parallel_tool_calls"] != false;
    g.penalty = Penalty { frequency: within(b, "frequency_penalty", 0.0, -2.0..=2.0)? as f32, presence: within(b, "presence_penalty", 0.0, -2.0..=2.0)? as f32 };
    g.logprobs = if b["logprobs"] == true { Some(within(b, "top_logprobs", 0.0, 0.0..=20.0)? as usize) } else { None };
    g.n = within(b, "n", 1.0, 1.0..=128.0)? as usize;
    Ok(())
}

pub fn parse(api: Api, b: &Value, m: &Model) -> Result<Gen> {
    let mut media = Vec::new();
    let mut messages = Vec::new();
    let mut tools: Vec<Value> = b["tools"].as_array().cloned().unwrap_or_default();
    let effort;
    match api {
        Api::OpenAi => {
            for msg in b["messages"].as_array().ok_or_else(|| anyhow!("messages missing"))? {
                let mut msg = msg.as_object().cloned().ok_or_else(|| anyhow!("bad message"))?;
                if let Some(c) = msg.get("content") {
                    let c = content(c, &mut media)?;
                    msg.insert("content".into(), c);
                }
                if let Some(Value::Array(calls)) = msg.get_mut("tool_calls") {
                    for c in calls {
                        if let Some(Value::String(a)) = c.pointer("/function/arguments") {
                            let a = serde_json::from_str::<Value>(a).unwrap_or_else(|_| json!({}));
                            c["function"]["arguments"] = a;
                        }
                    }
                }
                messages.push(Value::Object(msg));
            }
            let kw = &b["chat_template_kwargs"];
            effort = kw["reasoning_effort"].as_str().map(String::from)
                .or_else(|| (kw["enable_thinking"] == false).then(|| "off".into()))
                .or_else(|| b["reasoning_effort"].as_str().and_then(|e| m.effort_name(e)))
                .or_else(|| b["reasoning"]["effort"].as_str().and_then(|e| m.effort_name(e)));
        }
        Api::Anthropic => {
            let sys = text_of(&b["system"]);
            if !sys.is_empty() {
                messages.push(json!({"role": "system", "content": sys}));
            }
            for msg in b["messages"].as_array().ok_or_else(|| anyhow!("messages missing"))? {
                let role = msg["role"].as_str().unwrap_or("user");
                let Some(blocks) = msg["content"].as_array() else {
                    messages.push(json!({"role": role, "content": msg["content"]}));
                    continue;
                };
                let (mut parts, mut think, mut calls) = (Vec::new(), String::new(), Vec::new());
                for bl in blocks {
                    match bl["type"].as_str().unwrap_or("") {
                        "tool_result" => {
                            let c = &bl["content"];
                            let c = if c.is_array() { content(&Value::from(c.as_array().unwrap().iter().filter(|p| p["type"] != "tool_reference").cloned().collect::<Vec<_>>()), &mut media)? } else { c.clone() };
                            messages.push(json!({"role": "tool", "tool_call_id": bl["tool_use_id"], "content": c}));
                        }
                        "thinking" => think += bl["thinking"].as_str().unwrap_or(""),
                        "redacted_thinking" => {}
                        "tool_use" => calls.push(json!({"id": bl["id"], "type": "function", "function": {"name": bl["name"], "arguments": bl["input"]}})),
                        _ => parts.push(bl.clone()),
                    }
                }
                if parts.is_empty() && think.is_empty() && calls.is_empty() {
                    continue;
                }
                let mut o = Map::new();
                o.insert("role".into(), role.into());
                o.insert("content".into(), content(&Value::from(parts), &mut media)?);
                if !think.is_empty() {
                    o.insert("reasoning_content".into(), think.into());
                }
                if !calls.is_empty() {
                    o.insert("tool_calls".into(), calls.into());
                }
                messages.push(Value::Object(o));
            }
            tools = tools
                .iter()
                .filter(|t| t["name"].is_string() && t.get("input_schema").is_some())
                .map(|t| json!({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}))
                .collect();
            let th = &b["thinking"];
            effort = match th["type"].as_str() {
                Some("disabled") => Some("off".into()),
                Some("enabled") => Some(match th["budget_tokens"].as_u64().unwrap_or(0) {
                    0..=4096 => "low",
                    4097..=16384 => "high",
                    _ => "xhigh",
                }.into()),
                _ => b["output_config"]["effort"].as_str().and_then(|e| m.effort_name(e)),
            };
        }
    }
    if b["tool_choice"] == "none" || b["tool_choice"]["type"] == "none" {
        tools.clear();
    }
    let max_tokens = b["max_completion_tokens"].as_u64().or(b["max_tokens"].as_u64()).map(|v| v as usize);
    let stop = stops(if api == Api::OpenAi { &b["stop"] } else { &b["stop_sequences"] });
    let mut g = Gen { messages, tools, media, effort, max_tokens, sampling: sampling(b, m.sampling), stop, ..Gen::default() };
    answer(api, b, &mut g)?;
    Ok(g)
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn rand_id() -> String {
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("{:024x}", n ^ (n >> 17).wrapping_mul(0x9E3779B97F4A7C15))
}

/// OpenAI's form of tokens' probabilities.
fn logprobs(probs: &[Prob]) -> Value {
    let one = |t: &[u8], p: f32| json!({"token": String::from_utf8_lossy(t), "logprob": p, "bytes": t});
    let all: Vec<Value> = probs.iter().map(|p| {
        let mut v = one(&p.token, p.logprob);
        v["top_logprobs"] = p.top.iter().map(|(t, p)| one(t, *p)).collect();
        v
    }).collect();
    json!({"content": all, "refusal": null})
}

/// One of a response's answers so far.
#[derive(Default)]
struct Answer {
    think: String,
    text: String,
    probs: Vec<Prob>,
    calls: Vec<(String, String, Value)>,
    done: Option<Done>,
}

fn oa_finish(f: &Finish) -> &'static str {
    match f {
        Finish::Stop | Finish::StopSeq(_) | Finish::Gone => "stop",
        Finish::Length => "length",
        Finish::Tools => "tool_calls",
    }
}

/// Collects (non-stream) or streams (SSE, chunked) one response.
pub struct Out {
    api: Api,
    model: String,
    id: String,
    created: u64,
    w: Option<Box<dyn Write + Send>>,
    usage_chunk: bool,
    prompt: usize,
    cached: usize,
    answers: Vec<Answer>,
    /// The one that ended last.
    last: usize,
    /// The answers have probabilities.
    probs: bool,
    /// Anthropic stream: the open block (index, kind)
    block: Option<(usize, &'static str)>,
    blocks: usize,
}

impl Out {
    pub fn new(api: Api, model: &str, w: Option<Box<dyn Write + Send>>, b: &Value) -> Self {
        let id = if api == Api::OpenAi { format!("chatcmpl-{}", rand_id()) } else { format!("msg_{}", rand_id()) };
        let usage_chunk = b["stream_options"]["include_usage"] == true;
        let answers = if api == Api::OpenAi { b["n"].as_u64().unwrap_or(1).clamp(1, 128) } else { 1 };
        Self {
            api, model: model.into(), id, created: now(), w, usage_chunk, prompt: 0, cached: 0, answers: (0..answers).map(|_| Answer::default()).collect(),
            probs: api == Api::OpenAi && b["logprobs"] == true, last: 0, block: None, blocks: 0,
        }
    }

    fn send(&mut self, event: Option<&str>, data: &Value) -> bool {
        let Some(w) = self.w.as_mut() else { return true };
        let s = match event {
            Some(e) => format!("event: {e}\ndata: {data}\n\n"),
            None => format!("data: {data}\n\n"),
        };
        chunk(w, s.as_bytes()).is_ok()
    }

    pub fn ping(&mut self) -> bool {
        self.w.as_mut().is_none_or(ping)
    }

    fn oa_chunk(&mut self, i: usize, delta: Value, probs: &[Prob], finish: Value) -> bool {
        let mut d = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
            "choices": [{"index": i, "delta": delta, "finish_reason": finish}]});
        if !probs.is_empty() {
            d["choices"][0]["logprobs"] = logprobs(probs);
        }
        self.send(None, &d)
    }

    /// Anthropic stream: makes `kind` the open block (closing another), returns its index.
    fn open(&mut self, kind: &'static str, start: Value) -> (bool, usize) {
        if let Some((i, k)) = self.block {
            if k == kind && kind != "tool_use" {
                return (true, i);
            }
            if !self.send(Some("content_block_stop"), &json!({"type": "content_block_stop", "index": i})) {
                return (false, i);
            }
        }
        let i = self.blocks;
        self.blocks += 1;
        self.block = Some((i, kind));
        (self.send(Some("content_block_start"), &json!({"type": "content_block_start", "index": i, "content_block": start})), i)
    }

    /// An event of answer `a`; false: the client is gone.
    pub fn ev(&mut self, a: usize, ev: Ev) -> bool {
        let streaming = self.w.is_some();
        match ev {
            Ev::Wait | Ev::Progress(..) => self.ping(),
            Ev::Start { prompt, cached } => {
                (self.prompt, self.cached) = (prompt, cached);
                if !streaming {
                    return true;
                }
                match self.api {
                    Api::OpenAi => self.oa_chunk(a, json!({"role": "assistant", "content": null}), &[], Value::Null),
                    Api::Anthropic => {
                        let m = json!({"type": "message_start", "message": {"id": self.id, "type": "message", "role": "assistant", "model": self.model,
                            "content": [], "stop_reason": null, "stop_sequence": null,
                            "usage": {"input_tokens": prompt - cached, "cache_read_input_tokens": cached, "output_tokens": 0}}});
                        self.send(Some("message_start"), &m)
                    }
                }
            }
            Ev::Think(s) => {
                if !streaming {
                    self.answers[a].think += &s;
                    return true;
                }
                match self.api {
                    Api::OpenAi => self.oa_chunk(a, json!({"reasoning_content": s}), &[], Value::Null),
                    Api::Anthropic => {
                        let (ok, i) = self.open("thinking", json!({"type": "thinking", "thinking": "", "signature": ""}));
                        ok && self.send(Some("content_block_delta"), &json!({"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": s}}))
                    }
                }
            }
            Ev::Text(s, probs) => {
                if !streaming {
                    self.answers[a].text += &s;
                    self.answers[a].probs.extend(probs);
                    return true;
                }
                match self.api {
                    Api::OpenAi => self.oa_chunk(a, json!({"content": s}), &probs, Value::Null),
                    Api::Anthropic => {
                        let (ok, i) = self.open("text", json!({"type": "text", "text": ""}));
                        ok && self.send(Some("content_block_delta"), &json!({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": s}}))
                    }
                }
            }
            Ev::Tool { name, args } => {
                let id = if self.api == Api::OpenAi { format!("call_{}", rand_id()) } else { format!("toolu_{}", rand_id()) };
                let n = self.answers[a].calls.len();
                self.answers[a].calls.push((id.clone(), name.clone(), args.clone()));
                if !streaming {
                    return true;
                }
                match self.api {
                    Api::OpenAi => self.oa_chunk(a, json!({"tool_calls": [{"index": n, "id": id, "type": "function", "function": {"name": name, "arguments": args.to_string()}}]}), &[], Value::Null),
                    Api::Anthropic => {
                        let (ok, i) = self.open("tool_use", json!({"type": "tool_use", "id": id, "name": name, "input": {}}));
                        ok && self.send(Some("content_block_delta"), &json!({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": args.to_string()}}))
                    }
                }
            }
        }
    }

    /// Ends answer `a`. If that was the last one: what all of them took, for `finish`.
    pub fn end(&mut self, a: usize, d: Done) -> Option<Done> {
        let reason = oa_finish(&d.finish);
        self.answers[a].done = Some(d);
        self.last = a;
        if self.answers.iter().any(|a| a.done.is_none()) {
            if self.w.is_some() {
                self.oa_chunk(a, json!({}), &[], reason.into());
            }
            return None;
        }
        let done = || self.answers.iter().flat_map(|a| &a.done).map(|d| &d.n);
        let mut n = *done().next()?;
        for o in done().skip(1) {
            n.read += o.read;
            n.generated += o.generated;
            n.drafted += o.drafted;
            n.accepted += o.accepted;
            (n.prompt_ms, n.gen_ms, n.first) = (n.prompt_ms + o.prompt_ms, n.gen_ms.max(o.gen_ms), n.first.min(o.first).or(n.first));
        }
        Some(Done { finish: self.answers[a].done.as_ref()?.finish.clone(), n })
    }

    /// Ends the response: the JSON body (non-stream), or the closing SSE events.
    pub fn finish(mut self, d: &Done) -> Option<Value> {
        let n = &d.n;
        let n_gen = n.generated;
        let timings = json!({"cache_n": n.cached, "prompt_n": n.prompt - n.cached, "prompt_ms": n.prompt_ms, "predicted_n": n_gen, "predicted_ms": n.gen_ms,
            "prompt_per_second": (n.prompt - n.cached) as f64 * 1e3 / n.prompt_ms.max(1.0), "predicted_per_second": n_gen as f64 * 1e3 / n.gen_ms.max(1e-9)});
        let (an_finish, stop_seq) = match &d.finish {
            Finish::Stop | Finish::Gone => ("end_turn", Value::Null),
            Finish::Length => ("max_tokens", Value::Null),
            Finish::Tools => ("tool_use", Value::Null),
            Finish::StopSeq(s) => ("stop_sequence", Value::from(s.as_str())),
        };
        let oa_usage = json!({"prompt_tokens": n.prompt, "completion_tokens": n_gen, "total_tokens": n.prompt + n_gen, "prompt_tokens_details": {"cached_tokens": n.cached}});
        let an_usage = json!({"input_tokens": n.prompt - n.cached, "cache_read_input_tokens": n.cached, "cache_creation_input_tokens": 0, "output_tokens": n_gen});
        if self.w.is_some() {
            match self.api {
                Api::OpenAi => {
                    let mut c = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
                        "choices": [{"index": self.last, "delta": {}, "finish_reason": oa_finish(&d.finish)}], "timings": timings});
                    if !self.usage_chunk {
                        c["usage"] = oa_usage.clone();
                    }
                    self.send(None, &c);
                    if self.usage_chunk {
                        let u = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model, "choices": [], "usage": oa_usage});
                        self.send(None, &u);
                    }
                    if let Some(w) = self.w.as_mut() {
                        let _ = chunk(w, b"data: [DONE]\n\n");
                    }
                }
                Api::Anthropic => {
                    if let Some((i, _)) = self.block {
                        self.send(Some("content_block_stop"), &json!({"type": "content_block_stop", "index": i}));
                    }
                    self.send(Some("message_delta"), &json!({"type": "message_delta", "delta": {"stop_reason": an_finish, "stop_sequence": stop_seq}, "usage": an_usage}));
                    self.send(Some("message_stop"), &json!({"type": "message_stop"}));
                }
            }
            if let Some(w) = self.w.as_mut() {
                let _ = w.write_all(b"0\r\n\r\n").and_then(|_| w.flush());
            }
            return None;
        }
        Some(match self.api {
            Api::OpenAi => {
                let choices: Vec<Value> = self.answers.iter().enumerate().map(|(i, a)| {
                let mut msg = json!({"role": "assistant", "content": if a.text.is_empty() && !a.calls.is_empty() { Value::Null } else { Value::from(a.text.clone()) }});
                if !a.think.is_empty() {
                    msg["reasoning_content"] = a.think.clone().into();
                }
                if !a.calls.is_empty() {
                    msg["tool_calls"] = a.calls.iter().map(|(id, n, a)| json!({"id": id, "type": "function", "function": {"name": n, "arguments": a.to_string()}})).collect();
                }
                let mut c = json!({"index": i, "message": msg, "finish_reason": a.done.as_ref().map(|d| oa_finish(&d.finish))});
                if self.probs {
                    c["logprobs"] = logprobs(&a.probs);
                }
                c
                }).collect();
                json!({"id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
                    "choices": choices, "usage": oa_usage, "timings": timings})
            }
            Api::Anthropic => {
                let (mut c, all) = (Vec::new(), &self.answers[0]);
                if !all.think.is_empty() {
                    c.push(json!({"type": "thinking", "thinking": all.think, "signature": ""}));
                }
                if !all.text.is_empty() {
                    c.push(json!({"type": "text", "text": all.text}));
                }
                for (id, n, a) in &all.calls {
                    c.push(json!({"type": "tool_use", "id": id, "name": n, "input": a}));
                }
                json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": c,
                    "stop_reason": an_finish, "stop_sequence": stop_seq, "usage": an_usage})
            }
        })
    }

    /// An error after the stream started.
    pub fn fail(mut self, msg: &str) {
        let e = match self.api {
            _ if msg.starts_with(TOO_LONG) => error_body(self.api, msg),
            Api::OpenAi => json!({"error": {"message": msg, "type": "server_error"}}),
            Api::Anthropic => json!({"type": "error", "error": {"type": "api_error", "message": msg}}),
        };
        self.send(if self.api == Api::Anthropic { Some("error") } else { None }, &e);
        if let Some(w) = self.w.as_mut() {
            let _ = w.write_all(b"0\r\n\r\n").and_then(|_| w.flush());
        }
    }
}

/// A sign of life for a stream; false: the client is gone.
pub fn ping(w: &mut Box<dyn Write + Send>) -> bool {
    chunk(w, b": keep-alive\n\n").is_ok()
}

/// One HTTP chunk (chunked transfer encoding), flushed.
pub fn chunk(w: &mut Box<dyn Write + Send>, b: &[u8]) -> std::io::Result<()> {
    write!(w, "{:x}\r\n", b.len())?;
    w.write_all(b)?;
    w.write_all(b"\r\n")?;
    w.flush()
}

pub fn error_body(api: Api, msg: &str) -> Value {
    match api {
        Api::OpenAi => {
            let code = if msg.starts_with(TOO_LONG) { json!("context_length_exceeded") } else { json!(400) };
            json!({"error": {"message": msg, "type": "invalid_request_error", "code": code}})
        }
        Api::Anthropic => json!({"type": "error", "error": {"type": "invalid_request_error", "message": msg}}),
    }
}
