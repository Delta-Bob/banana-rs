//! What Mistral's own tokenizer (mistral-common, v15) does to messages and the chat template of NemoChonk's GGUFs does not.

use serde_json::{Value, json};

/// A turn is a run of messages of one role. A user's that is text and then one image gets the image first, and an assistant's
/// without reasoning loses the spaces at its end.
pub(super) fn normalize(messages: &mut [Value]) {
    for turn in messages.chunk_by_mut(|a, b| a["role"] == b["role"]) {
        match turn[0]["role"].as_str() {
            Some("user") => image_first(turn),
            Some("assistant") => trim_end(turn),
            _ => {}
        }
    }
}

fn is_text(part: &Value) -> bool {
    part["type"] == "text"
}

fn image_first(turn: &mut [Value]) {
    let parts = || turn.iter().filter_map(|m| m["content"].as_array()).flatten();
    let last = turn.iter().rev().find(|m| !matches!(&m["content"], Value::Null) && m["content"] != "" && m["content"] != json!([]));
    let ends = last.and_then(|m| m["content"].as_array()?.iter().rfind(|p| !is_text(p) || p["text"] != "")).is_some_and(|p| p["type"] == "image");
    if !ends || parts().filter(|p| !is_text(p)).count() != 1 {
        return;
    }
    let image = turn.iter_mut().filter_map(|m| m["content"].as_array_mut()).find_map(|c| Some(c.remove(c.iter().position(|p| !is_text(p))?)));
    let first = &mut turn[0]["content"];
    let mut content = vec![image.unwrap()];
    match first.take() {
        Value::Array(rest) => content.extend(rest),
        Value::String(s) => content.push(json!({"type": "text", "text": s})),
        _ => {}
    }
    *first = content.into();
}

fn trim_end(turn: &mut [Value]) {
    if turn.iter().any(|m| m["reasoning_content"].as_str().is_some_and(|r| !r.is_empty()) || m["content"].as_array().is_some_and(|c| !c.iter().all(is_text))) {
        return;
    }
    let texts = turn.iter_mut().flat_map(|m| match &mut m["content"] {
        Value::Array(parts) => parts.iter_mut().map(|p| &mut p["text"]).collect(),
        text => vec![text],
    });
    if let Some(Value::String(s)) = texts.filter(|t| t.as_str().is_some_and(|s| !s.is_empty())).last() {
        s.truncate(s.trim_end_matches(' ').len());
    }
}

#[test]
fn turns_are_as_mistral_common_has_them() {
    let (text, image) = (|s: &str| json!({"type": "text", "text": s}), json!({"type": "image"}));
    let user = |c: Value| json!({"role": "user", "content": c});
    let check = |mut messages: Vec<Value>, want: Vec<Value>| {
        normalize(&mut messages);
        assert_eq!(messages, want);
    };
    check(vec![user(json!([text("a"), text("b"), image]))], vec![user(json!([image, text("a"), text("b")]))]);
    check(vec![user("a".into()), user(json!([image]))], vec![user(json!([image, text("a")])), user(json!([]))]);
    for same in [json!([image]), json!([image, text("a")]), json!([text("a"), image, text("b")]), json!([text("a"), image, image])] {
        check(vec![user(same.clone())], vec![user(same)]);
    }
    check(vec![user(json!([text("a"), image])), user("b".into())], vec![user(json!([text("a"), image])), user("b".into())]);
    let answer = |s: &str, think: &str| json!({"role": "assistant", "content": s, "reasoning_content": think});
    check(vec![answer("a \n  ", "")], vec![answer("a \n", "")]);
    check(vec![answer("a  ", "hm")], vec![answer("a  ", "hm")]);
}
