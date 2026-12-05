//! Tokenizer and chat template against the HF tokenizer (`ref/text_dump.py`), plus the token ids of the
//! M0 dumps. Skips when the model directory or the dump is missing.

use std::path::{Path, PathBuf};

use text::{ChatTemplate, Tokenizer};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load() -> Option<(Tokenizer, ChatTemplate, serde_json::Value)> {
    let dir = root().join("models/Inkling-2-Mini");
    let cases = root().join("ref/dumps/text_cases.json");
    if !dir.exists() || !cases.exists() {
        eprintln!("skipping: model or ref/dumps/text_cases.json missing");
        return None;
    }
    let cases = serde_json::from_str(&std::fs::read_to_string(cases).unwrap()).unwrap();
    Some((Tokenizer::load(&dir).unwrap(), ChatTemplate::load(&dir).unwrap(), cases))
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

#[test]
fn encode_matches_hf() {
    let Some((tok, _, cases)) = load() else { return };
    for c in cases["encode"].as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let want = ids(&c["ids"]);
        assert_eq!(tok.encode(text, true), want, "encoding {text:?}");
        assert_eq!(tok.decode(&want), text, "decoding {text:?}");
    }
}

#[test]
fn chat_template_matches_hf() {
    let Some((tok, tpl, cases)) = load() else { return };
    for c in cases["chat"].as_array().unwrap() {
        let got = tpl.render(&c["ctx"]).unwrap();
        assert_eq!(got, c["text"].as_str().unwrap(), "rendering {}", c["ctx"]);
        assert_eq!(tok.encode(&got, true), ids(&c["ids"]));
    }
}
