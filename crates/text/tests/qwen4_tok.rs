//! The Qwen4 GGUF tokenizer against llama.cpp's (`ref/qwen4_tok_cases.py`). Needs `QWEN4_GGUF` and
//! `QWEN4_TOK_CASES`; skipped otherwise.

#[test]
fn matches_llama_cpp() {
    let (Ok(path), Ok(cases)) = (std::env::var("QWEN4_GGUF"), std::env::var("QWEN4_TOK_CASES")) else {
        eprintln!("QWEN4_GGUF / QWEN4_TOK_CASES not set, skipping");
        return;
    };
    let g = model::gguf::Gguf::open(path).unwrap();
    let tok = text::Tokenizer::from_gguf(&g).unwrap();
    let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(cases).unwrap()).unwrap();
    let mut bad = 0;
    for c in &cases {
        let t = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = tok.encode(t, true);
        if got != want {
            bad += 1;
            let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            eprintln!("mismatch at token {i} of {:?}...\n  got  {:?}\n  want {:?}", &t[..t.len().min(60)], &got[i..got.len().min(i + 8)], &want[i..want.len().min(i + 8)]);
        }
        assert_eq!(tok.decode(&want), t, "decode");
    }
    assert_eq!(bad, 0, "{bad} of {} cases differ", cases.len());
}
