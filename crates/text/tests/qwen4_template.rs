//! The Qwen4 GGUF chat template against llama.cpp's rendering (`ref/qwen4_template_cases.py`). Needs
//! `QWEN4_GGUF` and `QWEN4_TPL_CASES`; skipped otherwise.

#[test]
fn matches_llama_cpp() {
    let (Ok(path), Ok(cases)) = (std::env::var("QWEN4_GGUF"), std::env::var("QWEN4_TPL_CASES")) else {
        eprintln!("QWEN4_GGUF / QWEN4_TPL_CASES not set, skipping");
        return;
    };
    let g = model::gguf::Gguf::open(path).unwrap();
    let tpl = text::ChatTemplate::from_source(g.str("tokenizer.chat_template").unwrap()).unwrap();
    let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(cases).unwrap()).unwrap();
    for c in &cases {
        let mut ctx = c["request"].clone();
        // llama.cpp hands tool-call arguments to the template as objects
        for m in ctx["messages"].as_array_mut().unwrap() {
            for tc in m["tool_calls"].as_array_mut().into_iter().flatten() {
                let a = &mut tc["function"]["arguments"];
                if let Some(s) = a.as_str() {
                    *a = serde_json::from_str(s).unwrap();
                }
            }
        }
        ctx["add_generation_prompt"] = true.into();
        let got = tpl.render(&ctx).unwrap();
        assert_eq!(got, c["prompt"].as_str().unwrap(), "case {}", c["request"]);
    }
}
