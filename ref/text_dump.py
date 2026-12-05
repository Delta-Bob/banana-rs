"""M2: tokenizer and chat-template cases from the HF tokenizer, for the Rust text crate's tests.

Writes ref/dumps/text_cases.json: encodings of assorted strings, and rendered + tokenized chat templates.
"""

import json
import os

from transformers import AutoTokenizer

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Inkling-2-Mini")
tok = AutoTokenizer.from_pretrained(DIR)

STRINGS = [
    "The capital of France is",
    "Hello, world! It's 2026 and we've got 1234567 tokens.",
    "  leading spaces\n\n\ttabs and\r\nCRLF   trailing   ",
    "fn main() {\n    println!(\"{}\", x.iter().map(|v| v * 2).sum::<i32>());\n}\n",
    "Ünïcödé — “quotes”, 日本語のテキスト, 한국어, emoji 🎉🦀 and Ω≈ç√∫",
    "I'LL DO IT. You'D think so. they're 'quoted' words",
    "special tokens in text: <|message_user|> and <|end_message|><|content_text|>",
    "a" * 300 + " " + "xyz" * 50,
    "      \n      \n",
    "x y z",
]

CHATS = [
    dict(messages=[{"role": "user", "content": "Hi!"}]),
    dict(messages=[{"role": "user", "content": "Hi!"}], reasoning_effort=0.0),
    dict(messages=[{"role": "user", "content": "Hi!"}], reasoning_effort="medium"),
    dict(messages=[{"role": "user", "content": "Hi!"}], reasoning_effort=0.5),
    dict(
        messages=[
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Simple sum."},
            {"role": "user", "content": [{"type": "text", "text": "And 3+3?"}, {"type": "image"}]},
        ],
        reasoning_effort="high",
    ),
    dict(
        messages=[
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "units": "c", "days": 3, "detail": {"z": 1.5, "a": [1, "two", None, True]}}}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21}"},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather — in °C",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1}}, "required": ["city"]},
                },
            }
        ],
    ),
]

out = {"encode": [], "chat": []}
for s in STRINGS:
    out["encode"].append({"text": s, "ids": tok(s, add_special_tokens=False).input_ids})
for c in CHATS:
    text = tok.apply_chat_template(c["messages"], tools=c.get("tools"), tokenize=False, **({"reasoning_effort": c["reasoning_effort"]} if "reasoning_effort" in c else {}))
    out["chat"].append({"ctx": c, "text": text, "ids": tok(text, add_special_tokens=False).input_ids})
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dumps", "text_cases.json")
json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
print("wrote", path, len(out["encode"]), len(out["chat"]))
for c in out["chat"]:
    print(repr(c["text"][:400]))
