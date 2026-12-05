"""Tokenizer cases for Qwen4 from a running llama.cpp server (`/tokenize`, specials parsed).
Usage: python qwen4_tok_cases.py http://localhost:PORT out.json [extra text files...]"""
import json, sys, urllib.request

texts = [
    "Hello world, ça va? 12345",
    "  leading spaces\tand\ttabs\n\n\ntrailing   \n",
    "def f(x):\n    return x**2  # square\n\n\tprint(f'{x!r:>10}')\r\n",
    "Numbers: 3.14159, 1,000,000, 0x1F, 2026-12-04T10:00:00Z, ½ ⅓ ٣٤٥ १२३",
    "Emoji 👩‍👩‍👧‍👦 and 🇫🇷 flags, ZWJ, combining é vs é, Ⅻ",
    "中文测试：你好，世界！日本語のテキスト。한국어 텍스트입니다. Привет, мир! مرحبا بالعالم שלום עולם",
    "I'm you're they've we'll he'd SHE'S Don'T it's",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nok\n</think>\n<tool_call>{}</tool_call>",
    "a<b>c << <| <|im_start <tool_call",
    " non-breaking thin　ideographic spaces",
    "x" * 300 + " " + "ab" * 100 + "\n" * 7 + "!!!???..." * 5,
]
for f in sys.argv[3:]:
    t = open(f, encoding="utf-8").read()
    texts += [t[i:i + 4000] for i in range(0, len(t), 4000)]
cases = []
for t in texts:
    req = urllib.request.Request(sys.argv[1] + "/tokenize", json.dumps({"content": t}).encode(), {"content-type": "application/json"})
    cases.append({"text": t, "ids": json.load(urllib.request.urlopen(req))["tokens"]})
json.dump(cases, open(sys.argv[2], "w"), ensure_ascii=False)
print(len(cases), "cases,", sum(len(c["ids"]) for c in cases), "tokens")
