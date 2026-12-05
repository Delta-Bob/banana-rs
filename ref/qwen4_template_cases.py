"""Chat-template cases for Qwen4 from a running llama.cpp server (`/apply-template`).
Usage: python qwen4_template_cases.py http://localhost:PORT out.json"""
import json, sys, urllib.request

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
convs = [
    {"messages": [{"role": "user", "content": "Hi"}]},
    {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "2+2?"}]},
    {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
                  {"role": "user", "content": "Tell me a joke."}]},
    {"messages": [{"role": "user", "content": "Hi"},
                  {"role": "assistant", "content": "Hello!", "reasoning_content": "The user greets me."},
                  {"role": "user", "content": "Bye"}]},
    {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": tools},
    {"messages": [{"role": "user", "content": "Weather in Paris?"},
                  {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                   "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                  {"role": "tool", "tool_call_id": "c1", "content": "18C, cloudy"}], "tools": tools},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}]}]},
]
out = []
for c in convs:
    req = urllib.request.Request(sys.argv[1] + "/apply-template", json.dumps(c).encode(), {"content-type": "application/json"})
    out.append({"request": c, "prompt": json.load(urllib.request.urlopen(req))["prompt"]})
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
for o in out:
    print(repr(o["prompt"][-160:]))
