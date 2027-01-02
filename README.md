# banana-rs
super fast Qwen4 35B A3B, Muse Glimmer 1.5 30B and NemoChonk Nano 95B A7B on RDNA4 (RX 9070 / 9070 XT). rust + vulkan.

- built for rdna4 only, so the kernels don't compromise
- speculative decoding (mtp for qwen4 and nemochonk, dflash-2 for muse)
- `--ablate` removes refusals without touching the weights

## Speeds
| model | banana decode | banana prefill | llama.cpp decode | llama.cpp prefill | strata decode | strata prefill |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen4 35B A3B UD-Q4_K_M` | 178 tok/s | 4,886 tok/s | 50 tok/s | 974 tok/s | 115 tok/s | 2,832 tok/s |
| `Muse Glimmer 1.5 30B INT4-Q4_K` | 145 tok/s | 1,998 tok/s | 19 tok/s | 597 tok/s | does not fit* | does not fit* |
| `NemoChonk Nano 95B A7B IQ2_S` | 157 tok/s | 3,882 tok/s | not measured | not measured | not measured | not measured |

speeds are the median across the whole context range (8k to 262k), for questions about code. banana's are from january 2027, with answers of up to 1,500 tokens at the default sampling, qwen4's with `--ngram-ram`; llama.cpp's and strata's are from december 2026, with answers of 400 tokens, so they compare only roughly.

\* out of gpu memory at 262k context unless part of the model runs on the cpu.

## Requirements
- an RDNA4 gpu (see below)
- linux with a vulkan radv driver
- `glslangValidator` for the shaders (only to build)
- `ffmpeg` with `ffprobe`, only for videos
- free disk space for model
- 32 GB of system ram for nemochonk, about 22 GB of it free: most of its experts are kept there, the most used in vram. with less it still runs, but reads from disk all the time

### Which gpus
| gpu | vram | status |
|---|---:|---|
| RX 9070 | 16 GB | tested, all the speeds above are from it |
| RX 9070 XT | 16 GB | untested, should work: same chip with more cores |
| Radeon AI PRO R9700 | 32 GB | untested, should work: same chip as the 9070 XT with twice the vram |
| RX 9060 XT 16 GB | 16 GB | untested, may work but slower: half the cores and memory bandwidth of the 9070 XT |
| RX 9060, 9060 XT 8 GB | 8 GB | not supported, too little vram |

if you run it on an untested one, open an issue with how it went.

## Download
a prebuilt linux x86-64 binary is on the [releases page](https://github.com/Delta-Bob/banana-rs/releases/latest). it needs a cpu with avx2 and glibc 2.34 or newer.

## Build
```bash
cargo build --release
```

## How to run
```bash
# creates a server at 127.0.0.1:8080 with a context pool of 262,144 tokens at q4_r kv quantisation.
./target/release/banana serve -m unsloth:UD-Q4_K_M
# same for muse
./target/release/banana serve -m muse:Q4_K
```

in a terminal it shows a line for each finished request, and below the heading what is running now:
```
19:58:21  #12    tools      105k    330    825    612     84     7.7s       -    0.4s    7.3s
19:59:40  #3     done      99.2k  98.0k   1529   1.2k     79    1m22s    3.1s   1m04s   15.2s
time      req    state   context    new  tok/s  wrote  tok/s    total    wait    read   write
          #13    writing    104k                  312     78
          #14    reading   98.0k  96.0k   1500  63% read
1 writing, 1 reading, 78 tok/s, context pool 166k of 1.05M (15% full, past 45% in system RAM)
```
- `context` is all the tokens of the conversation, `new` those of the prompt that were not in the cache, and how fast it read them. `wrote` is the answer, and its speed
- `state` is how it ended: `done`, `tools` (it called some), `cut` (at its token limit), `gone` (the client left) or `error`
- `total` is the time it took: waiting for its turn, reading the prompt and writing
- `past 45% in system RAM`: when the pool is fuller than that, vram has no more room, and the rest goes to system ram. that costs a little speed

## Metrics
`GET /metrics` has the same as JSON, for monitors. it never waits for the gpu, so ask as often as you like: it is updated about every 250 ms, or after the step that is running, but not while a model loads.

```json
{
  "started": 1767139200000, "now_ms": 84210, "model": "muse:Q4_K",
  "context": {"used": 166000, "vram": 471860, "size": 1048576, "max_len": 1048576},
  "queued": 0,
  "active": [{"id": 13, "state": "writing", "arrived_ms": 79800, "first_token_ms": 80310, "prompt": 103880, "cached": 103550, "read": 330,
    "generated": 312, "drafted": 610, "accepted": 254, "read_ms": 400, "write_ms": 3900}],
  "ended": [{"id": 12, "state": "tools", "ended_ms": 79100, "...": "as above"}],
  "total": {"finished": 12, "errors": 0, "prompt": 951000, "cached": 902000, "read": 49000, "generated": 7300, "drafted": 14100, "accepted": 5900}
}
```
- `started` is when the server did, in unix ms. every `_ms` that is a moment counts from there, and `now_ms` is when all of this was so
- `total` only grows, and has the running requests in it: for a speed, divide how much it grew by how much `now_ms` did
- `id` is the number in the log. `queued` requests have none yet
- `state` in `active` is `reading`, `writing` or `waiting` (`why` says for what). `ended` has the last 64 requests, with the states of the log. an `error` has no counts
- `read` are the prompt tokens that were not `cached`, so far. a paused request may read some again
- `read_ms` and `write_ms` are how long it has been doing that, `first_token_ms` is null until there is one
- `drafted` and `accepted` are tokens of speculative decoding: guessed, and right
- `context` is the pool: tokens in it, how many vram has room for, its size, and the most one conversation can have. null until a model is loaded, like `model`

## Other cli options:

| flag | default | what it does |
|---|---|---|
| `-m, --model <model>` | first supported model in hf cache | a name from `banana models` (downloaded if missing) |
| `-c, --ctx-size <n>` | `262144` | the context pool in tokens: what all conversations share, and the only thing that sizes the kv cache |
| `--max-len <n>` | trained length | the most tokens one conversation can have: 1048576, for all models. never more than `-c`; longer prompts are rejected |
| `--max-len-override` | off | lets `--max-len` go past the trained length, where answers are untested |
| `--parallel <n>` | `16` | the most requests at the same time, if they fit in memory. 16 is the maximum. see [several agents](#several-agents-at-once) |
| `--kv <format>` | `q4r` | KV cache format: `f16`, `q4r` or `q2r` (half the size of `q4r`) |
| `--host <host>` | `127.0.0.1` | address to listen on |
| `--port <port>` | `8080` | port |
| `--spec-off` | off | turns off speculative decoding |
| `--vision-off` | off | no image or video input: the mmproj is neither downloaded nor loaded |
| `--ablate` | off | removes refusals |

`banana models` lists the models banana runs and which are downloaded.

## Models
- `unsloth:UD-Q4_K_M` - qwen4-35b-a3b, unsloth's 4-bit
- `muse:Q4_K` - muse-glimmer-1.5-30b, meta's 4-bit
- `nemochonk:IQ2_S` - nemochonk-nano-95b-a7b (mistral 5 nano, preview), GSQ-RCO 2-bit

all of them do chat, reasoning, tools and images over openai/anthropic apis. qwen4 and muse do videos, too.

### What a request can ask for
the same for every model:

| openai | anthropic | what it does |
|---|---|---|
| `response_format` (`json_schema`, `json_object`) | `output_config.format` | the answer is json that follows the schema, always: other tokens can't be picked |
| `tool_choice`: `required`, or a tool | `any`, or a `tool` | it has to call a tool, or that one. the arguments follow the tool's schema |
| `parallel_tool_calls: false` | `disable_parallel_tool_use` | at most one call |
| `frequency_penalty`, `presence_penalty` | | -2 to 2 |
| `logprobs`, `top_logprobs` | | the probability of each token of the answer, and of up to 20 others |
| `n` | | several answers to one prompt, up to 128 |

the model can still think first, whatever the answer has to look like. a tool call that is malformed or cut off comes as text.

## Several agents at once
send muse as many requests as you like: it decodes them together as long as they fit in the context pool (`-c`) and in memory, the others wait. if the pool runs full, the newest one pauses until there is room, and the oldest always goes on. what conversations have in common is read and stored once.

any one conversation can grow to `--max-len` of the pool: by default the 1,048,576 tokens muse was trained for, or all of `-c` if that is less.

qwen4 and nemochonk work on several requests, too, but not together: they take turns of a second or more. so a short one doesn't wait for a long one to end, but all of them together aren't faster than one after the other. each can have all of `-c`. the conversations that wait are kept in system ram (up to 2 GiB for nemochonk, 5 for qwen4), and so are older ones if there is room, so they aren't read again. a new question about the same long prompt, or a chat with the same system prompt, goes back to a saved place and reads on from there. a request whose conversation doesn't fit there waits for the others to end.

each conversation needs ~150 MB of its own at a cap of 262k, ~230 MB at 1M, in system ram when vram is full: that costs a little speed, but none has to wait for it. the `conversations at once` line at the start says how many fit. with too little vram free, one agent alone gets slower, too.

```bash
# a pool of 1M: one conversation up to 1M, or several that share it. needs 32 GB of ram, as that does not fit in 16 GB of vram
./target/release/banana serve -m muse:Q4_K -c 1048576
# one conversation up to 512k at a time, the others wait
./target/release/banana serve -m muse:Q4_K -c 524288 --parallel 1
```

| decode, all together | 4 agents busy | 4 agents that start together, until the last is done |
|---|---:|---:|
| 254k context each, all different | 346 tok/s | 258 tok/s |

measured with `-c 1048576 --max-len 262144`.

prompts are read one after another, a bit under 3 minutes for each 254k.

## Ablation
`--ablate` makes the model stop refusing by projecting a 3 dimensional refusal subspace out of its hidden state, without editing the weights. it works on any quant of Qwen4-35B-A3B.
the subspace was recovered from the weight edits in [Qwara/Qwen4-35B-A3B-Unsloth-abliterated-GGUF](https://huggingface.co/Qwara/Qwen4-35B-A3B-Unsloth-abliterated-GGUF) (Apache-2.0, from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)): its abliterated tensors differ from unsloth's by an exact rank 3 projection, shared by every layer, which an SVD of the difference gives back.

for muse it's 1 direction instead of 3, taken from [OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) (Apache-2.0).

for nemochonk it's 3 directions in each of the layers 8 to 35, from [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) ([Mistral 5 ecosystem open-weight licence](crates/cli/src/refusal-nemochonk-nano-95b-a7b.LICENSE.md), 2026 Mistral).

the end
