# banana-rs
fast qwen4-35b-a3b and muse-glimmer-1.5-30b on rdna4. rust + vulkan.

**~165 tok/s**, **~3,600 tok/s** prefill on with unsloth UD-Q4_K_M on a 9070 (16GB) + 32GB ram, at the full 262k context.

**~110 tok/s**, **~2,180 tok/s** prefill with muse Q4_K on the same setup (30k and 8k prompts).

- built for rdna4 only, so the kernels don't compromise
- speculative decoding (mtp for qwen4, dflash-2 for muse), vision, q4r kv cache
- `--ablate` removes refusals without touching the weights

```bash
cargo build --release
./target/release/banana serve -m unsloth:UD-Q4_K_M
# or
./target/release/banana serve -m muse:Q4_K
```

## vs llama.cpp
same `unsloth:UD-Q4_K_M` weights
| context | banana prefill | llama.cpp prefill | banana decode (mtp) | llama.cpp decode (mtp) |
|---:|---:|---:|---:|---:|
| 8k | 3,145 tok/s | 1,104 tok/s | 200 tok/s | 45 tok/s |
| 131k | 3,756 tok/s | 806 tok/s | 178 tok/s | 41 tok/s |
| 262k | 3,573 tok/s | 711 tok/s | 179 tok/s | 36 tok/s |

## Muse speed
`muse:Q4_K` at the full 262k context, not compared with llama.cpp yet
| prompt | prefill | decode (dflash-2) | decode (`--spec-off`) |
|---:|---:|---:|---:|
| short/8k | 2,180 tok/s | 100-150 tok/s | 35 tok/s |
| 30k | - | 110 tok/s | 34 tok/s |
| 255k | 1,180 tok/s | 50 tok/s | 28 tok/s |

## Requirements
- linux with a recent mesa (radv vulkan driver) and an rdna4 gpu
- `glslangValidator` for the shaders (`glslang` package)
- minimum of 32GB of combined ram/vram for the unsloth quant at default settings, recommended 16GB vram + 32GB ram for best experience (~180 tok/s on my setup of said specs)
- disk: 35 GB for `unsloth:UD-Q4_K_M`, 37 GB for `gsq:IQ3_XXS` (+0.9 GB vision), 18.1 GB for `muse:Q4_K`
- muse needs 16GB vram and meta's own INT4 GGUF (`muse:Q4_K` downloads it)

## Build
```bash
cargo build --release
```

## How to run
```bash
# creates a server at 127.0.0.1:8080 with a default context of 262,144 tokens at q4_r kv quantisation.
./target/release/banana serve -m unsloth:UD-Q4_K_M
# same for muse
./target/release/banana serve -m muse:Q4_K
```

## Other cli options:

| flag | default | what it does |
|---|---|---|
| `-m, --model <model>` | first supported model in hf cache | a name from `banana models` (downloaded if missing) |
| `-c, --ctx-size <n>` | `262144` | context per slot in tokens |
| `--parallel <n>` (also `-np`) | `1` | requests served at once: 1, 2 or 4. with more than 1, decode is no MTP, unoptimised (not recommended). muse only does 1 |
| `--kv <format>` | `q4r` | KV cache format: `f16`, `q8`, `q4r` or `q4r16` |
| `--host <host>` | `127.0.0.1` | address to listen on |
| `--port <port>` | `8080` | port |
| `--spec-off` | off | turns off speculative decoding |
| `--vision-off` | off | no image input: the mmproj is neither downloaded nor loaded |
| `--ablate` | off | removes refusals |

`banana models` lists the models banana runs and which are downloaded.

## Models
- `unsloth:UD-Q4_K_M` - qwen4-35b-a3b, unsloth's 4-bit
- `gsq:IQ3_XXS` - qwen4-35b-a3b, GSQ-RCO 3-bit
- `muse:Q4_K` - muse-glimmer-1.5-30b, meta's 4-bit

all of them do chat, reasoning, tools and images over openai/anthropic apis.

## Coding harnesses
With `banana serve -m muse:Q4_K` running. Tested with opencode 2.5.1 and pi 1.11.0.

opencode, in `~/.config/opencode/opencode.jsonc`:
```jsonc
"model": "banana/muse:Q4_K",
"providers": {
  "banana": {
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "none" },
    "models": {
      "muse:Q4_K": {
        "name": "Muse Glimmer 1.5 30B",
        "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"], "reasoning": { "supported": true, "effort": ["low", "medium", "high", "xhigh"] } },
        "compatibility": { "reasoningField": "reasoning_content" },
        "limit": { "context": 262144, "output": 32000 }
      }
    }
  }
}
```

pi, in `~/.pi/agent/models.json` (then `/thinking xhigh`, as pi sends its own level):
```json
{
  "providers": {
    "banana": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "models": [{
        "id": "muse:Q4_K", "name": "Muse Glimmer 1.5 30B",
        "reasoning": true, "input": ["text", "image"],
        "contextWindow": 262144, "maxTokens": 32000,
        "thinkingLevelMap": { "off": null, "minimal": null, "xhigh": "xhigh" }
      }]
    }
  }
}
```

## Ablation
`--ablate` makes the model stop refusing by projecting a 3 dimensional refusal subspace out of its hidden state, without editing the weights. it works on any quant of Qwen4-35B-A3B.
the subspace was recovered from the weight edits in [Qwara/Qwen4-35B-A3B-Unsloth-abliterated-GGUF](https://huggingface.co/Qwara/Qwen4-35B-A3B-Unsloth-abliterated-GGUF) (Apache-2.0, from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)): its abliterated tensors differ from unsloth's by an exact rank 3 projection, shared by every layer, which an SVD of the difference gives back.

for muse it's 1 direction instead of 3, taken from [OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) (Apache-2.0).

the end
