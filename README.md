# banana-rs
fast Qwen4-35B-A3B and Muse Glimmer 1.5-30B on rdna4. rust + vulkan.

**~165 tok/s**, **~3,600 tok/s** prefill on with unsloth UD-Q4_K_M on a 9070 (16GB) + 32GB ram, at the full 262k context.

- built for rdna4 only, so the kernels don't compromise
- speculative decoding (mtp for Qwen4, dflash-2 for Muse), vision (both models), q4r kv cache
- `--ablate` removes refusals without touching the weights (Qwen4)

```bash
cargo build --release
./target/release/banana serve -m unsloth:UD-Q4_K_M
# or Muse Glimmer 1.5 30B (INT4 Q4_K + drafter + vision projector)
./target/release/banana serve -m muse:Q4_K
```

## vs llama.cpp
same `unsloth:UD-Q4_K_M` weights
| context | banana prefill | llama.cpp prefill | banana decode (mtp) | llama.cpp decode (mtp) |
|---:|---:|---:|---:|---:|
| 8k | 3,145 tok/s | 1,104 tok/s | 200 tok/s | 45 tok/s |
| 131k | 3,756 tok/s | 806 tok/s | 178 tok/s | 41 tok/s |
| 262k | 3,573 tok/s | 711 tok/s | 179 tok/s | 36 tok/s |

## Requirements
- linux with a recent mesa (radv vulkan driver) and an rdna4 gpu
- `glslangValidator` for the shaders (`glslang` package)
- minimum of 32GB of combined ram/vram for the unsloth quant at default settings, recommended 16GB vram + 32GB ram for best experience (~180 tok/s on my setup of said specs)
- disk: 35 GB for `unsloth:UD-Q4_K_M`, 37 GB for `gsq:IQ3_XXS` (+0.9 GB vision), 18.1 GB for `muse:Q4_K`
- Muse Glimmer on a 9070 with the full 262k context allocated: prefill ~2,180 tok/s over the first 8k, ~1,180 on average over a 255k-token prompt. decode depends on how much of the draft is accepted: ~100-150 tok/s in short chats, ~110 after a 30k-token document, ~50 after a 255k-token one (~35, ~34 and ~28 without drafting).
- Muse Glimmer drafts with Meta's official DFlash-2 model and needs Meta's INT4 GGUF (other Q4_K quants are refused). It supports one slot (`--parallel 1`). Its vision encoder takes the main model's scratch memory (fits on 16 GB with q4r KV at the default context); image inputs only (no video) and images are capped at 1024 merged tokens by default, matching llama.cpp.

## Build
```bash
cargo build --release
```

## How to run
```bash
# creates a server at 127.0.0.1:8080 with a default context of 262,144 tokens at q4_r kv quantisation.
./target/release/banana serve -m unsloth:UD-Q4_K_M
```

## Other cli options:

| flag | default | what it does |
|---|---|---|
| `-m, --model <model>` | first supported model in hf cache | a name from `banana models` (downloaded if missing) |
| `-c, --ctx-size <n>` | `262144` | context per slot in tokens |
| `--parallel <n>` (also `-np`) | `1` | requests served at once: 1, 2 or 4. with more than 1, decode is no MTP, unoptimised (not recommended) |
| `--kv <format>` | `q4r` | KV cache format: `f16`, `q8`, `q4r` or `q4r16` |
| `--host <host>` | `127.0.0.1` | address to listen on |
| `--port <port>` | `8080` | port |
| `--spec-off` | off | turns off speculative decoding |
| `--vision-off` | off | no image input: the mmproj is neither downloaded nor loaded |
| `--ablate` | off | removes refusals |

`banana models` lists the models banana runs and which are downloaded.

## Models
- `unsloth:UD-Q4_K_M` - Qwen4-35B-A3B (Unsloth dynamic 4-bit + n-gram table)
- `gsq:IQ3_XXS` - Qwen4-35B-A3B (ISTA-DASLab GSQ-RCO 3-bit)
- `muse:Q4_K` - Muse Glimmer 1.5 30B dense multimodal (INT4 Q4_K + DFlash-2 drafter + `muse-glimmer-1.5` vision projector)

Both architectures speak the same OpenAI/Anthropic APIs. Muse Glimmer supports chat, streaming, reasoning (`to=self`), commentary, tool calling (ATEM markup) and image inputs; its output parser stops on `<|eot|>`/`<|end_of_text|>` and extracts tool calls from `to=<tool>` messages. For coding harnesses, its prompt cache keeps several conversations (side requests don't evict the main one; up to about 5 GB of host memory) and goes back to the last snapshot before a change in an earlier message.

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

the end
