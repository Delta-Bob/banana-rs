# Banana-rs
rust powered high speed qwen on rdna4 (only tested on a 9070)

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
| `--spec-off` | off | decode one token at a time, without MTP speculative decoding |
| `--vision-off` | off | no image input: the mmproj is neither downloaded nor loaded |
| `--ablate` | off | removes directions from the hidden state |

`banana models` lists the models banana runs and which are downloaded.

the end
