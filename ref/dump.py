"""M0: golden reference dumps from the HF model (see PLAN.md §10).

For each case this writes ref/dumps/<case>.safetensors with:
  input_ids [T]                          prompt tokens
  positions [P]                          which prompt positions the per-position tensors keep
  embed [P, D]                           normed embedding (input to visit 0)
  visit_out.{v} [P, D]                   output of layer run v (0..47)
  router_idx.{v} [P, 8], router_w.{v} [P, 8], router_logits.{v} [P, 128]
  final_hidden [P, D]                    after final attention-residual mix + norm
  logits_last [V]                        full logits at the last prompt position
  logits_topk_val/idx [P, 64]            top-64 logits at the kept positions
  greedy [N]                             greedy continuation through the cached decode path (optional)

Long prompts keep only the first 8 and last 64 positions, to keep the dumps small.
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_ref  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dumps")

STORY = (
    "The lighthouse keeper had not spoken to another person in three winters. Each evening he climbed the "
    "spiral stairs, trimmed the wick, and wrote a single line in the log: weather, ships seen, anything odd. "
    "On the night the fog came in thick as wool, he heard a bell ringing far out at sea, where no bell should be."
)


def long_text(tok, target_tokens: int) -> str:
    base = (
        "Section {i}. In distributed systems, a consensus protocol lets a set of machines agree on a single value "
        "even when some of them fail. The classic results show that with asynchronous messaging and even one "
        "crash failure, no deterministic protocol can guarantee termination, which is why practical systems add "
        "timeouts, leaders and randomness. Token {i} marks this paragraph. "
    )
    parts, i = [], 0
    while True:
        parts.append(base.format(i=i))
        i += 1
        if len(tok("".join(parts)).input_ids) >= target_tokens:
            break
    return "".join(parts) + "Question: which paragraph number mentions token 7? Answer: paragraph"


def cases(tok):
    chat = tok.apply_chat_template(
        [{"role": "user", "content": "Write a haiku about the Rust programming language."}],
        add_generation_prompt=True,
        tokenize=False,
        reasoning_effort=0.0,
    )
    return [
        ("raw_paris", "The capital of France is", 24),
        ("raw_story", STORY, 24),
        ("chat_haiku", chat, 48),
        ("long_1300", long_text(tok, 1300), 0),
    ]


def run_case(model, tok, name, text, n_greedy):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    T = ids.shape[1]
    keep = list(range(T)) if T <= 80 else list(range(8)) + list(range(T - 64, T))
    keep_t = torch.tensor(keep)
    tm = model.model.language_model
    rec: dict[str, torch.Tensor] = {}
    visit = [0]
    hooks = []

    def layer_hook(_m, _args, out):
        rec[f"visit_out.{visit[0]}"] = out[0, keep_t].float().clone()
        visit[0] += 1

    def make_router_hook(layer_idx):
        def router_hook(_m, _args, out):
            logits, w, idx = out
            v = visit[0]
            rec[f"router_logits.{v}"] = logits.view(T, -1)[keep_t].float().clone()
            rec[f"router_w.{v}"] = w.view(T, -1)[keep_t].float().clone()
            rec[f"router_idx.{v}"] = idx.view(T, -1)[keep_t].to(torch.int32).clone()

        return router_hook

    def embed_hook(_m, _args, out):
        rec["embed"] = out[0, keep_t].float().clone()

    def final_hook(_m, _args, out):
        rec["final_hidden"] = out[0, keep_t].float().clone()

    for i, layer in enumerate(tm.layers):
        hooks.append(layer.register_forward_hook(layer_hook))
        hooks.append(layer.mlp.gate.register_forward_hook(make_router_hook(i)))
    hooks.append(tm.embed_tokens.register_forward_hook(embed_hook))
    hooks.append(tm.norm.register_forward_hook(final_hook))

    t0 = time.time()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    assert visit[0] == 48, f"expected 48 layer runs, saw {visit[0]}"
    logits = out.logits[0].float()
    rec["input_ids"] = ids[0].to(torch.int32)
    rec["positions"] = keep_t.to(torch.int32)
    rec["logits_last"] = logits[-1].clone()
    tv, ti = torch.topk(logits[keep_t], 64, dim=-1)
    rec["logits_topk_val"], rec["logits_topk_idx"] = tv.contiguous(), ti.to(torch.int32).contiguous()
    t_fwd = time.time() - t0

    greedy_text = None
    if n_greedy:
        t0 = time.time()
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=n_greedy, do_sample=False, use_cache=True)
        rec["greedy"] = g[0, T:].to(torch.int32).contiguous()
        greedy_text = tok.decode(g[0, T:])
        t_gen = time.time() - t0
    else:
        t_gen = 0.0

    save_file(rec, os.path.join(OUT, f"{name}.safetensors"))
    top = torch.topk(logits[-1], 5)
    return {
        "name": name,
        "prompt_tokens": T,
        "kept_positions": len(keep),
        "top5_last": [[tok.decode([int(i)]), round(float(v), 3)] for v, i in zip(top.values, top.indices)],
        "greedy": greedy_text,
        "forward_s": round(t_fwd, 1),
        "generate_s": round(t_gen, 1),
    }


def make_images():
    from PIL import Image, ImageDraw

    a = Image.new("RGB", (240, 160), "white")  # a whole number of 40 px tiles
    d = ImageDraw.Draw(a)
    d.ellipse((20, 30, 110, 120), fill=(220, 30, 30))
    d.rectangle((140, 40, 220, 120), fill=(30, 60, 220))
    b = Image.new("RGB", (130, 70), (250, 240, 200))  # not a multiple of 40: tests padding
    d = ImageDraw.Draw(b)
    d.polygon([(10, 60), (65, 8), (120, 60)], fill=(20, 150, 40))
    return [
        ("vision_shapes", a, "What shapes are in this picture, and what colour is each one?"),
        ("vision_padded", b, "Describe this picture in one sentence."),
    ]


def run_vision_case(model, processor, name, image, question, n_greedy=32):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(msgs, add_generation_prompt=True, reasoning_effort=0.0)
    inputs = processor(text=text, images=[image], return_tensors="pt")
    rec: dict[str, torch.Tensor] = {}

    def vt_hook(_m, _args, out):
        rec["image_features"] = out.pooler_output.float().clone()
        rec["vit_last_hidden"] = out.last_hidden_state.float().clone()

    h = model.model.vision_tower.register_forward_hook(vt_hook)
    t0 = time.time()
    with torch.no_grad():
        out = model(**inputs, use_cache=False)
        g = model.generate(**inputs, max_new_tokens=n_greedy, do_sample=False, use_cache=True)
    h.remove()
    T = inputs.input_ids.shape[1]
    rec["input_ids"] = inputs.input_ids[0].to(torch.int32)
    rec["pixel_values"] = inputs.pixel_values.float().contiguous()
    rec["image_grid_thw"] = inputs.image_grid_thw.to(torch.int32)
    rec["logits_last"] = out.logits[0, -1].float().clone()
    rec["greedy"] = g[0, T:].to(torch.int32).contiguous()
    save_file(rec, os.path.join(OUT, f"{name}.safetensors"))
    return {
        "name": name,
        "prompt_tokens": T,
        "image_size": list(image.size),
        "grid_thw": inputs.image_grid_thw[0].tolist(),
        "greedy": processor.tokenizer.decode(g[0, T:]),
        "seconds": round(time.time() - t0, 1),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    model, tok = hf_ref.load()
    only = set(sys.argv[1:])
    manifest_path = os.path.join(OUT, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    for name, text, n_greedy in cases(tok):
        if only and name not in only:
            continue
        info = run_case(model, tok, name, text, n_greedy)
        manifest[name] = info
        print(json.dumps(info, ensure_ascii=False), flush=True)
        json.dump(manifest, open(manifest_path, "w"), indent=1, ensure_ascii=False)
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(hf_ref.MODEL_DIR)
    for name, image, question in make_images():
        if only and name not in only:
            continue
        info = run_vision_case(model, processor, name, image, question)
        manifest[name] = info
        print(json.dumps(info, ensure_ascii=False), flush=True)
        json.dump(manifest, open(manifest_path, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
