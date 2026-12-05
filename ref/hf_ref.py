"""Reference runner for Inkling 2 Mini on the CPU, built on the HF Transformers modeling code.

Transformers dequantizes every expert on load (about 49 GB in bf16), which does not fit in 30 GB of RAM.
This runner swaps the expert module for one that dequantizes single experts on demand from the
memory-mapped checkpoint, using the same formulas as transformers' Inkling2LoopDequantizeExperts.
Everything else is the unmodified HF model, run in float32.
"""

from __future__ import annotations

import collections
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

import transformers.models.inkling2_loop.modeling_inkling2_loop as mod

MODEL_DIR = os.environ.get(
    "INKLING_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Inkling-2-Mini")
)
CKPT = os.path.join(MODEL_DIR, "model-00001-of-00001.safetensors")

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class ExpertStore:
    """Dequantizes one expert at a time from the checkpoint, with a small LRU of float32 results."""

    def __init__(self, path: str, cache_bytes: int = 6 << 30):
        self.f = safe_open(path, "pt")
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self.cache_bytes = cache_bytes
        self.used = 0
        self.small = {}

    def _get_small(self, name):
        if name not in self.small:
            self.small[name] = self.f.get_tensor(name)
        return self.small[name]

    def _dequant(self, layer: int, e: int, which: str) -> torch.Tensor:
        p = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
        w = self.f.get_slice(p)[e]
        s = self.f.get_slice(p + "_scale")[e].float()
        if w.dtype == torch.uint8:  # NVFP4: even element in the low nibble, one E4M3 scale per 16, per-expert factor
            amax = self._get_small(p + "_amax")[e].float()
            den = self._get_small(p + "_outer_scale_denominator").float()[0]
            codes = w.long()
            vals = torch.stack((E2M1[codes & 0xF], E2M1[codes >> 4]), dim=-1).reshape(w.shape[0], -1)
            vals = vals.view(w.shape[0], -1, 16) * s[..., None] * (amax / den)
        else:  # MXFP8: E4M3 values, one power-of-two scale per 32
            vals = w.float().view(w.shape[0], -1, 32) * torch.exp2(s - 127)[..., None]
        out = vals.reshape(w.shape[0], -1)
        if which == "w13":  # checkpoint rows alternate gate/up; HF wants [gate; up]
            out = out.view(-1, 2, out.shape[1]).transpose(0, 1).reshape(out.shape)
        return out.contiguous()

    def get(self, layer: int, e: int):
        key = (layer, e)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        val = (self._dequant(layer, e, "w13"), self._dequant(layer, e, "w2"))
        nbytes = sum(t.numel() * 4 for t in val)
        while self.used + nbytes > self.cache_bytes and self.cache:
            _, old = self.cache.popitem(last=False)
            self.used -= sum(t.numel() * 4 for t in old)
        self.cache[key] = val
        self.used += nbytes
        return val


STORE: ExpertStore | None = None


class LazyExperts(nn.Module):
    """Drop-in for Inkling2LoopExperts without resident weights; same arithmetic as its forward."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.act_fn = mod.Inkling2LoopSoftcappedSwiGLU(config)
        self.layer_idx = -1

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(mask[e])
            gate_up, down = STORE.get(self.layer_idx, e)
            x = hidden_states[token_idx].float()
            gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
            h = F.linear(self.act_fn(gate, up), down)
            h = h * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, h.to(final.dtype))
        return final.to(hidden_states.dtype)


def load(dtype=torch.float32):
    global STORE
    mod.Inkling2LoopExperts = LazyExperts
    orig_init = mod.Inkling2LoopPreTrainedModel._init_weights

    def _init_weights(self, module):  # LazyExperts holds no weights to initialize
        if not isinstance(module, LazyExperts):
            orig_init(self, module)

    mod.Inkling2LoopPreTrainedModel._init_weights = _init_weights
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

    STORE = ExpertStore(CKPT)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=dtype)
    model.eval()
    for i, layer in enumerate(model.model.language_model.layers):
        layer.mlp.experts.layer_idx = i
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    return model, tok


if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count())
    model, tok = load()
    prompt = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
    ids = tok(prompt, return_tensors="pt").input_ids
    print("ids", ids.tolist())
    with torch.no_grad():
        out = model(input_ids=ids)
    top = torch.topk(out.logits[0, -1].float(), 10)
    for v, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"{v:8.3f} {i:7d} {tok.decode([i])!r}")
