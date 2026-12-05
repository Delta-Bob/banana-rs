"""M1: dequantized expert rows from the Python reference dequantizer, for the bit-exact check in Rust.

Writes ref/dumps/dequant.safetensors with, for each (layer, expert) below, every 7th row of w13 (in [gate; up]
order) and of w2, plus the row indices.
"""

import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_ref  # noqa: E402

CASES = [(0, 5), (11, 127), (19, 64), (20, 3), (23, 100)]  # NVFP4 layers 0-19, MXFP8 layers 20-23

store = hf_ref.ExpertStore(hf_ref.CKPT, cache_bytes=0)
out = {}
for layer, e in CASES:
    for which in ("w13", "w2"):
        full = store._dequant(layer, e, which)
        rows = torch.arange(0, full.shape[0], 7)
        out[f"{which}.{layer}.{e}"] = full[rows].contiguous()
        out[f"{which}.{layer}.{e}.rows"] = rows.to(torch.int32)
save_file(out, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dumps", "dequant.safetensors"))
print("ok", {k: tuple(v.shape) for k, v in out.items() if not k.endswith("rows")})
