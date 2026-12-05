"""Dequantizes a few rows of every tensor type in a GGUF with gguf-py's numpy code, as an independent reference
for crates/model/src/ggml.rs. Usage: python gguf_dequant_dump.py model-00001-of-0000N.gguf out.bin

Output: repeated records of (u32 name length, name, u64 row, u32 n, f32[n])."""
import struct, sys
import numpy as np
import gguf

seen = {}
with open(sys.argv[2], "wb") as out:
    for path in [sys.argv[1]]:
        for t in gguf.GGUFReader(path).tensors:
            ty = t.tensor_type
            if seen.get(ty, 0) >= 3:
                continue
            seen[ty] = seen.get(ty, 0) + 1
            ncols = int(t.shape[0])
            raw = np.asarray(t.data).reshape(-1)  # bytes for quantized types, values for float types
            nrows = int(np.prod(t.shape[1:])) if len(t.shape) > 1 else 1
            row_bytes = raw.nbytes // nrows
            for row in sorted({0, nrows // 2, nrows - 1}):
                rb = raw.view(np.uint8)[row * row_bytes:(row + 1) * row_bytes]
                vals = gguf.quants.dequantize(rb, ty)
                vals = np.asarray(vals, dtype=np.float32).reshape(-1)
                assert vals.size == ncols, (t.name, vals.size, ncols)
                name = t.name.encode()
                out.write(struct.pack("<I", len(name)) + name + struct.pack("<QI", row, ncols) + vals.tobytes())
            print(t.name, ty.name, t.shape)
