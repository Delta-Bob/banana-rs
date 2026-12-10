"""Writes crates/model/src/iq_grids.bin: the ggml IQ codebooks, as llama.cpp's ggml-common.h has them, from gguf-py's
packed copies. Layout (little endian, byte offsets as in ggml.rs and q4.glsl):
  0      iq2xxs_grid  256 x 8 bytes      14336  iq3xxs_grid 256 x 4 bytes
  2048   iq2xs_grid   512 x 8 bytes      15360  iq3s_grid   512 x 4 bytes
  6144   iq2s_grid   1024 x 8 bytes      17408  iq1s_grid  2048 x 8 signed bytes (-1, 0, 1)
Usage: python -I ref/iq_grids.py crates/model/src/iq_grids.bin"""
import sys
import numpy as np
from gguf import quants

out = b""
for cls in (quants.IQ2_XXS, quants.IQ2_XS, quants.IQ2_S, quants.IQ3_XXS, quants.IQ3_S, quants.IQ1_S):
    cls.init_grid()
    out += cls.grid.reshape(-1).astype(np.int8).tobytes()
assert len(out) == 33792, len(out)
open(sys.argv[1], "wb").write(out)
