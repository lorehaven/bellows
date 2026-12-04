#!/usr/bin/env python3
"""Adds IQ4_NL to crates/bellows-model/tests/data/gguf_blocks.json: three blocks (a scale and 32
4-bit indices each) from a fixed seed, with gguf-py's dequantized values as the reference.

    python3 scripts/gguf_fixture_iq4nl.py      # needs gguf-py (pip install gguf) and numpy
"""
import json, pathlib, numpy as np
from gguf import GGMLQuantizationType, quants

path = pathlib.Path(__file__).resolve().parent.parent / "crates/bellows-model/tests/data/gguf_blocks.json"
rng = np.random.default_rng(20261204)
blocks = []
for scale in (0.0123, -0.75, 3.5):
    d = np.array([scale], dtype=np.float16).tobytes()
    nibbles = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
    blocks.append(d + nibbles)
raw = b"".join(blocks)
values = quants.dequantize(np.frombuffer(raw, dtype=np.uint8), GGMLQuantizationType.IQ4_NL)
cases = json.loads(path.read_text())
cases["IQ4_NL"] = {"raw": raw.hex(), "values": [float(v) for v in values.reshape(-1)]}
path.write_text(json.dumps(cases, indent=1) + "\n")
print("IQ4_NL:", len(values.reshape(-1)), "values")
