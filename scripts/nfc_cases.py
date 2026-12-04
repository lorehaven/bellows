#!/usr/bin/env python3
"""Writes crates/bellows-tokenizer/tests/data/nfc_cases.json: [input, NFC] pairs from Python's
unicodedata (the NFD form of every character with a canonical decomposition, the Hangul
syllables, and seeded random runs of bases and combining marks out of order). Run from the
repo root; the Unicode version must match scripts/unicode_tables.py."""
import json, random, unicodedata

cases = []
for cp in range(0x110000):
    c = chr(cp)
    d = unicodedata.normalize("NFD", c)
    if d != c:
        cases.append(d)
rng = random.Random(20261204)
marks = [chr(cp) for cp in range(0x300, 0x370)] + ["̣", "̨", "ְ", "่", "゙", "़", "ཱ"]
bases = ["a", "e", "o", "u", "A", "Α", "а", "う", "क", "ཀ", "ᄀ", "ᅡ", "ᆨ", "가", " "]
for _ in range(600):
    cases.append("".join(rng.choice(bases if rng.random() < 0.4 else marks) for _ in range(rng.randint(1, 8))))
pairs = [[s, unicodedata.normalize("NFC", s)] for s in cases]
path = "crates/bellows-tokenizer/tests/data/nfc_cases.json"
open(path, "w").write(json.dumps(pairs, ensure_ascii=True) + "\n")
print(len(pairs), "cases, Unicode", unicodedata.unidata_version)
