#!/usr/bin/env python3
"""Regenerates crates/bellows-tokenizer/src/unicode.rs (letter and mark ranges, and the NFC
tables: combining classes, canonical decompositions, primary composites) from Python's
unicodedata. Run from the repo root."""
import unicodedata


def ranges(pred):
    out, start = [], None
    for cp in range(0x110000):
        ok = pred(chr(cp))
        if ok and start is None:
            start = cp
        if not ok and start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, 0x10FFFF))
    return out


def fmt(name, rs, doc):
    lines = [f"/// {doc}", f"pub(crate) static {name}: &[(u32, u32)] = &["]
    for i in range(0, len(rs), 6):
        lines.append("    " + ", ".join(f"(0x{a:x}, 0x{b:x})" for a, b in rs[i : i + 6]) + ",")
    lines.append("];")
    return "\n".join(lines)


def canonical(cp):
    d = unicodedata.decomposition(chr(cp))
    if not d or d.startswith("<"):
        return None
    return [int(x, 16) for x in d.split()]


# NFC data (Hangul syllables are algorithmic and not in these tables).
CCC = []  # (start, end, class) runs of equal non-zero combining class
for cp in range(0x110000):
    k = unicodedata.combining(chr(cp))
    if k and CCC and CCC[-1][1] == cp - 1 and CCC[-1][2] == k:
        CCC[-1] = (CCC[-1][0], cp, k)
    elif k:
        CCC.append((cp, cp, k))
DECOMP = []  # (char, first, second or 0): one canonical decomposition step
COMPOSE = []  # (first, second, composite): primary composites
for cp in range(0x110000):
    d = None if 0xAC00 <= cp <= 0xD7A3 else canonical(cp)
    if d is None:
        continue
    DECOMP.append((cp, d[0], d[1] if len(d) > 1 else 0))
    if len(d) == 2 and unicodedata.normalize("NFC", chr(d[0]) + chr(d[1])) == chr(cp):
        COMPOSE.append((d[0], d[1], cp))
COMPOSE.sort()


def fmt3(name, rows, ty, doc):
    lines = [f"/// {doc}", f"pub(crate) static {name}: &[{ty}] = &["]
    for i in range(0, len(rows), 4):
        lines.append("    " + ", ".join("(" + ", ".join(f"0x{v:x}" for v in r) + ")" for r in rows[i : i + 4]) + ",")
    lines.append("];")
    return "\n".join(lines)


L = ranges(lambda c: unicodedata.category(c).startswith("L"))
M = ranges(lambda c: unicodedata.category(c).startswith("M"))
src = f"""//! Unicode general categories the split patterns need (`\\p{{L}}`, `\\p{{M}}`), as sorted
//! inclusive ranges, and the canonical tables of NFC normalisation. Generated from Python's `unicodedata` (Unicode {unicodedata.unidata_version}) by
//! `scripts/unicode_tables.py`; do not edit by hand.

{fmt('LETTER', L, 'General category L (letters).')}

{fmt('MARK', M, 'General category M (combining marks).')}

{fmt3('CCC', CCC, '(u32, u32, u8)', 'Canonical combining class: (first, last, class) for the non-zero classes.')}

{fmt3('DECOMP', DECOMP, '(u32, u32, u32)', 'One canonical decomposition step: (char, first, second or 0), sorted by char.')}

{fmt3('COMPOSE', COMPOSE, '(u32, u32, u32)', 'Primary composites: (first, second, composite), sorted by (first, second).')}

/// Whether `c` falls in one of the sorted `ranges`.
pub(crate) fn in_ranges(ranges: &[(u32, u32)], c: char) -> bool {{
    let c = c as u32;
    ranges.binary_search_by(|&(a, b)| if c < a {{ std::cmp::Ordering::Greater }} else if c > b {{ std::cmp::Ordering::Less }} else {{ std::cmp::Ordering::Equal }}).is_ok()
}}
"""
open("crates/bellows-tokenizer/src/unicode.rs", "w").write(src)
print(len(L), "letter ranges,", len(M), "mark ranges,", len(DECOMP), "decompositions,", len(COMPOSE), "composites, Unicode", unicodedata.unidata_version)
