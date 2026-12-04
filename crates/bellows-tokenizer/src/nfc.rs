//! Unicode NFC normalisation (canonical decomposition, canonical ordering, canonical
//! composition), for the `NFC` normaliser of byte-level tokenizers. Tables in `unicode.rs`;
//! Hangul syllables are handled algorithmically. Checked against Python's
//! `unicodedata.normalize("NFC", ...)` in `tests/tokenizer.rs`.

use crate::unicode::{CCC, COMPOSE, DECOMP};
use std::borrow::Cow;

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

/// The NFC form of `text`; borrowed when nothing can change (every character below U+0300,
/// where no character decomposes or combines).
pub(crate) fn nfc(text: &str) -> Cow<'_, str> {
    if text.chars().all(|c| (c as u32) < 0x300) {
        return Cow::Borrowed(text);
    }
    let mut chars = Vec::with_capacity(text.len());
    for c in text.chars() {
        decompose(c as u32, &mut chars);
    }
    reorder(&mut chars);
    compose(&mut chars);
    Cow::Owned(chars.into_iter().filter_map(char::from_u32).collect())
}

fn ccc(c: u32) -> u8 {
    CCC.binary_search_by(|&(a, b, _)| {
        if c < a {
            std::cmp::Ordering::Greater
        } else if c > b {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    })
    .map_or(0, |i| CCC[i].2)
}

/// Full canonical decomposition of `c`, appended to `out`.
fn decompose(c: u32, out: &mut Vec<u32>) {
    if (S_BASE..S_BASE + S_COUNT).contains(&c) {
        let s = c - S_BASE;
        out.push(L_BASE + s / N_COUNT);
        out.push(V_BASE + (s % N_COUNT) / T_COUNT);
        if !s.is_multiple_of(T_COUNT) {
            out.push(T_BASE + s % T_COUNT);
        }
        return;
    }
    match DECOMP.binary_search_by_key(&c, |&(ch, _, _)| ch) {
        Ok(i) => {
            let (_, a, b) = DECOMP[i];
            decompose(a, out);
            if b != 0 {
                decompose(b, out);
            }
        }
        Err(_) => out.push(c),
    }
}

/// Canonical ordering: each run of non-starters sorted (stably) by combining class.
fn reorder(chars: &mut [u32]) {
    let mut i = 0;
    while i < chars.len() {
        if ccc(chars[i]) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && ccc(chars[i]) != 0 {
            i += 1;
        }
        chars[start..i].sort_by_key(|&c| ccc(c));
    }
}

fn pair(a: u32, b: u32) -> Option<u32> {
    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        return Some(S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&a)
        && (a - S_BASE).is_multiple_of(T_COUNT)
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&b)
    {
        return Some(a + (b - T_BASE));
    }
    COMPOSE
        .binary_search_by_key(&(a, b), |&(x, y, _)| (x, y))
        .ok()
        .map(|i| COMPOSE[i].2)
}

/// Canonical composition: each character combines with the last starter unless a character
/// of the same or higher class (or a starter) stands between them.
fn compose(chars: &mut Vec<u32>) {
    let mut out: Vec<u32> = Vec::with_capacity(chars.len());
    let mut starter: Option<usize> = None;
    let mut last_class: i16 = -1;
    for &c in chars.iter() {
        let class = ccc(c);
        if let Some(s) = starter {
            // Not blocked: nothing between, or everything between has a lower class.
            let blocked = last_class != -1 && (last_class == 0 || last_class >= i16::from(class));
            if !blocked && let Some(composite) = pair(out[s], c) {
                out[s] = composite;
                continue;
            }
        }
        if class == 0 {
            starter = Some(out.len());
            last_class = -1;
        } else {
            last_class = i16::from(class);
        }
        out.push(c);
    }
    *chars = out;
}

#[cfg(test)]
mod tests {
    /// Every case of `tests/data/nfc_cases.json` (from `scripts/nfc_cases.py`: Python's
    /// `unicodedata.normalize("NFC", ...)`).
    #[test]
    fn matches_python_unicodedata() {
        let text = include_str!("../tests/data/nfc_cases.json");
        let cases = quench_serde::json::parse(text).unwrap();
        let cases = cases.as_array().unwrap();
        assert!(cases.len() > 13_000);
        for case in cases {
            let pair = case.as_array().unwrap();
            let (input, want) = (pair[0].as_str().unwrap(), pair[1].as_str().unwrap());
            assert_eq!(
                super::nfc(input),
                want,
                "{:?}",
                input.chars().map(|c| c as u32).collect::<Vec<_>>()
            );
        }
        assert!(matches!(
            super::nfc("plain ascii ąę"),
            std::borrow::Cow::Borrowed(_)
        ));
    }
}
