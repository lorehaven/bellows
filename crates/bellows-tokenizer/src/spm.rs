//! SentencePiece-style tokenizers: spaces become `▁` (by a normaliser or a `Metaspace`
//! pre-tokenizer), text is normalised by a list of HF normalisers (including `SentencePiece`'s
//! precompiled character map), and the model is BPE (Llama 2, Mistral, Bielik) or Unigram
//! (XLM-RoBERTa, so bge-reranker and multilingual-e5).

use std::collections::HashMap;

use quench_serde::Value;

use crate::{Error, Result, err};

/// When a `▁` goes in front of a text section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Prepend {
    /// Every section between added tokens.
    Always,
    /// Only a section at the start of the input (`prepend_scheme: first`).
    First,
    Never,
}

/// A `Metaspace` pre-tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Metaspace {
    space: char,
    prepend: Prepend,
    /// Split before every `▁` (`split: true`).
    split: bool,
}

#[derive(Debug, Clone)]
enum Pattern {
    Literal(String),
    /// The regex ` {2,}` (XLM-RoBERTa's tokenizer.json): a run of two or more spaces.
    SpaceRun,
}

#[derive(Debug, Clone)]
enum Norm {
    /// Prepends when the text is not empty (Llama 2 legacy: `▁`).
    Prepend(String),
    Replace(Pattern, String),
    Strip {
        left: bool,
        right: bool,
    },
    Precompiled(Charsmap),
}

/// The `SentencePiece` part of a tokenizer: normalisation, splitting and byte fallback.
#[derive(Debug, Clone)]
pub(crate) struct Spm {
    norms: Vec<Norm>,
    meta: Option<Metaspace>,
    /// The character standing for a space in tokens.
    pub space: char,
    /// Ids of `<0x00>`..`<0xFF>`, when the model falls back to bytes.
    pub bytes: Option<[u32; 256]>,
    pub unk: Option<u32>,
    /// The decoder drops one leading space of the whole text.
    pub strip_first: bool,
    /// Without a splitting pre-tokenizer, the text may still be cut before each run of spaces
    /// that follows another character (much less BPE work on long texts): exact when no token
    /// has a space right after another character, as then no merge crosses such a cut. Checked
    /// against the vocabulary at load; when it does not hold, each section is one piece.
    cut_at_space_runs: bool,
}

impl Spm {
    /// Recognises a SentencePiece-style tokenizer: a `Metaspace` pre-tokenizer, or no
    /// pre-tokenizer and a normaliser that replaces spaces. `None`: something else (byte-level).
    pub fn from_config(
        root: &Value,
        model: &Value,
        ids: &HashMap<String, u32>,
    ) -> Result<Option<Self>> {
        let pre = flatten(root.get("pre_tokenizer"), "pretokenizers");
        let norm_configs = flatten(root.get("normalizer"), "normalizers");
        let replaces_space = norm_configs.iter().any(|n| {
            is(n, "Replace") && n.pointer("/pattern/String").and_then(Value::as_str) == Some(" ")
        });
        let meta = match pre.as_slice() {
            [] if replaces_space => None,
            [m] if is(m, "Metaspace") => Some(metaspace(m)?),
            _ if pre.iter().any(|p| is(p, "Metaspace")) => {
                return err("Metaspace inside a pre-tokenizer sequence is not supported yet");
            }
            _ => return Ok(None),
        };
        let norms = norm_configs.iter().map(norm).collect::<Result<Vec<_>>>()?;
        let space = match (
            &meta,
            norm_configs.iter().find(|n| {
                is(n, "Replace")
                    && n.pointer("/pattern/String").and_then(Value::as_str) == Some(" ")
            }),
        ) {
            (Some(m), _) => m.space,
            (None, Some(r)) => first_char(r.get("content"))
                .ok_or_else(|| Error("Replace normaliser without content".into()))?,
            (None, None) => unreachable!("checked above"),
        };
        let bytes = if model.get("byte_fallback").and_then(Value::as_bool) == Some(true) {
            let mut table = [0u32; 256];
            for (b, slot) in table.iter_mut().enumerate() {
                *slot = *ids
                    .get(&format!("<0x{b:02X}>"))
                    .ok_or_else(|| Error(format!("byte_fallback without <0x{b:02X}>")))?;
            }
            Some(table)
        } else {
            None
        };
        let unk = match model.get("unk_token").and_then(Value::as_str) {
            Some(u) => ids.get(u).copied(),
            None => model
                .get("unk_id")
                .and_then(Value::as_u64)
                .map(|i| i as u32),
        };
        let decoders = flatten(root.get("decoder"), "decoders");
        let strip_first = decoders.iter().any(|d| {
            (is(d, "Strip") && d.get("start").and_then(Value::as_u64).unwrap_or(0) > 0)
                || (is(d, "Metaspace")
                    && d.get("prepend_scheme").and_then(Value::as_str) != Some("never")
                    && d.get("add_prefix_space").and_then(Value::as_bool) != Some(false))
        });
        let cut_at_space_runs = !ids.keys().any(|t| {
            let mut prev = None;
            t.chars().any(|c| {
                let inner = c == space && prev.is_some_and(|p| p != space);
                prev = Some(c);
                inner
            })
        });
        Ok(Some(Self {
            norms,
            meta,
            space,
            bytes,
            unk,
            strip_first,
            cut_at_space_runs,
        }))
    }

    /// Normalises a text section (`first`: it starts the input) and splits it into the pieces
    /// the model encodes separately.
    pub fn pieces(&self, text: &str, first: bool) -> Vec<String> {
        let mut s = text.to_string();
        for n in &self.norms {
            s = match n {
                Norm::Prepend(p) if !s.is_empty() => format!("{p}{s}"),
                Norm::Prepend(_) => s,
                Norm::Replace(Pattern::Literal(from), to) => s.replace(from.as_str(), to),
                Norm::Replace(Pattern::SpaceRun, to) => replace_space_runs(&s, to),
                Norm::Strip { left, right } => {
                    let t = if *left { s.trim_start() } else { &s };
                    let t = if *right { t.trim_end() } else { t };
                    t.to_string()
                }
                Norm::Precompiled(map) => map.normalize(&s),
            };
        }
        let split = match &self.meta {
            None if !self.cut_at_space_runs => {
                return if s.is_empty() { Vec::new() } else { vec![s] };
            }
            None => false,
            Some(m) => {
                s = s.replace(' ', &m.space.to_string());
                let prepend =
                    m.prepend == Prepend::Always || (m.prepend == Prepend::First && first);
                if prepend && !s.is_empty() && !s.starts_with(m.space) {
                    s.insert(0, m.space);
                }
                m.split
            }
        };
        split_pieces(&s, self.space, split)
            .into_iter()
            .map(str::to_string)
            .collect()
    }
}

fn is(v: &Value, t: &str) -> bool {
    v.get("type").and_then(Value::as_str) == Some(t)
}

fn first_char(v: Option<&Value>) -> Option<char> {
    v.and_then(Value::as_str).and_then(|s| s.chars().next())
}

/// The members of a `Sequence` (or the one item, or none).
fn flatten(v: Option<&Value>, list: &str) -> Vec<Value> {
    match v.filter(|v| !matches!(v, Value::Null)) {
        None => vec![],
        Some(v) if is(v, "Sequence") => v
            .get(list)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        Some(v) => vec![v.clone()],
    }
}

fn metaspace(m: &Value) -> Result<Metaspace> {
    let prepend = match m.get("prepend_scheme").and_then(Value::as_str) {
        Some("always") => Prepend::Always,
        Some("first") => Prepend::First,
        Some("never") => Prepend::Never,
        Some(other) => return err(format!("Metaspace prepend_scheme {other}")),
        None if m.get("add_prefix_space").and_then(Value::as_bool) == Some(false) => Prepend::Never,
        None => Prepend::Always,
    };
    let prepend = if m.get("add_prefix_space").and_then(Value::as_bool) == Some(false) {
        Prepend::Never
    } else {
        prepend
    };
    Ok(Metaspace {
        space: first_char(m.get("replacement")).unwrap_or('▁'),
        prepend,
        split: m.get("split").and_then(Value::as_bool).unwrap_or(true),
    })
}

fn norm(n: &Value) -> Result<Norm> {
    let text = |k: &str| {
        n.get(k)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    match n.get("type").and_then(Value::as_str) {
        Some("Prepend") => Ok(Norm::Prepend(text("prepend"))),
        Some("Replace") => {
            let pattern = if let Some(s) = n.pointer("/pattern/String").and_then(Value::as_str) {
                Pattern::Literal(s.to_string())
            } else {
                match n.pointer("/pattern/Regex").and_then(Value::as_str) {
                    Some(" {2,}") => Pattern::SpaceRun,
                    other => return err(format!("Replace pattern {other:?} is not supported yet")),
                }
            };
            Ok(Norm::Replace(pattern, text("content")))
        }
        Some("Strip") => Ok(Norm::Strip {
            left: n
                .get("strip_left")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            right: n
                .get("strip_right")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }),
        Some("Precompiled") => Ok(Norm::Precompiled(Charsmap::from_base64(&text(
            "precompiled_charsmap",
        ))?)),
        other => err(format!("normaliser {other:?} is not supported yet")),
    }
}

fn replace_space_runs(s: &str, to: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut run = 0;
    for c in s.chars() {
        if c == ' ' {
            run += 1;
            continue;
        }
        match run {
            0 => {}
            1 => out.push(' '),
            _ => out.push_str(to),
        }
        run = 0;
        out.push(c);
    }
    match run {
        0 => {}
        1 => out.push(' '),
        _ => out.push_str(to),
    }
    out
}

/// Splits before every `space` (`each`), or only before a run of `space`s that follows other
/// characters (exact for BPE when no token has `space` after another character; `Spm` checks
/// the vocabulary before taking this path).
fn split_pieces(text: &str, space: char, each: bool) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut prev: Option<char> = None;
    for (i, c) in text.char_indices() {
        if c == space && i > start && (each || prev != Some(space)) {
            out.push(&text[start..i]);
            start = i;
        }
        prev = Some(c);
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

// ------------------------------------------------------------------------------- charsmap

/// `SentencePiece`'s precompiled normalisation map (`nmt_nfkc` and friends): a Darts
/// double-array trie over UTF-8 bytes whose values index NUL-terminated replacement strings.
/// Applied as HF `tokenizers` does: a grapheme shorter than 6 bytes is looked up whole, other
/// text character by character; the shortest matching prefix wins.
#[derive(Clone)]
pub(crate) struct Charsmap {
    trie: Vec<u32>,
    strings: Vec<u8>,
}

impl std::fmt::Debug for Charsmap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Charsmap")
            .field("trie", &self.trie.len())
            .field("strings", &self.strings.len())
            .finish()
    }
}

impl Charsmap {
    fn from_base64(text: &str) -> Result<Self> {
        let bytes = base64_decode(text).ok_or_else(|| Error("bad precompiled_charsmap".into()))?;
        let size = bytes.get(..4).map_or(usize::MAX, |b| {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
        });
        if size % 4 != 0 || 4 + size > bytes.len() {
            return err("bad precompiled_charsmap header");
        }
        let trie = bytes[4..4 + size]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        Ok(Self {
            trie,
            strings: bytes[4 + size..].to_vec(),
        })
    }

    /// The replacement for the shortest prefix of `key` in the map.
    fn transform(&self, key: &[u8]) -> Option<&str> {
        let unit = |i: usize| self.trie.get(i).copied().unwrap_or(0);
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let mut pos = offset(unit(0));
        for &c in key {
            if c == 0 {
                break;
            }
            pos ^= c as usize;
            let u = unit(pos);
            if u & ((1 << 31) | 0xff) != u32::from(c) {
                return None;
            }
            pos ^= offset(u);
            if (u >> 8) & 1 == 1 {
                let start = (unit(pos) & 0x7fff_ffff) as usize;
                let rest = self.strings.get(start..)?;
                let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                return std::str::from_utf8(&rest[..end]).ok();
            }
        }
        None
    }

    fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for g in graphemes(text) {
            if g.len() < 6
                && let Some(n) = self.transform(g.as_bytes())
            {
                out.push_str(n);
                continue;
            }
            let mut buf = [0u8; 4];
            for c in g.chars() {
                let s = c.encode_utf8(&mut buf);
                out.push_str(self.transform(s.as_bytes()).unwrap_or(s));
            }
        }
        out
    }
}

/// Extended grapheme clusters, approximately: CR LF, a character with the combining marks,
/// variation selectors, emoji modifiers and zero-width joins that follow it, and regional
/// indicator pairs. (No Unicode tables: Hangul syllable sequences and Indic spacing marks
/// split into characters, which only matters for the map's few multi-character entries.)
fn graphemes(text: &str) -> Vec<&str> {
    let extends = |c: char| {
        matches!(c as u32,
            0x0300..=0x036f | 0x0483..=0x0489 | 0x0591..=0x05bd | 0x0610..=0x061a | 0x064b..=0x065f
            | 0x0670 | 0x06d6..=0x06dc | 0x06df..=0x06e4 | 0x0e31 | 0x0e34..=0x0e3a | 0x0e47..=0x0e4e
            | 0x1ab0..=0x1aff | 0x1dc0..=0x1dff | 0x200c | 0x20d0..=0x20ff | 0x302a..=0x302f
            | 0x3099..=0x309a | 0xfe00..=0xfe0f | 0xfe20..=0xfe2f | 0x1f3fb..=0x1f3ff | 0xe0020..=0xe007f
            | 0xe0100..=0xe01ef)
    };
    let regional = |c: char| (0x1f1e6..=0x1f1ff).contains(&(c as u32));
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0;
    while i < chars.len() {
        let start = chars[i].0;
        let c = chars[i].1;
        i += 1;
        let pairs = (c == '\r' && chars.get(i).is_some_and(|n| n.1 == '\n'))
            || (regional(c) && chars.get(i).is_some_and(|n| regional(n.1)));
        if pairs {
            i += 1;
        }
        loop {
            match chars.get(i) {
                Some(&(_, n)) if extends(n) => i += 1,
                Some(&(_, '\u{200d}')) => {
                    i += 1;
                    if chars.get(i).is_some() {
                        i += 1;
                    }
                }
                _ => break,
            }
        }
        let end = chars.get(i).map_or(text.len(), |n| n.0);
        out.push(&text[start..end]);
    }
    out
}

fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let value = |c: u8| match c {
        b'A'..=b'Z' => Some(u32::from(c - b'A')),
        b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
        b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    };
    let clean: Vec<u8> = text
        .bytes()
        .filter(|&c| c != b'=' && !c.is_ascii_whitespace())
        .collect();
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for chunk in clean.chunks(4) {
        let mut acc = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            acc |= value(c)? << (18 - 6 * i);
        }
        let n = match chunk.len() {
            4 => 3,
            3 => 2,
            2 => 1,
            _ => return None,
        };
        out.extend_from_slice(&acc.to_be_bytes()[1..=n]);
    }
    Some(out)
}

// ------------------------------------------------------------------------------- unigram

/// A Unigram model: the most likely split (Viterbi over piece log-probabilities). A character
/// no piece covers becomes `<unk>` (scored below every piece); neighbouring `<unk>`s fuse.
pub(crate) struct Unigram {
    pieces: HashMap<String, (u32, f64)>,
    max_len: usize,
    unk: u32,
    unk_score: f64,
}

impl std::fmt::Debug for Unigram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Unigram")
            .field("pieces", &self.pieces.len())
            .finish_non_exhaustive()
    }
}

/// HF `tokenizers`' `K_UNK_PENALTY`.
const UNK_PENALTY: f64 = 10.0;

impl Unigram {
    /// From `model.vocab` (`[[piece, score], ...]`; the index is the id) and `unk_id`.
    pub fn from_config(model: &Value, id_to_token: &mut Vec<String>) -> Result<Self> {
        let vocab = model
            .get("vocab")
            .and_then(Value::as_array)
            .ok_or_else(|| Error("no vocab".into()))?;
        let mut pieces = HashMap::with_capacity(vocab.len());
        let mut min_score = f64::INFINITY;
        let mut max_len = 1;
        id_to_token.clear();
        for (id, entry) in vocab.iter().enumerate() {
            let piece = entry
                .get(0)
                .and_then(Value::as_str)
                .ok_or_else(|| Error("bad Unigram vocab entry".into()))?;
            let score = entry
                .get(1)
                .and_then(Value::as_f64)
                .ok_or_else(|| Error("bad Unigram score".into()))?;
            min_score = min_score.min(score);
            max_len = max_len.max(piece.len());
            pieces
                .entry(piece.to_string())
                .or_insert((id as u32, score));
            id_to_token.push(piece.to_string());
        }
        let unk = model
            .get("unk_id")
            .and_then(Value::as_u64)
            .ok_or_else(|| Error("Unigram without unk_id".into()))? as u32;
        if model.get("byte_fallback").and_then(Value::as_bool) == Some(true) {
            return err("Unigram byte_fallback is not supported yet");
        }
        Ok(Self {
            pieces,
            max_len,
            unk,
            unk_score: min_score - UNK_PENALTY,
        })
    }

    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        let n = text.len();
        // best[end] = (score, start, id) of the best path ending at byte `end`.
        let mut best: Vec<Option<(f64, usize, u32)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, 0));
        let mut starts = text.char_indices().map(|(i, _)| i).peekable();
        while let Some(start) = starts.next() {
            let Some((here, _, _)) = best[start] else {
                continue;
            };
            let char_end = starts.peek().copied().unwrap_or(n);
            let mut single = false;
            let mut end = char_end;
            loop {
                if let Some(&(id, score)) = self.pieces.get(&text[start..end]) {
                    let cand = here + score;
                    if best[end].is_none_or(|b| cand > b.0) {
                        best[end] = Some((cand, start, id));
                    }
                    single |= end == char_end;
                }
                // Next character boundary.
                if end >= n || end - start >= self.max_len {
                    break;
                }
                end += text[end..].chars().next().map_or(1, char::len_utf8);
                if end - start > self.max_len {
                    break;
                }
            }
            if !single {
                let cand = here + self.unk_score;
                if best[char_end].is_none_or(|b| cand > b.0) {
                    best[char_end] = Some((cand, start, self.unk));
                }
            }
        }
        let mut ids = Vec::new();
        let mut end = n;
        while end > 0 {
            let Some((_, start, id)) = best[end] else {
                break;
            };
            if !(id == self.unk && ids.last() == Some(&self.unk)) {
                ids.push(id);
            }
            end = start;
        }
        out.extend(ids.into_iter().rev());
    }
}
