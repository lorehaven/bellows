//! Tokenizers from HF `tokenizer.json` files.
//!
//! Supported now: byte-level BPE (Qwen2/2.5/3, Llama 3 and most current models) with the
//! GPT-4-style split pattern; SentencePiece-style BPE (Llama 2, Mistral, Bielik: `▁` for spaces,
//! byte fallback), either as the legacy normaliser (`Prepend` + `Replace`) or a `Metaspace`
//! pre-tokenizer; added/special tokens, and `TemplateProcessing` post-processors.
//!
//! The split pattern is matched by hand instead of a regex engine: the Qwen pattern needs a
//! lookahead (`\s+(?!\S)`), which `quench-regex` does not have, and a hand-written matcher is
//! faster anyway. `\p{L}` and `\p{M}` use generated Unicode tables; `\p{N}`/`\s` map to
//! `char::is_numeric`/`is_whitespace`. A byte-level `NFC` normaliser is applied (`nfc.rs`);
//! other byte-level normalisers are refused.
//!
//! Also: Unigram (XLM-RoBERTa, for bge-reranker), and byte-level BPE vocabularies from GGUF
//! metadata ([`Tokenizer::from_gguf`]).

mod nfc;
mod pretok;
mod spm;
mod unicode;

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use quench_serde::Value;

pub use pretok::Pretokenizer;
use spm::{Spm, Unigram};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tokenizer: {}", self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}

/// The vocabulary part of a GGUF file's metadata (see [`Tokenizer::from_gguf`]).
#[derive(Debug, Clone, Copy)]
pub struct GgufVocab<'a> {
    /// `tokenizer.ggml.model` (`gpt2` for byte-level BPE).
    pub model: &'a str,
    /// `tokenizer.ggml.pre` (llama.cpp's pre-tokenizer name: `qwen2`, `qwen35`, `llama-bpe`).
    pub pre: &'a str,
    /// `tokenizer.ggml.tokens`: the token texts, by id.
    pub tokens: &'a [String],
    /// `tokenizer.ggml.token_type` (1 normal, 3 control, 4 user defined, ...).
    pub types: &'a [i64],
    /// `tokenizer.ggml.merges`: `"left right"` pairs, by rank.
    pub merges: &'a [String],
    /// `tokenizer.ggml.bos_token_id`.
    pub bos: Option<u32>,
    /// `tokenizer.ggml.add_bos_token`: the post-processor puts the BOS token first. `None` (the
    /// key is absent): llama.cpp's default for the pre-tokenizer (true for Llama 3).
    pub add_bos: Option<bool>,
}

/// A token that is matched as a whole before BPE (special tokens such as `<|im_start|>`, and
/// non-special added tokens such as Qwen's `<think>`), from `added_tokens`.
#[allow(clippy::struct_excessive_bools)] // the flags of HF's `added_tokens` entries
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    /// Dropped by `decode(.., skip_special = true)`.
    pub special: bool,
    /// Whitespace just before the token is part of the match (not encoded).
    pub lstrip: bool,
    /// Whitespace just after the token is part of the match (not encoded).
    pub rstrip: bool,
    /// Matched only as a whole word (no letter, digit or `_` right before or after).
    pub single_word: bool,
}

/// How text becomes pieces and tokens become bytes.
#[derive(Debug, Clone)]
enum Mode {
    ByteLevel(Pretokenizer),
    Spm(Box<Spm>),
}

/// One part of a post-processor template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Token(u32),
    /// The first text.
    A,
    /// The second text of a pair.
    B,
}

/// A BPE or Unigram tokenizer.
pub struct Tokenizer {
    id_to_token: Vec<String>,
    /// (left id, right id) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Single-character tokens, the starting point of BPE.
    char_ids: HashMap<char, u32>,
    added: Vec<AddedToken>,
    /// Id -> index in `added`.
    added_ids: HashMap<u32, usize>,
    added_first_bytes: [bool; 256],
    /// Byte-level mode: apply NFC to the text between added tokens.
    nfc: bool,
    /// `ignore_merges` (Llama 3): a pre-token that is a vocabulary entry as a whole is that
    /// token, merges or not. The vocabulary, kept only then.
    whole_words: Option<HashMap<String, u32>>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    mode: Mode,
    unigram: Option<Unigram>,
    single: Vec<Part>,
    pair: Vec<Part>,
}

impl fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab", &self.id_to_token.len())
            .field("merges", &self.merges.len())
            .field("added", &self.added.len())
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

/// GPT-2's reversible byte -> printable char map.
fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..=255u8 {
        let printable = matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
        table[b as usize] = if printable {
            char::from(b)
        } else {
            let c = char::from_u32(next).unwrap_or('?');
            next += 1;
            c
        };
    }
    table
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let root =
            quench_serde::json::parse(text).map_err(|e| Error(format!("invalid JSON: {e}")))?;
        Self::from_value(&root)
    }

    /// A tokenizer from a GGUF file's `tokenizer.ggml.*` metadata (byte-level BPE vocabularies,
    /// `tokenizer.ggml.model = gpt2`), through the equivalent `tokenizer.json`.
    pub fn from_gguf(v: &GgufVocab<'_>) -> Result<Self> {
        if v.model != "gpt2" {
            return err(format!(
                "GGUF tokenizer model {} is not supported yet (byte-level BPE only)",
                v.model
            ));
        }
        let pattern = pretok::gguf_pattern(v.pre)
            .ok_or_else(|| Error(format!("GGUF pre-tokenizer {} is not supported yet", v.pre)))?;
        let mut vocab = quench_serde::Map::new();
        let mut added = Vec::new();
        for (id, t) in v.tokens.iter().enumerate() {
            match v.types.get(id).copied().unwrap_or(1) {
                // 3: control (special), 4: user defined; both are matched whole before BPE.
                ty @ (3 | 4) => added.push(
                    quench_serde::json!({"id": id, "content": t.as_str(), "special": ty == 3}),
                ),
                _ => {
                    vocab.insert(t.clone(), Value::from(id as u64));
                }
            }
        }
        let add_bos = v
            .add_bos
            .unwrap_or_else(|| pretok::gguf_ignores_merges(v.pre));
        let post = match (add_bos, v.bos) {
            (true, Some(bos)) => {
                let name = v.tokens.get(bos as usize).cloned().unwrap_or_default();
                let tok = |n: &str| quench_serde::json!({"SpecialToken": {"id": n, "type_id": 0}});
                let seq = |s: &str| quench_serde::json!({"Sequence": {"id": s, "type_id": 0}});
                quench_serde::json!({
                    "type": "TemplateProcessing",
                    "single": [tok(&name), seq("A")],
                    "pair": [tok(&name), seq("A"), tok(&name), seq("B")],
                })
            }
            _ => Value::Null,
        };
        let root = quench_serde::json!({
            // llama.cpp sets ignore_merges for the Llama 3 pre-tokenizers, as their tokenizer.json.
            "model": {"type": "BPE", "vocab": Value::Object(vocab), "merges": v.merges,
                      "ignore_merges": pretok::gguf_ignores_merges(v.pre)},
            "added_tokens": added,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": pattern}},
                {"type": "ByteLevel"},
            ]},
            "post_processor": post,
        });
        Self::from_value(&root)
    }

    /// A tokenizer from a parsed `tokenizer.json`.
    #[allow(clippy::too_many_lines)]
    pub fn from_value(root: &Value) -> Result<Self> {
        let model = root.get("model").ok_or_else(|| Error("no model".into()))?;
        let mut id_to_token = Vec::new();
        let mut token_to_id = HashMap::new();
        let unigram = match model.get("type").and_then(Value::as_str) {
            Some("BPE") => {
                let vocab = model
                    .get("vocab")
                    .and_then(Value::as_object)
                    .ok_or_else(|| Error("no vocab".into()))?;
                id_to_token = vec![String::new(); vocab.len()];
                token_to_id.reserve(vocab.len());
                for (token, id) in vocab {
                    let id = id
                        .as_u64()
                        .ok_or_else(|| Error(format!("bad id for {token}")))?
                        as usize;
                    if id >= id_to_token.len() {
                        id_to_token.resize(id + 1, String::new());
                    }
                    id_to_token[id].clone_from(token);
                    token_to_id.insert(token.clone(), id as u32);
                }
                None
            }
            Some("Unigram") => {
                let u = Unigram::from_config(model, &mut id_to_token)?;
                for (id, t) in id_to_token.iter().enumerate() {
                    token_to_id.entry(t.clone()).or_insert(id as u32);
                }
                Some(u)
            }
            other => return err(format!("model type {other:?} is not supported yet")),
        };

        let mut merges = HashMap::new();
        let list = match (&unigram, model.get("merges").and_then(Value::as_array)) {
            (Some(_), _) => &[][..],
            (None, Some(list)) => list.as_slice(),
            (None, None) => return err("no merges"),
        };
        for (rank, m) in list.iter().enumerate() {
            let (a, b) = match m {
                Value::String(s) => s
                    .split_once(' ')
                    .ok_or_else(|| Error(format!("bad merge {s}")))?,
                Value::Array(pair) if pair.len() == 2 => (
                    pair[0].as_str().unwrap_or_default(),
                    pair[1].as_str().unwrap_or_default(),
                ),
                _ => return err("bad merge entry"),
            };
            let (Some(&ia), Some(&ib), Some(&im)) = (
                token_to_id.get(a),
                token_to_id.get(b),
                token_to_id.get(&format!("{a}{b}")),
            ) else {
                return err(format!("merge {a} {b} refers to unknown tokens"));
            };
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }

        let mut added = Vec::new();
        for t in root
            .get("added_tokens")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let id = t
                .get("id")
                .and_then(Value::as_u64)
                .ok_or_else(|| Error("added token without id".into()))? as u32;
            let content = t
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let flag = |k: &str| t.get(k).and_then(Value::as_bool).unwrap_or(false);
            if id as usize >= id_to_token.len() {
                id_to_token.resize(id as usize + 1, String::new());
            }
            id_to_token[id as usize].clone_from(&content);
            token_to_id.insert(content.clone(), id);
            added.push(AddedToken {
                id,
                content,
                special: flag("special"),
                lstrip: flag("lstrip"),
                rstrip: flag("rstrip"),
                single_word: flag("single_word"),
            });
        }
        // Longest first, so `<|im_start|>` wins over a shorter prefix.
        added.sort_by_key(|a| std::cmp::Reverse(a.content.len()));
        added.retain(|a| !a.content.is_empty());
        let added_ids = added.iter().enumerate().map(|(i, a)| (a.id, i)).collect();
        let mut added_first_bytes = [false; 256];
        for t in &added {
            if let Some(&b) = t.content.as_bytes().first() {
                added_first_bytes[b as usize] = true;
            }
        }

        let byte_to_char = byte_chars();
        let char_to_byte = byte_to_char
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, b as u8))
            .collect();
        let char_ids: HashMap<char, u32> = token_to_id
            .iter()
            .filter_map(|(t, id)| {
                let mut chars = t.chars();
                match (chars.next(), chars.next()) {
                    (Some(c), None) => Some((c, *id)),
                    _ => None,
                }
            })
            .collect();
        let (single, pair) = post_processor(root.get("post_processor"), &token_to_id)?;
        let mut nfc = false;
        let mode = match Spm::from_config(root, model, &token_to_id)? {
            Some(s) => Mode::Spm(Box::new(s)),
            None if unigram.is_some() => {
                return err("a Unigram model needs a Metaspace pre-tokenizer");
            }
            None => {
                nfc = byte_level_normalizer(root.get("normalizer"))?;
                // Every byte must have its character token, or input would be dropped.
                if let Some(b) = (0..256).find(|&b| !char_ids.contains_key(&byte_to_char[b])) {
                    return err(format!(
                        "the vocabulary has no token for byte {b:#04x} ('{}')",
                        byte_to_char[b]
                    ));
                }
                Mode::ByteLevel(Pretokenizer::from_config(root.get("pre_tokenizer"))?)
            }
        };
        let ignore_merges = model
            .get("ignore_merges")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let whole_words =
            (ignore_merges && matches!(mode, Mode::ByteLevel(_))).then_some(token_to_id);
        Ok(Self {
            id_to_token,
            merges,
            char_ids,
            added,
            added_ids,
            added_first_bytes,
            nfc,
            whole_words,
            byte_to_char,
            char_to_byte,
            mode,
            unigram,
            single,
            pair,
        })
    }

    /// Ids in the vocabulary: the highest id, of the model vocabulary or an added token, + 1 (ids
    /// without a token decode to nothing). Not the model's embedding rows, which are often
    /// padded past it (Qwen: 151,936 rows for 151,669 ids); callers use it as an id bound.
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// The text of token `id` as stored in the vocabulary (byte-level tokens in GPT-2's
    /// printable byte characters, `SentencePiece` tokens with `▁`).
    pub fn token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(String::as_str)
    }

    /// Id of a special added token (`"special": true`) by its text.
    pub fn special(&self, content: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|t| t.special && t.content == content)
            .map(|t| t.id)
    }

    /// Id of any added token, special or not (Qwen3's `</think>` is not special), by its text.
    pub fn added_token(&self, content: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|t| t.content == content)
            .map(|t| t.id)
    }

    /// Encodes `text`. With `add_special`, the post-processor's tokens are added (for
    /// Qwen3-Embedding that is the trailing `<|endoftext|>` its pooling relies on).
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        if !add_special {
            return self.encode_text(text);
        }
        Self::apply(&self.single, &self.encode_text(text), &[])
    }

    /// Encodes a text pair with the post-processor's pair template (a cross-encoder's
    /// `<s> a </s></s> b </s>`); without one, the two encodings back to back.
    pub fn encode_pair(&self, a: &str, b: &str) -> Vec<u32> {
        let (a, b) = (self.encode_text(a), self.encode_text(b));
        if self.pair.is_empty() {
            return [a, b].concat();
        }
        Self::apply(&self.pair, &a, &b)
    }

    fn apply(template: &[Part], a: &[u32], b: &[u32]) -> Vec<u32> {
        if template.is_empty() {
            return a.to_vec();
        }
        let mut out = Vec::with_capacity(a.len() + b.len() + template.len());
        for part in template {
            match part {
                Part::Token(id) => out.push(*id),
                Part::A => out.extend_from_slice(a),
                Part::B => out.extend_from_slice(b),
            }
        }
        out
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut start = 0;
        let mut i = 0;
        let bytes = text.as_bytes();
        let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        while i < bytes.len() {
            if self.added_first_bytes[bytes[i] as usize]
                && let Some(t) = self.added.iter().find(|t| {
                    text[i..].starts_with(t.content.as_str())
                        && !(t.single_word
                            && (word(text[..i].chars().next_back())
                                || word(text[i + t.content.len()..].chars().next())))
                })
            {
                let mut cut = i;
                if t.lstrip {
                    cut = start + text[start..i].trim_end().len();
                }
                self.encode_section(&text[start..cut], start == 0, &mut out);
                out.push(t.id);
                i += t.content.len();
                if t.rstrip {
                    i = text.len() - text[i..].trim_start().len();
                }
                start = i;
                continue;
            }
            i += 1;
        }
        self.encode_section(&text[start..], start == 0, &mut out);
        out
    }

    /// Encodes text between added tokens (`first`: it starts the input).
    fn encode_section(&self, text: &str, first: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match &self.mode {
            Mode::ByteLevel(pretok) => {
                let text = if self.nfc {
                    nfc::nfc(text)
                } else {
                    std::borrow::Cow::Borrowed(text)
                };
                for piece in pretok.split(&text) {
                    if let Some(words) = &self.whole_words {
                        let word: String = piece
                            .bytes()
                            .map(|b| self.byte_to_char[b as usize])
                            .collect();
                        if let Some(&id) = words.get(&word) {
                            out.push(id);
                            continue;
                        }
                    }
                    let mut ids: Vec<u32> = piece
                        .bytes()
                        .filter_map(|b| self.char_ids.get(&self.byte_to_char[b as usize]).copied())
                        .collect();
                    self.bpe(&mut ids);
                    out.extend_from_slice(&ids);
                }
            }
            Mode::Spm(s) => {
                for piece in s.pieces(text, first) {
                    match &self.unigram {
                        Some(u) => u.encode(&piece, out),
                        None => self.encode_spm_piece(s, &piece, out),
                    }
                }
            }
        }
    }

    fn encode_spm_piece(&self, s: &Spm, piece: &str, out: &mut Vec<u32>) {
        let mut ids = Vec::with_capacity(piece.len());
        for c in piece.chars() {
            if let Some(&id) = self.char_ids.get(&c) {
                ids.push(id);
            } else if let Some(bytes) = &s.bytes {
                let mut buf = [0u8; 4];
                ids.extend(c.encode_utf8(&mut buf).bytes().map(|b| bytes[b as usize]));
            } else if let Some(unk) = s.unk {
                // fuse_unk: one <unk> for a run.
                if ids.last() != Some(&unk) {
                    ids.push(unk);
                }
            }
        }
        self.bpe(&mut ids);
        out.extend_from_slice(&ids);
    }

    /// Merges the lowest-ranked adjacent pair (leftmost first among equal ranks) until none is
    /// left, as HF `tokenizers` does: a linked list of symbols and a heap of candidate pairs,
    /// O(n log n) in the piece length.
    fn bpe(&self, ids: &mut Vec<u32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let n = ids.len();
        if n < 2 {
            return;
        }
        // Symbol i: ids[i], with neighbours; `usize::MAX` = none. A merged-away symbol is dead.
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (1..=n)
            .map(|i| if i == n { usize::MAX } else { i })
            .collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, ids: &[u32], l: usize, r: usize| {
            if let Some(&(rank, merged)) = self.merges.get(&(ids[l], ids[r])) {
                heap.push(Reverse((rank, l, r, ids[l], ids[r], merged)));
            }
        };
        for i in 0..n - 1 {
            push(&mut heap, ids, i, i + 1);
        }
        while let Some(Reverse((_, l, r, a, b, merged))) = heap.pop() {
            // Stale: a side was merged away or changed since this pair was queued.
            if !alive[l] || !alive[r] || next[l] != r || ids[l] != a || ids[r] != b {
                continue;
            }
            ids[l] = merged;
            alive[r] = false;
            next[l] = next[r];
            if next[r] != usize::MAX {
                prev[next[r]] = l;
            }
            if prev[l] != usize::MAX {
                push(&mut heap, ids, prev[l], l);
            }
            if next[l] != usize::MAX {
                push(&mut heap, ids, l, next[l]);
            }
        }
        let mut k = 0;
        for i in 0..n {
            if alive[i] {
                ids[k] = ids[i];
                k += 1;
            }
        }
        ids.truncate(k);
    }

    /// Decodes ids to text; invalid UTF-8 (a token cut mid-character) becomes U+FFFD. A
    /// `SentencePiece` decoder's leading-space strip applies here (to the whole text).
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let bytes = self.decode_bytes(ids, skip_special);
        let text = match (&self.mode, bytes.first()) {
            (Mode::Spm(s), Some(b' ')) if s.strip_first => &bytes[1..],
            _ => &bytes[..],
        };
        String::from_utf8_lossy(text).into_owned()
    }

    /// Decodes ids to raw bytes (for streaming, where a character may span tokens). Token by
    /// token: no leading-space strip.
    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(t) = self.added_ids.get(&id).map(|&i| &self.added[i]) {
                if !(skip_special && t.special) {
                    bytes.extend_from_slice(t.content.as_bytes());
                }
                continue;
            }
            let Some(token) = self.id_to_token.get(id as usize) else {
                continue;
            };
            match &self.mode {
                Mode::ByteLevel(_) => {
                    bytes.extend(token.chars().filter_map(|c| self.char_to_byte.get(&c)));
                }
                Mode::Spm(s) => {
                    if let Some(b) = byte_token(token) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        for c in token.chars() {
                            let c = if c == s.space { ' ' } else { c };
                            bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
        }
        bytes
    }
}

/// `<0xHH>` -> the byte.
fn byte_token(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Reads `TemplateProcessing` (possibly inside a `Sequence`) into the single and pair
/// templates (empty: the text as it is).
fn post_processor(
    config: Option<&Value>,
    ids: &HashMap<String, u32>,
) -> Result<(Vec<Part>, Vec<Part>)> {
    let Some(config) = config.filter(|c| !matches!(c, Value::Null)) else {
        return Ok((vec![], vec![]));
    };
    match config.get("type").and_then(Value::as_str) {
        Some("Sequence") => {
            for p in config
                .get("processors")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let found = post_processor(Some(p), ids)?;
                if !found.0.is_empty() || !found.1.is_empty() {
                    return Ok(found);
                }
            }
            Ok((vec![], vec![]))
        }
        Some("TemplateProcessing") => {
            let template = |key: &str| -> Result<Vec<Part>> {
                let mut parts = Vec::new();
                for part in config
                    .get(key)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if let Some(seq) = part.pointer("/Sequence/id").and_then(Value::as_str) {
                        parts.push(if seq == "B" { Part::B } else { Part::A });
                    } else if let Some(name) =
                        part.pointer("/SpecialToken/id").and_then(Value::as_str)
                    {
                        // The template's `special_tokens` map gives the ids (possibly several);
                        // without an entry, the name is the token text.
                        let listed = config
                            .get("special_tokens")
                            .and_then(|m| m.get(name))
                            .and_then(|t| t.get("ids"));
                        if let Some(list) = listed.and_then(Value::as_array) {
                            for v in list {
                                let id = v.as_u64().ok_or_else(|| {
                                    Error(format!("bad id for special token {name}"))
                                })?;
                                parts.push(Part::Token(id as u32));
                            }
                        } else {
                            let id = *ids
                                .get(name)
                                .ok_or_else(|| Error(format!("unknown special token {name}")))?;
                            parts.push(Part::Token(id));
                        }
                    }
                }
                Ok(parts)
            };
            Ok((template("single")?, template("pair")?))
        }
        Some("ByteLevel") | None => Ok((vec![], vec![])),
        Some(other) => err(format!("post-processor {other} is not supported yet")),
    }
}

/// The normaliser of a byte-level tokenizer: none, or `NFC` (alone or in a `Sequence`). Returns
/// whether NFC applies; anything else would tokenize differently from HF, so it is refused.
fn byte_level_normalizer(config: Option<&Value>) -> Result<bool> {
    let Some(config) = config.filter(|c| !matches!(c, Value::Null)) else {
        return Ok(false);
    };
    match config.get("type").and_then(Value::as_str) {
        Some("NFC") => Ok(true),
        Some("Sequence") => {
            let mut nfc = false;
            for n in config
                .get("normalizers")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                nfc |= byte_level_normalizer(Some(n))?;
            }
            Ok(nfc)
        }
        other => err(format!(
            "normalizer {other:?} is not supported with a byte-level model (NFC is)"
        )),
    }
}
