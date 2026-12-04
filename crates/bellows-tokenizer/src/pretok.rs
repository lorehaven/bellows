//! The split ("pre-tokenizer") step, matched by hand.
//!
//! Qwen2/3 use (and Llama 3 the same with `\p{N}{1,3}`):
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ` ?[^\s\p{L}\p{N}]+[\r\n]*`
//!   | \s*[\r\n]+ | \s+(?!\S) | \s+
//! ```
//!
//! Qwen3.5 has letters and combining marks together (`[\p{L}\p{M}]+`, and `\p{M}` out of the
//! punctuation class). Alternatives are tried in order at each position, as a backtracking regex
//! engine would. `\p{L}`/`\p{M}` come from generated tables (`unicode.rs`), `\p{N}` and `\s` from
//! `char::is_numeric`/`is_whitespace` (the same Unicode properties).

use quench_serde::Value;

use crate::unicode::{LETTER, MARK, in_ranges};
use crate::{Error, Result};

/// The split pattern family, chosen from `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pretokenizer {
    /// Longest run of digits kept together (1 for Qwen, 3 for Llama 3).
    max_digits: usize,
    /// Combining marks count as letters (Qwen3.5).
    marks: bool,
}

const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn is_l(c: char) -> bool {
    in_ranges(LETTER, c)
}

fn is_m(c: char) -> bool {
    in_ranges(MARK, c)
}

fn is_n(c: char) -> bool {
    c.is_numeric()
}

fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

impl Pretokenizer {
    pub const fn qwen() -> Self {
        Self {
            max_digits: 1,
            marks: false,
        }
    }

    pub const fn qwen35() -> Self {
        Self {
            max_digits: 1,
            marks: true,
        }
    }

    pub const fn llama3() -> Self {
        Self {
            max_digits: 3,
            marks: false,
        }
    }

    /// Recognises the pre-tokenizer of a `tokenizer.json`.
    pub fn from_config(config: Option<&Value>) -> Result<Self> {
        let config = config.ok_or_else(|| Error("no pre_tokenizer".into()))?;
        let mut patterns = Vec::new();
        collect_patterns(config, &mut patterns);
        match patterns.as_slice() {
            [p] if p == QWEN => Ok(Self::qwen()),
            [p] if p == QWEN35 => Ok(Self::qwen35()),
            [p] if p == LLAMA3 => Ok(Self::llama3()),
            _ => Err(Error(format!(
                "pre-tokenizer pattern {patterns:?} is not supported yet"
            ))),
        }
    }

    /// Splits `text` into pieces that BPE encodes independently.
    pub fn split<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let at = |i: usize| chars.get(i).map_or(text.len(), |c| c.0);
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let end = self.match_at(&chars, i);
            out.push(&text[at(i)..at(end)]);
            i = end;
        }
        out
    }

    /// End (exclusive, in chars) of the match starting at `i`.
    fn match_at(&self, chars: &[(usize, char)], i: usize) -> usize {
        let n = chars.len();
        let c = |j: usize| chars[j].1;
        let run = |from: usize, pred: &dyn Fn(char) -> bool| {
            let mut j = from;
            while j < n && pred(c(j)) {
                j += 1;
            }
            j
        };
        let first = c(i);
        let marks = self.marks;
        let word = |ch: char| is_l(ch) || (marks && is_m(ch));

        // 'contractions, Unicode case-insensitive as HF's `(?i:...)`: besides ASCII case, the
        // long s (U+017F) folds to `s`; no other character folds to these letters.
        let fold = |ch: char| {
            if ch == '\u{17F}' {
                's'
            } else {
                ch.to_ascii_lowercase()
            }
        };
        if first == '\'' && i + 1 < n {
            let a = fold(c(i + 1));
            if matches!(a, 's' | 't' | 'm' | 'd') {
                return i + 2;
            }
            if i + 2 < n {
                let b = fold(c(i + 2));
                if matches!((a, b), ('r' | 'v', 'e') | ('l', 'l')) {
                    return i + 3;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+ (Qwen3.5: [\p{L}\p{M}]+; a leading mark is part of the run)
        if word(first) {
            return run(i, &word);
        }
        if !is_crlf(first) && !is_n(first) && i + 1 < n && word(c(i + 1)) {
            return run(i + 1, &word);
        }
        // \p{N}{1,max}
        if is_n(first) {
            return run(i, &is_n).min(i + self.max_digits);
        }
        // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let other = |ch: char| !ch.is_whitespace() && !word(ch) && !is_n(ch);
        let from = if first == ' ' { i + 1 } else { i };
        let end = run(from, &other);
        if end > from {
            return run(end, &is_crlf);
        }
        // The rest all start with whitespace.
        let ws_end = run(i, &char::is_whitespace);
        if ws_end == i {
            return i + 1; // unreachable for valid input; never stall
        }
        // \s*[\r\n]+ : up to and including the last newline of the run
        if let Some(last) = (i..ws_end).rev().find(|&j| is_crlf(c(j))) {
            return last + 1;
        }
        // \s+(?!\S) : the run, leaving its last char to prefix the next word
        if ws_end == n {
            return ws_end;
        }
        if ws_end - i >= 2 {
            return ws_end - 1;
        }
        // \s+
        ws_end
    }
}

fn collect_patterns(config: &Value, out: &mut Vec<String>) {
    match config.get("type").and_then(Value::as_str) {
        Some("Sequence") => {
            for p in config
                .get("pretokenizers")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                collect_patterns(p, out);
            }
        }
        Some("Split") => {
            if let Some(p) = config.pointer("/pattern/Regex").and_then(Value::as_str) {
                out.push(p.to_string());
            }
        }
        _ => {}
    }
}

/// The split pattern of a llama.cpp pre-tokenizer name (`tokenizer.ggml.pre`).
/// The GGUF pre-tokenizers whose models encode a whole-vocabulary word as one token
/// (`ignore_merges`), and that add BOS when the file does not say (llama.cpp's defaults).
pub(crate) fn gguf_ignores_merges(pre: &str) -> bool {
    matches!(pre, "llama-bpe" | "llama3" | "smaug-bpe")
}

pub(crate) fn gguf_pattern(pre: &str) -> Option<&'static str> {
    match pre {
        "qwen2" => Some(QWEN),
        "qwen35" => Some(QWEN35),
        "llama-bpe" | "llama3" | "smaug-bpe" => Some(LLAMA3),
        _ => None,
    }
}
