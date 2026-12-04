---
title: API reference
parent: bellows-tokenizer
grand_parent: Crates
nav_order: 2
---

Everything public is at the crate root. The modules `pretok`, `spm` and `unicode` are private; of them only `Pretokenizer` is re-exported (`pub use pretok::Pretokenizer`). In particular `pretok::gguf_pattern` (the `tokenizer.ggml.pre` name to split-pattern map) is `pub(crate)`; it is documented on [Formats](formats.md#gguf-vocabularies) and [Internals](internals.md).

No item is `unsafe`, feature-gated or `#[must_use]`. All public types are `Send + Sync` (they own only `String`s, `Vec`s, `HashMap`s and plain data). `Tokenizer` is not `Clone`; share it behind an `Arc`.

Public items, in source order: [`Error`](#error), [`Result`](#result), [`GgufVocab`](#ggufvocab), [`AddedToken`](#addedtoken), [`Tokenizer`](#tokenizer) and its 11 methods, [`Pretokenizer`](#pretokenizer) and its 5 methods.

## `Error`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error;        // "tokenizer: {0}"
impl std::error::Error for Error {}
```

The one error type: a message. `Display` prefixes `tokenizer: `; the field holds the bare message (callers such as `bellows-model` read `e.0`). All errors come from construction; encoding and decoding cannot fail.

Every message, by where it is raised (`{...}` is filled in; `{x:?}` uses `Debug`, so an absent JSON string shows as `None` and a present one as `Some("...")`):

| Raised by | Message |
|---|---|
| `from_file` | `{path}: {io error}` |
| `from_json` | `invalid JSON: {parse error}` |
| `from_gguf` | `GGUF tokenizer model {model} is not supported yet (byte-level BPE only)` |
| `from_gguf` | `GGUF pre-tokenizer {pre} is not supported yet` |
| model | `no model` |
| model | `model type {type:?} is not supported yet` |
| BPE model | `no vocab`; `bad id for {token}`; `no merges` |
| BPE merges | `bad merge {s}` (a string without a space); `bad merge entry` (neither a string nor a 2-element array); `merge {a} {b} refers to unknown tokens` (`a`, `b` or `ab` not in the vocabulary) |
| Unigram model | `no vocab`; `bad Unigram vocab entry`; `bad Unigram score`; `Unigram without unk_id`; `Unigram byte_fallback is not supported yet`; `a Unigram model needs a Metaspace pre-tokenizer` |
| `added_tokens` | `added token without id` |
| `post_processor` | `unknown special token {name}`; `post-processor {type} is not supported yet` |
| byte-level `pre_tokenizer` | `no pre_tokenizer`; `pre-tokenizer pattern {patterns:?} is not supported yet` |
| SentencePiece setup | `Metaspace inside a pre-tokenizer sequence is not supported yet`; `Metaspace prepend_scheme {scheme}`; `Replace normaliser without content`; `byte_fallback without <0x{HH}>` |
| SentencePiece normalisers | `normaliser {type:?} is not supported yet`; `Replace pattern {regex:?} is not supported yet`; `bad precompiled_charsmap`; `bad precompiled_charsmap header` |

## `Result`

```rust
pub type Result<T> = std::result::Result<T, Error>;
```

## `GgufVocab`

```rust
#[derive(Debug, Clone, Copy)]
pub struct GgufVocab<'a> {
    /// `tokenizer.ggml.model` (`gpt2` for byte-level BPE).
    pub model: &'a str,
    /// `tokenizer.ggml.pre` (llama.cpp's pre-tokenizer name: `qwen2`, `qwen35`, `llama-bpe`).
    pub pre: &'a str,
    pub tokens: &'a [String],
    /// `tokenizer.ggml.token_type` (1 normal, 3 control, 4 user defined, ...).
    pub types: &'a [i64],
    pub merges: &'a [String],
    pub bos: Option<u32>,
    pub add_bos: Option<bool>,
}
```

The vocabulary part of a GGUF file's metadata, borrowed, for [`Tokenizer::from_gguf`](#tokenizerfrom_gguf). The caller reads the keys (this crate does not parse GGUF):

| Field | GGUF key |
|---|---|
| `model` | `tokenizer.ggml.model` |
| `pre` | `tokenizer.ggml.pre` |
| `tokens` | `tokenizer.ggml.tokens` (index = id) |
| `types` | `tokenizer.ggml.token_type` (index = id; missing entries count as 1, normal) |
| `merges` | `tokenizer.ggml.merges` (`"a b"` strings, in rank order) |
| `bos` | `tokenizer.ggml.bos_token_id` |
| `add_bos` | `tokenizer.ggml.add_bos_token`; `None` when the key is absent: llama.cpp's default, true for the Llama 3 pre-tokenizers (`llama-bpe`, `llama3`, `smaug-bpe`), false otherwise |

(In the source, the doc comment "A token that is matched as a whole before BPE (special tokens such as `<|im_start|>`)." sits above this struct's own comment; it belongs to `AddedToken`.)

## `AddedToken`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
}
```

A token matched as a whole before BPE (special tokens such as `<|im_start|>`, and non-special added tokens). `special` controls only whether `decode(.., skip_special = true)` drops it. The type is public but no public method returns it; the `Tokenizer` keeps its list private.

## `Tokenizer`

```rust
pub struct Tokenizer { /* private */ }
impl fmt::Debug for Tokenizer;   // Tokenizer { vocab, merges, added, mode, .. } with counts
```

A BPE or Unigram tokenizer. Immutable after construction; every method takes `&self`.

### `Tokenizer::from_file`

```rust
pub fn from_file(path: &Path) -> Result<Self>
```

Reads `path` as UTF-8 (`std::fs::read_to_string`) and calls `from_json`. I/O errors become `Error("{path}: {e}")`.

### `Tokenizer::from_json`

```rust
pub fn from_json(text: &str) -> Result<Self>
```

Parses `text` with `quench_serde::json::parse` (`invalid JSON: {e}` on failure) and calls `from_value`.

### `Tokenizer::from_gguf`

```rust
pub fn from_gguf(v: &GgufVocab<'_>) -> Result<Self>
```

A tokenizer from a GGUF file's `tokenizer.ggml.*` metadata, through the equivalent `tokenizer.json`: byte-level BPE only (`model == "gpt2"`), with `pre` mapped to one of the three known split patterns. Token types 3 (control) and 4 (user defined) become added tokens (`special` = type 3); with `add_bos` and a `bos`, a `TemplateProcessing` post-processor that prepends the BOS token (single: `BOS A`; pair: `BOS A BOS B`). Details: [Formats](formats.md#gguf-vocabularies).

### `Tokenizer::from_value`

```rust
pub fn from_value(root: &Value) -> Result<Self>
```

A tokenizer from a parsed `tokenizer.json` (`quench_serde::Value`). Reads `model` (`BPE` or `Unigram`), `added_tokens`, `normalizer`, `pre_tokenizer`, `post_processor` and `decoder`; everything it supports, refuses or ignores is listed on [Formats](formats.md).

### `Tokenizer::vocab_size`

```rust
pub fn vocab_size(&self) -> usize
```

Number of id slots: the number of model vocabulary entries, or one more than the highest id of the vocabulary and the added tokens if that is larger (normally the two agree). Ids with no token (a gap in a BPE vocabulary) are counted and decode to nothing. It is not the model's embedding row count, which is often padded past it (Qwen3: 151,936 rows, 151,669 ids). Bellows uses it only as an id bound: `/detokenize` rejects ids at or above it, and guided decoding reads the bytes of every id below it (logit rows past it have no text).

### `Tokenizer::token`

```rust
pub fn token(&self, id: u32) -> Option<&str>
```

The token string of `id` as stored (byte-level tokens in GPT-2's printable-character alphabet, e.g. `Ġworld`; SentencePiece tokens with `▁`; added tokens as written). `None` past `vocab_size`; `Some("")` for an id in a gap.

### `Tokenizer::special`

```rust
pub fn special(&self, content: &str) -> Option<u32>
```

The id of a **special** added token (`"special": true`) by its exact text. `None` for ordinary vocabulary tokens and for non-special added tokens (Qwen3's `<think>`/`</think>`). Linear search.

### `Tokenizer::added_token`

```rust
pub fn added_token(&self, content: &str) -> Option<u32>
```

The id of any added token by its exact text, special or not (bellows-server finds `</think>` with it). Linear search.

### `Tokenizer::encode`

```rust
pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32>
```

Encodes `text`:

1. Added tokens are found first, longest content first at each position, anywhere in the text (they are never split), honouring `lstrip`, `rstrip` and `single_word` ([Formats](formats.md#added_tokens)).
2. The text between them is encoded by the model: byte-level (NFC if the file asks for it, split pattern, then BPE over byte characters) or SentencePiece (normalisers, `▁` for spaces, then BPE with byte fallback, or Unigram).
3. With `add_special`, the post-processor's single template is applied (for Qwen3-Embedding: the trailing `<|endoftext|>` its pooling relies on); without a template, nothing is added.

Never fails. Byte-level mode represents every byte (loading checks it). In SentencePiece BPE a character with no token becomes its byte-fallback ids, or `<unk>` (runs fused to one); with neither it is dropped, as HF `tokenizers` does.

### `Tokenizer::encode_pair`

```rust
pub fn encode_pair(&self, a: &str, b: &str) -> Vec<u32>
```

Encodes a text pair with the post-processor's pair template (a cross-encoder's `<s> a </s></s> b </s>`); without a pair template, the two encodings back to back. Special tokens are always added when the template exists (there is no `add_special` flag).

### `Tokenizer::decode`

```rust
pub fn decode(&self, ids: &[u32], skip_special: bool) -> String
```

Decodes ids to text: `decode_bytes`, then, for SentencePiece tokenizers whose decoder strips the first space, one leading space of the whole text is removed; invalid UTF-8 (a token sequence cut mid-character) becomes U+FFFD (`String::from_utf8_lossy`).

### `Tokenizer::decode_bytes`

```rust
pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8>
```

Decodes ids to raw bytes, token by token, for streaming where a character may span tokens. Per id: an added token gives its content (or nothing if `skip_special` and it is special); a byte-level token maps each character back through GPT-2's byte table; a SentencePiece token `<0xHH>` gives that byte, any other token its UTF-8 with the space marker replaced by `' '`. Unknown ids are skipped. No leading-space strip.

## `Pretokenizer`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pretokenizer { /* private: max_digits, marks */ }
```

The split ("pre-tokenizer") step of byte-level BPE, matched by hand: one of three pattern families (the regexes are on [Formats](formats.md#split-patterns)).

### `Pretokenizer::qwen`

```rust
pub const fn qwen() -> Self
```

The Qwen2/2.5/3 pattern: digits one at a time, combining marks not part of words.

### `Pretokenizer::qwen35`

```rust
pub const fn qwen35() -> Self
```

The Qwen3.5 pattern: letters and combining marks together (`[\p{L}\p{M}]+`), marks removed from the punctuation class.

### `Pretokenizer::llama3`

```rust
pub const fn llama3() -> Self
```

The Llama 3 pattern: as Qwen, but runs of up to 3 digits (`\p{N}{1,3}`).

### `Pretokenizer::from_config`

```rust
pub fn from_config(config: Option<&Value>) -> Result<Self>
```

Recognises the `pre_tokenizer` of a `tokenizer.json`: collects the `pattern.Regex` of every `Split` (inside `Sequence`s too) and requires exactly one, equal character for character to one of the three known patterns. `None` -> `no pre_tokenizer`; anything else (no `Split`, two `Split`s, another regex, a `pattern.String`) -> `pre-tokenizer pattern [...] is not supported yet`. Other members of the sequence (`ByteLevel`, ...) are ignored.

### `Pretokenizer::split`

```rust
pub fn split<'t>(&self, text: &'t str) -> Vec<&'t str>
```

Splits `text` into the pieces BPE encodes independently. The pieces are non-empty, contiguous and cover `text` exactly. Never fails or panics.

```rust
use bellows_tokenizer::Pretokenizer;
assert_eq!(Pretokenizer::qwen().split(" ...\n"), [" ...\n"]);
assert_eq!(Pretokenizer::qwen().split("trail  "), ["trail", "  "]);
```
