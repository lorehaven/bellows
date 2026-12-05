---
title: bellows-tokenizer
parent: Crates
nav_order: 8
has_children: true
permalink: /crates/bellows-tokenizer/
---

`bellows-tokenizer` (crate `bellows_tokenizer`) turns text into token ids and back for the models Bellows runs. It reads Hugging Face `tokenizer.json` files and the `tokenizer.ggml.*` vocabulary of GGUF files, and replaces the Rust `tokenizers` crate (and its regex and Unicode dependencies) with a small hand-written implementation of the parts these models use.

* Version: `0.4.0`. Edition 2024. `rust-version = "1.90"`. License MIT. No features. `unsafe_code = "forbid"` (workspace lint).
* Models: byte-level BPE (Qwen2/2.5/3/3.5, Llama 3), SentencePiece-style BPE with byte fallback (Llama 2, Mistral, Bielik), Unigram (XLM-RoBERTa: bge-reranker, multilingual-e5).
* Pre-tokenizer split patterns are matched by hand, not by a regex engine: exactly three patterns are recognised (Qwen2/3, Qwen3.5, Llama 3). See [Formats](formats.md).
* Added/special tokens are matched whole before BPE; `TemplateProcessing` post-processors (single and pair templates) are applied on request.
* GGUF: byte-level BPE vocabularies (`tokenizer.ggml.model = gpt2`) only.
* Not implemented: byte-level normalisers other than `NFC` (refused at load), WordPiece, Unigram byte fallback, GGUF SentencePiece (`llama`) vocabularies (refused at load), and added tokens with `normalized: true` are matched against the raw text (as `normalized: false`).

## Install

```toml
[dependencies]
bellows-tokenizer = { version = "0.1", registry = "ennor" }   # in the workspace: { workspace = true }
```

## Dependencies

| Crate | Kind | Why |
|---|---|---|
| `quench-serde` (0.1.10) | normal and dev | `json::parse` and `Value` for `tokenizer.json`; `json!` and `Map` to build the equivalent `tokenizer.json` of a GGUF vocabulary |

Unicode letter and mark tables are generated into `src/unicode.rs` (Unicode 16.0.0, from Python's `unicodedata`, by `scripts/unicode_tables.py`); base64 and the SentencePiece normalisation trie are decoded by hand. No other dependencies.

Users in the workspace: [bellows-model](../bellows-model/index.md) (`gguf_model::tokenizer` builds a `GgufVocab`), [bellows-chat](../bellows-chat/index.md) (incremental detokenisation), [bellows-server](../bellows-server/index.md) and the `bellows` CLI.

## Where to go next

* [Usage](usage.md): loading, encoding, decoding, streaming, pairs, GGUF.
* [API reference](api.md): every public item and every error text.
* [Formats](formats.md): what of `tokenizer.json` is supported, refused or ignored, and how a GGUF vocabulary becomes a tokenizer.
* [Internals](internals.md): the split matcher, BPE merging, SentencePiece normalisation, the Unigram Viterbi search.
* [Testing](testing.md)

## Minimal example

```rust
use std::path::Path;
use bellows_tokenizer::Tokenizer;

let tok = Tokenizer::from_file(Path::new("Qwen3-Embedding-0.6B/tokenizer.json"))?;
let ids = tok.encode("Hello world!", false);
assert_eq!(ids, [9707, 1879, 0]);
assert_eq!(tok.decode(&ids, false), "Hello world!");
assert_eq!(tok.special("<|im_start|>"), Some(151_644));
# Ok::<(), bellows_tokenizer::Error>(())
```

(Ids from `tests/data/qwen3_cases.json`, which holds `encode(text, true)`: the same ids followed by `<|endoftext|>` 151643.)
