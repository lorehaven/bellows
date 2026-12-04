---
title: Usage
parent: bellows-tokenizer
grand_parent: Crates
nav_order: 1
---

## 1. Load a `tokenizer.json` and round-trip text

```rust
use std::path::Path;
use bellows_tokenizer::Tokenizer;

let tok = Tokenizer::from_file(Path::new("tokenizer.json"))?;
let ids = tok.encode("I'm sure you're RIGHT, it'LL work.", false);
let text = tok.decode(&ids, false);
assert_eq!(text, "I'm sure you're RIGHT, it'LL work.");
println!("{} tokens, vocabulary {}", ids.len(), tok.vocab_size());
# Ok::<(), bellows_tokenizer::Error>(())
```

`from_file` reads the whole file as UTF-8 and parses it with `quench-serde`. Loading fails with an [`Error`](api.md#error) for anything the crate does not implement (an unknown pre-tokenizer pattern, a normaliser it lacks, a `WordPiece` model, ...), never by silently tokenising differently in those cases; see [Formats](formats.md) for the parts that are ignored rather than refused.

Pitfall: `vocab_size()` is the highest id + 1 over the model vocabulary and the added tokens, which is not the model's embedding size (that is often padded).

## 2. Encoding for a model: special tokens

```rust
let with = tok.encode("Hello world!", true);    // applies the post-processor's single template
let without = tok.encode("Hello world!", false);
// Qwen3-Embedding's post-processor appends <|endoftext|> (151643), which its pooling relies on
assert_eq!(with, [9707, 1879, 0, 151_643]);
assert_eq!(without, [9707, 1879, 0]);
```

`add_special = true` applies the `TemplateProcessing` single template (a BOS for Llama-style tokenizers, `<s> ... </s>` for XLM-RoBERTa); a tokenizer without one encodes the text unchanged. Special tokens written in the text itself (`<|im_start|>`, `<s>`) are always recognised and become their ids, whatever `add_special` is: chat templates rely on this.

## 3. Decoding, with and without special tokens

```rust
let ids = [151_644u32, 9707];                     // <|im_start|> Hello
assert_eq!(tok.decode(&ids, true), "Hello");      // skip_special drops tokens marked "special"
assert_eq!(tok.decode(&ids, false), "<|im_start|>Hello");
```

Only added tokens with `"special": true` are skipped. Unknown ids (past the vocabulary) are skipped silently. Invalid UTF-8 (an id sequence that ends inside a character) becomes U+FFFD in `decode`.

## 4. Streaming: decode bytes, not strings

A multi-byte character can be split across tokens, so a streaming detokeniser works on bytes and emits text only when it is complete. [bellows-chat](../bellows-chat/index.md) does this; the core is:

```rust
let mut pending: Vec<u8> = Vec::new();
for id in generated_ids {
    pending.extend(tok.decode_bytes(&[id], true));
    match std::str::from_utf8(&pending) {
        Ok(s) => { print!("{s}"); pending.clear(); }
        Err(e) if e.error_len().is_none() => {}               // incomplete character: wait
        Err(_) => { print!("{}", String::from_utf8_lossy(&pending)); pending.clear(); }
    }
}
```

Pitfall: `decode_bytes` works token by token and never strips the leading space that a SentencePiece decoder removes (`decode` does, once, for the whole text). Decoding a SentencePiece stream token by token therefore starts with a space; the caller drops it.

## 5. Text pairs (cross-encoders, rerankers)

```rust
let tok = Tokenizer::from_file(Path::new("bge-reranker-v2-m3/tokenizer.json"))?;
let ids = tok.encode_pair("what is a panda?", "The giant panda is a bear species.");
// XLM-RoBERTa pair template: <s> a </s> </s> b </s>
assert_eq!(ids.first(), tok.special("<s>").as_ref());
# Ok::<(), bellows_tokenizer::Error>(())
```

Without a pair template the two encodings are concatenated with nothing between them.

## 6. A tokenizer from a GGUF file

```rust
use bellows_tokenizer::{GgufVocab, Tokenizer};

// normally read from the GGUF metadata; see bellows_model::gguf_model::tokenizer
let tokens: Vec<String> = /* tokenizer.ggml.tokens */;
let types: Vec<i64> = /* tokenizer.ggml.token_type */;
let merges: Vec<String> = /* tokenizer.ggml.merges, "a b" each */;
let vocab = GgufVocab {
    model: "gpt2",               // tokenizer.ggml.model
    pre: "qwen2",                // tokenizer.ggml.pre
    tokens: &tokens,
    types: &types,
    merges: &merges,
    bos: None,                   // tokenizer.ggml.bos_token_id
    add_bos: None,               // tokenizer.ggml.add_bos_token (None: absent)
};
let tok = Tokenizer::from_gguf(&vocab)?;
# Ok::<(), bellows_tokenizer::Error>(())
```

The GGUF fields are converted into the equivalent `tokenizer.json` and loaded by `from_value`; see [Formats](formats.md#gguf-vocabularies). Pitfalls: only `model = "gpt2"`, and only `pre` in `qwen2`, `qwen35`, `llama-bpe`, `llama3`, `smaug-bpe`; other values are refused with `GGUF tokenizer model ... is not supported yet` / `GGUF pre-tokenizer ... is not supported yet`.

## 7. Using the split step alone

```rust
use bellows_tokenizer::Pretokenizer;

let p = Pretokenizer::qwen();
assert_eq!(p.split("Hello world!"), ["Hello", " world", "!"]);
assert_eq!(p.split("a  b"), ["a", " ", " b"]);
assert_eq!(p.split("x\n\n  y"), ["x", "\n\n", " ", " y"]);
assert_eq!(p.split("123"), ["1", "2", "3"]);
assert_eq!(Pretokenizer::llama3().split("12345"), ["123", "45"]);
assert_eq!(p.split("don't"), ["don", "'t"]);
```

(These are the assertions of the `split_follows_the_pattern` test.) The pieces borrow from the input and cover it exactly, in order.

## 8. Building from an already parsed document

```rust
let root = quench_serde::json::parse(&std::fs::read_to_string("tokenizer.json").unwrap()).unwrap();
let tok = bellows_tokenizer::Tokenizer::from_value(&root)?;
# Ok::<(), bellows_tokenizer::Error>(())
```

Useful when the caller already holds the `tokenizer.json` as a `quench_serde::Value` (for example to read `added_tokens` for a chat template). `from_json` is `parse` followed by `from_value`.
