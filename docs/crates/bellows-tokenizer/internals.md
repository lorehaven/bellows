---
title: Internals
parent: bellows-tokenizer
grand_parent: Crates
nav_order: 4
---

Algorithms and their limits, from `src/lib.rs`, `src/pretok.rs`, `src/spm.rs` and `src/unicode.rs`.

## Encoding pipeline

```text
text
 └─ added-token scan (longest content first)  ──> added ids
     └─ each section between them:
          byte-level:  split pattern ──> UTF-8 bytes as GPT-2 chars ──> BPE
          SentencePiece: normalisers ──> Metaspace (spaces -> ▁, prepend) ──> pieces ──> BPE (+ byte fallback / <unk>) or Unigram
 └─ post-processor template (encode with add_special, encode_pair)
```

The added-token scan walks the input byte by byte. A 256-entry table of the first bytes of all added tokens skips positions that cannot start one; at a candidate position the list (sorted by content length, longest first) is searched linearly; a `single_word` token is skipped when a letter, digit or `_` touches it, and `lstrip`/`rstrip` move the section boundaries over the adjacent whitespace. Because an added token's first byte is either ASCII or a UTF-8 lead byte, a match can only start at a character boundary. Whether a section is "first" (starts the input, for `Metaspace` `prepend_scheme: first`) is true only for the section before the first added token.

## The split matcher

`Pretokenizer::split` matches the alternatives of the split regex by hand, in order, at each position, as a backtracking regex engine would pick them, and returns the match end:

1. `'s`, `'t`, `'m`, `'d`, `'re`, `'ve`, `'ll` (ASCII case-insensitive).
2. A word: a run of letters (with Qwen3.5: letters and combining marks), optionally preceded by one character that is not CR/LF, a letter or a number.
3. Numbers: a run of `\p{N}` cut to 1 digit (Qwen) or 3 (Llama 3).
4. Punctuation: an optional space, a run of characters that are not whitespace, letters (or marks for Qwen3.5) or numbers, then any CR/LF.
5. Whitespace runs: up to and including the last CR/LF of the run (`\s*[\r\n]+`); else at the end of input, the whole run; else a run of 2+ leaves its last character to prefix the next word (`\s+(?!\S)`); else the single character (`\s+`).

A guard advances one character if nothing matched (unreachable for valid input). Character classes: `\p{L}` and `\p{M}` from the generated tables in `unicode.rs` (Unicode 16.0.0 general categories L and M as sorted ranges, binary search); `\p{N}` is `char::is_numeric`, `\s` is `char::is_whitespace`. The `lib.rs` header comment says `\p{L}` maps to `char::is_alphabetic`; that is no longer true (the tables replaced it). The cost is linear in the input.

`pretok::gguf_pattern(pre: &str) -> Option<&'static str>` maps llama.cpp pre-tokenizer names to the three pattern strings (`qwen2`, `qwen35`, `llama-bpe`/`llama3`/`smaug-bpe`); it is `pub(crate)` (see [API](api.md)).

## BPE

* The vocabulary is a `HashMap<String, u32>` while loading; merges are stored as `(left id, right id) -> (rank, merged id)`; single-character tokens are indexed as `char -> id`, the starting point of BPE.
* Each piece starts as one id per character (byte-level: per byte, via GPT-2 characters; SentencePiece: per character, with byte fallback ids or `<unk>`), then merges as HF `tokenizers` does: a doubly linked list of symbols and a binary heap of candidate pairs keyed by (rank, position); the lowest rank merges first, the leftmost among equal ranks, and pairs made stale by an earlier merge are skipped when popped. A piece of `p` ids costs O(p log p), so long runs of one character class (a base64 blob, a long SentencePiece word) stay cheap.
* Byte-level mode has a token for every byte (checked at load), so nothing is dropped before BPE.
* With the `NFC` normaliser, each section between added tokens is normalised first (`nfc.rs`); a section whose characters are all below U+0300 is passed through without copying.

## SentencePiece normalisation

* `Prepend`, `Replace`, `Strip` and `Precompiled` run in file order on each section; then, with `Metaspace`, spaces become the space character and the prepend scheme applies; then the text is cut into pieces before the space character (each occurrence with `split: true`; otherwise, without a splitting pre-tokenizer, only at a run that follows other characters). That cut saves BPE work on long texts and is exact when no token has the space character right after another character: no merge can then cross it, and merges in separate pieces do not interact. `Spm::from_config` checks the vocabulary at load; when a token like `a▁` exists, each section is encoded as one piece, as HF does (`spm_merges_across_spaces_match_hf`).
* **Precompiled charsmap**: the base64 blob is a little-endian u32 trie size, a Darts double-array trie of that many bytes over UTF-8 bytes, then NUL-terminated replacement strings indexed by the trie's values. Applied as HF `tokenizers` does: each grapheme shorter than 6 bytes is looked up whole; otherwise (or if not found) character by character; the shortest matching prefix wins. Graphemes are approximated without Unicode tables: CR LF, a character with the combining marks, variation selectors, emoji modifiers and zero-width joins that follow it, and regional-indicator pairs. Hangul syllable sequences and Indic spacing marks split into characters, which only matters for the map's few multi-character entries.

## Unigram

* `vocab` gives `(piece, score)` per id; the longest piece (in bytes) bounds the search. The `<unk>` score is the lowest piece score minus 10 (HF `tokenizers`' `K_UNK_PENALTY`).
* Encoding is a Viterbi search over byte positions at character boundaries: `best[end]` holds the highest total score of a segmentation ending there. From each reachable start, every vocabulary piece starting there (up to the maximum length) is tried; if no piece covers just the next character, `<unk>` covers it. The path is read back from the end; consecutive `<unk>`s are fused into one. Ties keep the first path found.
* Cost: O(characters x max piece length) hash lookups per section.

## Decoding

`decode_bytes` checks each id against the added tokens first (a hash map from id), then the vocabulary. Byte-level tokens map back through the inverse GPT-2 byte table (characters outside it are dropped). SentencePiece tokens `<0xHH>` (exactly two hex digits) are bytes; other tokens are UTF-8 with the space character replaced by `' '`. `decode` strips one leading space of the whole result when the decoder says so, then converts lossily.

## Performance notes

* Loading builds several hash maps over the vocabulary (150 k entries for Qwen) and parses the whole JSON document with `quench-serde`.
* `special` and `added_token` are linear in the number of added tokens; `decode_bytes` looks ids up in a hash map.
* No caching of piece encodings.
