---
title: Formats
parent: bellows-tokenizer
grand_parent: Crates
nav_order: 3
---

What of a Hugging Face `tokenizer.json` is read, what is refused (an [`Error`](api.md#error) at load time), and what is silently ignored; then how a GGUF vocabulary is turned into a tokenizer. Checked against `src/lib.rs`, `src/pretok.rs` and `src/spm.rs`.

## Order of reading

`Tokenizer::from_value` reads, in this order (the first failure is reported): `model` (vocabulary and merges), `added_tokens`, `post_processor`, then decides between SentencePiece and byte-level mode from `pre_tokenizer` and `normalizer` (and reads `decoder` in SentencePiece mode). Other top-level keys (`version`, `truncation`, `padding`) are ignored.

## `model`

| `model.type` | Read | Refused | Ignored |
|---|---|---|---|
| `"BPE"` | `vocab` (object token -> id); `merges`: either `"a b"` strings or `["a", "b"]` arrays, rank = position, the first entry of a pair wins; in SentencePiece mode also `byte_fallback`, `unk_token` (or `unk_id`) | missing `model` / `vocab` / `merges`; a non-integer id; a merge string without a space; a merge that is neither a string nor a 2-element array; a merge whose `a`, `b` or `a + b` is not in the vocabulary | `dropout`, `continuing_subword_prefix`, `end_of_word_suffix`, `fuse_unk` (unknown characters are always fused), `ignore_merges` in SentencePiece mode (byte-level mode honours it: a pre-token that is a vocabulary entry as a whole is that one token); `byte_fallback`/`unk_token` in byte-level mode |
| `"Unigram"` | `vocab` (array of `[piece, score]`, index = id), `unk_id` (required) | missing or malformed entries; no `unk_id`; `byte_fallback: true`; no SentencePiece pre-tokenizer setup (`a Unigram model needs a Metaspace pre-tokenizer`) | `merges` |
| anything else (`WordPiece`, `WordLevel`, missing) | | `model type {type:?} is not supported yet` | |

A merge array element that is not a string reads as `""` (then fails as an unknown token).

## `added_tokens`

Each entry: `id` (required, `added token without id`), `content` (default `""`), `special` (default `false`), `lstrip`, `rstrip`, `single_word` (default `false`). An added token replaces whatever the vocabulary had at its id and maps its content to that id; an empty `content` is never matched. Matching: before any model step, at every byte position, the longest added token whose content starts there wins; text between added tokens is encoded separately. With `lstrip` the whitespace just before the token, with `rstrip` the whitespace just after it, belongs to the match and is not encoded; with `single_word` the token matches only when no letter, digit or `_` touches it on either side. Ignored: `normalized` (every added token is matched against the raw text; HF matches `normalized: true` tokens after the normaliser, which differs only when the normaliser changes the token's text). Checked against HF `tokenizers` on edited copies of the Qwen3 file (`added_token_flags_and_template_ids_match_hf`).

## `post_processor`

| Type | Handling |
|---|---|
| absent or `null` | no template: `encode(_, true)` adds nothing, `encode_pair` concatenates |
| `"TemplateProcessing"` | `single` and `pair` lists; each item `{"Sequence": {"id": "A" or "B"}}` (any id other than `"B"` counts as A) or `{"SpecialToken": {"id": name}}`, the ids taken from the template's `special_tokens` map (`special_tokens[name].ids`, possibly several; `bad id for special token {name}` if one is not a number), or, without an entry, the name looked up in the vocabulary and added tokens (`unknown special token {name}` if missing). Other item shapes are skipped. `type_id` is ignored. |
| `"Sequence"` | its `processors` in order; the first that yields a non-empty single or pair template is used |
| `"ByteLevel"`, or an object without `type` | no template |
| others (`RobertaProcessing`, `BertProcessing`, ...) | refused: `post-processor {type} is not supported yet` |

## Mode: byte-level or SentencePiece

`pre_tokenizer` and `normalizer` are flattened (a `Sequence` gives its `pretokenizers`/`normalizers`, `null` or absent gives none, anything else is a list of one). Then:

| Pre-tokenizers | Normalisers | Mode |
|---|---|---|
| none | some `Replace` with `pattern.String == " "` | SentencePiece, legacy normaliser style (Llama 2, Mistral, Bielik: `Prepend` + `Replace`) |
| exactly one, of type `Metaspace` | any | SentencePiece with `Metaspace` (XLM-RoBERTa, newer Llama 2 exports) |
| a `Metaspace` among several | | refused: `Metaspace inside a pre-tokenizer sequence is not supported yet` |
| anything else | | byte-level; the split pattern must be recognised (below) |

A Unigram model must end up in SentencePiece mode.

## Byte-level mode

* **`pre_tokenizer`**: the `pattern.Regex` of every `Split` in it (sequences searched recursively) is collected; there must be exactly one, equal character for character to one of the [split patterns](#split-patterns) below. Absent -> `no pre_tokenizer`; anything else -> `pre-tokenizer pattern [...] is not supported yet` (this includes GPT-2-style tokenizers whose only pre-tokenizer is `ByteLevel` with `use_regex`). `Split.behavior`, `Split.invert`, `ByteLevel.add_prefix_space`, `ByteLevel.trim_offsets`, `ByteLevel.use_regex` are ignored.
* **`normalizer`**: `null`/absent (none) or `NFC`, alone or in a `Sequence` (Qwen's). NFC is applied to the text between added tokens before the split pattern (`src/nfc.rs`: canonical decomposition, ordering and composition from generated Unicode 16 tables, Hangul by formula; checked against Python's `unicodedata` on 13,853 cases and against HF `tokenizers` on decomposed Qwen3 input). Anything else (`Lowercase`, `NFKC`, `Strip`, ...) is refused: `normalizer Some("Lowercase") is not supported with a byte-level model (NFC is)`.
* **Byte coverage**: every one of the 256 GPT-2 byte characters must be a token, or loading fails with `the vocabulary has no token for byte 0x.. ('.')`; so byte-level encoding never drops input.
* **`decoder`**: not read. Decoding maps each token character back through GPT-2's byte table.
* Encoding: each piece's UTF-8 bytes become GPT-2 byte characters (printable bytes `!`..`~`, `0xA1`..`0xAC`, `0xAE`..`0xFF` map to themselves, the other 68 to U+0100 onward in byte order), each looked up as a single-character token, then BPE merges.

### Split patterns

The three recognised regexes, exactly as they must appear in `tokenizer.json` (`pattern.Regex`):

```text
Qwen2/2.5/3 (Pretokenizer::qwen):
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+

Qwen3.5 (Pretokenizer::qwen35):
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+

Llama 3 (Pretokenizer::llama3):
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

How they are matched without a regex engine is on [Internals](internals.md#the-split-matcher).

## SentencePiece mode

* **Normalisers**, applied in order to each text section between added tokens:

  | Type | Fields read | Effect |
  |---|---|---|
  | `Prepend` | `prepend` | prepends the string when the section is not empty |
  | `Replace` | `pattern.String` (any literal) or `pattern.Regex` equal to `" {2,}"`; `content` | literal replace-all; or every run of 2+ spaces becomes `content` (a single space stays) |
  | `Strip` | `strip_left`, `strip_right` (default false) | trims Unicode whitespace |
  | `Precompiled` | `precompiled_charsmap` (base64) | SentencePiece's precompiled normalisation map (`nmt_nfkc` and others) |

  Refused: any other type (`NFC`, `NFKC`, `Lowercase`, `BertNormalizer`, ...) as `normaliser {type:?} is not supported yet`; any other `Replace` regex as `Replace pattern {regex:?} is not supported yet`; a charsmap that is not base64 or whose header size is not a multiple of 4 or overruns the data.
* **Space character**: `Metaspace.replacement` (first character, default `▁`), or in legacy mode the first character of the space-replacing `Replace`'s `content` (`Replace normaliser without content` if empty).
* **`Metaspace`**: `prepend_scheme` `"always"` (a `▁` before every section that does not start with one), `"first"` (only the section at the start of the input), `"never"`; any other value is refused (`Metaspace prepend_scheme {scheme}`). Without `prepend_scheme`: `always`, unless `add_prefix_space` is `false`. `add_prefix_space: false` forces `never` in any case. `split` (default `true`): pieces start at every `▁`; with `false` (and always in legacy mode) a piece starts only at the first `▁` of a run that follows other characters.
* **Byte fallback**: with `model.byte_fallback: true` every `<0x00>` .. `<0xFF>` token must exist (`byte_fallback without <0x41>`, for example); characters with no token are then encoded as their UTF-8 bytes. Otherwise unknown characters become the `<unk>` id (`model.unk_token` looked up in the vocabulary, else `model.unk_id`), one per run; with neither, they are dropped.
* **`decoder`**: only one property is read: whether to strip one leading space of the decoded text. True when any decoder (a `Sequence`'s `decoders` are searched) is `Strip` with `start > 0`, or `Metaspace` with `prepend_scheme` not `"never"` and `add_prefix_space` not `false`. Everything else about decoding is fixed: `<0xHH>` tokens are bytes (`ByteFallback`), the space character becomes `' '` (`Replace`/`Metaspace`), tokens are concatenated (`Fuse`).

## What the tests confirm

The test suite compares `encode` and `decode` with HF `tokenizers` output for four real files (see [Testing](testing.md)): Qwen3-Embedding-0.6B (byte-level, Qwen pattern), Qwen3.5-0.8B (Qwen3.5 pattern), Bielik-4.5B-v3.0-Instruct (legacy SentencePiece BPE, byte fallback, `Strip` decoder), bge-reranker-v2-m3 (Unigram, `Precompiled` + `Strip` + `Replace` normalisers, `Metaspace`, pair template). Other files using the same features are expected to work; that is not verified.

## GGUF vocabularies

`Tokenizer::from_gguf(&GgufVocab)` builds the `tokenizer.json` a byte-level BPE GGUF vocabulary corresponds to and loads it with `from_value`. The caller (in Bellows, `bellows_model::gguf_model::tokenizer`) copies these metadata keys into [`GgufVocab`](api.md#ggufvocab): `tokenizer.ggml.model`, `.pre`, `.tokens`, `.token_type`, `.merges`, `.bos_token_id`, `.add_bos_token`.

1. `model` must be `"gpt2"` (byte-level BPE); anything else (`llama` for SentencePiece vocabularies, `bert`, `t5`, ...) is refused with `GGUF tokenizer model {model} is not supported yet (byte-level BPE only)`.
2. `pre` (llama.cpp's pre-tokenizer name) selects the split pattern:

   | `tokenizer.ggml.pre` | Pattern |
   |---|---|
   | `qwen2` | Qwen2/2.5/3 |
   | `qwen35` | Qwen3.5 |
   | `llama-bpe`, `llama3`, `smaug-bpe` | Llama 3 |
   | anything else | refused: `GGUF pre-tokenizer {pre} is not supported yet` |

3. Token `id` with type 3 (control) or 4 (user defined) becomes an added token `{"id": id, "content": token, "special": type == 3}`; every other token (types 1 normal, 2 unknown, 5 unused, 6 byte, or no type entry) goes into the BPE `vocab` as `token -> id`.
4. `merges` are used as they are (`"a b"` strings, in rank order). For the Llama 3 pre-tokenizers the model gets `ignore_merges: true`, as llama.cpp and Llama 3's `tokenizer.json` do.
5. With `add_bos` true (given, or by default for the Llama 3 pre-tokenizers when the key is absent, as llama.cpp) and `bos = Some(id)`: a `TemplateProcessing` post-processor with `single = [BOS, A]` and `pair = [BOS, A, BOS, B]` (`BOS` = the text of token `id`, empty if out of range). Otherwise no post-processor. `tokenizer.ggml.add_eos_token` and `eos_token_id` are not used.
6. The resulting document:

   ```json
   {
     "model": {"type": "BPE", "vocab": {...}, "merges": [...]},
     "added_tokens": [...],
     "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
       {"type": "Split", "pattern": {"Regex": "<pattern>"}},
       {"type": "ByteLevel"}
     ]},
     "post_processor": <template or null>
   }
   ```

   which then follows the byte-level rules above (no normaliser, no decoder).

Consequences: control tokens such as `<|im_start|>` are matched whole in text, as with `tokenizer.json`; if two GGUF tokens have the same text, the later id wins for encoding (both decode). SentencePiece GGUF files (Llama 2, Mistral, Gemma) cannot be loaded.
