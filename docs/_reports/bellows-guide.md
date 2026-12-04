# Gap report: bellows-guide 0.1.0

> **Fixed 2026-12-04** (the pages of the book describe the fixed behaviour; the text below is the original finding):
> * Stack overflow on a left-recursive `$ref`: `Grammar::json_schema` now refuses cycles made of alternatives only (`` `$ref` recursion that reaches itself without an object or array in between is not supported ``); test `left_recursion_is_refused_and_nesting_recursion_works`.
> * `additionalProperties`: an undeclared key cannot spell a declared key (no extra-schema value for a declared key, no repeated keys); escaped spellings and properties past the 64th are not checked (documented).
> * An empty `guided_choice` entry can be chosen (`can_end()` true at the start).
> * Strings hold well-formed UTF-8 only: overlong forms, surrogates and code points above U+10FFFF are refused.
> * Tests added for `oneOf`, `allOf`, `const`, `nullable`, `minItems`/`maxItems`, the nesting limit and the error texts (13 tests).
> * By design, documented: `oneOf` exclusivity is not enforced; property order is strict (as xgrammar).

Written with the new pages under `docs/crates/bellows-guide/`. Sources checked: `crates/bellows-guide/src/{lib,matcher}.rs`, `tests/guide.rs`, `Cargo.toml`, the token-level glue in `crates/bellows-server/src/guided.rs` and `crates/bellows-engine/src/engine.rs` (`sample_constrained`), and `docs/plan.md`. `cargo test --release -p bellows-guide`: 7 passed (2026-12-04). Behaviours marked "checked" were run in a scratch program outside the repository.

## 1. Stale or wrong statements

There were no previous crate docs. Doc comments and `plan.md` against the code:

* `docs/plan.md:102` (design table): "Guided decoding: JSON schema -> grammar -> per-step token mask, using a precomputed vocabulary trie." There is no trie and no per-step mask in the common case: each step samples, checks the token's bytes with `Matcher::accepts`, and resamples on a refusal (16 tries, then one full-vocabulary check). `plan.md:260-266` (M4 notes) describes the real design.
* `docs/plan.md:42-43` lists "guided decoding" under bellows-engine. The engine only has the `Constraint` trait and the rejection sampler; schema handling is in bellows-guide and the token glue in bellows-server.
* `src/lib.rs:12-17` (crate doc) lists supported/ignored/refused keywords. Accurate for what it lists, but "Ignored (allowed but not enforced): `format`, `minimum`, ... annotations" omits that **every** unknown keyword is ignored (`uniqueItems`, `minProperties`, `contains`, `propertyNames`, ...), and that keywords next to `$ref`, `anyOf`/`oneOf`, `allOf`, `const` and `enum` are ignored too. Also, `oneOf` is compiled as `anyOf` (no exclusivity), which the doc does not say.
* `src/matcher.rs:39-40` (`Frame::Str` doc): "`len` characters so far" - escapes and UTF-8 lead bytes count one each, so a surrogate pair `😀` counts two characters (checked: passes `maxLength: 2`, fails `maxLength: 1`). JSON Schema counts code points (one).

## 2. Undocumented in the code (now documented)

* `Grammar::start`, `Matcher::accepts` on an empty slice (`true` even for a dead matcher; checked), `Matcher::advance` staying dead.
* All `Error` message texts (none are listed in doc comments).
* Type inference without `type` (`properties`/`required` -> object, `items` -> array, `minLength`/`maxLength` -> string, else any) at `src/lib.rs:198-209`.
* `nullable` (OpenAPI) support is mentioned in the crate doc only.
* Count keywords are clamped to `u32::MAX - 1` (`src/lib.rs:236`); nesting limit 64 (`src/lib.rs:153`).
* `const`/`enum` literals must be produced in `quench_serde::json::to_string`'s spelling (compact, raw UTF-8, `1.0` != `1`; checked).
* Tuple-form `items: [...]` is refused with `a schema must be an object or a boolean` (checked).

## 3. Open questions and suspected bugs

* **Stack overflow on left-recursive `$ref` (suspected bug, security-relevant).** `src/lib.rs:296-312` inserts a placeholder `Union` for a `$ref` and compiles the target; when the target reaches the same `$ref` with no object/array in between, the result is a `Union` cycle (`Union([id])` or `Union([.., id, ..])`). `Matcher::start_value` (`src/matcher.rs:415-421`) recurses through unions without a guard and overflows the stack on the first byte. Checked: `{"anyOf": [{"$ref": "#"}, {"type": "null"}]}` compiles, then `accepts(b"n")` aborts the process (`has overflowed its stack`). bellows-server compiles request-supplied schemas (`guided_json`, `response_format.json_schema`, tool `parameters`) and runs the matcher on the engine thread, so one request can abort the server. Fix idea: detect union cycles without byte consumption at compile time and refuse them.
* `additionalProperties` other than `false` (`src/matcher.rs:316-322`): the extra-key branch accepts any string, including a declared key's name, so a declared property can be written with the extra-value schema (`{"a": "x"}` passes `{"properties": {"a": {"type": "integer"}}, "additionalProperties": true}`), and keys can repeat (`{"a": 1, "a": 2}` passes). Both checked. The comment says "harmless"; it weakens the schema.
* `Grammar::choice` with an empty string (`src/matcher.rs:403-409`): the empty candidate is only taken when a byte arrives, so `can_end()` is false at the start and an end-of-sequence token is refused; the empty choice can never be produced (checked: `can_end()` false on a fresh matcher for `["", "a"]`).
* UTF-8 validation in strings is loose (`src/matcher.rs:233-240`): overlong 3-byte forms (`E0 80 80`, checked), UTF-16 surrogates (`ED A0..`) and code points above U+10FFFF (`F4 90..`) are accepted. The detokeniser later turns such bytes into U+FFFD, so the response may not match the schema byte for byte.
* `oneOf` exclusivity is not enforced (`src/lib.rs:184-189`); an output matching two alternatives is accepted.
* Strict schema order differs from JSON Schema semantics; deliberate (xgrammar-like), but a client sending a schema whose property order is not the desired output order gets reordered output.
* No test for `oneOf`, `allOf`, `const`, `nullable`, `minItems`, the nesting limit, or any error text.
