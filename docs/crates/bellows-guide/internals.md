---
title: Internals
parent: bellows-guide
grand_parent: Crates
nav_order: 3
---

## Schema keywords

How `Grammar::json_schema` treats each keyword (`src/lib.rs`, `Compiler::compile_inner` and `typed`). Keywords are looked at in this order; the first rule that applies decides.

| Order | Keyword(s) | Effect |
|---|---|---|
| 0 | the schema is `true` / `false` | `true`: any value. `false`: error |
| 1 | `pattern`, `prefixItems`, `patternProperties`, `not`, `if`, `then`, `else` | **refused** (error), wherever they appear, including next to `$ref` |
| 2 | `$ref` | local references only: `#` (the root) or `#/...` resolved as a JSON pointer from the root (`#/$defs/x`, `#/definitions/x`, any other path). **All sibling keywords are ignored.** |
| 3 | `const` | exactly the compact JSON of the value |
| 4 | `enum` | exactly one of the compact JSON texts of the values (non-empty list) |
| 5 | `anyOf`, `oneOf` | a union of the alternatives, followed side by side. `oneOf` is treated as `anyOf` (no exclusivity check). Sibling keywords are ignored |
| 6 | `allOf` | a one-element list is that schema; anything else is refused. Sibling keywords are ignored |
| 7 | `type` (string or list) | one alternative per type; `nullable: true` (OpenAPI style) adds `null` |
| 7a | no `type` | inferred: `properties` or `required` gives `object`; `items` gives `array`; `minLength` or `maxLength` gives `string`; otherwise **any value** (and `nullable` is then irrelevant) |

Per type:

| Type | Keywords used | Notes |
|---|---|---|
| `object` | `properties`, `required`, `additionalProperties` | keys in `properties` order; `required` names must be declared properties; `additionalProperties` absent or `false`: no other keys; `true`: other keys with any value; a schema: other keys with values of that schema. An other key never spells a declared key's name (see [Limits](#limits)) |
| `array` | `items` (one schema; default any), `minItems`, `maxItems` | the old tuple form `items: [...]` is refused (`a schema must be an object or a boolean`) |
| `string` | `minLength`, `maxLength` | lengths count characters, see [Strings](#strings) |
| `integer` | none | `-?(0|[1-9][0-9]*)` |
| `number` | none | JSON number grammar (fraction and exponent allowed) |
| `boolean` | none | `true` or `false` |
| `null` | none | `null` |

**Ignored** (accepted, not enforced): `format`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `uniqueItems`, `minProperties`, `maxProperties`, `contains`, `dependentRequired`, `dependentSchemas`, `propertyNames`, `unevaluatedProperties`, `default`, `title`, `description`, `examples`, `$schema`, `$id`, `$defs`/`definitions` themselves (only reached through `$ref`), and any unknown key. Checked in a scratch program: `{"type": "integer", "minimum": 5}` accepts `1`; `{"type": "array", "uniqueItems": true}` accepts `[1,1]`.

Count limits (`minItems`, `maxItems`, `minLength`, `maxLength`) are clamped to `u32::MAX - 1`. Nesting deeper than 64 subschemas is refused.

### Literals (`const`, `enum`, booleans, `null`, choices)

A literal set is a list of byte strings. `const` and `enum` values are written with `quench_serde::json::to_string`: compact (`{"a":1}` without spaces), non-ASCII characters as raw UTF-8, numbers as that writer spells them (`1.0` stays `1.0`, so `{"const": 1.0}` accepts `1.0` but not `1`). The model must produce exactly that spelling: an escaped form of the same string (`"ż"` for `"ż"`) or extra whitespace inside an object/array literal is refused.

## The matcher

`Matcher` is a pushdown automaton over bytes. Its state is a **set of stacks** (deduplicated after every byte); each stack is a list of frames plus a whitespace counter:

| Frame | Meaning |
|---|---|
| `Val { node }` | a value of `node` starts here |
| `Str { min, max, len, esc, utf8, kpos, live }` | inside a string: characters so far, escape state (`\`, `\u` + up to 4 hex digits), UTF-8 continuation bytes still due and the range of the next one; for an undeclared object key, the bytes read (`kpos`) and a bit set of the declared keys they still spell (`live`) |
| `Num { int, phase }` | inside a number; 9 phases (start, after `-`, leading `0`, integer digits, after `.`, fraction digits, after `e`, after exponent sign, exponent digits) |
| `Lit { node, pos, rep }` | inside a literal set: `pos` bytes matched, consistent with candidate `rep` and every candidate sharing that prefix |
| `Obj { node, phase, next, cur }` | inside an object: phase (open, colon, after value, comma), the index of the next declared property allowed, the property whose value is being read |
| `Key { pos, rep }` | inside a declared key (matched like a literal over the allowed properties) |
| `Arr { node, phase, count }` | inside an array: phase and items so far |

Unions (`anyOf`, type lists, `nullable`) fork the stack: one copy per alternative, all fed the same bytes until only some survive. A frame that is complete but cannot take the next byte (a number followed by `,`, a literal that may end) is popped and the byte is re-fed to the parent frame.

### Objects

Declared properties must appear in schema order. After the property at index `i`, the next key may be any declared property from `i + 1` up to and including the **first required** one (optional ones can be skipped, a required one cannot). `}` is allowed once no required property is left. `,` is only allowed when another key is still possible. When `additionalProperties` allows extra keys, an undeclared key is matched as any string (its value against the `additionalProperties` schema). Because that branch accepts any key, it also accepts a declared key's name with the extra-value schema and accepts repeated keys (see [Limits](#limits)).

### Strings

Length counts characters: a UTF-8 lead byte, a plain ASCII byte or an escape (`\n`, `\uXXXX`) each count one. A surrogate pair written as two `\u` escapes counts two (JSON Schema counts one code point). Control bytes below `0x20` are refused; escapes must be one of `\" \\ \/ \b \f \n \r \t \uXXXX`. Lead bytes `0xC2..=0xDF`, `0xE0..=0xEF`, `0xF0..=0xF4` are accepted with the right number of continuation bytes `0x80..=0xBF`, and the first continuation byte is narrowed as UTF-8 requires: `0xA0..=0xBF` after `0xE0` (no overlong forms), `0x80..=0x9F` after `0xED` (no surrogates), `0x90..=0xBF` after `0xF0`, `0x80..=0x8F` after `0xF4` (nothing above U+10FFFF). So the output is always valid UTF-8.

### Whitespace

Allowed only where a stack's top frame is a nested value start, an object or an array (between tokens), at most `MAX_WS` (32) bytes in a run. Never before the top-level value, inside keys, strings, numbers or literals, or after the top-level value (once the stack is empty nothing more is accepted).

### Cost

`advance` and `accepts` are O(bytes x live stacks x frames-touched). Stacks stay few for typical schemas: one per open union alternative. Stack depth is the JSON nesting depth. `accepts` clones the stack set once per call.

## How the matcher masks logits

The crate itself has no notion of tokens. The token-level glue is in bellows-server (`crates/bellows-server/src/guided.rs`) and bellows-engine (`sample_constrained` in `crates/bellows-engine/src/engine.rs`):

1. **Vocabulary bytes** (`Vocab`, built once per server on first guided request): for every id in `0..vocab_size + 4096`, `Tokenizer::decode_bytes(&[id], true)`; trailing empty entries are dropped. Special tokens decode to nothing (skip_special), so they are never allowed by the matcher.
2. **Constraint** (`Guided`, one per response choice, implements `bellows_engine::Constraint`):
   * `allows(token)`: an end-of-sequence id is allowed iff `matcher.can_end()`; any other token iff its bytes are non-empty and `matcher.accepts(bytes)`.
   * `advance(token)`: feeds the token's bytes (EOS ids are not fed).
   * `only()`: once `matcher.is_closed()`, only the EOS ids may come.
   * With a reasoning parser, the constraint is inactive (everything allowed, nothing fed) until the `</think>` token has been generated, unless the rendered prompt already ends with `</think>`.
3. **Sampling** (engine): if `only()` is set, all other logits are set to `-inf` and the sampler runs. Otherwise the sampler draws a token unconstrained and asks `allows`; on a refusal that token's logit becomes `-inf` and it draws again, up to 16 rejections (`MAX_REJECTIONS`). After that it checks **every** remaining token once with `allows`, masks the refused ones, and samples from the rest. If nothing is allowed, it samples unconstrained.

So there is no precomputed token trie and no full mask per step in the common case: with a model that mostly follows the format, one `accepts` call per step suffices. Greedy decoding stays exact (the best allowed token is found). The worst case per step is one `accepts` per vocabulary entry. With sampling, the rejection loop changes which random draws are used, so seeded outputs differ from unconstrained runs with the same seed.

The request side (which request fields become which grammar: `response_format`, `guided_json`, `guided_choice`, `structured_outputs`, forcing `tool_choice`) is described in [bellows-server internals](../bellows-server/internals.md#structured-output) and the [HTTP API reference](../../server/index.md).

## Limits

* **Left-recursive `$ref` is refused.** A schema that reaches its own `$ref` again without consuming a byte (`{"allOf": [{"$ref": "#"}]}`, or `{"anyOf": [{"$ref": "#"}, {"type": "null"}]}`) would make the matcher expand alternatives forever. After compiling, `Grammar::check_left_recursion` walks the `Union` edges (the only edges taken without reading a byte) depth-first and refuses any cycle among them. Recursion through an object or array (`{"properties": {"kids": {"items": {"$ref": "#"}}}}`) is fine: each level reads `{` or `[` first.
* With `additionalProperties`, an undeclared key may not spell a declared key's name, so a declared key cannot be written with the extra-value schema or repeated. The check compares the bytes as written: a declared name spelled with escapes (`"\u0061"` for `a`) is not caught, and only the first 64 declared properties are checked.
* `oneOf` is `anyOf`: an output that matches two alternatives is accepted (as xgrammar does).
* Numeric bounds, formats, `uniqueItems` and the like are not enforced: validate the result if they matter.
* Property order is strict: a model that writes keys in another order is forced into schema order.
* A grammar is never "stuck" by construction except through the cases above; but if the sampler falls back to unconstrained sampling (no allowed token), the matcher dies and from then on every step checks the full vocabulary and samples unconstrained.
