---
title: Testing
parent: bellows-guide
grand_parent: Crates
nav_order: 4
---

## Running the tests

```bash
cargo test --release -p bellows-guide
```

All tests are in `tests/guide.rs` (13 tests; no unit tests in `src/`). No model, GPU or network is needed. Result on 2026-12-04: 13 passed.

| Test | Checks |
|---|---|
| `sage_plan_schema` | Sage's planner schema: valid outputs with and without whitespace; wrong enum, wrong order, missing required, `maxItems`, extra key refused; prefixes alive or dead |
| `sage_verdict_schema_nested_objects` | an array of objects with required keys; escapes and multi-byte characters (`é ż 🎉`) in strings |
| `strings_numbers_literals` | `minLength`/`maxLength` in characters, an escape counts one, control characters refused, a UTF-8 character split across `advance` calls; integer and number grammars; `enum` of mixed literals, inside arrays |
| `unions_refs_and_extras` | `anyOf`, type lists, a recursive `$ref` through `$defs`, optional properties left out, `additionalProperties: true` |
| `any_json_and_choices` | `any_json` (nothing after the value), `any_object`, `choice` with one choice a prefix of another (`is_closed`) |
| `whitespace_runs_are_bounded` | 32 spaces accepted, 33 refused, none before the value |
| `unsupported_keywords_are_refused` | `pattern`, `not`, an unknown type, a required property not declared |

The token-level wrapper (bellows-server's `Guided`) is tested end to end in `crates/bellows-server/tests/server.rs` (`structured_output_and_forced_tool_calls`).

`left_recursion_is_refused_and_nesting_recursion_works`: three left-recursive schemas (`anyOf` on `#`, a two-step `$defs` cycle through `oneOf`, a one-element `allOf`) are refused; recursion through arrays and objects matches nested input.

The other tests:

| Test | Checks |
|---|---|
| `undeclared_keys_cannot_repeat_declared_ones` | with `additionalProperties`, a declared name as an undeclared key and a repeated key are refused; a declared name as a prefix and an empty key are fine; declared keys still follow in order |
| `strings_hold_well_formed_utf8_only` | overlong 2/3/4-byte forms, a surrogate, code points above U+10FFFF, a lone continuation byte and a cut-short character are refused; `maxLength` counts characters |
| `an_empty_choice_can_be_chosen` | `can_end()` is true before any byte when `""` is a choice |
| `combinators_const_nullable_and_counts` | `oneOf`, a one-element `allOf` (two elements refused), an object `const`, a mixed `enum`, `nullable`, `minItems`/`maxItems` |
| `error_texts` | the texts of the refusals (`pattern`, empty `enum`, crossed bounds, an undeclared required property, `false`, a non-object schema, nesting past 64, an empty `guided_choice`) |

Not covered: `oneOf` exclusivity (not enforced, see [Internals](internals.md#limits)).

## Testing code built on the crate

Use three kinds of assertions, as `tests/guide.rs` does:

```rust
use std::sync::Arc;
use bellows_guide::Grammar;

fn full(g: &Arc<Grammar>, text: &str) -> bool {          // a complete valid output
    let mut m = g.start();
    m.advance(text.as_bytes()) && m.can_end()
}
fn prefix_ok(g: &Arc<Grammar>, text: &str) -> bool {     // a prefix that must stay alive
    g.start().accepts(text.as_bytes())
}
```

* texts that must match (`full` is true),
* texts that must not (`full` is false),
* prefixes that must stay alive (`prefix_ok`), which is what guided decoding relies on: a prefix that is wrongly refused forces the model away from a valid output.

To test a token-level wrapper, split the same valid text into different byte chunks (one byte at a time, splits inside multi-byte characters and escapes) and check each chunk is allowed.
