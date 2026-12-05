---
title: bellows-guide
parent: Crates
nav_order: 4
has_children: true
permalink: /crates/bellows-guide/
---

`bellows-guide` (crate `bellows_guide`) is the structured-output (guided decoding) core: a JSON schema, "any JSON", "any JSON object" or a fixed list of strings is compiled into a [`Grammar`](api.md#grammar), and a [`Matcher`](api.md#matcher) follows the generated **bytes** and says which continuations are still possible. It plays the role xgrammar / outlines play in vLLM. It knows nothing about tokens or models: [bellows-server](../bellows-server/index.md) wraps a `Matcher` into a token-level constraint for [bellows-engine](../bellows-engine/index.md) (see [Internals: masking logits](internals.md#how-the-matcher-masks-logits)).

* Version: `0.3.0`. Edition 2024. MSRV (`rust-version`) 1.90. License MIT.
* No Cargo features. Workspace lints: `unsafe_code = "forbid"`, `missing_debug_implementations = "deny"`; no `unsafe`.
* No I/O, no threads, no global state. `Grammar` is immutable and shared through `Arc`; `Matcher` is a cheap, cloneable cursor.
* Strict generation, as xgrammar's default in vLLM: object properties in schema order, optional ones may be left out, undeclared keys refused unless `additionalProperties` allows them; whitespace between tokens in runs of at most [`MAX_WS`](api.md#max_ws) = 32 bytes, none before or after the top-level value.
* Refused schema keywords: `pattern`, `prefixItems`, `patternProperties`, `not`, `if`, `then`, `else`. See [Internals](internals.md#schema-keywords) for the full keyword table.

## Install

```toml
[dependencies]
bellows-guide = { version = "0.1", registry = "ennor" }   # in the workspace: { workspace = true }
```

## Dependencies

| Crate | Why |
|---|---|
| `quench-serde` | schemas arrive as `quench_serde::Value`; `json::to_string` spells `enum`/`const` literals; `Value::pointer` resolves `$ref` |

No dev-dependencies are declared; the tests use `quench-serde` through the normal dependency.

## Where to go next

* [Usage](usage.md): compile schemas, drive a matcher, build a token mask.
* [API reference](api.md): every public item.
* [Internals](internals.md): supported keywords, the byte-level pushdown matcher, how bellows masks logits with it, limits and what is refused.
* [Testing](testing.md)

## Minimal example

```rust
use bellows_guide::Grammar;
use quench_serde::json::parse;

let schema = parse(r#"{"type": "object",
    "properties": {"kind": {"enum": ["factual", "chitchat"]}, "n": {"type": "integer"}},
    "required": ["kind"], "additionalProperties": false}"#).unwrap();
let grammar = Grammar::json_schema(&schema)?;       // Arc<Grammar>

let mut m = grammar.start();
assert!(m.accepts(br#"{"kind": "fa"#));             // still possible
assert!(!m.accepts(br#"{"kind": "fx"#));            // not
assert!(m.advance(br#"{"kind": "factual", "n": 3}"#) && m.can_end());
# Ok::<(), bellows_guide::Error>(())
```

Checked in a scratch program against this crate version.
