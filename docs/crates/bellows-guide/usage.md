---
title: Usage
parent: bellows-guide
grand_parent: Crates
nav_order: 1
---

Examples 1-6 are taken from `tests/guide.rs` or were run in a scratch program against this crate version; example 7 is the token-level wrapper bellows-server uses, shortened.

## 1. Compile a schema and check a whole output

Goal: does a finished text satisfy the schema?

```rust
use bellows_guide::Grammar;
use quench_serde::json::parse;

fn full(g: &std::sync::Arc<Grammar>, text: &str) -> bool {
    let mut m = g.start();
    m.advance(text.as_bytes()) && m.can_end()
}

let g = Grammar::json_schema(&parse(r#"{"type": "object", "properties": {
    "kind": {"type": "string", "enum": ["factual", "current", "chitchat"]},
    "queries": {"type": "array", "items": {"type": "string"}, "maxItems": 2}},
    "required": ["kind", "queries"], "additionalProperties": false}"#).unwrap())?;
assert!(full(&g, r#"{"kind": "factual", "queries": ["a b", "c"]}"#));
assert!(full(&g, "{\n  \"kind\":\"chitchat\",\n  \"queries\": []\n}"));
assert!(!full(&g, r#"{"queries": [], "kind": "factual"}"#));          // schema order
assert!(!full(&g, r#"{"kind": "factual"}"#));                          // required
assert!(!full(&g, r#"{"kind": "factual", "queries": [], "x": 1}"#));  // extra key
# Ok::<(), bellows_guide::Error>(())
```

Effect: `advance` returns false at the first byte no parse accepts; `can_end` says the value is complete. Both conditions are needed: `{"kind": "factual"` advances fine but cannot end.

Pitfall: the matcher is **strict** like xgrammar: keys come in schema order, even though JSON Schema itself does not care about order. Validate model output from other sources with a real validator, not with this matcher.

## 2. Look ahead without consuming

Goal: ask whether a candidate continuation fits (this is what a token check does).

```rust
let mut m = g.start();
assert!(m.accepts(br#"{"kind": "fa"#));     // could become "factual"
assert!(!m.accepts(br#"{"kind": "fx"#));
assert!(!m.accepts(br#"{"kin": "#));
m.advance(br#"{"kind": "#);                 // commit a prefix
assert!(m.accepts(b"\"cur"));
```

Effect: `accepts` works on a copy; `advance` commits. Both take any byte slice, so a token that ends in the middle of a UTF-8 character, an escape or a keyword is fine; the next call continues the same character.

## 3. Unions, nullable and recursive schemas

```rust
let g = Grammar::json_schema(&parse(r#"{"anyOf": [{"type": "integer"},
    {"type": "string", "maxLength": 2}, {"type": "null"}]}"#).unwrap())?;
assert!(full(&g, "5") && full(&g, "\"ab\"") && full(&g, "null"));
assert!(!full(&g, "\"abc\""));

let g = Grammar::json_schema(&parse(r#"{"type": ["string", "null"]}"#).unwrap())?;
assert!(full(&g, "null") && full(&g, "\"x\""));

let tree = Grammar::json_schema(&parse(r##"{"$defs": {"node": {"type": "object",
    "properties": {"v": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}},
    "required": ["v"]}}, "$ref": "#/$defs/node"}"##).unwrap())?;
assert!(full(&tree, r#"{"v": 1, "kids": [{"v": 2}, {"v": 3, "kids": []}]}"#));
# Ok::<(), bellows_guide::Error>(())
```

Effect: alternatives are followed in parallel until the bytes decide. `$ref` targets are compiled once and may refer to themselves through objects or arrays.

A `$ref` that reaches itself **without** an object or array in between (`{"anyOf": [{"$ref": "#"}, ...]}`) is refused with an error; see [Internals: limits](internals.md#limits).

## 4. Fixed choices

Goal: vLLM's `guided_choice`: the output is one of a list of raw strings.

```rust
let g = Grammar::choice(&["yes".into(), "no".into(), "not sure".into()])?;
let mut m = g.start();
assert!(m.advance(b"no") && m.can_end() && !m.is_closed());   // "not sure" is still possible
assert!(m.advance(b"t sure") && m.is_closed());               // now only the end may follow
assert!(Grammar::choice(&[]).is_err());
# Ok::<(), bellows_guide::Error>(())
```

Effect: `is_closed` turns true only when every live parse is finished; a token-level wrapper then allows nothing but end-of-sequence.

## 5. Any JSON, any object

```rust
let any = Grammar::any_json();
assert!(full(&any, r#"{"a": [1, 2.5, -3e2, "x", true, false, null, {}], "b": {"c": []}}"#));
assert!(!full(&any, r#"{"a": 1} x"#));         // nothing after the value
assert!(!any.start().accepts(b" {"));          // no whitespace before it
let obj = Grammar::any_object();               // response_format: json_object
assert!(full(&obj, "{}") && !full(&obj, "[]"));
```

Pitfall: whitespace between tokens is capped at 32 bytes per run (`MAX_WS`); `{` followed by 33 spaces is refused.

## 6. Handle refused schemas

```rust
use bellows_guide::{Error, Grammar};

match Grammar::json_schema(&parse(r#"{"type": "string", "pattern": "a+"}"#).unwrap()) {
    Err(Error(msg)) => assert_eq!(msg, "`pattern` is not supported in guided decoding schemas"),
    Ok(_) => unreachable!(),
}
assert!(Grammar::json_schema(&parse(r#"{"type": "object", "required": ["x"]}"#).unwrap()).is_err());
```

Effect: an unsupported construct is an error, not a silently weaker grammar, for the refused keywords. Keywords in the "ignored" list (`minimum`, `format`, ...) do **not** error; see [Internals](internals.md#schema-keywords). bellows-server turns the error into a 400 `unsupported JSON schema: <message>`.

## 7. A token-level constraint

Goal: allow only tokens whose bytes keep the output valid; what bellows-server's private `Guided` type does for [bellows-engine](../bellows-engine/index.md)'s `Constraint` trait.

```rust
use std::sync::Arc;
use bellows_engine::Constraint;
use bellows_guide::Matcher;

#[derive(Debug)]
struct Guided { matcher: Matcher, vocab: Arc<Vec<Vec<u8>>>, eos: Vec<u32> }

impl Constraint for Guided {
    fn allows(&self, token: u32) -> bool {
        if self.eos.contains(&token) {
            return self.matcher.can_end();
        }
        let bytes = self.vocab.get(token as usize).map_or(&[][..], Vec::as_slice);
        !bytes.is_empty() && self.matcher.accepts(bytes)
    }
    fn advance(&mut self, token: u32) {
        if !self.eos.contains(&token) {
            let bytes = self.vocab.get(token as usize).cloned().unwrap_or_default();
            self.matcher.advance(&bytes);
        }
    }
    fn only(&self) -> Option<&[u32]> {
        self.matcher.is_closed().then_some(&self.eos[..])
    }
}
```

Build `vocab` once per tokenizer: `(0..n).map(|id| tokenizer.decode_bytes(&[id], true)).collect()`. Pitfall: special tokens decode to empty bytes and are refused here, so the end-of-sequence ids must be handled explicitly as above.
