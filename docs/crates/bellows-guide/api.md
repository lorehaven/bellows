---
title: API reference
parent: bellows-guide
grand_parent: Crates
nav_order: 2
---

Everything public is at the crate root: `Error`, `Grammar`, and the re-exports `Matcher` and `MAX_WS` from the private module `matcher`. The node types (`Node`, `Prop`) and the node-id constants are `pub(crate)`. There are no macros, no `unsafe`, no feature gates and no `#[must_use]` attributes.

## `Error`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error;      // writes the message as is
impl std::error::Error for Error {}
```

A schema (or choice list) the matcher cannot enforce. Messages produced, verbatim:

| Message | When |
|---|---|
| `guided_choice is empty` | `Grammar::choice(&[])` |
| `the schema nests too deeply` | more than 64 nested subschemas being compiled at once |
| ``a `false` schema allows nothing`` | a subschema is `false` |
| `a schema must be an object or a boolean` | a subschema is a number, string, array or null |
| `` `KEY` is not supported in guided decoding schemas `` | the object has `pattern`, `prefixItems`, `patternProperties`, `not`, `if`, `then` or `else` (the first one found in that order) |
| `` `enum` must be a list `` / `` `enum` is empty `` | bad `enum` |
| `` `anyOf` must be a non-empty list `` / `` `oneOf` must be a non-empty list `` | bad `anyOf` / `oneOf` |
| `` `allOf` is supported with one schema only `` | `allOf` that is not a one-element list |
| `` `type` must be strings `` / `` `type` must be a string or a list `` | bad `type` |
| ``unknown type `T` `` | a `type` other than `object`, `array`, `string`, `integer`, `number`, `boolean`, `null` |
| `` `required` must be strings `` / `` `required` must be a list `` | bad `required` |
| `` `properties` must be an object `` | bad `properties` |
| ``required property `P` is not in `properties` `` | a required name without a declared property |
| `` `KEY` must be a non-negative integer `` | `minItems`, `maxItems`, `minLength`, `maxLength` not an unsigned integer |
| `minItems is larger than maxItems` / `minLength is larger than maxLength` | contradictory bounds |
| `` `$ref` R: only local references are supported `` | a `$ref` that does not start with `#` |
| `` `$ref` R points nowhere `` | a JSON pointer that resolves to nothing |
| ``` `$ref` recursion that reaches itself without an object or array in between is not supported ``` | a `$ref` cycle made of alternatives only (left recursion), e.g. `{"anyOf": [{"$ref": "#"}, {"type": "null"}]}`; checked after compiling |

## `Grammar`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grammar { /* nodes: Vec<Node>, root: u32 */ }
```

What the output must be: a graph of nodes (any value, object, array, string, integer, number, literal set, union) and a root. All constructors return `Arc<Grammar>` so that matchers can share it. `Grammar` holds only owned data and is `Send + Sync`.

### `Grammar::any_json`

```rust
pub fn any_json() -> Arc<Self>
```

Any JSON value.

### `Grammar::any_object`

```rust
pub fn any_object() -> Arc<Self>
```

Any JSON object (OpenAI `response_format: {"type": "json_object"}`). Keys and values are unconstrained.

### `Grammar::choice`

```rust
pub fn choice(choices: &[String]) -> Result<Arc<Self>, Error>
```

Exactly one of `choices`, as raw text (vLLM's `guided_choice`): no quotes are added. Errors: `guided_choice is empty` for an empty slice. One choice may be a prefix of another (`"no"`, `"not sure"`): the matcher keeps both open until the bytes decide (see [`Matcher::is_closed`](#matcheris_closed)). An empty string is a valid choice: `can_end()` is true before any byte.

### `Grammar::json_schema`

```rust
pub fn json_schema(schema: &Value) -> Result<Arc<Self>, Error>
```

Compiles a JSON schema (`quench_serde::Value`). Supported, ignored and refused keywords are listed in [Internals: schema keywords](internals.md#schema-keywords). Errors: the table under [`Error`](#error). Compilation is a single recursive pass; each `$ref` target is compiled once (recursive schemas point back at it).

### `Grammar::start`

```rust
pub fn start(self: &Arc<Self>) -> Matcher
```

A matcher at the beginning of the output (one live parse, expecting the root value with no leading whitespace). Clones the `Arc`.

## `Matcher`

```rust
#[derive(Debug, Clone)]
pub struct Matcher { /* grammar: Arc<Grammar>, stacks: Vec<Stack> */ }
```

The set of live parses (stacks of frames) after the bytes consumed so far. `Clone` copies the stacks and shares the grammar. `Send + Sync`. There is no public constructor other than `Grammar::start`.

### `Matcher::is_alive`

```rust
pub fn is_alive(&self) -> bool
```

True while some parse is alive. False after a failed `advance`.

### `Matcher::can_end`

```rust
pub fn can_end(&self) -> bool
```

The output may end here: some parse has finished its top-level value, or its only open frame is a top-level number or literal that is complete as it stands (`12` may be followed by `3` but may also end; `"no"` among `["no", "not sure"]`).

### `Matcher::is_closed`

```rust
pub fn is_closed(&self) -> bool
```

The output is complete and nothing may follow: at least one parse is alive and every live parse has finished. bellows-server then allows only end-of-sequence tokens.

### `Matcher::accepts`

```rust
pub fn accepts(&self, bytes: &[u8]) -> bool
```

Whether `bytes` could come next, without consuming them. Works on a copy of the stacks. An empty slice gives `true`, even on a dead matcher (checked); test `is_alive()` separately if that matters. Cost: O(`bytes.len()` x live stacks x stack depth).

### `Matcher::advance`

```rust
pub fn advance(&mut self, bytes: &[u8]) -> bool
```

Consumes `bytes` one at a time. Returns `false` as soon as no parse survives a byte; the matcher is then dead (`is_alive()` is false) and stays dead. An empty slice returns `true` without looking at the state. Bytes may split UTF-8 characters, escapes or keywords anywhere: the state is byte-level.

## `MAX_WS`

```rust
pub const MAX_WS: u8 = 32;
```

Longest run of whitespace bytes (space, `\n`, `\t`, `\r`) allowed between JSON tokens. The 33rd consecutive whitespace byte kills that parse, so a model cannot pad forever.

## Panics

None of the public functions panic on any schema or byte input. A schema whose `$ref` cycle is reached without consuming a byte (left recursion, for example `{"anyOf": [{"$ref": "#"}, {"type": "null"}]}`) is refused by `Grammar::json_schema`: the matcher would expand it forever.
