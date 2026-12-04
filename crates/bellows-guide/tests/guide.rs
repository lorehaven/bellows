//! Schemas against texts that must match, texts that must not, and prefixes that must stay
//! alive.

use bellows_guide::Grammar;
use quench_serde::json::parse;

fn full(g: &std::sync::Arc<Grammar>, text: &str) -> bool {
    let mut m = g.start();
    m.advance(text.as_bytes()) && m.can_end()
}

fn prefix_ok(g: &std::sync::Arc<Grammar>, text: &str) -> bool {
    g.start().accepts(text.as_bytes())
}

fn schema(s: &str) -> std::sync::Arc<Grammar> {
    Grammar::json_schema(&parse(s).unwrap()).unwrap()
}

#[test]
fn sage_plan_schema() {
    let g = schema(
        r#"{"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["factual", "current", "chitchat"]},
            "queries": {"type": "array", "items": {"type": "string"}, "maxItems": 2}},
           "required": ["kind", "queries"], "additionalProperties": false}"#,
    );
    assert!(full(&g, r#"{"kind": "factual", "queries": ["a b", "c"]}"#));
    assert!(full(
        &g,
        "{\n  \"kind\":\"chitchat\",\n  \"queries\": []\n}"
    ));
    assert!(!full(&g, r#"{"kind": "other", "queries": []}"#));
    assert!(
        !full(&g, r#"{"queries": [], "kind": "factual"}"#),
        "schema order"
    );
    assert!(!full(&g, r#"{"kind": "factual"}"#), "required");
    assert!(
        !full(&g, r#"{"kind": "factual", "queries": ["a", "b", "c"]}"#),
        "maxItems"
    );
    assert!(
        !full(&g, r#"{"kind": "factual", "queries": [], "x": 1}"#),
        "extra key"
    );
    assert!(prefix_ok(&g, r#"{"kind": "fa"#));
    assert!(!prefix_ok(&g, r#"{"kind": "fx"#));
    assert!(!prefix_ok(&g, r#"{"kin": "#));
}

#[test]
fn sage_verdict_schema_nested_objects() {
    let g = schema(
        r#"{"type": "object", "properties": {
            "notice": {"type": "string"},
            "unsupported": {"type": "array", "maxItems": 4, "items": {"type": "object",
                "properties": {"claim": {"type": "string"},
                               "severity": {"type": "string", "enum": ["contradicted", "core", "detail"]},
                               "reason": {"type": "string"}},
                "required": ["claim", "severity", "reason"], "additionalProperties": false}}},
           "required": ["notice", "unsupported"], "additionalProperties": false}"#,
    );
    assert!(full(
        &g,
        r#"{"notice": "", "unsupported": [{"claim": "x \"y\" é ż 🎉", "severity": "core", "reason": "no\nsource"}]}"#
    ));
    assert!(!full(
        &g,
        r#"{"notice": "", "unsupported": [{"claim": "x", "severity": "core"}]}"#
    ));
}

#[test]
fn strings_numbers_literals() {
    let g = schema(r#"{"type": "string", "maxLength": 3, "minLength": 1}"#);
    assert!(full(&g, r#""abc""#));
    assert!(full(&g, r#""żół""#), "length counts characters");
    assert!(full(&g, r#""a\nb""#), "an escape is one character");
    assert!(!full(&g, r#""abcd""#));
    assert!(!full(&g, r#""""#));
    assert!(!prefix_ok(&g, "\"a\u{1}"), "control characters");
    // A multibyte character split across tokens.
    let mut m = g.start();
    assert!(m.advance(&[b'"', 0xc5]) && m.advance(&[0xbc, b'"']) && m.can_end());

    let g = schema(r#"{"type": "integer"}"#);
    for ok in ["0", "-12", "7"] {
        assert!(full(&g, ok), "{ok}");
    }
    for bad in ["01", "1.5", "-", "1e3", "+1"] {
        assert!(!full(&g, bad), "{bad}");
    }
    let g = schema(r#"{"type": "number"}"#);
    for ok in ["0.5", "-1e-3", "12E+2", "3"] {
        assert!(full(&g, ok), "{ok}");
    }
    assert!(!full(&g, "1."));

    let g = schema(r#"{"enum": [1, 10, "a", null, true]}"#);
    for ok in ["1", "10", "\"a\"", "null", "true"] {
        assert!(full(&g, ok), "{ok}");
    }
    assert!(!full(&g, "100"));
    let g = schema(r#"{"type": "array", "items": {"enum": [1, 10]}}"#);
    assert!(full(&g, "[1,10, 1]"));
    assert!(!full(&g, "[11]"));
}

#[test]
fn unions_refs_and_extras() {
    let g = schema(
        r#"{"anyOf": [{"type": "integer"}, {"type": "string", "maxLength": 2}, {"type": "null"}]}"#,
    );
    assert!(full(&g, "5") && full(&g, "\"ab\"") && full(&g, "null"));
    assert!(!full(&g, "\"abc\""));
    let g = schema(r#"{"type": ["string", "null"]}"#);
    assert!(full(&g, "null") && full(&g, "\"x\""));

    let g = schema(
        r##"{"$defs": {"node": {"type": "object", "properties": {"v": {"type": "integer"},
            "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}}, "required": ["v"]}},
           "$ref": "#/$defs/node"}"##,
    );
    assert!(full(
        &g,
        r#"{"v": 1, "kids": [{"v": 2}, {"v": 3, "kids": []}]}"#
    ));
    assert!(full(&g, r#"{"v": 1}"#), "optional property left out");

    let g = schema(
        r#"{"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": true}"#,
    );
    assert!(full(&g, r#"{"a": 1, "zz": [1, {"q": null}]}"#));
    assert!(full(&g, "{}"));
}

#[test]
fn any_json_and_choices() {
    let g = Grammar::any_json();
    assert!(full(
        &g,
        r#"{"a": [1, 2.5, -3e2, "x", true, false, null, {}], "b": {"c": []}}"#
    ));
    assert!(!full(&g, r#"{"a": }"#));
    assert!(!full(&g, r#"{"a": 1} x"#), "nothing after the value");
    let g = Grammar::any_object();
    assert!(full(&g, "{}"));
    assert!(!full(&g, "[]"));
    let g = Grammar::choice(&["yes".into(), "no".into(), "not sure".into()]).unwrap();
    assert!(full(&g, "yes") && full(&g, "not sure"));
    assert!(!full(&g, "yes!"));
    let mut m = g.start();
    assert!(
        m.advance(b"no") && !m.is_closed(),
        "\"not sure\" is still possible"
    );
    assert!(m.advance(b"t sure") && m.is_closed());
}

#[test]
fn whitespace_runs_are_bounded() {
    let g = Grammar::any_json();
    assert!(prefix_ok(&g, &format!("{{{}", " ".repeat(32))));
    assert!(!prefix_ok(&g, &format!("{{{}", " ".repeat(33))));
    assert!(!prefix_ok(&g, " {"), "no whitespace before the value");
}

#[test]
fn unsupported_keywords_are_refused() {
    for s in [
        r#"{"type": "string", "pattern": "a+"}"#,
        r#"{"not": {}}"#,
        r#"{"type": "thing"}"#,
        r#"{"type": "object", "required": ["x"]}"#,
    ] {
        assert!(Grammar::json_schema(&parse(s).unwrap()).is_err(), "{s}");
    }
}

#[test]
fn left_recursion_is_refused_and_nesting_recursion_works() {
    // A `$ref` that reaches itself through alternatives only would expand forever.
    for s in [
        r##"{"anyOf":[{"$ref":"#"},{"type":"null"}]}"##,
        r##"{"$defs":{"a":{"anyOf":[{"$ref":"#/$defs/b"},{"type":"integer"}]},"b":{"oneOf":[{"$ref":"#/$defs/a"}]}},"$ref":"#/$defs/a"}"##,
        r##"{"allOf":[{"$ref":"#"}]}"##,
    ] {
        let e = Grammar::json_schema(&parse(s).unwrap()).unwrap_err();
        assert!(e.to_string().contains("reaches itself"), "{s}: {e}");
    }
    // Recursion through an array or object level is fine.
    let tree = schema(r##"{"anyOf":[{"type":"integer"},{"type":"array","items":{"$ref":"#"}}]}"##);
    assert!(full(&tree, "[1,[2,[3]],[]]"));
    assert!(!full(&tree, "[1,\"x\"]"));
    let node = schema(
        r##"{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#"},{"type":"null"}]}},"required":["next"]}"##,
    );
    assert!(full(&node, r#"{"next":{"next":null}}"#));
}

fn full_bytes(g: &std::sync::Arc<Grammar>, bytes: &[u8]) -> bool {
    let mut m = g.start();
    m.advance(bytes) && m.can_end()
}

#[test]
fn undeclared_keys_cannot_repeat_declared_ones() {
    let g = schema(
        r#"{"type": "object", "properties": {"a": {"type": "integer"}, "ab": {"type": "integer"}},
            "additionalProperties": {"type": "string"}}"#,
    );
    assert!(full(&g, r#"{"a": 1, "zz": "x"}"#));
    assert!(
        full(&g, r#"{"abc": "x", "b": "y"}"#),
        "a declared name as a prefix is fine"
    );
    assert!(full(&g, r#"{"": "x"}"#));
    assert!(!full(&g, r#"{"a": "x"}"#), "`a` with the extra schema");
    assert!(
        !full(&g, r#"{"a": 1, "a": "x"}"#),
        "a duplicate of a declared key"
    );
    assert!(!full(&g, r#"{"zz": "x", "ab": "y"}"#));
    // Declared keys still come in order after an undeclared one.
    assert!(full(&g, r#"{"zz": "x", "ab": 2}"#));
}

#[test]
fn strings_hold_well_formed_utf8_only() {
    let g = schema(r#"{"type": "string"}"#);
    for ok in [
        "\"ą\"",
        "\"€\"",
        "\"\u{10FFFF}\"",
        "\"\u{D7FF}\u{E000}\"",
        "\"😀\"",
    ] {
        assert!(full(&g, ok), "{ok}");
    }
    for bad in [
        &b"\"\xC0\x80\""[..],    // overlong 2-byte
        b"\"\xE0\x80\x80\"",     // overlong 3-byte
        b"\"\xED\xA0\x80\"",     // UTF-16 surrogate
        b"\"\xF0\x80\x80\x80\"", // overlong 4-byte
        b"\"\xF4\x90\x80\x80\"", // above U+10FFFF
        b"\"\xF5\x80\x80\x80\"",
        b"\"\x80\"",     // lone continuation byte
        b"\"\xE2\x82\"", // cut short
    ] {
        assert!(!full_bytes(&g, bad), "{bad:x?}");
    }
    let g = schema(r#"{"type": "string", "maxLength": 2}"#);
    assert!(
        full(&g, "\"ąę\"") && !full(&g, "\"ąęś\""),
        "length counts characters"
    );
}

#[test]
fn an_empty_choice_can_be_chosen() {
    let g = Grammar::choice(&[String::new(), "no".into()]).unwrap();
    assert!(g.start().can_end(), "the empty choice: nothing at all");
    assert!(full(&g, "no"));
    assert!(!full(&g, "n"));
}

#[test]
fn combinators_const_nullable_and_counts() {
    let g = schema(r#"{"oneOf": [{"type": "integer"}, {"type": "boolean"}]}"#);
    assert!(full(&g, "3") && full(&g, "true") && !full(&g, "\"3\""));
    let g = schema(r#"{"allOf": [{"type": "array", "items": {"type": "integer"}}]}"#);
    assert!(full(&g, "[1, 2]") && !full(&g, "[\"x\"]"));
    assert!(
        Grammar::json_schema(
            &parse(r#"{"allOf": [{"type": "integer"}, {"minimum": 0}]}"#).unwrap()
        )
        .is_err()
    );
    let g = schema(r#"{"const": {"k": [1, "x"]}}"#);
    assert!(full(&g, r#"{"k":[1,"x"]}"#) && !full(&g, r#"{"k":[1,"y"]}"#));
    let g = schema(r#"{"enum": ["a", 2, null]}"#);
    assert!(full(&g, "\"a\"") && full(&g, "2") && full(&g, "null") && !full(&g, "\"b\""));
    let g = schema(r#"{"type": "integer", "nullable": true}"#);
    assert!(full(&g, "null") && full(&g, "7") && !full(&g, "7.5"));
    let g =
        schema(r#"{"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3}"#);
    assert!(
        !full(&g, "[1]")
            && full(&g, "[1, 2]")
            && full(&g, "[1, 2, 3]")
            && !full(&g, "[1, 2, 3, 4]")
    );
    assert!(!full(&g, "[]"));
}

#[test]
fn error_texts() {
    let err = |s: &str| {
        Grammar::json_schema(&parse(s).unwrap())
            .unwrap_err()
            .to_string()
    };
    assert!(err(r#"{"type": "string", "pattern": "a"}"#).contains("pattern"));
    assert!(err(r#"{"enum": []}"#).contains("`enum` is empty"));
    assert!(
        err(r#"{"type": "array", "minItems": 3, "maxItems": 1}"#)
            .contains("minItems is larger than maxItems")
    );
    assert!(
        err(r#"{"type": "string", "minLength": 3, "maxLength": 1}"#)
            .contains("minLength is larger than maxLength")
    );
    assert!(
        err(r#"{"type": "object", "required": ["x"]}"#)
            .contains("required property `x` is not in `properties`")
    );
    assert!(err("false").contains("allows nothing"));
    assert!(err("3").contains("must be an object or a boolean"));
    let deep = format!(
        "{}{}",
        r#"{"type": "array", "items": "#.repeat(70),
        "{}".to_string() + &"}".repeat(70)
    );
    assert!(err(&deep).contains("nests too deeply"));
    assert!(
        Grammar::choice(&[])
            .unwrap_err()
            .to_string()
            .contains("guided_choice is empty")
    );
}
