//! Chat templates against Jinja2 renders (`data/qwen3_template_cases.json`, made with HF's
//! settings: `trim_blocks`, `lstrip_blocks`, tojson = `json.dumps(ensure_ascii=False)`), and the
//! streaming helpers.

use bellows_chat::reasoning::{self, ReasoningStream};
use bellows_chat::stop::StopMatcher;
use bellows_chat::template::ChatTemplate;
use bellows_chat::tools::{ToolStream, parse_hermes};
use quench_serde::Value;

#[test]
fn qwen3_template_matches_jinja2() {
    let template = ChatTemplate::new(include_str!("data/qwen3.jinja"), "", "<|im_end|>").unwrap();
    let cases = quench_serde::json::parse(include_str!("data/qwen3_template_cases.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let input = &case[0];
        let want = case[1].as_str().unwrap();
        let mut extra = quench_serde::Map::new();
        if let Some(t) = input.get("enable_thinking") {
            extra.insert("enable_thinking", t.clone());
        }
        let got = template
            .render(
                &input["messages"],
                input.get("tools"),
                input["add_generation_prompt"].as_bool().unwrap(),
                Some(&extra),
            )
            .unwrap();
        assert_eq!(got, want, "case {}", quench_serde::json::to_string(input));
    }
}

#[test]
fn tool_call_arguments_given_as_strings_are_parsed() {
    let template = ChatTemplate::new(include_str!("data/qwen3.jinja"), "", "<|im_end|>").unwrap();
    let as_object = quench_serde::json::parse(
        r#"[{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":{"a":1}}}]}]"#,
    )
    .unwrap();
    let as_string = quench_serde::json::parse(
        r#"[{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":"{\"a\": 1}"}}]}]"#,
    )
    .unwrap();
    let a = template.render(&as_object, None, false, None).unwrap();
    assert_eq!(a, template.render(&as_string, None, false, None).unwrap());
    assert!(a.contains(r#"{"name": "f", "arguments": {"a": 1}}"#), "{a}");
}

#[test]
fn stop_strings_hold_back_partial_matches() {
    let mut m = StopMatcher::new(vec!["STOP".into(), "\n\n".into()]);
    let mut out = String::new();
    for piece in ["Hello ", "wor", "ld S", "TO", "P and more"] {
        out.push_str(&m.push(piece));
    }
    assert!(m.stopped());
    assert_eq!(out, "Hello world ");
    let mut m = StopMatcher::new(vec!["STOP".into()]);
    assert_eq!(m.push("a S"), "a ");
    assert_eq!(m.push("x"), "Sx");
    assert_eq!(m.push("ST"), "");
    assert_eq!(m.finish(), "ST");
}

#[test]
fn hermes_tool_calls() {
    let text = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Kraków\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"time\", \"arguments\": {}}\n</tool_call>";
    let (content, calls) = parse_hermes(text);
    assert_eq!(content, "Let me check.");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(
        quench_serde::json::parse(&calls[0].arguments).unwrap()["city"],
        Value::String("Kraków".into())
    );
    assert_eq!(calls[1].arguments, "{}");
    // Broken JSON stays content; no markup means no calls.
    let (content, calls) = parse_hermes("<tool_call>{oops</tool_call> done");
    assert!(calls.is_empty() && content.contains("{oops"), "{content}");
    assert_eq!(parse_hermes("plain").0, "plain");

    // Streaming never leaks the markup.
    let mut s = ToolStream::default();
    let mut streamed = String::new();
    for piece in [
        "Sure",
        ". <tool",
        "_call>\n{\"name\": \"t\", ",
        "\"arguments\": {}}\n</tool_call>",
    ] {
        streamed.push_str(&s.push(piece));
    }
    let (rest, calls) = s.finish();
    assert_eq!(
        streamed, "Sure.",
        "the space before the call is dropped at the end"
    );
    assert_eq!(rest, "");
    assert_eq!(calls[0].name, "t");
}

#[test]
fn think_blocks() {
    assert_eq!(
        reasoning::split("<think>\nplan\n</think>\n\nanswer", false),
        (Some("plan".into()), "answer".into())
    );
    assert_eq!(
        reasoning::split("plan</think>answer", true),
        (Some("plan".into()), "answer".into())
    );
    assert_eq!(
        reasoning::split("just text", false),
        (None, "just text".into())
    );
    assert_eq!(
        reasoning::split("just text", true),
        (Some("just text".into()), String::new())
    );
    let mut s = ReasoningStream::default();
    let mut reasoning = String::new();
    let mut content = String::new();
    for piece in ["<think>", "a b", " c</th", "ink>\n\nfinal", " words"] {
        let d = s.push(piece);
        reasoning.push_str(&d.reasoning);
        content.push_str(&d.content);
    }
    assert_eq!(reasoning, "a b c");
    assert_eq!(content, "final words");

    // No `<think>` at the start (enable_thinking=false): everything is content.
    let mut s = ReasoningStream::default();
    let mut content = String::new();
    for piece in ["<th", "e answer", " is 4"] {
        let d = s.push(piece);
        assert_eq!(d.reasoning, "");
        content.push_str(&d.content);
    }
    content.push_str(&s.finish().content);
    assert_eq!(content, "<the answer is 4");

    // Started inside by the prompt: reasoning until `</think>`.
    let mut s = ReasoningStream::new(true);
    let d = s.push("hmm</think>\n\nok");
    assert_eq!((d.reasoning.as_str(), d.content.as_str()), ("hmm", "ok"));
}

#[test]
fn qwen3_coder_xml_tool_calls() {
    use bellows_chat::tools::{ToolStream, parse_tool_calls};
    let tools = vec![quench_serde::json::parse(
        r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
            "city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},"tags":{"type":"array"}}}}}"#,
    )
    .unwrap()];
    let text = "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n<parameter=tags>\n[\"a\", 1]\n</parameter>\n</function>\n</tool_call>";
    let (content, calls) = parse_tool_calls(text, &tools);
    assert_eq!(content, "Let me check.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    let args = quench_serde::json::parse(&calls[0].arguments).unwrap();
    assert_eq!(args.get("city").and_then(Value::as_str), Some("New York"));
    assert_eq!(args.get("days").and_then(Value::as_i64), Some(3));
    assert_eq!(args.get("metric").and_then(Value::as_bool), Some(true));
    assert_eq!(
        args.get("tags").and_then(Value::as_array).map(Vec::len),
        Some(2)
    );

    // A string-typed parameter that looks like a number stays a string; without schemas
    // every value is text.
    let (_, calls) = parse_tool_calls(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n</function>\n</tool_call>",
        &tools,
    );
    assert_eq!(
        quench_serde::json::parse(&calls[0].arguments)
            .unwrap()
            .get("city")
            .and_then(Value::as_str),
        Some("123")
    );

    // Streamed: the markup is held back and each block parsed at its `</tool_call>`; hermes JSON still works.
    let mut stream = ToolStream::new(tools.clone());
    let mut shown = String::new();
    for piece in [
        "Sure. <tool",
        "_call>\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>",
    ] {
        shown.push_str(&stream.push(piece));
    }
    let (rest, calls) = stream.finish();
    assert_eq!(shown, "Sure.");
    assert_eq!(rest, "");
    assert_eq!(calls[0].arguments, r#"{"days": 2}"#);
    let (_, calls) = parse_tool_calls(
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
        &tools,
    );
    assert_eq!(calls[0].arguments, r#"{"city": "Paris"}"#);

    // Malformed XML stays content.
    let (content, calls) = parse_tool_calls(
        "<tool_call>\n<function=f>\n<parameter=x>\n1\n</function>\n</tool_call>",
        &tools,
    );
    assert_eq!(calls, [] as [bellows_chat::tools::ToolCall; 0]);
    assert!(content.contains("<function=f>"));
}

/// Feeds `text` in pieces of every size from 1 to 9 bytes (on char boundaries).
fn pieces(text: &str, size: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars.chunks(size).map(|c| c.iter().collect()).collect()
}

#[test]
fn reasoning_stream_agrees_with_split() {
    let cases = [
        ("<think>\na\n\n</think>\n\nb", false),
        ("<think>a\n</think>b", false),
        ("  <think>x</think>y", false),
        ("plain text", false),
        ("<think>\ncut off\n", false),
        ("hmm\n</think>\n\nok", true),
        ("<think>\nliteral open\n</think>ok", true),
        ("still thinking", true),
        ("\n", true),
    ];
    for (text, inside) in cases {
        let (want_r, want_c) = reasoning::split(text, inside);
        for size in 1..10 {
            let mut s = ReasoningStream::new(inside);
            let (mut r, mut c) = (String::new(), String::new());
            for p in pieces(text, size) {
                let d = s.push(&p);
                r.push_str(&d.reasoning);
                c.push_str(&d.content);
            }
            let d = s.finish();
            r.push_str(&d.reasoning);
            c.push_str(&d.content);
            assert_eq!(c, want_c, "{text:?} size {size}");
            assert_eq!(
                r,
                want_r.clone().unwrap_or_default(),
                "{text:?} size {size}"
            );
        }
    }
}

#[test]
fn tool_call_whitespace_and_text_after_calls() {
    let call = "<tool_call>\n{\"name\": \"t\", \"arguments\": {}}\n</tool_call>";
    let (content, calls) = parse_hermes(&format!("x {call} y"));
    assert_eq!(
        (content.as_str(), calls.len()),
        ("x y", 1),
        "one space, not two"
    );
    let (content, _) = parse_hermes(&format!("\n{call}\n{call}\n"));
    assert_eq!(content, "");
    let (content, _) = parse_hermes(&format!("before\n\n{call}\nafter\n"));
    assert_eq!(content, "before\n\nafter");
    assert_eq!(
        parse_hermes("  no calls  \n").0,
        "  no calls  \n",
        "unchanged without calls"
    );

    // Streaming: text after a complete call arrives as it is generated, not at the end.
    let mut s = ToolStream::default();
    let mut streamed = s.push(&format!("a {call}"));
    assert_eq!(streamed, "a");
    streamed.push_str(&s.push(" more text"));
    assert_eq!(streamed, "a more text");
    let (rest, calls) = s.finish();
    assert_eq!((rest.as_str(), calls.len()), ("", 1));

    // Every chunking gives what the non-streamed parse gives.
    let text = format!("Hi there. {call}\n<tool_call>{{bad</tool_call> tail {call}");
    let (want, want_calls) = parse_hermes(&text);
    for size in 1..10 {
        let mut s = ToolStream::default();
        let mut got = String::new();
        for p in pieces(&text, size) {
            got.push_str(&s.push(&p));
        }
        let (rest, calls) = s.finish();
        got.push_str(&rest);
        assert_eq!(
            (got.as_str(), calls.len()),
            (want.as_str(), want_calls.len()),
            "size {size}"
        );
    }
    assert!(want.contains("{bad") && want_calls.len() == 2, "{want}");
}

#[test]
fn detokenizer_releases_complete_utf8() {
    let mut d = bellows_chat::detok::Detokenizer::new(true);
    assert_eq!(d.push_bytes(&[0xC4]), "", "half of ą waits");
    assert_eq!(d.push_bytes(&[0x85, b'x']), "ąx");
    // An invalid byte becomes U+FFFD; the incomplete character after it keeps waiting.
    assert_eq!(d.push_bytes(&[0xFF, 0xE2, 0x82]), "\u{FFFD}");
    assert_eq!(d.push_bytes(&[0xAC]), "€");
    assert_eq!(d.push_bytes(&[0xE2]), "");
    assert_eq!(d.finish(), "\u{FFFD}", "cut short at the end");
}

#[test]
fn python_dumps_with_indent() {
    let v = quench_serde::json::parse(r#"{"a": [1, {"b": "ł"}], "c": {}, "d": []}"#).unwrap();
    // json.dumps(v, ensure_ascii=False, indent=2)
    assert_eq!(
        bellows_chat::json::python_dumps(&v, Some(2)),
        "{\n  \"a\": [\n    1,\n    {\n      \"b\": \"ł\"\n    }\n  ],\n  \"c\": {},\n  \"d\": []\n}"
    );
    assert_eq!(
        bellows_chat::json::python_dumps(&v, None),
        r#"{"a": [1, {"b": "ł"}], "c": {}, "d": []}"#
    );
}

#[test]
fn template_from_a_model_dir() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("chat_template_dir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    assert!(
        ChatTemplate::from_model_dir(&dir).unwrap().is_none(),
        "no template: a base model"
    );
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"bos_token": {"content": "<s>"}, "eos_token": "</s>",
            "chat_template": [{"name": "tool_use", "template": "T"},
                              {"name": "default", "template": "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}{{ eos_token }}"}]}"#,
    )
    .unwrap();
    let t = ChatTemplate::from_model_dir(&dir).unwrap().unwrap();
    let messages = quench_serde::json::parse(r#"[{"role": "user", "content": "hi"}]"#).unwrap();
    assert_eq!(t.render(&messages, None, true, None).unwrap(), "<s>hi</s>");
    // chat_template.jinja wins over the config.
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{{ strftime_now('%Y') | length }}",
    )
    .unwrap();
    let t = ChatTemplate::from_model_dir(&dir).unwrap().unwrap();
    assert_eq!(t.render(&messages, None, true, None).unwrap(), "4");
}
