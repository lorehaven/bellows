//! Encodings checked against HF `tokenizers` (cases in `data/qwen3_cases.json`, generated with
//! `tokenizers.Tokenizer.from_file(...).encode(text).ids`). Needs the Qwen3-Embedding-0.6B
//! tokenizer in the HF cache (or `BELLOWS_QWEN3_TOKENIZER`); skipped when absent.

use std::path::PathBuf;

use bellows_tokenizer::{Pretokenizer, Tokenizer};

/// A missing model or tokenizer skips the test, unless `BELLOWS_REQUIRE_MODELS` is set (CI with
/// the models): then it fails, so a run without them cannot pass silently.
fn missing<T>(what: &str) -> Option<T> {
    assert!(
        std::env::var_os("BELLOWS_REQUIRE_MODELS").is_none(),
        "{what} is not available and BELLOWS_REQUIRE_MODELS is set"
    );
    eprintln!("skipped: {what} is not available");
    None
}

fn qwen3_tokenizer() -> Option<Tokenizer> {
    let path = std::env::var_os("BELLOWS_QWEN3_TOKENIZER")
        .map(PathBuf::from)
        .or_else(|| {
            let home = std::env::var_os("HOME")?;
            let snaps = PathBuf::from(home)
                .join(".cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots");
            let snap = std::fs::read_dir(snaps).ok()?.next()?.ok()?.path();
            Some(snap.join("tokenizer.json"))
        });
    let Some(path) = path else {
        return missing("the Qwen3 tokenizer (Qwen/Qwen3-Embedding-0.6B)");
    };
    if !path.exists() {
        return missing(&path.display().to_string());
    }
    Some(Tokenizer::from_file(&path).unwrap())
}

#[test]
fn matches_hf_tokenizers_on_qwen3() {
    let Some(tok) = qwen3_tokenizer() else { return };
    let cases = quench_serde::json::parse(include_str!("data/qwen3_cases.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let text = case[0].as_str().unwrap();
        let want: Vec<u32> = case[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(tok.encode(text, true), want, "{text:?}");
        // Round trip without the added <|endoftext|>.
        assert_eq!(tok.decode(&want[..want.len() - 1], false), text);
    }
    assert_eq!(tok.special("<|im_start|>"), Some(151_644));
    // `</think>` is an added token but not a special one.
    assert_eq!(tok.special("</think>"), None);
    assert_eq!(tok.added_token("</think>"), Some(151_668));
    assert_eq!(tok.decode(&[151_644, 9707], true), "Hello");
    // The NFC normaliser: decomposed input encodes like HF (which composes it first).
    assert_eq!(
        tok.encode(
            "e\u{301} cafe\u{301} \u{1100}\u{1161}\u{11a8} a\u{328}\u{301}",
            false
        ),
        [963, 51950, 126_804, 220, 5861, 53839]
    );
}

/// The Qwen3 `tokenizer.json`, parsed, for variants of it.
fn qwen3_json() -> Option<quench_serde::Value> {
    let path = hf_file("Qwen--Qwen3-Embedding-0.6B", "tokenizer.json")?;
    Some(quench_serde::json::parse(&std::fs::read_to_string(path).unwrap()).unwrap())
}

/// Added-token `lstrip`, `rstrip` and `single_word`, the `special_tokens` map of a
/// `TemplateProcessing`, and refused normalisers, against HF `tokenizers` on edited copies of
/// the Qwen3 file (ids from HF `tokenizers` 0.22 with the same edits).
#[test]
fn added_token_flags_and_template_ids_match_hf() {
    use quench_serde::Value;
    let Some(base) = qwen3_json() else { return };
    let mut flagged = base.clone();
    for t in flagged
        .get_mut("added_tokens")
        .and_then(Value::as_array_mut)
        .unwrap()
    {
        let content = t
            .get("content")
            .and_then(Value::as_str)
            .unwrap()
            .to_string();
        let obj = t.as_object_mut().unwrap();
        if content == "<tool_call>" {
            obj.insert("lstrip".to_string(), Value::Bool(true));
            obj.insert("rstrip".to_string(), Value::Bool(true));
        }
        if content == "</tool_call>" {
            obj.insert("single_word".to_string(), Value::Bool(true));
        }
    }
    let tok = Tokenizer::from_value(&flagged).unwrap();
    assert_eq!(tok.encode("a  <tool_call>  b", false), [64, 151_657, 65]);
    assert_eq!(
        tok.encode("x</tool_call>y", false),
        [87, 522, 14172, 13429, 82244]
    );
    assert_eq!(
        tok.encode("x </tool_call> y", false),
        [87, 220, 151_658, 379]
    );

    let mut templated = base.clone();
    let template = r#"{"type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "CLS", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {"CLS": {"id": "CLS", "ids": [151643, 151644], "tokens": ["<|endoftext|>", "<|im_start|>"]}}}"#;
    templated.as_object_mut().unwrap().insert(
        "post_processor".to_string(),
        quench_serde::json::parse(template).unwrap(),
    );
    assert_eq!(
        Tokenizer::from_value(&templated)
            .unwrap()
            .encode("hi", true),
        [151_643, 151_644, 6023]
    );

    let mut lowercase = base;
    lowercase.as_object_mut().unwrap().insert(
        "normalizer".to_string(),
        quench_serde::json::parse(r#"{"type": "Lowercase"}"#).unwrap(),
    );
    let e = Tokenizer::from_value(&lowercase).unwrap_err();
    assert!(e.0.contains("Lowercase"), "{e}");
}

#[test]
fn split_follows_the_pattern() {
    let p = Pretokenizer::qwen();
    assert_eq!(p.split("Hello world!"), ["Hello", " world", "!"]);
    assert_eq!(p.split("a  b"), ["a", " ", " b"]);
    assert_eq!(p.split("x\n\n  y"), ["x", "\n\n", " ", " y"]);
    assert_eq!(p.split("trail  "), ["trail", "  "]);
    assert_eq!(p.split("123"), ["1", "2", "3"]);
    assert_eq!(Pretokenizer::llama3().split("12345"), ["123", "45"]);
    assert_eq!(p.split("don't"), ["don", "'t"]);
    assert_eq!(p.split(" ...\n"), [" ...\n"]);
    // Contractions fold case as HF's Unicode `(?i:...)` (checked with HF `tokenizers`): the long
    // s is `s`, the Kelvin sign is no contraction letter.
    assert_eq!(p.split("it'sa"), ["it", "'s", "a"]);
    assert_eq!(p.split("it'\u{17F}a"), ["it", "'\u{17F}", "a"]);
    assert_eq!(p.split("we'LLa"), ["we", "'LL", "a"]);
    assert_eq!(p.split("it'\u{212A}a"), ["it", "'\u{212A}a"]);
}

/// SentencePiece-style BPE (legacy `Prepend` + `Replace` normaliser, byte fallback) against HF
/// `tokenizers` on Bielik's tokenizer (cases in `data/bielik_cases.json`: text, ids, decode,
/// decode keeping specials).
#[test]
fn matches_hf_tokenizers_on_bielik() {
    let Some(path) = hf_file("speakleash--Bielik-4.5B-v3.0-Instruct", "tokenizer.json") else {
        return;
    };
    let tok = Tokenizer::from_file(&path).unwrap();
    let cases = quench_serde::json::parse(include_str!("data/bielik_cases.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let text = case[0].as_str().unwrap();
        let want: Vec<u32> = case[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(tok.encode(text, true), want, "{text:?}");
        assert_eq!(
            tok.decode(&want, true),
            case[2].as_str().unwrap(),
            "decode {text:?}"
        );
        assert_eq!(
            tok.decode(&want, false),
            case[3].as_str().unwrap(),
            "decode with specials {text:?}"
        );
    }
}

fn hf_file(repo: &str, file: &str) -> Option<PathBuf> {
    let found = (|| {
        let home = std::env::var_os("HOME")?;
        let snaps =
            PathBuf::from(home).join(format!(".cache/huggingface/hub/models--{repo}/snapshots"));
        let path = std::fs::read_dir(snaps)
            .ok()?
            .next()?
            .ok()?
            .path()
            .join(file);
        path.exists().then_some(path)
    })();
    found.or_else(|| missing(&format!("{repo}/{file}")))
}

/// Unigram with the precompiled `nmt_nfkc` map, `Strip`, `Replace` and `Metaspace`, plus the
/// pair template, against HF `tokenizers` on bge-reranker-v2-m3 (XLM-RoBERTa).
#[test]
fn matches_hf_tokenizers_on_xlm_roberta() {
    let Some(path) = hf_file("BAAI--bge-reranker-v2-m3", "tokenizer.json") else {
        return;
    };
    let tok = Tokenizer::from_file(&path).unwrap();
    let cases = quench_serde::json::parse(include_str!("data/xlmr_cases.json")).unwrap();
    let ids = |v: &quench_serde::Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    for case in cases.get("single").unwrap().as_array().unwrap() {
        let text = case[0].as_str().unwrap();
        let want = ids(&case[1]);
        assert_eq!(tok.encode(text, true), want, "{text:?}");
        assert_eq!(
            tok.decode(&want, true),
            case[2].as_str().unwrap(),
            "decode {text:?}"
        );
        assert_eq!(
            tok.decode(&want, false),
            case[3].as_str().unwrap(),
            "decode with specials {text:?}"
        );
    }
    for case in cases.get("pair").unwrap().as_array().unwrap() {
        let (a, b) = (case[0].as_str().unwrap(), case[1].as_str().unwrap());
        assert_eq!(tok.encode_pair(a, b), ids(&case[2]), "{a:?} / {b:?}");
    }
}

/// Qwen3.5's split pattern (letters and combining marks together) against HF `tokenizers`.
/// (Text that is not NFC differs: the NFC normaliser is not applied yet.)
#[test]
fn matches_hf_tokenizers_on_qwen35() {
    let Some(path) = hf_file("Qwen--Qwen3.5-0.8B", "tokenizer.json") else {
        return;
    };
    let tok = Tokenizer::from_file(&path).unwrap();
    let cases = quench_serde::json::parse(include_str!("data/qwen35_cases.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let text = case[0].as_str().unwrap();
        let want: Vec<u32> = case[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(tok.encode(text, true), want, "{text:?}");
        assert_eq!(tok.decode(&want, false), text);
    }
}

/// A byte-level vocabulary with `abc` as a word but only the `b c` merge: BPE alone gives
/// `a` + `bc`; with `ignore_merges` (set for the Llama 3 GGUF pre-tokenizer, as llama.cpp
/// does) the whole word is one token.
#[test]
fn ignore_merges_takes_whole_words() {
    let tokens: Vec<String> = (0u8..=255)
        .map(|b| byte_char(b).to_string())
        .chain(["bc".into(), "abc".into()])
        .collect();
    let types = vec![1i64; tokens.len()];
    let merges = vec!["b c".to_string()];
    let make = |pre| {
        let v = bellows_tokenizer::GgufVocab {
            model: "gpt2",
            pre,
            tokens: &tokens,
            types: &types,
            merges: &merges,
            bos: None,
            add_bos: None,
        };
        Tokenizer::from_gguf(&v).unwrap()
    };
    let (plain, whole) = (make("qwen2"), make("llama-bpe"));
    assert_eq!(plain.encode("abc", false), vec![u32::from(b'a'), 256]);
    assert_eq!(whole.encode("abc", false), vec![257]);
    assert_eq!(
        whole.encode("abcb", false),
        vec![u32::from(b'a'), 256, u32::from(b'b')],
        "not a word: merges as usual"
    );
}

/// GGUF files without `add_bos_token` get llama.cpp's default: BOS for the Llama 3
/// pre-tokenizer, none for Qwen.
#[test]
fn gguf_bos_default_follows_the_pre_tokenizer() {
    let tokens: Vec<String> = (0u8..=255)
        .map(|b| byte_char(b).to_string())
        .chain(["<|begin|>".to_string()])
        .collect();
    let types: Vec<i64> = (0..256).map(|_| 1).chain([3]).collect();
    let vocab = |pre, add_bos| bellows_tokenizer::GgufVocab {
        model: "gpt2",
        pre,
        tokens: &tokens,
        types: &types,
        merges: &[],
        bos: Some(256),
        add_bos,
    };
    let enc = |pre, add_bos| {
        Tokenizer::from_gguf(&vocab(pre, add_bos))
            .unwrap()
            .encode("a", true)
    };
    assert_eq!(enc("llama-bpe", None), vec![256, u32::from(b'a')]);
    assert_eq!(enc("qwen2", None), vec![u32::from(b'a')]);
    assert_eq!(enc("llama-bpe", Some(false)), vec![u32::from(b'a')]);
    assert_eq!(enc("qwen2", Some(true)), vec![256, u32::from(b'a')]);
}

/// GPT-2's byte-to-character map (printable bytes stand for themselves).
fn byte_char(b: u8) -> char {
    let printable = |b: u8| {
        (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b)
    };
    if printable(b) {
        return char::from(b);
    }
    let n = (0u8..b).filter(|&x| !printable(x)).count() as u32;
    char::from_u32(256 + n).unwrap()
}

/// A `SentencePiece` BPE vocabulary with tokens that hold a space after another character
/// (`a▁`, `a▁b`): BPE runs over the whole text, as HF does, not over pieces cut before each
/// space. Expected ids from HF `tokenizers` on `tests/data/spm_space_merges.json`.
#[test]
fn spm_merges_across_spaces_match_hf() {
    let t = Tokenizer::from_value(
        &quench_serde::json::parse(include_str!("data/spm_space_merges.json")).unwrap(),
    )
    .unwrap();
    for (text, ids) in [
        ("a b", &[1, 8][..]),
        ("ab", &[6, 3]),
        ("a  b c", &[1, 5, 7, 1, 4]),
        ("ca bab", &[1, 4, 8, 2, 3]),
        (" a", &[1, 6]),
        ("b a b", &[7, 1, 8]),
        ("a", &[6]),
    ] {
        assert_eq!(t.encode(text, false), ids, "{text:?}");
        assert_eq!(t.decode(ids, false), text, "{text:?}");
    }
}
