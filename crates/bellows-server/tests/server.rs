//! The HTTP API end to end over a real socket, with a scripted model (no GPU) and the Qwen3-1.7B
//! tokenizer and chat template from the HF cache (skipped when absent).
//!
//! The model "generates" a script: it reads each sequence back through its block table and
//! emits the next token of the script after the longest script prefix the sequence ends with,
//! then EOS. Hidden states are `[sum of tokens, 1]`.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bellows_chat::template::ChatTemplate;
use bellows_engine::{Engine, EngineHandle, HandleOptions, Model};
use bellows_model::dense::{Batch, BatchOutput, Output};
use bellows_model::vision::{ImagePrompt, VisionConfig, VisionInput};
use bellows_server::{GenerationDefaults, Server, ServerOptions, Task};
use bellows_tokenizer::Tokenizer;
use quench_serde::Value;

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

const EOS: u32 = 151_645; // <|im_end|>

type Script = Arc<Mutex<Vec<u32>>>;

struct Scripted {
    vocab: usize,
    script: Script,
    cache: Mutex<HashMap<u32, u32>>,
    hidden: usize,
    /// Every forward call waits while this is set (holds requests pending).
    gate: Arc<AtomicBool>,
    /// Every forward call takes this long (a slow model).
    delay: Duration,
    /// Simulates a lost device: `forward` fails and `device_lost` is true.
    lost: Arc<AtomicBool>,
    eos: u32,
    /// Grids of the images `prepare_images` was given.
    images: Arc<Mutex<Vec<[u32; 3]>>>,
}

/// The classifier logit of a pair: a function of its token sum.
fn pair_logit(sum: u64) -> f32 {
    (sum % 10) as f32 - 5.0
}

impl Model for Scripted {
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String> {
        while self.gate.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(2));
        }
        std::thread::sleep(self.delay);
        if self.lost.load(Ordering::Relaxed) {
            return Err("simulated device loss".into());
        }
        let script = self.script.lock().unwrap().clone();
        let mut cache = self.cache.lock().unwrap();
        let bs = 16;
        let slot = |seq: u32, p: u32| batch.tables[seq as usize][(p / bs) as usize] * bs + p % bs;
        let mut next = Vec::new();
        for r in &batch.rows {
            cache.insert(slot(r.seq, r.position), r.token);
            let seq: Vec<u32> = (0..=r.position).map(|p| cache[&slot(r.seq, p)]).collect();
            let k = (0..=script.len())
                .rev()
                .find(|&k| seq.ends_with(&script[..k]))
                .unwrap_or(0);
            let sum: u64 = seq.iter().map(|&t| u64::from(t)).sum();
            next.push((script.get(k).copied().unwrap_or(self.eos), sum));
        }
        let mut out = BatchOutput::default();
        for &(row, kind) in &batch.outputs {
            let (token, sum) = next[row as usize];
            match kind {
                Output::Logits => {
                    let mut l = vec![0.0f32; self.vocab];
                    l[token as usize] = 10.0;
                    out.logits.extend(l);
                }
                Output::Hidden if self.hidden == 1 => out.hidden.push(pair_logit(sum)),
                Output::Hidden => out.hidden.extend([sum as f32, 1.0]),
            }
        }
        Ok(out)
    }
    fn num_blocks(&self) -> u32 {
        256
    }
    fn block_size(&self) -> u32 {
        16
    }
    fn max_model_len(&self) -> u32 {
        512
    }
    fn max_batch_tokens(&self) -> u32 {
        256
    }
    fn max_seqs(&self) -> u32 {
        8
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn hidden_size(&self) -> usize {
        self.hidden
    }
    fn device_lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }
    fn prepare_images(
        &self,
        prompt: &[u32],
        images: &[VisionInput],
    ) -> Result<ImagePrompt, String> {
        assert!(prompt.len() <= 512);
        self.images
            .lock()
            .unwrap()
            .extend(images.iter().map(|i| i.grid));
        Ok(ImagePrompt {
            embeds: Vec::new(),
            positions: Vec::new(),
            delta: 0,
        })
    }
}

struct Fixture {
    addr: SocketAddr,
    script: Script,
    tokenizer: Tokenizer,
    gate: Arc<AtomicBool>,
    lost: Arc<AtomicBool>,
    images: Arc<Mutex<Vec<[u32; 3]>>>,
    /// Starts the server's graceful shutdown.
    shutdown: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    _runtime: tokio::runtime::Runtime,
}

#[derive(Default, Clone, Copy)]
struct Setup {
    max_pending: usize,
    delay: Duration,
    /// Qwen3.5-0.8B (vision tower config, image template) instead of Qwen3-1.7B.
    vision: bool,
    max_images: Option<usize>,
    /// `--reasoning-budget` and its message.
    reasoning_budget: Option<(usize, &'static str)>,
}

fn start(task: Task) -> Option<Fixture> {
    start_with(task, Setup::default())
}

fn start_with(task: Task, setup: Setup) -> Option<Fixture> {
    let id = if setup.vision {
        "Qwen/Qwen3.5-0.8B"
    } else {
        "Qwen/Qwen3-1.7B"
    };
    let dir = bellows_model::resolve(id).ok().or_else(|| missing(id))?;
    let tokenizer = Tokenizer::from_file(&dir.join("tokenizer.json")).ok()?;
    // <|im_end|>, then <|endoftext|>.
    let (eos, eot) = if setup.vision {
        (248_046, 248_044)
    } else {
        (EOS, 151_643)
    };
    let vision = if setup.vision {
        VisionConfig::from_dir(&dir).unwrap()
    } else {
        None
    };
    let images = Arc::<Mutex<Vec<[u32; 3]>>>::default();
    let template = ChatTemplate::from_model_dir(&dir).unwrap();
    let script: Script = Arc::default();
    let (gate, lost) = (Arc::<AtomicBool>::default(), Arc::<AtomicBool>::default());
    let model = Scripted {
        vocab: tokenizer.vocab_size().max(151_936),
        script: script.clone(),
        cache: Mutex::default(),
        hidden: if task == Task::Classify { 1 } else { 2 },
        gate: gate.clone(),
        delay: setup.delay,
        lost: lost.clone(),
        eos,
        images: images.clone(),
    };
    let engine = EngineHandle::spawn_with(
        Engine::new(model, [eos, eot]),
        HandleOptions {
            max_pending: setup.max_pending,
            ..HandleOptions::default()
        },
    );
    let options = ServerOptions {
        served_model_name: "qwen".into(),
        root: dir.display().to_string(),
        task,
        tool_parser: true,
        reasoning_parser: Some(false),
        max_model_len: 512,
        eos: vec![eos, eot],
        vision,
        max_images: setup.max_images,
        reasoning_budget: setup
            .reasoning_budget
            .and_then(|(n, message)| bellows_server::budget::Budget::new(n, message, &tokenizer)),
    };
    let server = Arc::new(Server::new(
        engine,
        Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap(),
        template,
        GenerationDefaults::from_model_dir(&dir),
        options,
    ));
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown, stop) = tokio::sync::oneshot::channel::<()>();
    runtime.spawn(bellows_server::serve_on(server, listener, async move {
        let _ = stop.await;
    }));
    Some(Fixture {
        addr,
        script,
        tokenizer,
        gate,
        lost,
        images,
        shutdown: Mutex::new(Some(shutdown)),
        _runtime: runtime,
    })
}

impl Fixture {
    fn say(&self, text: &str) {
        *self.script.lock().unwrap() = self.tokenizer.encode(text, false);
    }

    /// (status, body) of one request.
    fn call(&self, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
        let mut s = TcpStream::connect(self.addr).unwrap();
        let body = body.unwrap_or("");
        write!(
            s,
            "{method} {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).unwrap();
        let raw = String::from_utf8(raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        let status = head[9..12].parse().unwrap();
        let body = if head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            dechunk(rest)
        } else {
            rest.to_string()
        };
        (status, body)
    }

    fn json(&self, path: &str, body: &str) -> (u16, Value) {
        let (status, text) = self.call("POST", path, Some(body));
        (
            status,
            quench_serde::json::parse(&text).unwrap_or_else(|e| panic!("{e}: {text}")),
        )
    }

    /// The `data:` payloads of an SSE response.
    fn events(&self, path: &str, body: &str) -> Vec<String> {
        let (status, text) = self.call("POST", path, Some(body));
        assert_eq!(status, 200, "{text}");
        text.lines()
            .filter_map(|l| l.strip_prefix("data: ").or_else(|| l.strip_prefix("data:")))
            .map(String::from)
            .collect()
    }
}

fn dechunk(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((size, rest)) = s.split_once("\r\n") {
        let n = usize::from_str_radix(size.trim(), 16).unwrap();
        if n == 0 {
            break;
        }
        out.push_str(&rest[..n]);
        s = &rest[n + 2..];
    }
    out
}

fn s(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not a string: {v:?}"))
}

#[test]
fn info_endpoints() {
    let Some(f) = start(Task::Generate) else {
        return;
    };
    assert_eq!(f.call("GET", "/health", None).0, 200);
    let (status, models) = f.call("GET", "/v1/models", None);
    assert_eq!(status, 200);
    let models = quench_serde::json::parse(&models).unwrap();
    assert_eq!(s(&models["data"][0]["id"]), "qwen");
    assert_eq!(models["data"][0]["max_model_len"].as_u64(), Some(512));
    let (_, metrics) = f.call("GET", "/metrics", None);
    assert!(
        metrics.contains("vllm:num_requests_running{model_name=\"qwen\"} 0"),
        "{metrics}"
    );
    let (status, t) = f.json("/tokenize", r#"{"prompt": "hello world"}"#);
    assert_eq!(status, 200);
    let (_, d) = f.json(
        "/detokenize",
        &format!(
            "{{\"tokens\": {}}}",
            quench_serde::json::to_string(&t["tokens"])
        ),
    );
    assert_eq!(s(&d["prompt"]), "hello world");
    assert_eq!(f.call("GET", "/nope", None).0, 404);
}

#[test]
fn chat_completion_with_reasoning_and_usage() {
    let Some(f) = start(Task::Generate) else {
        return;
    };
    f.say("<think>\nadd them\n</think>\n\nIt is 4.");
    let (status, r) = f.json(
        "/v1/chat/completions",
        r#"{"model": "qwen", "messages": [{"role": "user", "content": "2+2?"}], "temperature": 0}"#,
    );
    assert_eq!(status, 200, "{r:?}");
    let choice = &r["choices"][0];
    assert_eq!(s(&choice["message"]["content"]), "It is 4.");
    assert_eq!(s(&choice["message"]["reasoning_content"]), "add them");
    assert_eq!(s(&choice["finish_reason"]), "stop");
    assert_eq!(s(&r["object"]), "chat.completion");
    let usage = &r["usage"];
    assert_eq!(
        usage["completion_tokens"].as_u64().unwrap() as usize,
        f.tokenizer
            .encode("<think>\nadd them\n</think>\n\nIt is 4.", false)
            .len()
            + 1
    );
    let prompt = f.tokenizer.encode(
        "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n",
        false,
    );
    assert_eq!(
        usage["prompt_tokens"].as_u64().unwrap() as usize,
        prompt.len()
    );

    // Length limit, stop strings, n > 1.
    f.say("one two three four five six");
    let (_, r) = f.json(
        "/v1/chat/completions",
        r#"{"messages": [{"role": "user", "content": "count"}], "max_tokens": 2}"#,
    );
    assert_eq!(s(&r["choices"][0]["finish_reason"]), "length");
    assert_eq!(r["usage"]["completion_tokens"].as_u64(), Some(2));
    let (_, r) = f.json(
        "/v1/chat/completions",
        r#"{"messages": [{"role": "user", "content": "count"}], "stop": [" four"], "n": 3}"#,
    );
    for i in 0..3 {
        assert_eq!(s(&r["choices"][i]["message"]["content"]), "one two three");
        assert_eq!(s(&r["choices"][i]["finish_reason"]), "stop");
    }
}

#[test]
fn tool_calls_are_parsed() {
    let Some(f) = start(Task::Generate) else {
        return;
    };
    f.say("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Kraków\"}}\n</tool_call>");
    let body = r#"{"messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]}"#;
    let (status, r) = f.json("/v1/chat/completions", body);
    assert_eq!(status, 200, "{r:?}");
    let choice = &r["choices"][0];
    assert_eq!(s(&choice["finish_reason"]), "tool_calls");
    assert!(choice["message"]["content"].is_null());
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(s(&call["function"]["name"]), "get_weather");
    let args = quench_serde::json::parse(s(&call["function"]["arguments"])).unwrap();
    assert_eq!(s(&args["city"]), "Kraków");

    // Streaming: content never shows the markup, the call arrives as one delta.
    let events = f.events(
        "/v1/chat/completions",
        &body.replace("\"messages\"", "\"stream\": true, \"messages\""),
    );
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| quench_serde::json::parse(e).unwrap())
        .collect();
    let content: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "");
    let call = chunks
        .iter()
        .find_map(|c| c["choices"][0]["delta"].get("tool_calls"))
        .unwrap();
    assert_eq!(s(&call[0]["function"]["name"]), "get_weather");
    assert_eq!(call[0]["index"].as_u64(), Some(0));
    assert_eq!(
        s(&chunks.last().unwrap()["choices"][0]["finish_reason"]),
        "tool_calls"
    );
    // Two calls of the same tool within a second still get different ids.
    let first_id = s(&r["choices"][0]["message"]["tool_calls"][0]["id"]);
    assert!(first_id.starts_with("chatcmpl-tool-"), "{first_id}");
    assert_ne!(first_id, s(&call[0]["id"]));
}

#[test]
fn streaming_chat_and_completions() {
    let Some(f) = start(Task::Generate) else {
        return;
    };
    f.say("Zażółć gęślą jaźń 🎉 done");
    let body = r#"{"messages": [{"role": "user", "content": "hi"}], "stream": true, "stream_options": {"include_usage": true},
        "chat_template_kwargs": {"enable_thinking": false}}"#;
    let events = f.events("/v1/chat/completions", body);
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| quench_serde::json::parse(e).unwrap())
        .collect();
    assert_eq!(s(&chunks[0]["choices"][0]["delta"]["role"]), "assistant");
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"].get(0)?["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "Zażółć gęślą jaźń 🎉 done");
    let usage = &chunks.last().unwrap()["usage"];
    assert!(usage["completion_tokens"].as_u64().unwrap() > 5);
    assert_eq!(
        s(&chunks[chunks.len() - 2]["choices"][0]["finish_reason"]),
        "stop"
    );

    f.say(" world!");
    let (status, r) = f.json(
        "/v1/completions",
        r#"{"model": "qwen", "prompt": "Hello", "max_tokens": 10}"#,
    );
    assert_eq!(status, 200, "{r:?}");
    assert_eq!(s(&r["choices"][0]["text"]), " world!");
    let events = f.events("/v1/completions", r#"{"prompt": "Hello", "stream": true}"#);
    let text: String = events
        .iter()
        .filter(|e| *e != "[DONE]")
        .filter_map(|e| {
            quench_serde::json::parse(e).ok()?["choices"][0]["text"]
                .as_str()
                .map(String::from)
        })
        .collect();
    assert_eq!(text, " world!");
}

#[test]
fn errors_look_like_openai() {
    let Some(f) = start(Task::Generate) else {
        return;
    };
    let (status, r) = f.json(
        "/v1/chat/completions",
        r#"{"model": "other", "messages": [{"role": "user", "content": "x"}]}"#,
    );
    assert_eq!(status, 404);
    assert!(s(&r["error"]["message"]).contains("does not exist"));
    let long = "word ".repeat(600);
    let (status, r) = f.json("/v1/completions", &format!("{{\"prompt\": \"{long}\"}}"));
    assert_eq!(status, 400);
    assert!(s(&r["error"]["message"]).contains("maximum context length"));
    assert_eq!(f.json("/v1/chat/completions", r#"{"messages": []}"#).0, 400);
    assert_eq!(
        f.json(
            "/v1/chat/completions",
            r#"{"messages": [{"role": "user", "content": "x"}], "logprobs": "yes"}"#
        )
        .0,
        400
    );
    assert_eq!(f.call("POST", "/v1/chat/completions", Some("{nope")).0, 400);
    assert_eq!(f.json("/v1/embeddings", r#"{"input": "x"}"#).0, 400);
}

#[test]
fn embeddings() {
    let Some(f) = start(Task::Embed) else { return };
    let (status, r) = f.json(
        "/v1/embeddings",
        r#"{"input": ["a", "bb"], "model": "qwen"}"#,
    );
    assert_eq!(status, 200, "{r:?}");
    for i in 0..2 {
        let v: Vec<f64> = r["data"][i]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert_eq!(v.len(), 2);
        assert!(
            (v[0] * v[0] + v[1] * v[1] - 1.0).abs() < 1e-5,
            "not normalised: {v:?}"
        );
        assert_eq!(r["data"][i]["index"].as_u64(), Some(i as u64));
    }
    let (_, r) = f.json(
        "/v1/embeddings",
        r#"{"input": "a", "encoding_format": "base64", "dimensions": 1}"#,
    );
    assert_eq!(s(&r["data"][0]["embedding"]), "AACAPw=="); // [1.0]
    assert_eq!(
        f.json(
            "/v1/chat/completions",
            r#"{"messages": [{"role": "user", "content": "x"}]}"#
        )
        .0,
        400
    );
}

#[test]
fn logprobs_chat_and_completions() {
    let Some(f) = start(Task::Generate) else {
        return;
    };
    f.say(" world!");
    let script = f.tokenizer.encode(" world!", false);
    // The scripted logits: 10 for the script token, 0 for the other 151935.
    let want = 10.0 - (10f64.exp() + 151_935.0).ln();
    let body = r#"{"messages": [{"role": "user", "content": "hi"}], "logprobs": true, "top_logprobs": 2,
        "chat_template_kwargs": {"enable_thinking": false}}"#;
    let (status, r) = f.json("/v1/chat/completions", body);
    assert_eq!(status, 200, "{r:?}");
    let content = r["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(content.len(), script.len() + 1, "{content:?}"); // + EOS
    assert_eq!(s(&content[0]["token"]), " world");
    assert!((content[0]["logprob"].as_f64().unwrap() - want).abs() < 1e-4);
    let top = content[0]["top_logprobs"].as_array().unwrap();
    assert_eq!(top.len(), 2);
    assert_eq!(s(&top[0]["token"]), " world");
    assert_eq!(s(&top[1]["token"]), "!"); // a 0 logit: ties go to the lowest id
    assert_eq!(
        content[0]["bytes"].as_array().unwrap().len(),
        " world".len()
    );
    // Plain logprobs: no alternatives.
    let (_, r) = f.json(
        "/v1/chat/completions",
        &body.replace(r#""top_logprobs": 2,"#, ""),
    );
    assert_eq!(
        r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    // Without logprobs the field is null.
    let (_, r) = f.json(
        "/v1/chat/completions",
        &body.replace(r#""logprobs": true, "top_logprobs": 2,"#, ""),
    );
    assert!(r["choices"][0]["logprobs"].is_null());

    // Completions: the legacy shape, offsets into the generated text.
    let (status, r) = f.json(
        "/v1/completions",
        r#"{"prompt": "Hello", "logprobs": 1, "max_tokens": 2}"#,
    );
    assert_eq!(status, 200, "{r:?}");
    let lp = &r["choices"][0]["logprobs"];
    assert_eq!(s(&lp["tokens"][0]), " world");
    assert_eq!(s(&lp["tokens"][1]), "!");
    assert_eq!(lp["text_offset"][1].as_u64(), Some(6));
    assert!((lp["top_logprobs"][0][" world"].as_f64().unwrap() - want).abs() < 1e-4);

    // Streaming: every token's logprob arrives exactly once.
    let events = f.events(
        "/v1/chat/completions",
        &body.replace("\"messages\"", "\"stream\": true, \"messages\""),
    );
    let streamed: Vec<String> = events
        .iter()
        .filter(|e| *e != "[DONE]")
        .filter_map(|e| {
            let v = quench_serde::json::parse(e).ok()?;
            let list = v["choices"][0]["logprobs"]["content"].as_array()?.clone();
            Some(
                list.iter()
                    .map(|t| s(&t["token"]).to_string())
                    .collect::<Vec<_>>(),
            )
        })
        .flatten()
        .collect();
    assert_eq!(streamed.len(), script.len() + 1, "{streamed:?}");
    assert_eq!(streamed[0], " world");

    // Too many alternatives, and top_logprobs without logprobs, are refused.
    let (status, _) = f.json(
        "/v1/chat/completions",
        &body.replace("\"top_logprobs\": 2", "\"top_logprobs\": 21"),
    );
    assert_eq!(status, 400);
    let (status, _) = f.json(
        "/v1/chat/completions",
        &body.replace("\"logprobs\": true", "\"logprobs\": false"),
    );
    assert_eq!(status, 400);
}

#[test]
fn continue_final_message_and_echo() {
    let Some(f) = start(Task::Generate) else {
        return;
    };
    // The scripted model continues "Once upon" with " a time." when the prompt ends with it.
    f.say("Once upon a time.");
    let body = r#"{"messages": [{"role": "user", "content": "story"}, {"role": "assistant", "content": "Once upon"}],
        "continue_final_message": true, "add_generation_prompt": false}"#;
    let (status, r) = f.json("/v1/chat/completions", body);
    assert_eq!(status, 200, "{r:?}");
    assert_eq!(s(&r["choices"][0]["message"]["content"]), " a time.");
    // (The script only continues if the prompt ends with "Once upon": no <|im_end|> after it.)
    let (status, _) = f.json(
        "/v1/chat/completions",
        &body.replace(
            r#", "add_generation_prompt": false"#,
            r#", "add_generation_prompt": true"#,
        ),
    );
    assert_eq!(status, 400);

    f.say(" world!");
    let (status, r) = f.json("/v1/completions", r#"{"prompt": "Hello", "echo": true}"#);
    assert_eq!(status, 200, "{r:?}");
    assert_eq!(s(&r["choices"][0]["text"]), "Hello world!");
    let events = f.events(
        "/v1/completions",
        r#"{"prompt": "Hello", "echo": true, "stream": true}"#,
    );
    let text: String = events
        .iter()
        .filter(|e| *e != "[DONE]")
        .filter_map(|e| {
            quench_serde::json::parse(e).ok()?["choices"][0]["text"]
                .as_str()
                .map(String::from)
        })
        .collect();
    assert_eq!(text, "Hello world!");
}

#[test]
fn structured_output_and_forced_tool_calls() {
    let Some(f) = start(Task::Generate) else {
        return;
    };
    let user = r#""messages": [{"role": "user", "content": "go"}], "chat_template_kwargs": {"enable_thinking": false}"#;
    let schema = r#"{"type": "object", "properties": {"kind": {"type": "string", "enum": ["factual", "chitchat"]},
        "queries": {"type": "array", "items": {"type": "string"}, "maxItems": 2}}, "required": ["kind", "queries"],
        "additionalProperties": false}"#;

    // Output that already fits is left alone.
    f.say(r#"{"kind": "factual", "queries": ["a b"]}"#);
    let body = format!(
        r#"{{{user}, "response_format": {{"type": "json_schema", "json_schema": {{"name": "plan", "strict": true, "schema": {schema}}}}}}}"#
    );
    let (status, r) = f.json("/v1/chat/completions", &body);
    assert_eq!(status, 200, "{r:?}");
    assert_eq!(
        s(&r["choices"][0]["message"]["content"]),
        r#"{"kind": "factual", "queries": ["a b"]}"#
    );

    // Output that does not fit is steered: the script wants prose, the grammar wants JSON.
    f.say("Sure, here it is.");
    let (_, r) = f.json(
        "/v1/chat/completions",
        &body.replace("}}}}", "}}}, \"max_tokens\": 60}"),
    );
    let text = s(&r["choices"][0]["message"]["content"]);
    assert!(text.starts_with('{'), "{text}");

    // guided_choice: one of the choices exactly.
    f.say("maybe");
    let (_, r) = f.json(
        "/v1/chat/completions",
        &format!(r#"{{{user}, "guided_choice": ["yes", "no"]}}"#),
    );
    let text = s(&r["choices"][0]["message"]["content"]);
    assert!(text == "yes" || text == "no", "{text}");
    assert_eq!(s(&r["choices"][0]["finish_reason"]), "stop");

    // A named tool choice: the output is the arguments.
    let tools = r#""tools": [{"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
        {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}]"#;
    f.say(r#"{"city": "Gdańsk"}"#);
    let named = format!(
        r#"{{{user}, {tools}, "tool_choice": {{"type": "function", "function": {{"name": "get_weather"}}}}}}"#
    );
    let (status, r) = f.json("/v1/chat/completions", &named);
    assert_eq!(status, 200, "{r:?}");
    let call = &r["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(s(&call["function"]["name"]), "get_weather");
    assert_eq!(
        s(&quench_serde::json::parse(s(&call["function"]["arguments"])).unwrap()["city"]),
        "Gdańsk"
    );
    assert!(r["choices"][0]["message"]["content"].is_null());
    assert_eq!(s(&r["choices"][0]["finish_reason"]), "stop");
    // ... and streamed: no content, one tool_calls delta.
    let events = f.events(
        "/v1/chat/completions",
        &named.replace("\"tools\"", "\"stream\": true, \"tools\""),
    );
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| quench_serde::json::parse(e).unwrap())
        .collect();
    let content: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "");
    let call = chunks
        .iter()
        .find_map(|c| c["choices"][0]["delta"].get("tool_calls"))
        .unwrap();
    assert_eq!(s(&call[0]["function"]["name"]), "get_weather");

    // "required": a list of calls.
    f.say(r#"[{"name": "get_time", "parameters": {}}]"#);
    let (status, r) = f.json(
        "/v1/chat/completions",
        &format!(r#"{{{user}, {tools}, "tool_choice": "required"}}"#),
    );
    assert_eq!(status, 200, "{r:?}");
    assert_eq!(
        s(&r["choices"][0]["message"]["tool_calls"][0]["function"]["name"]),
        "get_time"
    );
    assert_eq!(
        s(&r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]),
        "{}"
    );
    assert_eq!(s(&r["choices"][0]["finish_reason"]), "tool_calls");

    // What cannot be enforced is refused.
    let (status, r) = f.json(
        "/v1/chat/completions",
        &format!(r#"{{{user}, "guided_json": {{"type": "string", "pattern": "a+"}}}}"#),
    );
    assert_eq!(status, 400);
    assert!(s(&r["error"]["message"]).contains("pattern"));
    let (status, _) = f.json("/v1/chat/completions", &format!(r#"{{{user}, {tools}, "tool_choice": {{"type": "function", "function": {{"name": "nope"}}}}}}"#));
    assert_eq!(status, 400);
}

#[test]
fn rerank_and_score() {
    let Some(f) = start(Task::Classify) else {
        return;
    };
    let docs = ["a cat", "the dog barks", "x", "Kraków"];
    let want: Vec<f64> = docs
        .iter()
        .map(|d| {
            let sum: u64 = f
                .tokenizer
                .encode_pair("pets?", d)
                .iter()
                .map(|&t| u64::from(t))
                .sum();
            1.0 / (1.0 + (-f64::from(pair_logit(sum))).exp())
        })
        .collect();
    let (status, r) = f.json(
        "/rerank",
        &format!(
            r#"{{"query": "pets?", "documents": {}, "top_n": 3}}"#,
            quench_serde::json::to_string(&Value::from(
                docs.iter().map(|d| Value::from(*d)).collect::<Vec<_>>()
            ))
        ),
    );
    assert_eq!(status, 200, "{r:?}");
    let results = r["results"].as_array().unwrap();
    assert_eq!(results.len(), 3, "top_n");
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by(|&a, &b| want[b].total_cmp(&want[a]).then(a.cmp(&b)));
    for (k, res) in results.iter().enumerate() {
        let i = res["index"].as_u64().unwrap() as usize;
        assert_eq!(i, order[k]);
        assert!((res["relevance_score"].as_f64().unwrap() - want[i]).abs() < 1e-6);
        assert_eq!(s(&res["document"]["text"]), docs[i]);
    }
    let (status, sc) = f.json("/score", r#"{"text_1": "pets?", "text_2": ["a cat", "x"]}"#);
    assert_eq!(status, 200, "{sc:?}");
    let data = sc["data"].as_array().unwrap();
    assert!(
        (data[0]["score"].as_f64().unwrap() - want[0]).abs() < 1e-6
            && (data[1]["score"].as_f64().unwrap() - want[2]).abs() < 1e-6
    );
    let (status, e) = f.json(
        "/score",
        r#"{"text_1": ["a", "b"], "text_2": ["a", "b", "c"]}"#,
    );
    assert_eq!(status, 400, "{e:?}");
    // A generation route on a classifier, and scoring is counted in the metrics.
    assert_eq!(f.json("/v1/completions", r#"{"prompt": "hi"}"#).0, 400);
    let (_, metrics) = f.call("GET", "/metrics", None);
    assert!(
        metrics
            .contains("vllm:request_success_total{model_name=\"qwen\",finished_reason=\"stop\"} 6"),
        "{metrics}"
    );
}

#[test]
fn busy_and_lost_device_give_503() {
    let Some(f) = start_with(
        Task::Generate,
        Setup {
            max_pending: 2,
            ..Setup::default()
        },
    ) else {
        return;
    };
    f.say("ok");
    f.gate.store(true, Ordering::Relaxed);
    let addr = f.addr;
    let held: Vec<_> = (0..2)
        .map(|_| {
            std::thread::spawn(move || {
                let mut s = TcpStream::connect(addr).unwrap();
                let body = r#"{"prompt": "a", "max_tokens": 2}"#;
                write!(s, "POST /v1/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{body}", body.len()).unwrap();
                let mut out = String::new();
                s.read_to_string(&mut out).unwrap();
                out
            })
        })
        .collect();
    // Wait until both are pending.
    for _ in 0..500 {
        let (_, m) = f.call("GET", "/metrics", None);
        if m.contains("vllm:num_requests_running{model_name=\"qwen\"} 1")
            || m.contains("vllm:num_requests_waiting{model_name=\"qwen\"} 1")
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(50));
    let (status, e) = f.json("/v1/completions", r#"{"prompt": "a", "max_tokens": 2}"#);
    assert_eq!(status, 503, "{e:?}");
    assert!(
        s(&e["error"]["message"]).contains("the server is busy (2 requests pending)"),
        "{e:?}"
    );
    assert_eq!(s(&e["error"]["type"]), "ServiceUnavailableError");
    f.gate.store(false, Ordering::Relaxed);
    for h in held {
        assert!(h.join().unwrap().starts_with("HTTP/1.1 200"));
    }

    // A lost device: the request in flight and every later one get 503.
    f.lost.store(true, Ordering::Relaxed);
    let (status, e) = f.json("/v1/completions", r#"{"prompt": "a", "max_tokens": 2}"#);
    assert_eq!(status, 503, "{e:?}");
    // The sequence in the failing batch gets the forward error (503 as the device is lost).
    assert!(
        s(&e["error"]["message"]).contains("simulated device loss"),
        "{e:?}"
    );
    let (status, e) = f.json(
        "/v1/chat/completions",
        r#"{"messages": [{"role": "user", "content": "hi"}]}"#,
    );
    assert_eq!(status, 503, "{e:?}");
    assert_eq!(
        f.call("GET", "/health", None).0,
        503,
        "/health reports the stop"
    );
}

#[test]
fn a_client_that_goes_away_stops_its_stream() {
    let Some(f) = start_with(
        Task::Generate,
        Setup {
            delay: Duration::from_millis(3),
            ..Setup::default()
        },
    ) else {
        return;
    };
    f.say(&"word ".repeat(150));
    let mut sock = TcpStream::connect(f.addr).unwrap();
    let body = r#"{"prompt": "go", "max_tokens": 400, "stream": true}"#;
    write!(
        sock,
        "POST /v1/completions HTTP/1.1\r\nhost: x\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut first = [0u8; 512];
    let n = sock.read(&mut first).unwrap();
    assert!(String::from_utf8_lossy(&first[..n]).starts_with("HTTP/1.1 200"));
    drop(sock);
    let generated = |m: &str| -> f64 {
        m.lines()
            .find(|l| l.starts_with("vllm:generation_tokens_total"))
            .and_then(|l| l.rsplit(' ').next())
            .unwrap()
            .parse()
            .unwrap()
    };
    let mut stopped = false;
    for _ in 0..400 {
        let (_, m) = f.call("GET", "/metrics", None);
        if m.contains("vllm:num_requests_running{model_name=\"qwen\"} 0")
            && m.contains("vllm:num_requests_waiting{model_name=\"qwen\"} 0")
        {
            let full = f.tokenizer.encode(&"word ".repeat(150), false).len() as f64;
            assert!(
                generated(&m) < full / 2.0,
                "the sequence was cut short: {} of {full} tokens",
                generated(&m)
            );
            stopped = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(stopped, "the sequence kept running after the client left");
}

#[test]
fn shutdown_lets_a_running_stream_finish() {
    let Some(f) = start_with(
        Task::Generate,
        Setup {
            delay: Duration::from_millis(3),
            ..Setup::default()
        },
    ) else {
        return;
    };
    f.say(&"word ".repeat(60));
    let mut sock = TcpStream::connect(f.addr).unwrap();
    let body = r#"{"prompt": "go", "max_tokens": 200, "stream": true}"#;
    write!(sock, "POST /v1/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut first = [0u8; 256];
    let n = sock.read(&mut first).unwrap();
    assert!(String::from_utf8_lossy(&first[..n]).starts_with("HTTP/1.1 200"));
    let _ = f.shutdown.lock().unwrap().take().unwrap().send(());
    let mut rest = Vec::new();
    sock.read_to_end(&mut rest).unwrap();
    let text = String::from_utf8_lossy(&rest);
    assert!(
        text.contains("data: [DONE]"),
        "the stream was cut at shutdown: {text}"
    );
    // New connections are no longer served.
    std::thread::sleep(Duration::from_millis(50));
    let refused = TcpStream::connect(f.addr).map_or(true, |mut s| {
        let _ = write!(
            s,
            "GET /health HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n"
        );
        let mut out = String::new();
        s.read_to_string(&mut out).map_or(true, |_| out.is_empty())
    });
    assert!(refused, "a new request was served after shutdown");
}

/// Standard base64 (for `data:` URLs).
fn base64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            out.push(if i <= c.len() {
                char::from(A[(n >> (18 - 6 * i) & 63) as usize])
            } else {
                '='
            });
        }
    }
    out
}

/// A chat with `images` copies of a 64 x 48 PNG and a question.
fn image_chat(images: usize, url: &str) -> String {
    let part = format!(r#"{{"type": "image_url", "image_url": {{"url": "{url}"}}}}"#);
    let parts = vec![part; images].join(", ");
    format!(
        r#"{{"model": "qwen", "max_tokens": 16, "temperature": 0, "messages": [{{"role": "user", "content": [{parts}, {{"type": "text", "text": "What is this?"}}]}}]}}"#
    )
}

/// Images end to end: a `data:` URL PNG is decoded and preprocessed, the template's
/// placeholder is expanded to the image's token count, and the engine hands the model the
/// image (its grid as `preprocess` gives it); refusals: a non-`data:` URL, more images than
/// `--limit-mm-per-prompt`, an image for a text-only model.
#[test]
fn images_reach_the_model() {
    let Some(f) = start_with(
        Task::Generate,
        Setup {
            vision: true,
            max_images: Some(1),
            ..Setup::default()
        },
    ) else {
        return;
    };
    let (w, h) = (64u32, 48u32);
    let rgba: Vec<u8> = (0..w * h)
        .flat_map(|i| [(i % 256) as u8, 40, 200, 255])
        .collect();
    let url = format!(
        "data:image/png;base64,{}",
        base64(&quench_image::encode_png(w, h, &rgba))
    );
    let dir = bellows_model::resolve("Qwen/Qwen3.5-0.8B").unwrap();
    let vision = VisionConfig::from_dir(&dir).unwrap().unwrap();
    let want = bellows_model::vision::preprocess(&rgba, w, h, &vision).unwrap();

    f.say("A gradient.");
    let (status, v) = f.json("/v1/chat/completions", &image_chat(1, &url));
    assert_eq!(status, 200, "{v:?}");
    assert_eq!(
        v["choices"][0]["message"]["content"].as_str(),
        Some("A gradient.")
    );
    assert_eq!(*f.images.lock().unwrap(), [want.grid]);
    let text_only = r#"{"model": "qwen", "max_tokens": 16, "temperature": 0, "messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}]}]}"#;
    let (status, t) = f.json("/v1/chat/completions", text_only);
    assert_eq!(status, 200, "{t:?}");
    let tokens = |v: &Value| v["usage"]["prompt_tokens"].as_u64().unwrap();
    // The image adds its vision start/end markers and `tokens(merge)` pads.
    assert_eq!(
        tokens(&v) - tokens(&t),
        want.tokens(vision.merge) as u64 + 2
    );

    let error = |body: &str| {
        let (status, v) = f.json("/v1/chat/completions", body);
        assert_eq!(status, 400, "{v:?}");
        v["error"]["message"].as_str().unwrap().to_string()
    };
    assert!(error(&image_chat(1, "https://example.com/a.png")).contains("only data: URLs"));
    assert!(error(&image_chat(2, &url)).contains("At most 1 image(s)"));
    assert_eq!(
        f.images.lock().unwrap().len(),
        1,
        "refused requests reach no model"
    );

    let Some(text) = start(Task::Generate) else {
        return;
    };
    let (status, v) = text.json("/v1/chat/completions", &image_chat(1, &url));
    assert_eq!(status, 400);
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("text-only model")
    );
}

/// `--reasoning-budget`: after the budget the block is closed for the model, with the message.
#[test]
fn reasoning_is_cut_at_the_budget() {
    let script = "alpha beta gamma delta epsilon</think>\n\nThe answer.";
    let body = r#"{"messages": [{"role": "user", "content": "think"}], "max_tokens": 64, "temperature": 0, "chat_template_kwargs": {"enable_thinking": true}}"#;
    let reasoning = |budget| {
        let setup = Setup {
            vision: true,
            reasoning_budget: budget,
            ..Setup::default()
        };
        let f = start_with(Task::Generate, setup)?;
        f.say(script);
        let (status, r) = f.json("/v1/chat/completions", body);
        assert_eq!(status, 200, "{r:?}");
        let m = &r["choices"][0]["message"];
        // An empty block comes back as no reasoning at all.
        let reasoning = m["reasoning_content"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        Some((reasoning, s(&m["content"]).to_string()))
    };
    // Qwen3.5's template opens the block in the prompt: the output starts inside it.
    let Some((free, answer)) = reasoning(None) else {
        return;
    };
    assert_eq!(free.trim(), "alpha beta gamma delta epsilon");
    assert_eq!(answer.trim(), "The answer.");
    let (cut, _) = reasoning(Some((3, "Enough thinking."))).unwrap();
    assert_eq!(cut.trim(), "alpha beta gamma\nEnough thinking.");
    let (none, _) = reasoning(Some((0, ""))).unwrap();
    assert_eq!(none.trim(), "");
}
