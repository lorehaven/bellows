//! `bellows`: the command line.
//!
//! * `bellows serve MODEL [vLLM flags]`: the OpenAI-compatible server. The flags forge passes to
//!   `vllm serve` are accepted with the same meaning; the ones bellows cannot honour fail loudly
//!   (`--quantization`, `--tensor-parallel-size` > 1) and the ones that do not apply are accepted
//!   and ignored (`--trust-remote-code`, ...).
//! * `bellows embed`, `bellows generate`: one-off runs through the same engine.
//! * `bellows devices`: Vulkan devices (and the CPU).
//!
//! `--device cpu` runs the model on the CPU ([`CpuModel`], [`CpuEncoder`]) instead of a GPU.

use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, mpsc};
use std::time::Instant;

use bellows_chat::detok::Detokenizer;
use bellows_chat::template::ChatTemplate;
use bellows_core::ops;
use bellows_engine::{
    Engine, EngineHandle, Event, HandleOptions, Model, Request, RequestKind, SamplingParams,
};
use bellows_model::config::ModelConfig;
use bellows_model::cpu::{CpuEncoder, CpuModel, CpuOptions};
use bellows_model::dense::{DenseModel, KvFormat, ModelOptions};
use bellows_server::budget::Budget;
use bellows_server::{GenerationDefaults, Server, ServerOptions, Task};
use bellows_tokenizer::Tokenizer;
use bellows_vk::{Context, ContextOptions, Priority};
use quench_args::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(name = "bellows", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
#[allow(clippy::large_enum_variant)] // parsed once at startup
enum Cmd {
    /// List Vulkan devices
    Devices,
    /// Serve a model over the `OpenAI` API (vLLM-compatible flags)
    Serve(ServeArgs),
    /// Embed texts (last-token pooling, L2-normalised), as JSON lines
    Embed {
        /// Model directory or Hub id in the HF cache
        model: String,
        /// Prefix for every text (e.g. the Qwen3-Embedding query instruction)
        #[arg(long, default_value = "")]
        prefix: String,
        #[arg(long, default_value_t = 2048)]
        max_model_len: u32,
        /// Vulkan device index (see `bellows devices`)
        #[arg(long)]
        device: Option<String>,
        texts: Vec<String>,
    },
    /// Measure prefill and decode throughput (and, with --profile, GPU time per kernel)
    Bench {
        /// Model directory or Hub id in the HF cache
        model: String,
        /// Prompt tokens per request in the prefill measurement
        #[arg(long, default_value_t = 512)]
        prompt_len: usize,
        /// Tokens generated per request in the decode measurement
        #[arg(long = "gen", default_value_t = 128)]
        gen_len: usize,
        /// Prompt tokens per request in the decode measurement (its prefill time is subtracted)
        #[arg(long, default_value_t = 16)]
        context: usize,
        /// Concurrent requests, comma separated
        #[arg(long, default_value = "1,8,32")]
        batch: String,
        #[arg(long, default_value_t = 2048)]
        max_batch_tokens: u32,
        #[arg(long, default_value_t = 4096)]
        max_model_len: u32,
        #[arg(long, default_value_t = 0.8)]
        gpu_memory_utilization: f32,
        /// KV cache element type: auto (f16) or fp8
        #[arg(long)]
        kv_cache_dtype: Option<String>,
        /// Print GPU time per kernel for each decode run
        #[arg(long)]
        profile: bool,
        #[arg(long)]
        device: Option<String>,
    },
    /// Generate from a prompt (`--chat` wraps it in the model's chat template)
    Generate {
        /// Model directory or Hub id in the HF cache
        model: String,
        prompt: String,
        #[arg(long)]
        chat: bool,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        /// Default: the model's `generation_config.json`
        #[arg(long)]
        temperature: Option<f32>,
        #[arg(long)]
        top_p: Option<f32>,
        #[arg(long)]
        top_k: Option<usize>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value_t = 4096)]
        max_model_len: u32,
        /// KV cache element type: auto (f16) or fp8
        #[arg(long)]
        kv_cache_dtype: Option<String>,
        #[arg(long)]
        device: Option<String>,
    },
}

/// `vllm serve` flags. Defaults follow vLLM.
// Some flags are only parsed, so that vLLM command lines run unchanged.
#[allow(dead_code, clippy::struct_excessive_bools)] // vLLM's on/off flags
#[derive(quench_args::Args, Debug)]
struct ServeArgs {
    /// Model directory or Hub id in the HF cache
    model_tag: Option<String>,
    /// Same as the positional model
    #[arg(long)]
    model: Option<String>,
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Name in the API (default: the model as given)
    #[arg(long)]
    served_model_name: Option<String>,
    /// Longest prompt + output (default: the model's `max_position_embeddings`)
    #[arg(long)]
    max_model_len: Option<u32>,
    #[arg(long, default_value_t = 0.9)]
    gpu_memory_utilization: f32,
    /// GiB of device memory always left free for other processes (the desktop, other models),
    /// measured against what the driver reports they hold
    #[arg(long, default_value_t = 1.0)]
    gpu_memory_reserve: f32,
    /// GPU scheduling priority against other programs: low (the desktop goes first), medium,
    /// high (needs privileges; falls back to the default)
    #[arg(long, default_value = "low")]
    gpu_priority: String,
    /// Seconds one GPU submission may take before the GPU counts as hung and the server exits
    #[arg(long, default_value_t = 60)]
    gpu_timeout: u64,
    /// Most requests queued or running at once; more get 503 (0: no limit)
    #[arg(long, default_value_t = 1024)]
    max_pending_requests: usize,
    #[arg(long, default_value_t = 256)]
    max_num_seqs: u32,
    #[arg(long, default_value_t = 2048)]
    max_num_batched_tokens: u32,
    #[arg(long, default_value_t = 16)]
    block_size: u32,
    /// Exact number of KV blocks (instead of deriving it from --gpu-memory-utilization)
    #[arg(long)]
    num_gpu_blocks_override: Option<u32>,
    /// auto, bfloat16 (weights stay bf16, compute is f32)
    #[arg(long, default_value = "auto")]
    dtype: String,
    /// Not supported yet (M2): refused when given
    #[arg(long)]
    quantization: Option<String>,
    #[arg(long, default_value_t = 1)]
    tensor_parallel_size: u32,
    /// generate, embed (vLLM's older flag)
    #[arg(long)]
    task: Option<String>,
    /// generate, pooling, auto
    #[arg(long)]
    runner: Option<String>,
    /// embed (with --runner pooling)
    #[arg(long)]
    convert: Option<String>,
    #[arg(long)]
    enable_auto_tool_choice: bool,
    /// hermes, `qwen3_coder`, `qwen3_xml` (one parser reads both forms in `<tool_call>` blocks)
    #[arg(long)]
    tool_call_parser: Option<String>,
    /// qwen3, `deepseek_r1`: `<think>` goes to `reasoning_content`
    #[arg(long)]
    reasoning_parser: Option<String>,
    /// Tokens of reasoning before `</think>` is written for the model (llama-server's flag): -1 no limit, 0 none
    #[arg(long)]
    reasoning_budget: Option<i64>,
    /// Written before `</think>` when the reasoning budget runs out (default: nothing)
    #[arg(long)]
    reasoning_budget_message: Option<String>,
    /// Vulkan device index, vLLM's `auto`/`cuda`/`rocm`/`gpu` for the default GPU, or `cpu`
    #[arg(long)]
    device: Option<String>,
    /// Threads with `--device cpu` (default: the count in `VLLM_CPU_OMP_THREADS_BIND`, else one
    /// per physical core)
    #[arg(long)]
    cpu_threads: Option<usize>,
    /// GiB of RAM for the KV cache with `--device cpu` (default: `VLLM_CPU_KVCACHE_SPACE`, else 4)
    #[arg(long)]
    cpu_kv_cache_space: Option<f32>,
    /// `auto` reads `generation_config.json` for sampling defaults; `vllm` ignores it
    #[arg(long, default_value = "auto")]
    generation_config: String,
    /// Images per prompt: `{"image": N}` or `image=N`; 0 skips loading the vision encoder
    #[arg(long)]
    limit_mm_per_prompt: Option<String>,
    /// Speculative decoding, vLLM's JSON: `{"method": "ngram", "num_speculative_tokens": 4,
    /// "prompt_lookup_max": 4, "prompt_lookup_min": 2}` (prompt lookup) or `{"method": "mtp"}`
    /// (the model's MTP head, 3 drafts, after prompt lookup; also `draft_p_min`,
    /// `num_lookup_tokens`), and `max_draft_seqs` (sequences per pass that draft)
    #[arg(long)]
    speculative_config: Option<String>,
    /// Reuse the KV blocks of shared prompt prefixes (on by default, as in vLLM)
    #[arg(long)]
    enable_prefix_caching: bool,
    /// Turn the prefix cache off
    #[arg(long)]
    no_enable_prefix_caching: bool,
    /// Accepted for compatibility (no remote code is ever run)
    #[arg(long)]
    trust_remote_code: bool,
    #[arg(long)]
    disable_log_requests: bool,
    #[arg(long)]
    enforce_eager: bool,
    #[arg(long)]
    kv_cache_dtype: Option<String>,
    #[arg(long)]
    swap_space: Option<String>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bellows: {e}");
            ExitCode::FAILURE
        }
    }
}

type BoxError = Box<dyn std::error::Error>;

/// `--device`: a Vulkan index, or a vLLM backend name meaning "the default GPU" (`cpu` is
/// [`Target::Cpu`], handled before this).
fn device(spec: Option<&str>) -> Result<Option<usize>, BoxError> {
    match spec {
        None | Some("auto" | "cuda" | "rocm" | "gpu" | "vulkan") => Ok(None),
        Some(n) => Ok(Some(n.parse().map_err(|_| {
            format!("--device {n}: expected a device index, a GPU backend or cpu")
        })?)),
    }
}

fn is_cpu(spec: Option<&str>) -> bool {
    spec.is_some_and(|d| d.eq_ignore_ascii_case("cpu"))
}

/// Where a model runs.
#[derive(Clone, Copy)]
enum Target {
    Gpu(ContextOptions),
    Cpu(CpuOptions),
}

/// Threads in a `VLLM_CPU_OMP_THREADS_BIND` list (`0-15`, `0-7,16-23`, `0,2,4`); None for
/// `auto`, `all`, `nobind` or anything unreadable.
fn bind_count(list: &str) -> Option<usize> {
    let mut n = 0;
    for part in list
        .split(['|', ','])
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        n += if let Some((a, b)) = part.split_once('-') {
            b.trim()
                .parse::<usize>()
                .ok()?
                .checked_sub(a.trim().parse::<usize>().ok()?)?
                + 1
        } else {
            part.parse::<usize>().ok()?;
            1
        };
    }
    (n > 0).then_some(n)
}

/// CPU options from the flags, else vLLM's CPU environment, else the defaults.
fn cpu_options(threads: Option<usize>, kv_gib: Option<f32>) -> Result<CpuOptions, BoxError> {
    let env = |k: &str| {
        std::env::var(k)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let threads = threads
        .or_else(|| env("VLLM_CPU_OMP_THREADS_BIND").and_then(|l| bind_count(&l)))
        .unwrap_or_else(bellows_model::cpu::default_threads);
    if threads == 0 {
        return Err("--cpu-threads must be at least 1".into());
    }
    let gib = match kv_gib {
        Some(g) => g,
        None => match env("VLLM_CPU_KVCACHE_SPACE") {
            Some(v) => v
                .parse()
                .map_err(|_| format!("VLLM_CPU_KVCACHE_SPACE={v}: expected GiB"))?,
            None => 4.0,
        },
    };
    if !(gib > 0.0 && gib.is_finite()) {
        return Err("the CPU KV cache needs a positive number of GiB".into());
    }
    Ok(CpuOptions {
        threads,
        kv_bytes: (f64::from(gib) * f64::from(1u32 << 30)) as u64,
    })
}

/// A decoder on the GPU or the CPU.
#[allow(clippy::large_enum_variant)] // one per process, moved into the engine once
enum AnyModel {
    Gpu(DenseModel),
    Cpu(CpuModel),
}

impl AnyModel {
    fn config(&self) -> &ModelConfig {
        match self {
            Self::Gpu(m) => &m.config,
            Self::Cpu(m) => &m.config,
        }
    }
}

/// Runs `$body` with `$m` bound to the model, whichever kind it is.
macro_rules! with_model {
    ($model:expr, $m:ident => $body:expr) => {
        match $model {
            AnyModel::Gpu($m) => $body,
            AnyModel::Cpu($m) => $body,
        }
    };
}

struct Loaded {
    /// The GPU context (None on the CPU).
    ctx: Option<Context>,
    dir: PathBuf,
    model: AnyModel,
    tokenizer: Tokenizer,
    eos: Vec<u32>,
    defaults: GenerationDefaults,
}

/// Device options of the bench and one-shot commands: the defaults on the given device.
fn plain_device(spec: Option<&str>) -> Result<Target, BoxError> {
    if is_cpu(spec) {
        return Ok(Target::Cpu(cpu_options(None, None)?));
    }
    Ok(Target::Gpu(ContextOptions {
        device: device(spec)?,
        ..ContextOptions::default()
    }))
}

/// Device options of `serve`.
fn serve_device(a: &ServeArgs) -> Result<Target, BoxError> {
    if is_cpu(a.device.as_deref()) {
        return Ok(Target::Cpu(cpu_options(
            a.cpu_threads,
            a.cpu_kv_cache_space,
        )?));
    }
    let priority = match a.gpu_priority.as_str() {
        "low" => Priority::Low,
        "medium" | "default" => Priority::Medium,
        "high" => Priority::High,
        p => return Err(format!("--gpu-priority {p}: expected low, medium or high").into()),
    };
    if a.gpu_timeout == 0 {
        return Err("--gpu-timeout must be at least 1 second".into());
    }
    Ok(Target::Gpu(ContextOptions {
        device: device(a.device.as_deref())?,
        priority,
        timeout: std::time::Duration::from_secs(a.gpu_timeout),
        queue: bellows_vk::QueueKind::Compute,
    }))
}

/// Engine thread options of `serve`: the request cap, and exit (for a restart) when the GPU
/// hangs or is lost, since nothing on the device works afterwards.
fn serve_handle(a: &ServeArgs) -> HandleOptions {
    HandleOptions {
        max_pending: a.max_pending_requests,
        on_fatal: Some(Box::new(|why| {
            eprintln!("bellows: exiting: {why}");
            std::process::exit(70);
        })),
    }
}

fn reserve_bytes(a: &ServeArgs) -> Result<u64, BoxError> {
    if !(a.gpu_memory_reserve >= 0.0 && a.gpu_memory_reserve.is_finite()) {
        return Err("--gpu-memory-reserve must be a non-negative number of GiB".into());
    }
    Ok((f64::from(a.gpu_memory_reserve) * f64::from(1u32 << 30)) as u64)
}

/// The tokenizer of a model directory (`tokenizer.json`) or GGUF file (its metadata).
fn load_tokenizer(path: &std::path::Path) -> Result<Tokenizer, BoxError> {
    if bellows_model::gguf_model::is_gguf(path) {
        return Ok(bellows_model::gguf_model::tokenizer(
            &bellows_model::gguf::Gguf::open(path)?,
        )?);
    }
    Ok(Tokenizer::from_file(&path.join("tokenizer.json"))?)
}

/// The chat template of a model directory or GGUF file (`tokenizer.chat_template`).
fn load_template(path: &std::path::Path) -> Result<Option<ChatTemplate>, BoxError> {
    if bellows_model::gguf_model::is_gguf(path) {
        let g = bellows_model::gguf::Gguf::open(path)?;
        return match bellows_model::gguf_model::chat_template(&g) {
            Some((source, bos, eos)) => Ok(Some(ChatTemplate::new(&source, &bos, &eos)?)),
            None => Ok(None),
        };
    }
    Ok(ChatTemplate::from_model_dir(path)?)
}

fn load(
    target: Target,
    model: &str,
    options: ModelOptions,
    generation_config: bool,
) -> Result<Loaded, BoxError> {
    let dir = bellows_model::resolve(model)?;
    let started = Instant::now();
    let tokenizer = load_tokenizer(&dir)?;
    let (ctx, model) = match target {
        Target::Gpu(device) => {
            let ctx = Context::with_options(device)?;
            let model = DenseModel::load(&ctx, &dir, options)?;
            eprintln!(
                "bellows: loaded {} ({} layers) on {} in {:.1}s: {} KV blocks of {} tokens, {:.2} GiB on the device",
                dir.display(),
                model.config.layers,
                ctx.info().name,
                started.elapsed().as_secs_f32(),
                model.num_blocks(),
                model.block_size(),
                model.device_bytes() as f64 / f64::from(1u32 << 30),
            );
            (Some(ctx), AnyModel::Gpu(model))
        }
        Target::Cpu(cpu) => {
            if options.kv != KvFormat::F16 {
                eprintln!("bellows: --kv-cache-dtype ignored on the CPU: the KV cache is bf16");
            }
            let model = CpuModel::load(&dir, options, cpu)?;
            eprintln!(
                "bellows: loaded {} ({} layers) on the CPU ({} threads) in {:.1}s: {} KV blocks of {} tokens, {:.2} GiB of RAM",
                dir.display(),
                model.config.layers,
                model.threads(),
                started.elapsed().as_secs_f32(),
                model.num_blocks(),
                model.block_size(),
                model.bytes() as f64 / f64::from(1u32 << 30),
            );
            (None, AnyModel::Cpu(model))
        }
    };
    let defaults = if generation_config {
        GenerationDefaults::from_model_dir(&dir)
    } else {
        GenerationDefaults::default()
    };
    let mut eos = model.config().eos_tokens.clone();
    for t in &defaults.eos {
        if !eos.contains(t) {
            eos.push(*t);
        }
    }
    Ok(Loaded {
        ctx,
        dir,
        model,
        tokenizer,
        eos,
        defaults,
    })
}

#[allow(clippy::too_many_lines)]
fn run(cli: Cli) -> Result<(), BoxError> {
    match cli.cmd {
        Cmd::Devices => {
            for d in bellows_vk::devices()? {
                println!(
                    "{}: {} ({}, Vulkan {}, {:.1} GiB, {} KiB shared, push descriptors: {}, f16: {}, int8: {}, 16/8-bit storage: {}/{}, f16 matrix shapes: {:?}, fp8 matrix shapes: {:?}, bf16: {}, int dot: {})",
                    d.index,
                    d.name,
                    if d.discrete { "discrete" } else { "other" },
                    d.api_version,
                    d.device_local_bytes as f64 / f64::from(1u32 << 30),
                    d.max_shared_memory / 1024,
                    d.push_descriptor,
                    d.float16,
                    d.int8,
                    d.storage16,
                    d.storage8,
                    d.coop_f16,
                    d.coop_fp8,
                    d.bfloat16,
                    d.integer_dot
                );
            }
            println!(
                "cpu: {} threads by default (--device cpu)",
                bellows_model::cpu::default_threads()
            );
            Ok(())
        }
        Cmd::Serve(args) => serve(&args),
        Cmd::Bench {
            model,
            prompt_len,
            gen_len,
            context,
            batch,
            max_batch_tokens,
            max_model_len,
            gpu_memory_utilization,
            kv_cache_dtype,
            profile,
            device,
        } => {
            let batches: Vec<usize> = batch
                .split(',')
                .map(|b| {
                    b.trim()
                        .parse()
                        .map_err(|_| format!("--batch: bad number `{b}`"))
                })
                .collect::<Result<_, _>>()?;
            let max_seqs = batches.iter().copied().max().unwrap_or(1) as u32;
            let options = ModelOptions {
                max_model_len,
                max_batch_tokens,
                max_seqs,
                gpu_memory_utilization,
                kv: kv_format(kv_cache_dtype.as_deref())?,
                ..ModelOptions::default()
            };
            let loaded = load(plain_device(device.as_deref())?, &model, options, false)?;
            let shape = BenchShape {
                prompt_len,
                gen_len,
                context,
            };
            if profile && loaded.ctx.is_none() {
                return Err("--profile times GPU kernels; it needs a GPU".into());
            }
            let ctx = loaded.ctx;
            with_model!(loaded.model, m => bench(Engine::new(m, loaded.eos), ctx.as_ref(), shape, &batches, profile))
        }
        Cmd::Embed {
            model,
            prefix,
            max_model_len,
            device,
            texts,
        } => {
            let options = ModelOptions {
                max_model_len,
                max_batch_tokens: max_model_len,
                max_seqs: 64,
                ..ModelOptions::default()
            };
            let loaded = load(plain_device(device.as_deref())?, &model, options, false)?;
            let prompts: Vec<Vec<u32>> = texts
                .iter()
                .map(|t| loaded.tokenizer.encode(&format!("{prefix}{t}"), true))
                .collect();
            let started = Instant::now();
            let out =
                with_model!(loaded.model, m => embed_all(Engine::new(m, loaded.eos), prompts))?;
            eprintln!(
                "{} texts in {:.0} ms",
                texts.len(),
                started.elapsed().as_secs_f64() * 1000.0
            );
            for (text, v) in texts.iter().zip(out) {
                let nums: Vec<String> = v
                    .unwrap_or_default()
                    .iter()
                    .map(|x| format!("{x:.6}"))
                    .collect();
                println!(
                    "{{\"text\":{},\"embedding\":[{}]}}",
                    quench_serde::json::to_string(text),
                    nums.join(",")
                );
            }
            Ok(())
        }
        Cmd::Generate {
            model,
            prompt,
            chat,
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            max_model_len,
            kv_cache_dtype,
            device,
        } => {
            let options = ModelOptions {
                max_model_len,
                max_seqs: 1,
                kv: kv_format(kv_cache_dtype.as_deref())?,
                ..ModelOptions::default()
            };
            let loaded = load(plain_device(device.as_deref())?, &model, options, true)?;
            let text = if chat {
                let template =
                    load_template(&loaded.dir)?.ok_or("this model has no chat template")?;
                let messages = quench_serde::json!([{"role": "user", "content": prompt}]);
                template.render(&messages, None, true, None)?
            } else {
                prompt.clone()
            };
            let ids = loaded.tokenizer.encode(&text, !chat);
            let mut params: SamplingParams = loaded.defaults.params.clone();
            params.temperature = temperature.unwrap_or(params.temperature);
            params.top_p = top_p.unwrap_or(params.top_p);
            params.top_k = top_k.unwrap_or(params.top_k);
            params.seed = seed;
            let kind = RequestKind::Generate {
                params,
                max_tokens,
                min_tokens: 0,
                stop_tokens: vec![],
                ignore_eos: false,
                logprobs: None,
            };
            let echo = if chat { None } else { Some(prompt.as_str()) };
            with_model!(loaded.model, m => generate(Engine::new(m, loaded.eos), &loaded.tokenizer, ids, kind, echo))
        }
    }
}

/// Embeddings (L2-normalised) of the prompts, in order.
fn embed_all<M: Model>(
    mut engine: Engine<M>,
    prompts: Vec<Vec<u32>>,
) -> Result<Vec<Option<Vec<f32>>>, BoxError> {
    let n = prompts.len();
    let (tx, rx) = mpsc::channel();
    for (i, prompt) in prompts.into_iter().enumerate() {
        let tx = tx.clone();
        engine.add(Request {
            prompt,
            kind: RequestKind::Embed,
            constraint: None,
            images: Vec::new(),
            sink: Box::new(move |e| tx.send((i, e)).is_ok()),
        });
    }
    drop(tx);
    while engine.has_work() {
        engine.step();
    }
    let mut out: Vec<Option<Vec<f32>>> = vec![None; n];
    for (i, e) in rx {
        match e {
            Event::Embedding(mut v) => {
                ops::l2_normalize(&mut v);
                out[i] = Some(v);
            }
            Event::Error(_, e) => return Err(e.into()),
            _ => {}
        }
    }
    Ok(out)
}

/// Generates from `ids`, printing tokens as they come (after `echo`, the raw prompt, if given),
/// then the prompt and decode rates.
fn generate<M: Model>(
    mut engine: Engine<M>,
    tokenizer: &Tokenizer,
    ids: Vec<u32>,
    kind: RequestKind,
    echo: Option<&str>,
) -> Result<(), BoxError> {
    let prompt_len = ids.len();
    let (tx, rx) = mpsc::channel();
    engine.add(Request {
        prompt: ids,
        kind,
        constraint: None,
        images: Vec::new(),
        sink: Box::new(move |e| tx.send(e).is_ok()),
    });
    let started = Instant::now();
    let mut first = None;
    let mut generated = 0usize;
    let mut detok = Detokenizer::new(true);
    let mut out = std::io::stdout().lock();
    if let Some(p) = echo {
        write!(out, "{p}")?;
    }
    while engine.has_work() {
        engine.step();
        for e in rx.try_iter() {
            match e {
                Event::Token(t) => {
                    first.get_or_insert_with(|| started.elapsed());
                    generated += 1;
                    write!(out, "{}", detok.push(tokenizer, t))?;
                    out.flush()?;
                }
                Event::Error(_, e) => return Err(e.into()),
                _ => {}
            }
        }
    }
    writeln!(out, "{}", detok.finish())?;
    let first = first.unwrap_or_default();
    let decode = started.elapsed().saturating_sub(first).as_secs_f64();
    eprintln!(
        "prompt {prompt_len} tokens in {:.0} ms; {generated} tokens at {:.1} tok/s",
        first.as_secs_f64() * 1000.0,
        generated.saturating_sub(1) as f64 / decode.max(1e-9)
    );
    Ok(())
}

/// Runs `n` requests of `prompt_len` random tokens generating `gen_len` tokens each; returns the
/// wall time and the tokens generated.
fn bench_run<M: Model>(
    engine: &mut Engine<M>,
    vocab: u32,
    n: usize,
    prompt_len: usize,
    gen_len: usize,
    seed: u64,
) -> Result<(f64, usize), BoxError> {
    let (tx, rx) = mpsc::channel();
    let mut state = seed;
    for _ in 0..n {
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 33) % u64::from(vocab.min(100_000))) as u32
            })
            .collect();
        let tx = tx.clone();
        let kind = RequestKind::Generate {
            params: SamplingParams::greedy(),
            max_tokens: gen_len,
            min_tokens: gen_len,
            stop_tokens: vec![],
            ignore_eos: true,
            logprobs: None,
        };
        engine.add(Request {
            prompt,
            kind,
            constraint: None,
            images: Vec::new(),
            sink: Box::new(move |e| tx.send(e).is_ok()),
        });
    }
    drop(tx);
    let started = Instant::now();
    while engine.has_work() {
        engine.step();
    }
    let secs = started.elapsed().as_secs_f64();
    let mut tokens = 0;
    for e in rx {
        match e {
            Event::Token(_) => tokens += 1,
            Event::Error(_, e) => return Err(e.into()),
            _ => {}
        }
    }
    Ok((secs, tokens))
}

/// Request sizes of `bellows bench`.
#[derive(Debug, Clone, Copy)]
struct BenchShape {
    prompt_len: usize,
    gen_len: usize,
    context: usize,
}

fn bench<M: Model>(
    mut engine: Engine<M>,
    ctx: Option<&Context>,
    shape: BenchShape,
    batches: &[usize],
    profile: bool,
) -> Result<(), BoxError> {
    let BenchShape {
        prompt_len,
        gen_len,
        context,
    } = shape;
    let vocab = engine.model().vocab_size() as u32;
    // Warm-up: first submits compile pipelines in the driver.
    bench_run(&mut engine, vocab, 1, 16, 4, 1)?;
    println!(
        "| batch | prefill tok/s ({prompt_len}-token prompts) | decode tok/s ({gen_len} tokens after {context}) | per request |"
    );
    println!("| ---: | ---: | ---: | ---: |");
    for &n in batches {
        let (secs, _) = bench_run(&mut engine, vocab, n, prompt_len, 1, 7)?;
        let prefill = (n * prompt_len) as f64 / secs;
        let ctx = ctx.filter(|_| profile);
        if let Some(ctx) = ctx {
            ctx.set_profiling(true)?;
            let _ = ctx.take_profile();
        }
        // The decode run's own prefill, measured alone and subtracted.
        let (pre, _) = bench_run(&mut engine, vocab, n, context, 1, 13)?;
        if let Some(ctx) = ctx {
            let _ = ctx.take_profile();
        }
        let (secs, tokens) = bench_run(&mut engine, vocab, n, context, gen_len, 11)?;
        let secs = secs - pre;
        let decode = (tokens - n) as f64 / secs;
        println!(
            "| {n} | {prefill:.0} | {decode:.0} | {:.1} |",
            decode / n as f64
        );
        if let Some(ctx) = ctx {
            ctx.set_profiling(false)?;
            let kernels = ctx.take_profile();
            let gpu: f64 = kernels.iter().map(|k| k.total.as_secs_f64()).sum();
            eprintln!(
                "  decode, batch {n}: wall {secs:.2}s, GPU busy {gpu:.2}s ({:.0}%)",
                100.0 * gpu / secs
            );
            for k in kernels.iter().take(12) {
                eprintln!(
                    "    {:<18} {:>8.1} ms {:>5.1}%  {:>7} calls {:>8.1} us/call",
                    k.name,
                    k.total.as_secs_f64() * 1e3,
                    100.0 * k.total.as_secs_f64() / gpu.max(1e-12),
                    k.count,
                    k.total.as_secs_f64() * 1e6 / k.count as f64
                );
            }
        }
    }
    Ok(())
}

/// `--kv-cache-dtype`: `auto` keeps f16; `fp8` / `fp8_e4m3` stores e4m3 (scale 1, as vLLM
/// without calibrated scales).
fn kv_format(dtype: Option<&str>) -> Result<KvFormat, BoxError> {
    match dtype {
        None | Some("auto" | "float16" | "half" | "bfloat16") => Ok(KvFormat::F16),
        Some("fp8" | "fp8_e4m3") => Ok(KvFormat::Fp8),
        Some(other) => {
            Err(format!("--kv-cache-dtype {other} is not supported (auto, fp8, fp8_e4m3)").into())
        }
    }
}

#[allow(clippy::too_many_lines)]
fn serve(a: &ServeArgs) -> Result<(), BoxError> {
    let model = a
        .model
        .clone()
        .or(a.model_tag.clone())
        .ok_or("serve needs a model (positional or --model)")?;
    // The checkpoint's tensors say how weights are stored; the flag only has to agree.
    if let Some(q) = &a.quantization
        && !matches!(
            q.as_str(),
            "fp8" | "compressed-tensors" | "awq" | "awq_marlin"
        )
    {
        return Err(format!("--quantization {q} is not supported (bf16, float8, compressed-tensors int4 and AWQ checkpoints load as they are)").into());
    }
    if a.tensor_parallel_size != 1 {
        return Err("bellows runs on one GPU: --tensor-parallel-size must be 1".into());
    }
    if !matches!(a.dtype.as_str(), "auto" | "bfloat16" | "bf16") {
        eprintln!(
            "bellows: --dtype {} ignored: weights stay bf16, compute is f32",
            a.dtype
        );
    }
    let kv = kv_format(a.kv_cache_dtype.as_deref())?;
    let dir = bellows_model::resolve(&model)?;
    let encoder = bellows_model::encoder::is_encoder(&dir);
    let task = match (a.task.as_deref(), a.runner.as_deref(), a.convert.as_deref()) {
        (Some("classify" | "score" | "rerank"), _, _) | (_, _, Some("classify" | "score")) => {
            Task::Classify
        }
        (None, None | Some("pooling" | "auto"), None | Some("auto")) if encoder => Task::Classify,
        (Some("embed" | "embedding"), _, _) | (_, Some("pooling"), None | Some("embed")) => {
            Task::Embed
        }
        (_, _, Some(c)) if c != "embed" && c != "none" && c != "auto" => {
            return Err(format!("--convert {c} is not supported (embed, classify)").into());
        }
        (Some(t), _, _) if !matches!(t, "generate" | "auto") => {
            return Err(format!("--task {t} is not supported").into());
        }
        (_, Some(r), _) if !matches!(r, "generate" | "auto" | "pooling") => {
            return Err(format!("--runner {r} is not supported").into());
        }
        _ => Task::Generate,
    };
    let tool_parser =
        match (a.enable_auto_tool_choice, a.tool_call_parser.as_deref()) {
            (false, _) => false,
            (true, Some("hermes" | "qwen3_xml" | "qwen3_coder" | "qwen")) => true,
            (true, Some(p)) => return Err(format!(
                "--tool-call-parser {p} is not supported (hermes, qwen3_coder and qwen3_xml are)"
            )
            .into()),
            (true, None) => return Err("--enable-auto-tool-choice needs --tool-call-parser".into()),
        };
    let reasoning_parser = match a.reasoning_parser.as_deref() {
        None => None,
        Some("qwen3") => Some(false),
        Some("deepseek_r1") => Some(true),
        Some(p) => {
            return Err(
                format!("--reasoning-parser {p} is not supported (qwen3, deepseek_r1)").into(),
            );
        }
    };
    if task == Task::Classify {
        return serve_encoder(a, &model, &dir);
    }
    if encoder {
        return Err(format!(
            "{model} is an encoder: serve it with --runner pooling --convert classify"
        )
        .into());
    }
    let config = ModelConfig::from_dir(&dir)?;
    let max_model_len = a.max_model_len.unwrap_or(config.max_positions as u32);
    let cpu = is_cpu(a.device.as_deref());
    let mut max_images = image_limit(a.limit_mm_per_prompt.as_deref())?;
    if cpu && max_images != Some(0) {
        // The vision tower runs on the GPU only: prompts with images are refused.
        max_images = Some(0);
    }
    let recurrent = config
        .layer_kinds
        .contains(&bellows_model::config::LayerKind::Linear);
    let speculation = speculation(a.speculative_config.as_deref(), recurrent, a.max_num_seqs)?
        .filter(|_| task == Task::Generate);
    let options = ModelOptions {
        max_model_len,
        max_batch_tokens: if task == Task::Embed {
            a.max_num_batched_tokens.max(max_model_len)
        } else {
            a.max_num_batched_tokens
        },
        max_seqs: a.max_num_seqs,
        block_size: a.block_size,
        gpu_memory_utilization: a.gpu_memory_utilization,
        kv_blocks: a.num_gpu_blocks_override,
        kv,
        vision: max_images != Some(0),
        reserve_bytes: reserve_bytes(a)?,
        fp8_activations: true,
        draft_rows: speculation.map_or(0, |s| {
            if s.ngram.is_some() {
                s.tokens.max(s.lookup_tokens)
            } else {
                s.tokens
            }
        }),
        draft_seqs: speculation.map_or(0, |s| s.seqs),
        mtp: speculation.is_some_and(|s| s.mtp),
    };
    let loaded = load(
        serve_device(a)?,
        dir.to_str().ok_or("model path is not UTF-8")?,
        options,
        a.generation_config == "auto",
    )?;
    let template = if task == Task::Generate {
        load_template(&loaded.dir)?
    } else {
        None
    };
    if task == Task::Generate && template.is_none() {
        eprintln!(
            "bellows: the model has no chat template; /v1/chat/completions will refuse requests"
        );
    }
    if task == Task::Generate && a.generation_config == "auto" {
        let p = &loaded.defaults.params;
        eprintln!(
            "bellows: sampling defaults from generation_config.json: temperature {}, top_p {}, top_k {}, min_p {}",
            p.temperature, p.top_p, p.top_k, p.min_p
        );
    }
    let vision_config = match &loaded.model {
        AnyModel::Gpu(m) => m.vision_config().cloned(),
        AnyModel::Cpu(_) => None,
    };
    if let Some(v) = &vision_config {
        eprintln!(
            "bellows: vision encoder loaded ({} blocks); image_url parts are accepted",
            v.depth
        );
    }
    let caching = !a.no_enable_prefix_caching;
    let engine = with_model!(loaded.model, m => {
        let mut engine = Engine::with_prefix_caching(m, loaded.eos.clone(), caching);
        match speculation {
            Some(Speculation { mtp: false, ngram: Some(ngram), tokens, seqs, .. }) => {
                match engine.speculate(Box::new(ngram), tokens as usize) {
                    0 => eprintln!("bellows: --speculative-config ignored: this model takes no draft rows (CPU)"),
                    n => eprintln!(
                        "bellows: speculative decoding: ngram, {n} draft tokens, lookup {}..={} tokens, {seqs} sequences per pass",
                        ngram.min, ngram.max
                    ),
                }
            }
            Some(Speculation { mtp: true, ngram, tokens, seqs, p_min, lookup_tokens }) => {
                let lookup = ngram.map(|n| (Box::new(n) as Box<dyn bellows_engine::Drafter>, lookup_tokens as usize));
                match engine.speculate_mtp(tokens as usize, p_min, lookup) {
                    0 => return Err("--speculative-config mtp: the model has no multi-token-prediction head (or runs on the CPU)".into()),
                    n => eprintln!(
                        "bellows: speculative decoding: the model's MTP head{}, up to {n} draft tokens (each at least {p_min} likely), {seqs} sequences per pass",
                        ngram.map_or(String::new(), |g| format!(" after prompt lookup ({}..={} tokens, up to {lookup_tokens} drafts)", g.min, g.max))
                    ),
                }
            }
            Some(Speculation { mtp: false, ngram: None, .. }) | None => {}
        }
        EngineHandle::spawn_with(engine, serve_handle(a))
    });
    let reasoning_budget = match a.reasoning_budget {
        None | Some(-1) => None,
        Some(n) if n < -1 => {
            return Err(
                format!("--reasoning-budget {n}: -1 (no limit), 0 or a token count").into(),
            );
        }
        Some(n) => {
            let message = a
                .reasoning_budget_message
                .as_deref()
                .unwrap_or(Budget::NO_MESSAGE);
            let b = Budget::new(n as usize, message, &loaded.tokenizer);
            if b.is_none() {
                eprintln!(
                    "bellows: --reasoning-budget ignored: the tokenizer has no </think> token"
                );
            }
            b
        }
    };
    let options = ServerOptions {
        served_model_name: a.served_model_name.clone().unwrap_or_else(|| model.clone()),
        root: display_root(&model, &loaded.dir),
        task,
        tool_parser,
        reasoning_parser,
        max_model_len,
        eos: loaded.eos.clone(),
        vision: vision_config,
        max_images,
        reasoning_budget,
    };
    let server = Arc::new(Server::new(
        engine,
        loaded.tokenizer,
        template,
        loaded.defaults,
        options,
    ));
    let addr: SocketAddr = format!("{}:{}", bracket_host(&a.host), a.port)
        .parse()
        .map_err(|e| format!("--host/--port: {e}"))?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        // The first line is what Switchboard (and uvicorn-watching tools) wait for.
        eprintln!("INFO:     Started server process [{}]", std::process::id());
        eprintln!("bellows: serving {model} ({task:?}) on http://{addr}");
        eprintln!("INFO:     Application startup complete.");
        bellows_server::serve_on(server, listener, shutdown_signal()).await
    })?;
    eprintln!("bellows: stopped");
    Ok(())
}

/// `serve` for a cross-encoder (`/rerank`, `/score`).
fn serve_encoder(a: &ServeArgs, model: &str, dir: &std::path::Path) -> Result<(), BoxError> {
    let config = bellows_model::encoder::EncoderConfig::from_dir(dir)?;
    let max_model_len = a
        .max_model_len
        .unwrap_or(config.max_len() as u32)
        .min(config.max_len() as u32);
    let options = ModelOptions {
        max_model_len,
        max_batch_tokens: a.max_num_batched_tokens.max(max_model_len),
        max_seqs: a.max_num_seqs,
        block_size: a.block_size,
        gpu_memory_utilization: a.gpu_memory_utilization,
        kv_blocks: a.num_gpu_blocks_override,
        kv: KvFormat::F16,
        vision: false,
        reserve_bytes: reserve_bytes(a)?,
        fp8_activations: true,
        draft_rows: 0,
        draft_seqs: 0,
        mtp: false,
    };
    let started = Instant::now();
    let tokenizer = load_tokenizer(dir)?;
    let (engine, max_model_len) = match serve_device(a)? {
        Target::Gpu(device) => {
            let ctx = Context::with_options(device)?;
            let encoder = bellows_model::encoder::EncoderModel::load(&ctx, dir, options)?;
            eprintln!(
                "bellows: loaded {} ({} layers, {} label(s)) on {} in {:.1}s, {:.2} GiB on the device",
                dir.display(),
                encoder.config.layers,
                encoder.labels(),
                ctx.info().name,
                started.elapsed().as_secs_f32(),
                encoder.device_bytes() as f64 / f64::from(1u32 << 30),
            );
            let max_model_len = encoder.options.max_model_len;
            (
                EngineHandle::spawn_with(Engine::new(encoder, Vec::new()), serve_handle(a)),
                max_model_len,
            )
        }
        Target::Cpu(cpu) => {
            let encoder = CpuEncoder::load(dir, options, cpu)?;
            eprintln!(
                "bellows: loaded {} ({} layers, {} label(s)) on the CPU ({} threads) in {:.1}s",
                dir.display(),
                encoder.config.layers,
                encoder.labels(),
                encoder.threads(),
                started.elapsed().as_secs_f32(),
            );
            let max_model_len = encoder.options.max_model_len;
            (
                EngineHandle::spawn_with(Engine::new(encoder, Vec::new()), serve_handle(a)),
                max_model_len,
            )
        }
    };
    let options = ServerOptions {
        served_model_name: a
            .served_model_name
            .clone()
            .unwrap_or_else(|| model.to_string()),
        root: display_root(model, dir),
        task: Task::Classify,
        tool_parser: false,
        reasoning_parser: None,
        max_model_len,
        eos: Vec::new(),
        vision: None,
        max_images: None,
        reasoning_budget: None,
    };
    let server = Arc::new(Server::new(
        engine,
        tokenizer,
        None,
        GenerationDefaults::default(),
        options,
    ));
    let addr: SocketAddr = format!("{}:{}", bracket_host(&a.host), a.port)
        .parse()
        .map_err(|e| format!("--host/--port: {e}"))?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("INFO:     Started server process [{}]", std::process::id());
        eprintln!("bellows: serving {model} (Classify) on http://{addr}");
        eprintln!("INFO:     Application startup complete.");
        bellows_server::serve_on(server, listener, shutdown_signal()).await
    })?;
    eprintln!("bellows: stopped");
    Ok(())
}

/// SIGTERM (Kubernetes, Switchboard's stop) or SIGINT.
async fn shutdown_signal() {
    use tokio::signal::unix::{SignalKind, signal};
    let term = async {
        match signal(SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending().await,
        }
    };
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        () = term => {}
    }
}

fn bracket_host(host: &str) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    }
}

fn display_root(model: &str, dir: &Path) -> String {
    if Path::new(model).exists() {
        dir.display().to_string()
    } else {
        model.to_string()
    }
}

/// `--speculative-config`, resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Speculation {
    /// Draft tokens per sequence and pass.
    tokens: u32,
    /// Sequences per pass that draft.
    seqs: u32,
    /// Drafts from the model's MTP head (else prompt lookup).
    mtp: bool,
    /// Prompt lookup: the drafter for `ngram`; with `mtp`, tried first when the config gives
    /// `prompt_lookup_min` or `prompt_lookup_max`.
    ngram: Option<bellows_engine::Ngram>,
    /// MTP: drafts stop at a pick less likely than this (`draft_p_min`).
    p_min: f32,
    /// MTP: most drafts of a lookup hit (`num_lookup_tokens`).
    lookup_tokens: u32,
}

/// MTP drafts stop at a pick less likely than this, unless `draft_p_min` says otherwise.
const DRAFT_P_MIN: f32 = 0.5;
/// MTP: a prompt-lookup hit drafts up to this many instead (`num_lookup_tokens`; 0: no lookup).
const LOOKUP_TOKENS: u32 = 6;

/// vLLM's `--speculative-config` JSON: methods `ngram` (prompt lookup) and `mtp` (the model's
/// multi-token-prediction head; `qwen3_next_mtp` and `qwen3_5_mtp` are taken as names of it).
///
/// `ngram` defaults: 4 draft tokens (a 5-row pass costs about 1.5 times a 1-row pass on the
/// 27B), lookup of 2 to 4 tokens (a missing bound follows the other).
///
/// `mtp` defaults (measured on the 27B on lorien): 3 head drafts, each at least
/// `draft_p_min` 0.5 likely (each costs a head pass); prompt lookup first, matching 5 to 10
/// tokens (shorter matches misfire on new text) and drafting up to `num_lookup_tokens` 6.
///
/// Both: drafts for 1 sequence per pass on models with recurrent state (each drafting
/// sequence keeps a state snapshot per draft row), else for 4.
fn speculation(
    arg: Option<&str>,
    recurrent: bool,
    max_seqs: u32,
) -> Result<Option<Speculation>, BoxError> {
    let Some(arg) = arg.map(str::trim).filter(|a| !a.is_empty()) else {
        return Ok(None);
    };
    let bad = |why: &str| -> BoxError { format!("--speculative-config {arg}: {why}").into() };
    let v = quench_serde::json::parse(arg).map_err(|_| bad("not JSON"))?;
    let obj = v.as_object().ok_or_else(|| bad("expected a JSON object"))?;
    let num = |k: &str| -> Result<Option<u32>, BoxError> {
        match obj.get(k) {
            None => Ok(None),
            Some(n) if n.is_null() => Ok(None),
            Some(n) => n
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| bad(&format!("{k} must be a whole number"))),
        }
    };
    let mtp = match obj.get("method").and_then(|m| m.as_str()) {
        Some("ngram") => false,
        Some("mtp" | "qwen3_next_mtp" | "qwen3_5_mtp") => true,
        Some(m) => return Err(bad(&format!("method {m} is not supported (ngram or mtp)"))),
        None => return Err(bad("no method (ngram or mtp)")),
    };
    let tokens = num("num_speculative_tokens")?.unwrap_or(if mtp { 3 } else { 4 });
    if tokens == 0 || tokens > 16 {
        return Err(bad("num_speculative_tokens must be 1 to 16"));
    }
    let lookup_tokens = if mtp {
        num("num_lookup_tokens")?.unwrap_or(LOOKUP_TOKENS)
    } else {
        tokens
    };
    if lookup_tokens > 16 {
        return Err(bad("num_lookup_tokens must be 0 to 16"));
    }
    let (low, high) = if mtp { (5, 10) } else { (2, 4) };
    let (min, max) = match (num("prompt_lookup_min")?, num("prompt_lookup_max")?) {
        (None, None) => (low, high),
        (Some(min), None) => (min, min.max(high)),
        (None, Some(max)) => (max.min(low), max),
        (Some(min), Some(max)) => (min, max),
    };
    if min == 0 || min > max {
        return Err(bad("prompt_lookup_min must be 1 to prompt_lookup_max"));
    }
    let p_min = match obj.get("draft_p_min") {
        None => DRAFT_P_MIN,
        Some(v) if v.is_null() => DRAFT_P_MIN,
        Some(v) => match v.as_f64() {
            Some(p) if (0.0..=1.0).contains(&p) => p as f32,
            _ => return Err(bad("draft_p_min must be a number from 0 to 1")),
        },
    };
    let seqs = num("max_draft_seqs")?
        .unwrap_or(if recurrent { 1 } else { 4 })
        .min(max_seqs);
    if seqs == 0 {
        return Err(bad("max_draft_seqs must be at least 1"));
    }
    Ok(Some(Speculation {
        tokens,
        seqs,
        p_min,
        lookup_tokens,
        mtp,
        ngram: (lookup_tokens > 0).then_some(bellows_engine::Ngram {
            min: min as usize,
            max: max as usize,
        }),
    }))
}

/// Images allowed per prompt from `--limit-mm-per-prompt`: vLLM's JSON (`{"image": 4}`) or the
/// older `image=4`. None when not given (no limit); 0 turns the vision encoder off.
fn image_limit(arg: Option<&str>) -> Result<Option<usize>, BoxError> {
    let Some(arg) = arg.map(str::trim).filter(|a| !a.is_empty()) else {
        return Ok(None);
    };
    let bad = || -> BoxError {
        format!("--limit-mm-per-prompt {arg}: expected {{\"image\": N}} or image=N").into()
    };
    if arg.starts_with('{') {
        let v = quench_serde::json::parse(arg).map_err(|_| bad())?;
        let obj = v.as_object().ok_or_else(bad)?;
        return match obj.get("image") {
            None => Ok(Some(0)),
            Some(n) => Ok(Some(n.as_u64().ok_or_else(bad)? as usize)),
        };
    }
    for part in arg.split(',') {
        let (k, v) = part.split_once('=').ok_or_else(bad)?;
        if k.trim() == "image" {
            return Ok(Some(v.trim().parse().map_err(|_| bad())?));
        }
    }
    Ok(Some(0))
}

#[cfg(test)]
mod tests {
    use super::{bind_count, image_limit, speculation};

    #[test]
    fn speculative_config_forms() {
        let s = |a: &str, rec: bool| speculation(Some(a), rec, 8);
        let full = s(r#"{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 5, "prompt_lookup_min": 1}"#, false)
            .unwrap()
            .unwrap();
        let lookup = |s: &super::Speculation| s.ngram.map(|n| (n.min, n.max)).unwrap();
        assert_eq!((full.tokens, lookup(&full), full.seqs), (3, (1, 5), 4));
        let plain = s(r#"{"method": "ngram"}"#, true).unwrap().unwrap();
        assert_eq!((plain.tokens, lookup(&plain), plain.seqs), (4, (2, 4), 1));
        let one = s(
            r#"{"method": "ngram", "prompt_lookup_max": 1, "max_draft_seqs": 20}"#,
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!((lookup(&one), one.seqs), ((1, 1), 8));
        let mtp = s(r#"{"method": "mtp"}"#, true).unwrap().unwrap();
        assert_eq!(
            (
                mtp.tokens,
                mtp.mtp,
                lookup(&mtp),
                mtp.lookup_tokens,
                mtp.p_min,
                mtp.seqs
            ),
            (3, true, (5, 10), 6, 0.5, 1)
        );
        let tuned = s(r#"{"method": "mtp", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "draft_p_min": 0, "num_lookup_tokens": 8}"#, true).unwrap().unwrap();
        assert_eq!(
            (
                tuned.tokens,
                lookup(&tuned),
                tuned.p_min,
                tuned.lookup_tokens
            ),
            (4, (4, 4), 0.0, 8)
        );
        let named = s(
            r#"{"method": "qwen3_5_mtp", "num_speculative_tokens": 2, "num_lookup_tokens": 0}"#,
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (named.tokens, named.mtp, named.ngram.is_none()),
            (2, true, true)
        );
        assert!(s(r#"{"method": "mtp", "draft_p_min": 1.5}"#, true).is_err());
        assert!(speculation(None, false, 8).unwrap().is_none());
        for bad in [
            r#"{"method": "eagle"}"#,
            r#"{"num_speculative_tokens": 3}"#,
            r#"{"method": "ngram", "num_speculative_tokens": 0}"#,
            r#"{"method": "ngram", "prompt_lookup_min": 5, "prompt_lookup_max": 2}"#,
            r#"{"method": "ngram", "num_speculative_tokens": -1}"#,
            "ngram",
        ] {
            assert!(s(bad, false).is_err(), "{bad}");
        }
    }

    #[test]
    fn omp_bind_lists_give_a_thread_count() {
        assert_eq!(bind_count("0-15"), Some(16));
        assert_eq!(bind_count("0-7,16-23"), Some(16));
        assert_eq!(bind_count("0,2,4"), Some(3));
        assert_eq!(bind_count("0-3|4-7"), Some(8));
        assert_eq!(bind_count("auto"), None);
        assert_eq!(bind_count("nobind"), None);
        assert_eq!(bind_count("7-3"), None);
    }

    #[test]
    fn limit_mm_per_prompt_forms() {
        assert_eq!(image_limit(None).unwrap(), None);
        assert_eq!(image_limit(Some(r#"{"image": 4}"#)).unwrap(), Some(4));
        assert_eq!(
            image_limit(Some(r#"{"image": 0, "video": 0}"#)).unwrap(),
            Some(0)
        );
        assert_eq!(image_limit(Some(r#"{"video": 1}"#)).unwrap(), Some(0));
        assert_eq!(image_limit(Some("image=2,video=0")).unwrap(), Some(2));
        assert!(image_limit(Some("image=lots")).is_err());
        assert!(image_limit(Some(r#"{"image": "x"}"#)).is_err());
    }
}
