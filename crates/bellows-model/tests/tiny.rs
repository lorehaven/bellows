//! Small generated checkpoints (no download): every weight format bellows reads, checked twice.
//! The dequantized values must equal what the test wrote (FP8 per-tensor, per-channel and block
//! scales; compressed-tensors int4, symmetric and asymmetric; AWQ), and the GPU forward pass must
//! match the CPU reference. Also: the fp8 KV cache, a pass split into several GPU submissions,
//! llama3 rope scaling, and Mistral's sliding-window limit. Needs a GPU; skipped with
//! `BELLOWS_SKIP_GPU=1` (the dequantization checks still run).

use bellows_core::dtype::{f8e4m3_to_f32, f32_to_bf16, f32_to_f8e4m3};
use bellows_core::ops;
use bellows_model::dense::{Batch, DenseModel, KvFormat, ModelOptions, Output, Row};
use bellows_model::reference::ReferenceModel;
use bellows_model::safetensors::{Checkpoint, LinearFormat};
use bellows_vk::Context;
use std::collections::HashMap;
use std::path::PathBuf;

const HIDDEN: usize = 128;
const INTER: usize = 256;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const VOCAB: usize = 512;

/// splitmix64: deterministic test weights.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in [-a, a).
    fn uniform(&mut self, a: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }
    fn nibble(&mut self) -> u32 {
        (self.next() >> 60) as u32
    }
}

/// How a linear weight is stored.
#[derive(Clone, Copy, PartialEq)]
enum Format {
    Bf16,
    /// FP8 with one scale for the tensor.
    Fp8Tensor,
    /// FP8 with a scale per output row (`[n, 1]`, compressed-tensors).
    Fp8Channel,
    /// FP8 with 128 x 128 block scales (`_scale_inv`, `weight_block_size`).
    Fp8Block,
    /// compressed-tensors `pack-quantized`, groups of 32, zero 8.
    Int4Sym,
    /// The same with packed zero points.
    Int4Asym,
    /// AWQ GEMM packing, groups of 32.
    Awq,
}

/// A checkpoint being written: tensors, and the dequantized value each linear weight must have.
struct Writer {
    rng: Rng,
    tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    expected: HashMap<String, Vec<f32>>,
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Writer {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng(seed),
            tensors: Vec::new(),
            expected: HashMap::new(),
        }
    }

    fn put(&mut self, name: &str, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
        self.tensors
            .push((name.to_string(), dtype, shape.to_vec(), bytes));
    }

    /// A bf16 tensor of uniform values (norm weights: around 1).
    fn bf16(&mut self, name: &str, shape: &[usize], center: f32, a: f32) {
        let n: usize = shape.iter().product();
        let v: Vec<u8> = (0..n)
            .flat_map(|_| f32_to_bf16(center + self.rng.uniform(a)).to_le_bytes())
            .collect();
        self.put(name, "BF16", shape, v);
    }

    /// A linear weight `[n, k]` (`name` ends in `.weight`) in `format`.
    #[allow(clippy::too_many_lines)]
    fn linear(&mut self, name: &str, n: usize, k: usize, format: Format) {
        let a = 1.5 / (k as f32).sqrt();
        let mut want = vec![0.0f32; n * k];
        match format {
            Format::Bf16 => {
                let mut bytes = Vec::with_capacity(2 * n * k);
                for w in &mut want {
                    let b = f32_to_bf16(self.rng.uniform(a));
                    *w = bellows_core::dtype::bf16_to_f32(b);
                    bytes.extend(b.to_le_bytes());
                }
                self.put(name, "BF16", &[n, k], bytes);
            }
            Format::Fp8Tensor | Format::Fp8Channel | Format::Fp8Block => {
                // Scale per (row block, column block).
                let (bn, bk) = match format {
                    Format::Fp8Tensor => (n, k),
                    Format::Fp8Channel => (1, k),
                    _ => (128, 128),
                };
                let (gn, gk) = (n.div_ceil(bn), k.div_ceil(bk));
                let scales: Vec<f32> = (0..gn * gk)
                    .map(|i| a / 200.0 * (1.0 + (i % 3) as f32))
                    .collect();
                let mut bytes = Vec::with_capacity(n * k);
                for r in 0..n {
                    for c in 0..k {
                        let s = scales[(r / bn) * gk + c / bk];
                        let q = f32_to_f8e4m3(self.rng.uniform(a) / s);
                        want[r * k + c] = f8e4m3_to_f32(q) * s;
                        bytes.push(q);
                    }
                }
                self.put(name, "F8_E4M3", &[n, k], bytes);
                let (scale_name, shape) = match format {
                    Format::Fp8Tensor => (format!("{name}_scale"), vec![1]),
                    Format::Fp8Channel => (format!("{name}_scale"), vec![n, 1]),
                    _ => (format!("{name}_scale_inv"), vec![gn, gk]),
                };
                self.put(&scale_name, "F32", &shape, f32_bytes(&scales));
            }
            Format::Int4Sym | Format::Int4Asym => {
                let groups = k / 32;
                let scales: Vec<f32> = (0..n * groups)
                    .map(|i| a / 6.0 * (1.0 + (i % 4) as f32 / 4.0))
                    .collect();
                let zeros: Vec<u32> = (0..n * groups)
                    .map(|_| {
                        if format == Format::Int4Sym {
                            8
                        } else {
                            self.rng.nibble()
                        }
                    })
                    .collect();
                let mut packed = vec![0u32; n * k / 8];
                for r in 0..n {
                    for c in 0..k {
                        let q = self.rng.nibble();
                        packed[r * (k / 8) + c / 8] |= q << (4 * (c % 8));
                        let g = r * groups + c / 32;
                        want[r * k + c] = (q as f32 - zeros[g] as f32) * scales[g];
                    }
                }
                self.put(
                    &format!("{name}_packed"),
                    "I32",
                    &[n, k / 8],
                    i32_bytes(&packed),
                );
                self.put(
                    &format!("{name}_scale"),
                    "F32",
                    &[n, groups],
                    f32_bytes(&scales),
                );
                if format == Format::Int4Asym {
                    // Packed along n: word (r / 8, g), nibble r % 8.
                    let mut zp = vec![0u32; n.div_ceil(8) * groups];
                    for r in 0..n {
                        for g in 0..groups {
                            zp[(r / 8) * groups + g] |= zeros[r * groups + g] << (4 * (r % 8));
                        }
                    }
                    self.put(
                        &format!("{name}_zero_point"),
                        "I32",
                        &[n.div_ceil(8), groups],
                        i32_bytes(&zp),
                    );
                }
            }
            Format::Awq => {
                // Column 8c + ORDER[i] sits in nibble i of word c.
                const ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
                let prefix = name.strip_suffix(".weight").unwrap();
                let groups = k / 32;
                let scales: Vec<f32> = (0..groups * n)
                    .map(|i| a / 6.0 * (1.0 + (i % 5) as f32 / 5.0))
                    .collect();
                let zeros: Vec<u32> = (0..groups * n).map(|_| self.rng.nibble()).collect();
                let mut qweight = vec![0u32; k * n / 8];
                let mut qzeros = vec![0u32; groups * n / 8];
                for (i, &col) in ORDER.iter().enumerate() {
                    for c in 0..n / 8 {
                        for g in 0..groups {
                            qzeros[g * (n / 8) + c] |= zeros[g * n + 8 * c + col] << (4 * i);
                        }
                    }
                }
                for kk in 0..k {
                    for c in 0..n / 8 {
                        for (i, &col) in ORDER.iter().enumerate() {
                            let q = self.rng.nibble();
                            qweight[kk * (n / 8) + c] |= q << (4 * i);
                            let (row, g) = (8 * c + col, kk / 32);
                            want[row * k + kk] =
                                (q as f32 - zeros[g * n + row] as f32) * scales[g * n + row];
                        }
                    }
                }
                self.put(
                    &format!("{prefix}.qweight"),
                    "I32",
                    &[k, n / 8],
                    i32_bytes(&qweight),
                );
                self.put(
                    &format!("{prefix}.qzeros"),
                    "I32",
                    &[groups, n / 8],
                    i32_bytes(&qzeros),
                );
                self.put(
                    &format!("{prefix}.scales"),
                    "F32",
                    &[groups, n],
                    f32_bytes(&scales),
                );
            }
        }
        self.expected.insert(name.to_string(), want);
    }

    /// `config.json` and `model.safetensors` in a fresh directory.
    fn write(self, name: &str, config: &str) -> (PathBuf, HashMap<String, Vec<f32>>) {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        let mut header = quench_serde::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in &self.tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(name.clone(), quench_serde::json!({"dtype": *dtype, "shape": shape.clone(), "data_offsets": [start, data.len()]}));
        }
        let mut text = quench_serde::json::to_string(&quench_serde::Value::Object(header));
        while !text.len().is_multiple_of(8) {
            text.push(' ');
        }
        let mut file = (text.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(text.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        (dir, self.expected)
    }
}

/// A model's shape and storage: `formats[layer]` = (q/k/v, o, gate/up, down).
struct Spec {
    model_type: &'static str,
    layers: usize,
    formats: Vec<[Format; 4]>,
    extra: &'static str,
}

fn build(name: &str, spec: &Spec) -> (PathBuf, HashMap<String, Vec<f32>>) {
    let mut w = Writer::new(
        name.bytes()
            .fold(7u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b))),
    );
    let qk_norm = spec.model_type == "qwen3";
    w.bf16("model.embed_tokens.weight", &[VOCAB, HIDDEN], 0.0, 1.0);
    for (l, f) in spec.formats.iter().enumerate() {
        let p = format!("model.layers.{l}.");
        w.bf16(&format!("{p}input_layernorm.weight"), &[HIDDEN], 1.0, 0.2);
        w.bf16(
            &format!("{p}post_attention_layernorm.weight"),
            &[HIDDEN],
            1.0,
            0.2,
        );
        w.linear(
            &format!("{p}self_attn.q_proj.weight"),
            HEADS * HEAD_DIM,
            HIDDEN,
            f[0],
        );
        w.linear(
            &format!("{p}self_attn.k_proj.weight"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            f[0],
        );
        w.linear(
            &format!("{p}self_attn.v_proj.weight"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            f[0],
        );
        w.linear(
            &format!("{p}self_attn.o_proj.weight"),
            HIDDEN,
            HEADS * HEAD_DIM,
            f[1],
        );
        if qk_norm {
            w.bf16(
                &format!("{p}self_attn.q_norm.weight"),
                &[HEAD_DIM],
                1.0,
                0.2,
            );
            w.bf16(
                &format!("{p}self_attn.k_norm.weight"),
                &[HEAD_DIM],
                1.0,
                0.2,
            );
        }
        w.linear(&format!("{p}mlp.gate_proj.weight"), INTER, HIDDEN, f[2]);
        w.linear(&format!("{p}mlp.up_proj.weight"), INTER, HIDDEN, f[2]);
        w.linear(&format!("{p}mlp.down_proj.weight"), HIDDEN, INTER, f[3]);
    }
    w.bf16("model.norm.weight", &[HIDDEN], 1.0, 0.2);
    w.linear("lm_head.weight", VOCAB, HIDDEN, Format::Bf16);
    let config = format!(
        r#"{{"architectures": ["Tiny"], "model_type": "{}", "hidden_size": {HIDDEN}, "intermediate_size": {INTER},
            "num_hidden_layers": {}, "num_attention_heads": {HEADS}, "num_key_value_heads": {KV_HEADS},
            "head_dim": {HEAD_DIM}, "vocab_size": {VOCAB}, "rope_theta": 10000, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096, "tie_word_embeddings": false, "eos_token_id": 0{}}}"#,
        spec.model_type, spec.layers, spec.extra
    );
    w.write(name, &config)
}

fn gpu() -> Option<Context> {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        eprintln!("skipped: BELLOWS_SKIP_GPU is set");
        return None;
    }
    Some(Context::new(None).unwrap())
}

fn prompt(len: usize, seed: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i * 37 + seed * 101 + 5) % VOCAB as u32)
        .collect()
}

fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    ops::max_abs_diff(a, b) / b.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

/// Last-token logits of `tokens` on the GPU, one sequence, `chunk` rows per pass.
fn gpu_logits(model: &DenseModel, tokens: &[u32], chunk: usize) -> Vec<f32> {
    let table: Vec<u32> = (0..tokens.len().div_ceil(model.block_size() as usize) as u32).collect();
    let mut logits = Vec::new();
    for from in (0..tokens.len()).step_by(chunk) {
        let to = (from + chunk).min(tokens.len());
        let rows = (from..to)
            .map(|p| Row {
                token: tokens[p],
                position: p as u32,
                seq: 0,
            })
            .collect();
        let outputs = if to == tokens.len() {
            vec![((to - from - 1) as u32, Output::Logits)]
        } else {
            vec![]
        };
        // Hybrid models carry the recurrent state in slot 0 (position 0 starts it afresh).
        let states = if model.recurrent() { vec![0] } else { vec![] };
        let batch = Batch {
            rows,
            tables: vec![table.clone()],
            outputs,
            states,
            ..Batch::default()
        };
        logits = model.forward(&batch).unwrap().logits;
    }
    logits
}

fn options(max_len: u32, rows: u32) -> ModelOptions {
    ModelOptions {
        max_model_len: max_len,
        max_batch_tokens: rows,
        max_seqs: 2,
        block_size: 16,
        kv_blocks: Some(max_len.div_ceil(16) + 8),
        ..ModelOptions::default()
    }
}

/// The mixed-format model of the test below: every layer mixes FP8 (per channel, per tensor,
/// 128 x 128 blocks), 4-bit (GPTQ symmetric and asymmetric, AWQ) and bf16 weights.
fn quantized_spec() -> Spec {
    use Format::*;
    Spec {
        model_type: "qwen3",
        layers: 3,
        formats: vec![
            [Fp8Channel, Fp8Tensor, Fp8Block, Fp8Channel],
            [Int4Sym, Int4Asym, Awq, Int4Asym],
            [Bf16, Fp8Block, Int4Sym, Awq],
        ],
        extra: r#", "quantization_config": {"weight_block_size": [128, 128]}"#,
    }
}

/// Every format dequantizes to the values written (exactly: the test computes them in f32 the
/// way the format defines them), and the GPU agrees with the CPU reference on a model that
/// mixes them all. With unquantized activations: the float8 path has its own test below.
#[test]
fn quantized_formats_dequantize_and_match_the_reference() {
    let (dir, expected) = build("tiny_quant", &quantized_spec());
    let ckpt = Checkpoint::open(&dir).unwrap();
    for (name, want) in &expected {
        let linear = ckpt.linear(name).unwrap();
        let got = linear.to_f32().unwrap();
        assert_eq!(got.len(), want.len(), "{name}");
        let bad = got
            .iter()
            .zip(want)
            .position(|(g, w)| g.to_bits() != w.to_bits());
        assert!(
            bad.is_none(),
            "{name}: element {} is {} not {}",
            bad.unwrap(),
            got[bad.unwrap()],
            want[bad.unwrap()]
        );
        // The CPU reference reads the same values.
        assert_eq!(
            &ckpt.f32(name).unwrap(),
            want,
            "{name} through Checkpoint::f32"
        );
    }
    let format = |n: &str| ckpt.linear(n).unwrap().format;
    assert_eq!(
        format("model.layers.0.mlp.gate_proj.weight"),
        LinearFormat::Fp8 { bn: 128, bk: 128 }
    );
    assert_eq!(
        format("model.layers.0.self_attn.q_proj.weight"),
        LinearFormat::Fp8 { bn: 1, bk: HIDDEN }
    );
    assert_eq!(
        format("model.layers.0.self_attn.o_proj.weight"),
        LinearFormat::Fp8 {
            bn: HIDDEN,
            bk: HEADS * HEAD_DIM
        }
    );
    assert_eq!(
        format("model.layers.1.mlp.gate_proj.weight"),
        LinearFormat::Int4 { group: 32 }
    );

    let Some(ctx) = gpu() else { return };
    let reference = ReferenceModel::load(&dir).unwrap();
    let model = DenseModel::load(
        &ctx,
        &dir,
        ModelOptions {
            fp8_activations: false,
            ..options(64, 64)
        },
    )
    .unwrap();
    for seed in 0..3 {
        let p = prompt(23, seed);
        let want = reference.forward(&p).unwrap().logits;
        let got = gpu_logits(&model, &p, 64);
        assert_eq!(ops::argmax(&got), ops::argmax(&want), "seed {seed}");
        let d = rel_diff(&got, &want);
        assert!(d < 5e-3, "seed {seed}: logits relative difference {d}");
    }
}

/// FP8 activations (`ModelOptions::fp8_activations`, on devices with float8 matrices): the
/// prompt's rows quantized to e4m3 before every per-channel or per-tensor FP8 weight. A tiny
/// random model is the hard case (no outlier structure, every error passed on through three
/// layers), so the bound is loose; the GEMM itself is checked exactly in bellows-kernels.
#[test]
fn fp8_activations_stay_close_to_the_reference() {
    let (dir, _) = build("tiny_quant_fp8act", &quantized_spec());
    let Some(ctx) = gpu() else { return };
    if !ctx.info().coop_fp8.contains(&[16, 16, 16]) {
        eprintln!("skipped: no float8 cooperative matrices");
        return;
    }
    let reference = ReferenceModel::load(&dir).unwrap();
    let model = DenseModel::load(&ctx, &dir, options(64, 64)).unwrap();
    for seed in 0..3 {
        let p = prompt(23, seed);
        let want = reference.forward(&p).unwrap().logits;
        let got = gpu_logits(&model, &p, 64);
        let d = rel_diff(&got, &want);
        eprintln!("seed {seed}: logits relative difference {d}");
        assert_eq!(ops::argmax(&got), ops::argmax(&want), "seed {seed}");
        assert!(d < 0.15, "seed {seed}: logits relative difference {d}");
    }
}

/// `--kv-cache-dtype fp8`: the KV cache stored as e4m3 stays close to the f32 reference (no
/// per-tensor scales, as vLLM's default), also when the prompt is fed in chunks.
#[test]
fn fp8_kv_cache_stays_close() {
    let spec = Spec {
        model_type: "qwen3",
        layers: 2,
        formats: vec![[Format::Bf16; 4]; 2],
        extra: "",
    };
    let (dir, _) = build("tiny_kv", &spec);
    let Some(ctx) = gpu() else { return };
    let reference = ReferenceModel::load(&dir).unwrap();
    let model = DenseModel::load(
        &ctx,
        &dir,
        ModelOptions {
            kv: KvFormat::Fp8,
            ..options(64, 64)
        },
    )
    .unwrap();
    let p = prompt(40, 4);
    let want = reference.forward(&p).unwrap().logits;
    for chunk in [64, 7] {
        let got = gpu_logits(&model, &p, chunk);
        let cos = ops::cosine(&got, &want);
        assert!(cos > 0.999, "chunks of {chunk}: cosine {cos}");
        assert_eq!(ops::argmax(&got), ops::argmax(&want), "chunks of {chunk}");
    }
}

/// A pass of 1,100 rows through 4 layers is cut into GPU submissions of 3 and 1 layers (4096
/// rows x layers each); the result equals the reference.
#[test]
fn long_passes_are_split_into_submissions() {
    let spec = Spec {
        model_type: "llama",
        layers: 4,
        formats: vec![[Format::Bf16; 4]; 4],
        extra: "",
    };
    let (dir, _) = build("tiny_split", &spec);
    let Some(ctx) = gpu() else { return };
    let reference = ReferenceModel::load(&dir).unwrap();
    let model = DenseModel::load(&ctx, &dir, options(1152, 1152)).unwrap();
    let p = prompt(1100, 9);
    let want = reference.forward(&p).unwrap().logits;
    let got = gpu_logits(&model, &p, 1152);
    assert_eq!(ops::argmax(&got), ops::argmax(&want));
    let d = rel_diff(&got, &want);
    assert!(d < 2e-3, "logits relative difference {d}");
}

/// Llama with llama3 rope scaling (an original context of 32, so the prompt reaches the scaled
/// band), and Mistral: within its sliding window it is plain attention; a longer
/// `max_model_len` is refused.
#[test]
fn llama3_rope_and_mistral_window() {
    let llama = Spec {
        model_type: "llama",
        layers: 2,
        formats: vec![[Format::Bf16; 4]; 2],
        extra: r#", "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 32}"#,
    };
    let mistral = Spec {
        model_type: "mistral",
        layers: 2,
        formats: vec![[Format::Bf16; 4]; 2],
        extra: r#", "sliding_window": 64"#,
    };
    let (llama_dir, _) = build("tiny_llama3", &llama);
    let (mistral_dir, _) = build("tiny_mistral", &mistral);
    let Some(ctx) = gpu() else { return };
    for dir in [&llama_dir, &mistral_dir] {
        let reference = ReferenceModel::load(dir).unwrap();
        let model = DenseModel::load(&ctx, dir, options(64, 64)).unwrap();
        let p = prompt(60, 2);
        let want = reference.forward(&p).unwrap().logits;
        let got = gpu_logits(&model, &p, 64);
        assert_eq!(ops::argmax(&got), ops::argmax(&want), "{}", dir.display());
        let d = rel_diff(&got, &want);
        assert!(
            d < 2e-3,
            "{}: logits relative difference {d}",
            dir.display()
        );
    }
    let refused = DenseModel::load(&ctx, &mistral_dir, options(128, 64))
        .err()
        .unwrap();
    assert!(
        refused.to_string().contains("sees 64 tokens back"),
        "{refused}"
    );
}

/// A GGUF tensor: name, ggml type id, ggml dims (innermost first), bytes.
type GgufTensor = (String, u32, Vec<u64>, Vec<u8>);

/// GGUF v3 bytes: `arch` metadata for the tiny shape (plus `extra` u32 keys under `arch.`),
/// then the tensors (32-byte aligned).
fn gguf_bytes(arch: &str, layers: usize, extra: &[(&str, u32)], tensors: &[GgufTensor]) -> Vec<u8> {
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    let string = |f: &mut Vec<u8>, s: &str| {
        f.extend((s.len() as u64).to_le_bytes());
        f.extend(s.as_bytes());
    };
    let mut u32s: Vec<(String, u32)> = [
        ("block_count", layers as u32),
        ("embedding_length", HIDDEN as u32),
        ("feed_forward_length", INTER as u32),
        ("attention.head_count", HEADS as u32),
        ("attention.head_count_kv", KV_HEADS as u32),
        ("context_length", 4096),
    ]
    .iter()
    .chain(extra)
    .map(|(k, v)| (format!("{arch}.{k}"), *v))
    .collect();
    u32s.push(("tokenizer.ggml.eos_token_id".into(), 0));
    let f32s = [
        (format!("{arch}.rope.freq_base"), 10_000.0f32),
        (format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6),
    ];
    f.extend((tensors.len() as u64).to_le_bytes());
    f.extend(((1 + u32s.len() + f32s.len()) as u64).to_le_bytes());
    string(&mut f, "general.architecture");
    f.extend(8u32.to_le_bytes());
    string(&mut f, arch);
    for (k, v) in &u32s {
        string(&mut f, k);
        f.extend(4u32.to_le_bytes());
        f.extend(v.to_le_bytes());
    }
    for (k, v) in &f32s {
        string(&mut f, k);
        f.extend(6u32.to_le_bytes());
        f.extend(v.to_le_bytes());
    }
    let mut offset = 0u64;
    for (name, ty, dims, bytes) in tensors {
        string(&mut f, name);
        f.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            f.extend(d.to_le_bytes());
        }
        f.extend(ty.to_le_bytes());
        f.extend(offset.to_le_bytes());
        offset = (offset + bytes.len() as u64).div_ceil(32) * 32;
    }
    f.resize(f.len().div_ceil(32) * 32, 0);
    for (_, _, _, bytes) in tensors {
        f.extend(bytes);
        f.resize(f.len().div_ceil(32) * 32, 0);
    }
    f
}

/// Encodes `values` as ggml type `ty` and returns (bytes, the values as the file holds them).
fn gguf_encode(ty: u32, values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    use bellows_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_f16};
    match ty {
        0 => (f32_bytes(values), values.to_vec()),
        1 => {
            let h: Vec<u16> = values.iter().map(|&v| f32_to_f16(v)).collect();
            (
                h.iter().flat_map(|x| x.to_le_bytes()).collect(),
                h.iter().map(|&x| f16_to_f32(x)).collect(),
            )
        }
        30 => {
            let h: Vec<u16> = values.iter().map(|&v| f32_to_bf16(v)).collect();
            (
                h.iter().flat_map(|x| x.to_le_bytes()).collect(),
                h.iter().map(|&x| bf16_to_f32(x)).collect(),
            )
        }
        8 => {
            // Q8_0: blocks of 32 = f16 scale + 32 i8.
            let (mut bytes, mut held) = (Vec::new(), Vec::new());
            for block in values.chunks(32) {
                let d = f32_to_f16(block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0);
                let df = f16_to_f32(d);
                bytes.extend(d.to_le_bytes());
                for &v in block {
                    let q = if df == 0.0 {
                        0
                    } else {
                        (v / df).round().clamp(-127.0, 127.0) as i8
                    };
                    bytes.push(q.cast_unsigned());
                    held.push(df * f32::from(q));
                }
            }
            (bytes, held)
        }
        other => panic!("type {other}"),
    }
}

/// llama.cpp's rotary row order for `heads` heads of `n / heads` rows: HF row `r` is file row
/// `perm(r)`.
fn rotary_row(r: usize, n: usize, heads: usize) -> usize {
    let d = n / heads;
    let (h, w) = (r / d, r % d);
    h * d + 2 * (w % (d / 2)) + w / (d / 2)
}

/// A GGUF file and its safetensors twin (F32, HF names and order, the values the GGUF holds).
struct GgufTwin {
    rng: Rng,
    tensors: Vec<GgufTensor>,
    twin: Writer,
}

impl GgufTwin {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng(seed),
            tensors: Vec::new(),
            twin: Writer::new(0),
        }
    }

    fn values(&mut self, len: usize, k: usize, norm: bool) -> Vec<f32> {
        let a = if norm { 0.2 } else { 1.5 / (k as f32).sqrt() };
        (0..len)
            .map(|_| if norm { 1.0 } else { 0.0 } + self.rng.uniform(a))
            .collect()
    }

    /// One tensor `[n, k]` (a norm when `n == 1`), with q/k rows permuted for `heads > 0`.
    fn plain(&mut self, hf: &str, gg: &str, n: usize, k: usize, ty: u32, heads: usize) {
        let norm = n == 1;
        let hf_values = self.values(n * k, k, norm);
        let mut file_order = hf_values.clone();
        if heads > 0 {
            for r in 0..n {
                let to = rotary_row(r, n, heads);
                file_order[to * k..(to + 1) * k].copy_from_slice(&hf_values[r * k..(r + 1) * k]);
            }
        }
        let (bytes, held) = gguf_encode(ty, &file_order);
        let mut held_hf = held.clone();
        if heads > 0 {
            for r in 0..n {
                let from = rotary_row(r, n, heads);
                held_hf[r * k..(r + 1) * k].copy_from_slice(&held[from * k..(from + 1) * k]);
            }
        }
        let dims = if norm {
            vec![k as u64]
        } else {
            vec![k as u64, n as u64]
        };
        self.tensors.push((gg.to_string(), ty, dims, bytes));
        let shape = if norm { vec![k] } else { vec![n, k] };
        self.twin.put(hf, "F32", &shape, f32_bytes(&held_hf));
        self.twin.expected.insert(hf.to_string(), held_hf);
    }

    /// A 1-D GGUF tensor `[k]` that HF stores as one row `[1, k]` (the shared expert's gate).
    fn row(&mut self, hf: &str, gg: &str, k: usize) {
        let values = self.values(k, k, false);
        self.tensors
            .push((gg.to_string(), 0, vec![k as u64], f32_bytes(&values)));
        self.twin.put(hf, "F32", &[1, k], f32_bytes(&values));
        self.twin.expected.insert(hf.to_string(), values);
    }

    /// A stacked expert tensor `[experts, n, k]` (`gg`), one HF tensor per expert: `hf(e)`.
    fn experts(
        &mut self,
        hf: &dyn Fn(usize) -> String,
        gg: &str,
        experts: usize,
        n: usize,
        k: usize,
        ty: u32,
    ) {
        let values = self.values(experts * n * k, k, false);
        let (bytes, held) = gguf_encode(ty, &values);
        self.tensors.push((
            gg.to_string(),
            ty,
            vec![k as u64, n as u64, experts as u64],
            bytes,
        ));
        for e in 0..experts {
            let part = held[e * n * k..(e + 1) * n * k].to_vec();
            self.twin.put(&hf(e), "F32", &[n, k], f32_bytes(&part));
            self.twin.expected.insert(hf(e), part);
        }
    }

    /// Writes `<name>.gguf` and the twin directory; returns (gguf path, twin dir, expected).
    fn write(
        self,
        name: &str,
        arch: &str,
        layers: usize,
        extra: &[(&str, u32)],
        config: &str,
    ) -> (PathBuf, PathBuf, HashMap<String, Vec<f32>>) {
        let (dir, expected) = self.twin.write(&format!("{name}_twin"), config);
        let path = dir.with_file_name(format!("{name}.gguf"));
        std::fs::write(&path, gguf_bytes(arch, layers, extra, &self.tensors)).unwrap();
        (path, dir, expected)
    }
}

/// Every HF tensor read from the GGUF equals the twin's; the GPU running the GGUF matches the
/// CPU reference running the twin within `tol`.
fn check_gguf_twin(
    path: &std::path::Path,
    twin: &std::path::Path,
    expected: &HashMap<String, Vec<f32>>,
    tol: f32,
) {
    let ckpt = Checkpoint::open(path).unwrap();
    for (name, want) in expected {
        assert_eq!(&ckpt.f32(name).unwrap(), want, "{name}");
    }
    let (g, t) = (
        bellows_model::config::ModelConfig::from_dir(path).unwrap(),
        bellows_model::config::ModelConfig::from_dir(twin).unwrap(),
    );
    assert_eq!(
        (
            g.layers, g.heads, g.kv_heads, g.head_dim, g.vocab, g.qk_norm
        ),
        (
            t.layers, t.heads, t.kv_heads, t.head_dim, t.vocab, t.qk_norm
        )
    );
    assert_eq!(
        g.moe
            .map(|m| (m.experts, m.top_k, m.intermediate, m.shared_intermediate)),
        t.moe
            .map(|m| (m.experts, m.top_k, m.intermediate, m.shared_intermediate))
    );
    assert_eq!(g.eos_tokens, [0]);

    let Some(ctx) = gpu() else { return };
    let reference = ReferenceModel::load(twin).unwrap();
    let model = DenseModel::load(&ctx, path, options(64, 64)).unwrap();
    let wants: Vec<Vec<f32>> = (0..8)
        .map(|seed| reference.forward(&prompt(30, seed)).unwrap().logits)
        .collect();
    for chunk in [64, 5, 1] {
        // At most one prompt off: a MoE router near-tie (see the safetensors MoE test).
        let mut off = Vec::new();
        for (seed, want) in wants.iter().enumerate() {
            let got = gpu_logits(&model, &prompt(30, seed as u32), chunk);
            let d = rel_diff(&got, want);
            if d >= tol || ops::argmax(&got) != ops::argmax(want) {
                off.push((seed, d));
            }
        }
        assert!(
            off.len() <= 1,
            "{}, chunks of {chunk}: prompts off (seed, relative difference) {off:?}",
            path.display()
        );
    }
}

/// A llama GGUF file (F32, F16, BF16 and `Q8_0` tensors; `q`/`k` rows in llama.cpp's rotary
/// order) and its safetensors twin: every HF tensor read from the GGUF equals the twin's, the
/// configs agree, and the GPU running the GGUF matches the CPU reference running the twin.
#[test]
fn gguf_file_matches_its_safetensors_twin() {
    let layers = 2;
    let mut g = GgufTwin::new(42);
    g.plain(
        "model.embed_tokens.weight",
        "token_embd.weight",
        VOCAB,
        HIDDEN,
        1,
        0,
    );
    g.plain("model.norm.weight", "output_norm.weight", 1, HIDDEN, 0, 0);
    g.plain("lm_head.weight", "output.weight", VOCAB, HIDDEN, 8, 0);
    for l in 0..layers {
        let (h, b) = (
            |s: &str| format!("model.layers.{l}.{s}"),
            |s: &str| format!("blk.{l}.{s}"),
        );
        g.plain(
            &h("input_layernorm.weight"),
            &b("attn_norm.weight"),
            1,
            HIDDEN,
            0,
            0,
        );
        g.plain(
            &h("post_attention_layernorm.weight"),
            &b("ffn_norm.weight"),
            1,
            HIDDEN,
            0,
            0,
        );
        g.plain(
            &h("self_attn.q_proj.weight"),
            &b("attn_q.weight"),
            HEADS * HEAD_DIM,
            HIDDEN,
            30,
            HEADS,
        );
        g.plain(
            &h("self_attn.k_proj.weight"),
            &b("attn_k.weight"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            8,
            KV_HEADS,
        );
        g.plain(
            &h("self_attn.v_proj.weight"),
            &b("attn_v.weight"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            1,
            0,
        );
        g.plain(
            &h("self_attn.o_proj.weight"),
            &b("attn_output.weight"),
            HIDDEN,
            HEADS * HEAD_DIM,
            0,
            0,
        );
        g.plain(
            &h("mlp.gate_proj.weight"),
            &b("ffn_gate.weight"),
            INTER,
            HIDDEN,
            8,
            0,
        );
        g.plain(
            &h("mlp.up_proj.weight"),
            &b("ffn_up.weight"),
            INTER,
            HIDDEN,
            30,
            0,
        );
        g.plain(
            &h("mlp.down_proj.weight"),
            &b("ffn_down.weight"),
            HIDDEN,
            INTER,
            1,
            0,
        );
    }
    let config = format!(
        r#"{{"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": {HIDDEN}, "intermediate_size": {INTER},
            "num_hidden_layers": {layers}, "num_attention_heads": {HEADS}, "num_key_value_heads": {KV_HEADS},
            "head_dim": {HEAD_DIM}, "vocab_size": {VOCAB}, "rope_theta": 10000, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096, "tie_word_embeddings": false, "eos_token_id": 0}}"#
    );
    let (path, twin, expected) = g.write("tiny_llama", "llama", layers, &[], &config);
    // F32 and F16 weights are kept as bf16 on the GPU (the f32 reference keeps them exact):
    // the safetensors twin on the GPU lands as far off (7e-3 to 1.1e-2 measured).
    check_gguf_twin(&path, &twin, &expected, 1.5e-2);
}

const EXPERTS: usize = 8;
const TOP_K: usize = 2;
const MOE_INTER: usize = 128;
/// The shared expert's width: different from `MOE_INTER` and `INTER`, so mixing them up fails.
const SHARED_INTER: usize = 96;

/// A `qwen3_moe` checkpoint: every layer sparse, its experts in `formats[layer]` (gate/up,
/// down); attention and the router in bf16.
fn build_moe(name: &str, formats: &[[Format; 2]]) -> (PathBuf, HashMap<String, Vec<f32>>) {
    let mut w = Writer::new(
        name.bytes()
            .fold(11u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b))),
    );
    w.bf16("model.embed_tokens.weight", &[VOCAB, HIDDEN], 0.0, 1.0);
    for (l, f) in formats.iter().enumerate() {
        let p = format!("model.layers.{l}.");
        w.bf16(&format!("{p}input_layernorm.weight"), &[HIDDEN], 1.0, 0.2);
        w.bf16(
            &format!("{p}post_attention_layernorm.weight"),
            &[HIDDEN],
            1.0,
            0.2,
        );
        w.linear(
            &format!("{p}self_attn.q_proj.weight"),
            HEADS * HEAD_DIM,
            HIDDEN,
            Format::Bf16,
        );
        w.linear(
            &format!("{p}self_attn.k_proj.weight"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            Format::Bf16,
        );
        w.linear(
            &format!("{p}self_attn.v_proj.weight"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            Format::Bf16,
        );
        w.linear(
            &format!("{p}self_attn.o_proj.weight"),
            HIDDEN,
            HEADS * HEAD_DIM,
            Format::Bf16,
        );
        w.bf16(
            &format!("{p}self_attn.q_norm.weight"),
            &[HEAD_DIM],
            1.0,
            0.2,
        );
        w.bf16(
            &format!("{p}self_attn.k_norm.weight"),
            &[HEAD_DIM],
            1.0,
            0.2,
        );
        w.linear(
            &format!("{p}mlp.gate.weight"),
            EXPERTS,
            HIDDEN,
            Format::Bf16,
        );
        for e in 0..EXPERTS {
            w.linear(
                &format!("{p}mlp.experts.{e}.gate_proj.weight"),
                MOE_INTER,
                HIDDEN,
                f[0],
            );
            w.linear(
                &format!("{p}mlp.experts.{e}.up_proj.weight"),
                MOE_INTER,
                HIDDEN,
                f[0],
            );
            w.linear(
                &format!("{p}mlp.experts.{e}.down_proj.weight"),
                HIDDEN,
                MOE_INTER,
                f[1],
            );
        }
    }
    w.bf16("model.norm.weight", &[HIDDEN], 1.0, 0.2);
    w.linear("lm_head.weight", VOCAB, HIDDEN, Format::Bf16);
    let config = format!(
        r#"{{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_size": {HIDDEN}, "intermediate_size": {INTER},
            "num_hidden_layers": {}, "num_attention_heads": {HEADS}, "num_key_value_heads": {KV_HEADS},
            "head_dim": {HEAD_DIM}, "vocab_size": {VOCAB}, "rope_theta": 10000, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096, "tie_word_embeddings": false, "eos_token_id": 0,
            "num_experts": {EXPERTS}, "num_experts_per_tok": {TOP_K}, "moe_intermediate_size": {MOE_INTER},
            "norm_topk_prob": true, "decoder_sparse_step": 1, "mlp_only_layers": [],
            "quantization_config": {{"weight_block_size": [128, 128]}}}}"#,
        formats.len()
    );
    w.write(name, &config)
}

/// `MoE` experts in every safetensors format (bf16, FP8 block and per-channel, int4 symmetric
/// and asymmetric, AWQ): they dequantize to the values written, and the GPU's grouped expert
/// matmul (whole prompt) and matvec (chunks of 5 and 1: decode rows, each picking its own
/// experts) match the CPU reference.
///
/// A router near-tie (two experts within the GPU's rounding of each other) flips the choice
/// and moves the logits by ~1e-2 whatever the format, by ~0.3 when the flip is on the last
/// token (the one compared). The whole-prompt pass runs on the f16-input expert GEMM, whose
/// rounding differs from the f32 matvec's: in `tiny_moe_3_2`, seed 7 flips there (0.33; the
/// matvec gives the same 0.35 with an fp8 KV cache instead), beside seed 4's tie. So two prompts
/// of the 8 may be off; a format or kernel bug shows in all of them (the others stay near 1e-3).
#[test]
fn moe_experts_in_every_format_match_the_reference() {
    use Format::*;
    let ctx = gpu();
    for f in [
        [Bf16, Bf16],
        [Fp8Block, Fp8Channel],
        [Fp8Channel, Fp8Block],
        [Int4Sym, Int4Asym],
        [Int4Asym, Int4Sym],
        [Awq, Awq],
    ] {
        let name = format!("tiny_moe_{}_{}", f[0] as u8, f[1] as u8);
        let (dir, expected) = build_moe(&name, &[f, f]);
        let ckpt = Checkpoint::open(&dir).unwrap();
        for (tensor, want) in &expected {
            assert_eq!(&ckpt.f32(tensor).unwrap(), want, "{tensor}");
        }
        let Some(ctx) = &ctx else { continue };
        let reference = ReferenceModel::load(&dir).unwrap();
        let model = DenseModel::load(ctx, &dir, options(64, 64)).unwrap();
        let wants: Vec<Vec<f32>> = (0..8)
            .map(|seed| reference.forward(&prompt(21, seed)).unwrap().logits)
            .collect();
        for chunk in [64, 5, 1] {
            let mut off = Vec::new();
            for (seed, want) in wants.iter().enumerate() {
                let got = gpu_logits(&model, &prompt(21, seed as u32), chunk);
                let d = rel_diff(&got, want);
                if d >= 5e-3 || ops::argmax(&got) != ops::argmax(want) {
                    off.push((seed, d));
                }
            }
            assert!(
                off.len() <= 2,
                "{name}, chunks of {chunk}: prompts off (seed, relative difference) {off:?}"
            );
        }
    }
}

/// A `qwen3moe` GGUF with stacked experts (`ffn_*_exps`, `Q8_0` gate/up, F16 down, BF16 in the
/// second layer) and a shared expert (`ffn_*_shexp`, `Q8_0`/F16, its gate a 1-D F32
/// `ffn_gate_inp_shexp`), and its safetensors twin: each expert read from the stack equals the
/// twin's, and the GPU's GGUF expert kernels match the reference.
#[test]
#[allow(clippy::too_many_lines)]
fn moe_gguf_experts_match_their_twin() {
    let layers = 2;
    let mut g = GgufTwin::new(7);
    g.plain(
        "model.embed_tokens.weight",
        "token_embd.weight",
        VOCAB,
        HIDDEN,
        30,
        0,
    );
    g.plain("model.norm.weight", "output_norm.weight", 1, HIDDEN, 0, 0);
    g.plain("lm_head.weight", "output.weight", VOCAB, HIDDEN, 30, 0);
    for l in 0..layers {
        let (h, b) = (
            |s: &str| format!("model.layers.{l}.{s}"),
            |s: &str| format!("blk.{l}.{s}"),
        );
        g.plain(
            &h("input_layernorm.weight"),
            &b("attn_norm.weight"),
            1,
            HIDDEN,
            0,
            0,
        );
        g.plain(
            &h("post_attention_layernorm.weight"),
            &b("ffn_norm.weight"),
            1,
            HIDDEN,
            0,
            0,
        );
        g.plain(
            &h("self_attn.q_proj.weight"),
            &b("attn_q.weight"),
            HEADS * HEAD_DIM,
            HIDDEN,
            30,
            0,
        );
        g.plain(
            &h("self_attn.k_proj.weight"),
            &b("attn_k.weight"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            30,
            0,
        );
        g.plain(
            &h("self_attn.v_proj.weight"),
            &b("attn_v.weight"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            30,
            0,
        );
        g.plain(
            &h("self_attn.o_proj.weight"),
            &b("attn_output.weight"),
            HIDDEN,
            HEADS * HEAD_DIM,
            30,
            0,
        );
        g.plain(
            &h("self_attn.q_norm.weight"),
            &b("attn_q_norm.weight"),
            1,
            HEAD_DIM,
            0,
            0,
        );
        g.plain(
            &h("self_attn.k_norm.weight"),
            &b("attn_k_norm.weight"),
            1,
            HEAD_DIM,
            0,
            0,
        );
        g.plain(
            &h("mlp.gate.weight"),
            &b("ffn_gate_inp.weight"),
            EXPERTS,
            HIDDEN,
            0,
            0,
        );
        let (gate_up, down) = if l == 0 { (8, 1) } else { (30, 8) };
        for (proj, file, n, k, ty) in [
            ("gate_proj", "ffn_gate_exps", MOE_INTER, HIDDEN, gate_up),
            ("up_proj", "ffn_up_exps", MOE_INTER, HIDDEN, gate_up),
            ("down_proj", "ffn_down_exps", HIDDEN, MOE_INTER, down),
        ] {
            g.experts(
                &|e| format!("model.layers.{l}.mlp.experts.{e}.{proj}.weight"),
                &b(&format!("{file}.weight")),
                EXPERTS,
                n,
                k,
                ty,
            );
        }
        for (proj, file, n, k, ty) in [
            ("gate_proj", "ffn_gate_shexp", SHARED_INTER, HIDDEN, 8),
            ("up_proj", "ffn_up_shexp", SHARED_INTER, HIDDEN, 8),
            ("down_proj", "ffn_down_shexp", HIDDEN, SHARED_INTER, 1),
        ] {
            g.plain(
                &h(&format!("mlp.shared_expert.{proj}.weight")),
                &b(&format!("{file}.weight")),
                n,
                k,
                ty,
                0,
            );
        }
        g.row(
            &h("mlp.shared_expert_gate.weight"),
            &b("ffn_gate_inp_shexp.weight"),
            HIDDEN,
        );
    }
    let config = format!(
        r#"{{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_size": {HIDDEN}, "intermediate_size": {INTER},
            "num_hidden_layers": {layers}, "num_attention_heads": {HEADS}, "num_key_value_heads": {KV_HEADS},
            "head_dim": {HEAD_DIM}, "vocab_size": {VOCAB}, "rope_theta": 10000, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096, "tie_word_embeddings": false, "eos_token_id": 0,
            "num_experts": {EXPERTS}, "num_experts_per_tok": {TOP_K}, "moe_intermediate_size": {MOE_INTER},
            "norm_topk_prob": true, "shared_expert_intermediate_size": {SHARED_INTER}}}"#
    );
    let extra = [
        ("expert_count", EXPERTS as u32),
        ("expert_used_count", TOP_K as u32),
        ("expert_feed_forward_length", MOE_INTER as u32),
        ("expert_shared_feed_forward_length", SHARED_INTER as u32),
    ];
    let (path, twin, expected) = g.write("tiny_moe_gguf", "qwen3moe", layers, &extra, &config);
    // F32/F16 weights become bf16 on the GPU, as in the llama GGUF test.
    check_gguf_twin(&path, &twin, &expected, 1.5e-2);
}

/// A batch size whose workspace cannot fit is refused naming the options to lower, not with a
/// raw Vulkan allocation error.
#[test]
fn an_oversized_workspace_names_the_options() {
    let spec = Spec {
        model_type: "qwen3",
        layers: 1,
        formats: vec![[Format::Bf16; 4]],
        extra: "",
    };
    let (dir, _) = build("tiny_workspace", &spec);
    let Some(ctx) = gpu() else { return };
    let e = DenseModel::load(
        &ctx,
        &dir,
        ModelOptions {
            kv_blocks: Some(8),
            ..options(64, 50_000_000)
        },
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        e.contains("--max-num-batched-tokens 50000000") && e.contains("lower them"),
        "{e}"
    );
}

/// llama.cpp's tiled value-head order (Qwen3.5 GGUF files with more value than key heads) is
/// the HF order with the value heads permuted: HF head `g * ratio + r` (key head g) is tiled
/// head `r * k_heads + g`. A hybrid model written both ways (every per-value-head tensor
/// permuted, `bellows_v_heads_tiled` set) must give the same logits, on the CPU reference and
/// on the GPU's `DeltaNet` kernels, for a whole prompt and for decode rows (recurrent state).
#[test]
#[allow(clippy::too_many_lines)] // one model written two ways
fn tiled_value_heads_are_a_permutation() {
    const KH: usize = 2;
    const VH: usize = 4;
    const KD: usize = 128; // the GPU kernel's only head size (Qwen3.5's)
    const VD: usize = 128;
    const CONV: usize = 4;
    let (ratio, cd, vd) = (VH / KH, 2 * KH * KD + VH * VD, VH * VD);
    // HF head of tiled head b.
    let hf_head = |b: usize| (b % KH) * ratio + b / KH;
    let mut rng = Rng(99);
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, center: f32, a: f32| {
        let n: usize = shape.iter().product();
        let v = (0..n)
            .map(|_| bellows_core::dtype::bf16_to_f32(f32_to_bf16(center + rng.uniform(a))))
            .collect();
        tensors.push((name, shape, v));
    };
    let lin = |k: usize| 1.5 / (k as f32).sqrt();
    add(
        "model.embed_tokens.weight".into(),
        vec![VOCAB, HIDDEN],
        0.0,
        1.0,
    );
    for l in 0..2 {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        // Qwen3.5 norms are (1 + w).
        add(p("input_layernorm.weight"), vec![HIDDEN], 0.0, 0.2);
        add(p("post_attention_layernorm.weight"), vec![HIDDEN], 0.0, 0.2);
        if l == 0 {
            add(
                p("linear_attn.in_proj_qkv.weight"),
                vec![cd, HIDDEN],
                0.0,
                lin(HIDDEN),
            );
            add(
                p("linear_attn.in_proj_z.weight"),
                vec![vd, HIDDEN],
                0.0,
                lin(HIDDEN),
            );
            add(
                p("linear_attn.in_proj_b.weight"),
                vec![VH, HIDDEN],
                0.0,
                lin(HIDDEN),
            );
            add(
                p("linear_attn.in_proj_a.weight"),
                vec![VH, HIDDEN],
                0.0,
                lin(HIDDEN),
            );
            add(p("linear_attn.conv1d.weight"), vec![cd, 1, CONV], 0.0, 0.5);
            add(p("linear_attn.A_log"), vec![VH], 0.0, 1.0);
            add(p("linear_attn.dt_bias"), vec![VH], 0.0, 1.0);
            add(p("linear_attn.norm.weight"), vec![VD], 1.0, 0.2);
            add(
                p("linear_attn.out_proj.weight"),
                vec![HIDDEN, vd],
                0.0,
                lin(vd),
            );
        } else {
            add(
                p("self_attn.q_proj.weight"),
                vec![HEADS * HEAD_DIM, HIDDEN],
                0.0,
                lin(HIDDEN),
            );
            add(
                p("self_attn.k_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, HIDDEN],
                0.0,
                lin(HIDDEN),
            );
            add(
                p("self_attn.v_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, HIDDEN],
                0.0,
                lin(HIDDEN),
            );
            add(
                p("self_attn.o_proj.weight"),
                vec![HIDDEN, HEADS * HEAD_DIM],
                0.0,
                lin(HEADS * HEAD_DIM),
            );
            add(p("self_attn.q_norm.weight"), vec![HEAD_DIM], 0.0, 0.2);
            add(p("self_attn.k_norm.weight"), vec![HEAD_DIM], 0.0, 0.2);
        }
        add(
            p("mlp.gate_proj.weight"),
            vec![INTER, HIDDEN],
            0.0,
            lin(HIDDEN),
        );
        add(
            p("mlp.up_proj.weight"),
            vec![INTER, HIDDEN],
            0.0,
            lin(HIDDEN),
        );
        add(
            p("mlp.down_proj.weight"),
            vec![HIDDEN, INTER],
            0.0,
            lin(INTER),
        );
    }
    add("model.norm.weight".into(), vec![HIDDEN], 0.0, 0.2);
    add(
        "lm_head.weight".into(),
        vec![VOCAB, HIDDEN],
        0.0,
        lin(HIDDEN),
    );

    // Tiled copy: rows (or, for out_proj, columns) of `per` values per value head, from `at`.
    let permute_rows = |v: &[f32], cols: usize, at: usize, per: usize| -> Vec<f32> {
        let mut out = v.to_vec();
        for b in 0..VH {
            let (to, from) = ((at + b * per) * cols, (at + hf_head(b) * per) * cols);
            out[to..to + per * cols].copy_from_slice(&v[from..from + per * cols]);
        }
        out
    };
    let tiled: Vec<(String, Vec<usize>, Vec<f32>)> = tensors
        .iter()
        .map(|(name, shape, v)| {
            let short = name.rsplit_once("linear_attn.").map_or("", |(_, s)| s);
            let v = match short {
                "in_proj_qkv.weight" => permute_rows(v, HIDDEN, 2 * KH * KD, VD),
                "conv1d.weight" => permute_rows(v, CONV, 2 * KH * KD, VD),
                "in_proj_z.weight" => permute_rows(v, HIDDEN, 0, VD),
                "in_proj_b.weight" | "in_proj_a.weight" => permute_rows(v, HIDDEN, 0, 1),
                "A_log" | "dt_bias" => permute_rows(v, 1, 0, 1),
                "out_proj.weight" => {
                    let mut out = v.clone();
                    for r in 0..HIDDEN {
                        for b in 0..VH {
                            let (to, from) = (r * vd + b * VD, r * vd + hf_head(b) * VD);
                            out[to..to + VD].copy_from_slice(&v[from..from + VD]);
                        }
                    }
                    out
                }
                _ => v.clone(),
            };
            (name.clone(), shape.clone(), v)
        })
        .collect();
    let config = |tiled: bool| {
        format!(
            r#"{{"architectures": ["Tiny"], "model_type": "qwen3_5_text", "hidden_size": {HIDDEN}, "intermediate_size": {INTER},
                "num_hidden_layers": 2, "num_attention_heads": {HEADS}, "num_key_value_heads": {KV_HEADS},
                "head_dim": {HEAD_DIM}, "vocab_size": {VOCAB}, "rope_theta": 10000, "rms_norm_eps": 1e-6,
                "max_position_embeddings": 4096, "tie_word_embeddings": false, "eos_token_id": 0,
                "layer_types": ["linear_attention", "full_attention"], "linear_num_key_heads": {KH},
                "linear_num_value_heads": {VH}, "linear_key_head_dim": {KD}, "linear_value_head_dim": {VD},
                "linear_conv_kernel_dim": {CONV}, "bellows_v_heads_tiled": {tiled}}}"#
        )
    };
    let write = |name: &str, ts: &[(String, Vec<usize>, Vec<f32>)], tiled: bool| {
        let mut w = Writer::new(0);
        for (n, shape, v) in ts {
            w.put(n, "F32", shape, f32_bytes(v));
        }
        w.write(name, &config(tiled)).0
    };
    let (hf_dir, tiled_dir) = (
        write("tiny_qwen35_hf", &tensors, false),
        write("tiny_qwen35_tiled", &tiled, true),
    );
    assert!(
        bellows_model::config::ModelConfig::from_dir(&tiled_dir)
            .unwrap()
            .linear
            .unwrap()
            .tiled
    );

    let hf = ReferenceModel::load(&hf_dir).unwrap();
    let tiled_ref = ReferenceModel::load(&tiled_dir).unwrap();
    let wants: Vec<Vec<f32>> = (0..3)
        .map(|seed| hf.forward(&prompt(25, seed)).unwrap().logits)
        .collect();
    for (seed, want) in wants.iter().enumerate() {
        let got = tiled_ref.forward(&prompt(25, seed as u32)).unwrap().logits;
        let d = rel_diff(&got, want);
        assert!(d < 1e-5, "reference, seed {seed}: tiled vs HF order {d}");
    }
    let Some(ctx) = gpu() else { return };
    for dir in [&hf_dir, &tiled_dir] {
        let model = DenseModel::load(&ctx, dir, options(64, 64)).unwrap();
        for (seed, want) in wants.iter().enumerate() {
            for chunk in [64, 1] {
                let got = gpu_logits(&model, &prompt(25, seed as u32), chunk);
                assert_eq!(
                    ops::argmax(&got),
                    ops::argmax(want),
                    "{}: seed {seed}, chunks of {chunk}",
                    dir.display()
                );
                let d = rel_diff(&got, want);
                assert!(
                    d < 2e-3,
                    "{}: seed {seed}, chunks of {chunk}: {d}",
                    dir.display()
                );
            }
        }
    }
}

/// A safetensors file's tensors: (name, dtype, shape, bytes), in file order.
type StTensor = (String, String, Vec<usize>, Vec<u8>);

fn read_st(dir: &std::path::Path) -> Vec<StTensor> {
    let file = std::fs::read(dir.join("model.safetensors")).unwrap();
    let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header = quench_serde::json::parse(std::str::from_utf8(&file[8..8 + n]).unwrap()).unwrap();
    let data = &file[8 + n..];
    let mut out: Vec<(usize, StTensor)> = header
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| *k != "__metadata__")
        .map(|(k, v)| {
            let off: Vec<usize> = v["data_offsets"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            let shape = v["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            (
                off[0],
                (
                    k.clone(),
                    v["dtype"].as_str().unwrap().to_string(),
                    shape,
                    data[off[0]..off[1]].to_vec(),
                ),
            )
        })
        .collect();
    out.sort_by_key(|(o, _)| *o);
    out.into_iter().map(|(_, t)| t).collect()
}

fn write_st(dir: &std::path::Path, tensors: &[StTensor]) {
    let mut header = quench_serde::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            quench_serde::json!({"dtype": dtype.as_str(), "shape": shape.clone(), "data_offsets": [start, data.len()]}),
        );
    }
    let mut text = quench_serde::json::to_string(&quench_serde::Value::Object(header));
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut file = (text.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(text.as_bytes());
    file.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
}

/// A config key bellows does not implement is refused by name, not ignored.
#[test]
fn unknown_config_keys_are_refused() {
    let spec = Spec {
        model_type: "qwen3",
        layers: 1,
        formats: vec![[Format::Bf16; 4]],
        extra: r#", "first_k_dense_replace": 1, "hidden_act": "gelu""#,
    };
    let (dir, _) = build("tiny_unknown_key", &spec);
    let c = bellows_model::config::ModelConfig::from_dir(&dir).unwrap();
    let e = c.check_dense().unwrap_err().to_string();
    assert!(
        e.contains("config key first_k_dense_replace (not implemented)")
            && e.contains("config hidden_act = \"gelu\""),
        "{e}"
    );
    // A family bellows does not know names the known ones.
    let spec = Spec {
        model_type: "qwen3_next",
        extra: "",
        ..spec
    };
    let (dir, _) = build("tiny_unknown_family", &spec);
    let e = bellows_model::config::ModelConfig::from_dir(&dir)
        .unwrap()
        .check_dense()
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("qwen3_next") && e.contains("known families: llama"),
        "{e}"
    );
}

/// GGUF: a metadata key bellows does not know (`expert_group_count`), and a tensor nothing
/// maps (gpt-oss attention sinks), are refused by name.
#[test]
fn unknown_gguf_keys_and_tensors_are_refused() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join("tiny_unknown_meta.gguf");
    std::fs::write(
        &path,
        gguf_bytes("qwen3", 1, &[("expert_group_count", 8)], &[]),
    )
    .unwrap();
    let e = bellows_model::config::ModelConfig::from_dir(&path)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("qwen3.expert_group_count (not implemented)"),
        "{e}"
    );
    let path = dir.join("tiny_unknown_tensor.gguf");
    let (bytes, _) = gguf_encode(0, &vec![0.5; HIDDEN * 4]);
    let tensors: Vec<GgufTensor> = (0..2)
        .map(|l| {
            (
                format!("blk.{l}.attn_sinks.weight"),
                0,
                vec![HIDDEN as u64, 4],
                bytes.clone(),
            )
        })
        .collect();
    std::fs::write(&path, gguf_bytes("qwen3", 2, &[], &tensors)).unwrap();
    let e = Checkpoint::open(&path).unwrap_err().to_string();
    assert!(
        e.contains("tensors bellows does not use: blk.N.attn_sinks.weight"),
        "{e}"
    );
}

/// A checkpoint tensor the loader did not read (here a shared expert next to a dense MLP) makes
/// the load fail, naming it once for all layers.
#[test]
fn unread_tensors_are_refused() {
    let Some(ctx) = gpu() else { return };
    let spec = Spec {
        model_type: "qwen3",
        layers: 2,
        formats: vec![[Format::Bf16; 4]; 2],
        extra: "",
    };
    let (dir, _) = build("tiny_unread", &spec);
    assert!(DenseModel::load(&ctx, &dir, options(64, 64)).is_ok());
    let mut tensors = read_st(&dir);
    for l in 0..2 {
        tensors.push((
            format!("model.layers.{l}.mlp.shared_expert.up_proj.weight"),
            "BF16".into(),
            vec![4, HIDDEN],
            vec![0; 8 * HIDDEN],
        ));
    }
    write_st(&dir, &tensors);
    let e = DenseModel::load(&ctx, &dir, options(64, 64))
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("tensors bellows does not use: model.layers.N.mlp.shared_expert.up_proj.weight"),
        "{e}"
    );
}

/// Experts stored fused (transformers 5: `experts.gate_up_proj [E, 2I, H]`, gate rows first;
/// `experts.down_proj [E, H, I]`) read as the same per-expert tensors as the unfused file.
#[test]
fn fused_experts_read_as_per_expert_tensors() {
    let (dir, _) = build_moe("tiny_moe_unfused", &[[Format::Bf16, Format::Bf16]; 2]);
    let fused_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("tiny_moe_fused");
    let _ = std::fs::remove_dir_all(&fused_dir);
    std::fs::create_dir_all(&fused_dir).unwrap();
    std::fs::copy(dir.join("config.json"), fused_dir.join("config.json")).unwrap();
    let tensors = read_st(&dir);
    let get = |n: &str| tensors.iter().find(|t| t.0 == n).unwrap().3.clone();
    let mut fused: Vec<StTensor> = tensors
        .iter()
        .filter(|t| !t.0.contains(".experts."))
        .cloned()
        .collect();
    for l in 0..2 {
        let p = format!("model.layers.{l}.mlp.experts.");
        let (mut gate_up, mut down) = (Vec::new(), Vec::new());
        for e in 0..EXPERTS {
            gate_up.extend(get(&format!("{p}{e}.gate_proj.weight")));
            gate_up.extend(get(&format!("{p}{e}.up_proj.weight")));
            down.extend(get(&format!("{p}{e}.down_proj.weight")));
        }
        fused.push((
            format!("{p}gate_up_proj"),
            "BF16".into(),
            vec![EXPERTS, 2 * MOE_INTER, HIDDEN],
            gate_up,
        ));
        fused.push((
            format!("{p}down_proj"),
            "BF16".into(),
            vec![EXPERTS, HIDDEN, MOE_INTER],
            down,
        ));
    }
    write_st(&fused_dir, &fused);
    let (a, b) = (
        Checkpoint::open(&dir).unwrap(),
        Checkpoint::open(&fused_dir).unwrap(),
    );
    let mut names: Vec<&str> = a.names().collect();
    names.sort_unstable();
    let mut fnames: Vec<&str> = b.names().collect();
    fnames.sort_unstable();
    assert_eq!(names, fnames);
    for n in &names {
        assert_eq!(a.f32(n).unwrap(), b.f32(n).unwrap(), "{n}");
    }
    assert_eq!(b.unread(|_| false), Vec::<String>::new());
}
