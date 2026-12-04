//! Load-time checks on small generated files (no GPU, no downloaded model): the config reader's
//! refusals and the checkpoint's FP8 block size and GPTQ detection.

use bellows_model::Error;
use bellows_model::config::ModelConfig;
use bellows_model::safetensors::Checkpoint;
use std::path::PathBuf;

/// A fresh directory under the target dir for one test.
fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const BASE: &str = r#""hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 256"#;

fn config(name: &str, extra: &str) -> Result<ModelConfig, Error> {
    let d = dir(name);
    std::fs::write(d.join("config.json"), format!("{{{BASE}, {extra}}}")).unwrap();
    ModelConfig::from_dir(&d)
}

#[test]
fn sliding_window_is_read_unless_disabled() {
    let mistral = config(
        "cfg_mistral",
        r#""model_type": "mistral", "sliding_window": 4096"#,
    )
    .unwrap();
    assert_eq!(mistral.sliding_window, Some(4096));
    let qwen = config(
        "cfg_qwen2",
        r#""model_type": "qwen2", "sliding_window": 32768, "use_sliding_window": false"#,
    )
    .unwrap();
    assert_eq!(qwen.sliding_window, None);
    let none = config(
        "cfg_qwen3",
        r#""model_type": "qwen3", "sliding_window": null"#,
    )
    .unwrap();
    assert_eq!(none.sliding_window, None);
}

#[test]
fn bad_mrope_section_is_an_error() {
    let e = config(
        "cfg_mrope",
        r#""model_type": "qwen3_5_text", "rope_parameters": {"mrope_section": ["a", 1, 2], "mrope_interleaved": true}"#,
    )
    .unwrap_err();
    assert!(e.to_string().contains("three integers"), "{e}");
}

/// Writes `model.safetensors` with zero-filled tensors of the given (name, dtype, shape, element
/// bytes), and an optional `config.json`.
fn checkpoint(
    name: &str,
    tensors: &[(&str, &str, &[usize], usize)],
    config: Option<&str>,
) -> Checkpoint {
    let d = dir(name);
    let mut header = Vec::new();
    let mut offset = 0;
    for (n, dtype, shape, size) in tensors {
        let bytes = shape.iter().product::<usize>() * size;
        let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
        header.push(format!(
            r#""{n}": {{"dtype": "{dtype}", "shape": [{}], "data_offsets": [{offset}, {}]}}"#,
            dims.join(", "),
            offset + bytes
        ));
        offset += bytes;
    }
    let header = format!("{{{}}}", header.join(", "));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.resize(file.len() + offset, 0);
    std::fs::write(d.join("model.safetensors"), file).unwrap();
    if let Some(c) = config {
        std::fs::write(d.join("config.json"), c).unwrap();
    }
    Checkpoint::open(&d).unwrap()
}

#[test]
fn fp8_block_size_comes_from_the_config_or_128() {
    // 300 rows in 128-row blocks: a grid of 3 x 2, which 100-row blocks would also give.
    let fp8 = |grid: &'static [usize]| {
        [
            ("l.weight", "F8_E4M3", &[300usize, 256][..], 1),
            ("l.weight_scale_inv", "F32", grid, 4),
        ]
    };
    let plain = checkpoint("fp8_plain", &fp8(&[3, 2]), None);
    assert!(plain.linear("l.weight").is_ok());
    let configured = checkpoint(
        "fp8_cfg",
        &fp8(&[3, 2]),
        Some(r#"{"quantization_config": {"weight_block_size": [100, 128]}}"#),
    );
    assert!(configured.linear("l.weight").is_ok());
    // A 60-row grid without a configured size is ambiguous.
    let e = checkpoint("fp8_odd", &fp8(&[5, 2]), None)
        .linear("l.weight")
        .unwrap_err();
    assert!(e.to_string().contains("weight_block_size"), "{e}");
    // A configured size the grid does not fit.
    let e = checkpoint(
        "fp8_bad",
        &fp8(&[5, 2]),
        Some(r#"{"quantization_config": {"weight_block_size": [128, 128]}}"#),
    )
    .linear("l.weight")
    .unwrap_err();
    assert!(e.to_string().contains("does not fit"), "{e}");
}

#[test]
fn gptq_is_named_as_unsupported() {
    let ckpt = checkpoint(
        "gptq",
        &[
            ("l.qweight", "I32", &[8, 64], 4),
            ("l.qzeros", "I32", &[1, 8], 4),
            ("l.scales", "F16", &[1, 64], 2),
            ("l.g_idx", "I32", &[64], 4),
        ],
        None,
    );
    let e = ckpt.linear("l.weight").unwrap_err();
    assert!(e.to_string().contains("GPTQ"), "{e}");
}

/// Writes `model.safetensors` from a raw header and `data` bytes, and opens it.
fn raw_checkpoint(name: &str, header: &str, data: usize) -> Result<Checkpoint, Error> {
    let d = dir(name);
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.resize(file.len() + data, 0);
    std::fs::write(d.join("model.safetensors"), file).unwrap();
    Checkpoint::open(&d)
}

/// The header is checked before any tensor is read: offsets inside the file and matching the
/// shape (with overflow-safe arithmetic), a known dtype, a sane header length.
#[test]
fn safetensors_headers_are_validated() {
    let entry = |dtype: &str, shape: &str, s: u64, e: u64| {
        format!(r#"{{"w": {{"dtype": "{dtype}", "shape": {shape}, "data_offsets": [{s}, {e}]}}}}"#)
    };
    let ok = raw_checkpoint("st_ok", &entry("F32", "[2, 2]", 0, 16), 16).unwrap();
    assert_eq!(ok.info("w").unwrap().shape, [2, 2]);
    assert_eq!(ok.f32("w").unwrap(), [0.0; 4]);
    let format_err = |name, header: &str, data| match raw_checkpoint(name, header, data) {
        Err(Error::Format(m)) => m,
        other => panic!("{name}: {other:?}"),
    };
    assert!(format_err("st_past", &entry("F32", "[2, 2]", 0, 16), 8).contains("bad entry w"));
    assert!(format_err("st_size", &entry("F32", "[2, 3]", 0, 16), 16).contains("bad entry w"));
    // An end offset that wraps `base + end` around u64, and a shape whose byte count wraps to 0.
    assert!(
        format_err(
            "st_wrap",
            &entry("F32", "[2, 2]", u64::MAX - 16, u64::MAX),
            16
        )
        .contains("bad entry w")
    );
    assert!(
        format_err(
            "st_shape",
            &entry("F32", "[4611686018427387904, 4]", 0, 0),
            0
        )
        .contains("bad entry w")
    );
    assert!(format_err("st_json", "{not json", 0).contains("model.safetensors"));
    assert!(format_err("st_array", "[1]", 0).contains("not an object"));
    assert!(
        matches!(raw_checkpoint("st_dtype", &entry("Q9", "[1]", 0, 1), 1), Err(Error::Unsupported(m)) if m.contains("dtype Q9"))
    );
    // A header length past the file.
    let d = dir("st_len");
    std::fs::write(d.join("model.safetensors"), 1000u64.to_le_bytes()).unwrap();
    assert!(
        matches!(Checkpoint::open(&d), Err(Error::Format(m)) if m.contains("bad header length 1000"))
    );
}

/// A directory with `config.json` resolves to itself; an id that is neither a directory nor in
/// the HF cache is an error.
#[test]
fn resolve_finds_directories() {
    let d = dir("resolve_dir");
    std::fs::write(d.join("config.json"), "{}").unwrap();
    assert_eq!(bellows_model::resolve(d.to_str().unwrap()).unwrap(), d);
    assert!(bellows_model::resolve("bellows-test/no-such-model-anywhere").is_err());
}

/// The error can cross threads and be kept (engine and server pass it between tasks).
#[test]
fn error_is_send_sync_and_clone() {
    fn check<T: Send + Sync + Clone + 'static>() {}
    check::<Error>();
    let e = Error::Unsupported("x".into());
    assert_eq!(e.clone(), e);
}

/// A one-tensor F32 GGUF file (version 3, no metadata) with the given dims and data offset.
fn gguf_file(name: &str, dims: &[u64], offset: u64, data: usize) -> std::path::PathBuf {
    let p = dir(name).join("m.gguf");
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend(1u64.to_le_bytes()); // tensors
    f.extend(0u64.to_le_bytes()); // keys
    f.extend(1u64.to_le_bytes());
    f.push(b'w');
    f.extend((dims.len() as u32).to_le_bytes());
    for d in dims {
        f.extend(d.to_le_bytes());
    }
    f.extend(0u32.to_le_bytes()); // F32
    f.extend(offset.to_le_bytes());
    f.resize(f.len().div_ceil(32) * 32 + data, 0);
    std::fs::write(&p, f).unwrap();
    p
}

/// GGUF tensor bounds are checked without wrapping: an offset near `u64::MAX` and dims whose
/// product overflows are refused, not read.
#[test]
fn gguf_tensor_bounds_are_checked() {
    use bellows_model::gguf::Gguf;
    let ok = Gguf::open(&gguf_file("gguf_ok", &[4], 0, 16)).unwrap();
    assert_eq!(ok.raw("w").unwrap(), [0u8; 16]);
    let err = |p: std::path::PathBuf| match Gguf::open(&p) {
        Err(Error::Format(m)) => m,
        other => panic!("{other:?}"),
    };
    assert!(err(gguf_file("gguf_past", &[8], 0, 16)).contains("data past the end"));
    assert!(err(gguf_file("gguf_wrap", &[4], u64::MAX - 8, 16)).contains("data past the end"));
    assert!(
        err(gguf_file("gguf_dims", &[1 << 32, 1 << 32, 4], 0, 0)).contains("data past the end")
    );
}
