//! Models: finding them, reading checkpoints, and running them on the GPU.
//!
//! * [`config::ModelConfig`]: the fields of `config.json` the architectures need.
//! * [`safetensors::Checkpoint`]: tensors of one or more `.safetensors` files (read, not mapped:
//!   mapping would need `unsafe`, and weights are copied to the GPU once anyway).
//! * [`gguf::GgufFile`] and [`gguf_model`]: GGUF files (llama.cpp's format) read as a
//!   checkpoint, with a `config.json`, tokenizer and chat template taken from their metadata.
//! * [`dense::DenseModel`]: the decoders on the GPU (Qwen2/2.5, Qwen3, Qwen3-MoE, Qwen3.5 hybrid
//!   linear attention, Llama, Mistral) over a paged KV cache shared by a batch of sequences.
//! * [`vision::VisionTower`]: the Qwen3.5 vision encoder (images in prompts).
//! * [`reference::ReferenceModel`]: the same forward pass on the CPU in f32, to check the GPU.
//! * [`encoder::EncoderModel`]: RoBERTa-family cross-encoders (bge-reranker-v2-m3) on the GPU,
//!   with [`encoder::ReferenceEncoder`] on the CPU.
//! * [`cpu::CpuModel`] and [`cpu::CpuEncoder`]: the decoders and encoders on the CPU, for
//!   serving (`--device cpu`), unlike the f32 references.

pub mod config;
pub mod cpu;
pub mod dense;
pub mod encoder;
pub mod gguf;
pub mod gguf_model;
pub mod reference;
pub mod safetensors;
pub mod vision;

use std::fmt;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Io(String),
    Format(String),
    Unsupported(String),
    Gpu(bellows_vk::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) | Self::Format(m) => write!(f, "{m}"),
            Self::Unsupported(m) => write!(f, "not supported yet: {m}"),
            Self::Gpu(e) => write!(f, "gpu: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<bellows_vk::Error> for Error {
    fn from(e: bellows_vk::Error) -> Self {
        Self::Gpu(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Finds a model: a directory with `config.json`, or a Hub id (`Qwen/Qwen3-Embedding-0.6B`)
/// already in the HF cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`).
/// Downloading is not done here yet.
pub fn resolve(model: &str) -> Result<PathBuf> {
    let direct = Path::new(model);
    if gguf_model::is_gguf(direct) {
        return Ok(direct.to_path_buf());
    }
    if direct.join("config.json").is_file() {
        return Ok(direct.to_path_buf());
    }
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })
        .ok_or_else(|| Error::Io("no HF cache directory".into()))?;
    let repo = hub.join(format!("models--{}", model.replace('/', "--")));
    let snapshot = std::fs::read_to_string(repo.join("refs/main"))
        .ok()
        .map(|r| repo.join("snapshots").join(r.trim()))
        .filter(|p| p.join("config.json").is_file())
        .or_else(|| {
            std::fs::read_dir(repo.join("snapshots"))
                .ok()?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| p.join("config.json").is_file())
        });
    snapshot.ok_or_else(|| {
        Error::Io(format!(
            "{model} is neither a model directory nor in {}",
            hub.display()
        ))
    })
}
