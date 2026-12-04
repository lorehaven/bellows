---
title: "API: crate root"
parent: bellows-model
nav_order: 2
---

The crate root (`src/lib.rs`) declares eight public modules and three items. Nothing is re-exported at the root: use the module paths (`bellows_model::dense::DenseModel`, ...). One item, `bellows_kernels::KvFormat`, is re-exported from `dense`.

Public items in total: 133 (11 in the root, 10 in `config`, 18 in `dense`, 18 in `encoder`, 25 in `gguf`, 7 in `gguf_model`, 5 in `reference`, 21 in `safetensors`, 18 in `vision`), each documented on its module's page. Public struct fields are listed with their struct.

## Modules

```rust
pub mod config;      // API: config
pub mod dense;       // API: dense
pub mod encoder;     // API: encoder
pub mod gguf;        // API: gguf
pub mod gguf_model;  // API: gguf_model
pub mod reference;   // API: reference
pub mod safetensors; // API: safetensors
pub mod vision;      // API: vision
```

Pages: [config](api-config.md), [cpu](api-cpu.md), [dense](api-dense.md), [encoder](api-encoder.md), [gguf](api-gguf.md), [gguf_model](api-gguf-model.md), [reference](api-reference.md), [safetensors](api-safetensors.md), [vision](api-vision.md).

## `Error`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Io(String),
    Format(String),
    Unsupported(String),
    Gpu(bellows_vk::Error),
}
impl fmt::Display for Error;
impl std::error::Error for Error {}
impl From<bellows_vk::Error> for Error;
```

The one error type of the crate. `Clone` and comparable (`bellows_vk::Error` is too), `Send + Sync`.

| Variant | Display | Meaning |
|---|---|---|
| `Io(m)` | `{m}` | A file could not be opened or read (the message starts with the path), or `resolve` found nothing. |
| `Format(m)` | `{m}` | The input is malformed or inconsistent (bad header, missing key, shape mismatch), a batch breaks a rule, or a memory check failed. |
| `Unsupported(m)` | `not supported yet: {m}` | Well-formed input this crate does not handle (a model type, dtype, GGUF type, quantization layout). |
| `Gpu(e)` | `gpu: {e}` | An error from [bellows-vk](../bellows-vk/index.md) (allocation, submission, a lost device). Produced by `?` on any `bellows_vk` call through the `From` impl. |

The messages each loader produces are listed in [Errors](errors.md). `Error` is `Send + Sync` when `bellows_vk::Error` is (it holds only owned data; not checked here).

## `Result`

```rust
pub type Result<T> = std::result::Result<T, Error>;
```

## `resolve`

```rust
pub fn resolve(model: &str) -> Result<PathBuf>
```

Finds a model on disk. In this order:

1. If `model` is a path to an existing file with the extension `.gguf` ([`gguf_model::is_gguf`](api-gguf-model.md#is_gguf)), returns it.
2. If `model/config.json` is a file, returns `model` (a model directory).
3. Otherwise treats `model` as a Hub id (`org/name`) and looks in the HF cache: the first of `$HF_HUB_CACHE`, `$HF_HOME/hub`, `$HOME/.cache/huggingface/hub` whose variable is set (only the variable is checked, not that the directory exists). The repository directory is `models--{model with '/' replaced by "--"}`. It returns `snapshots/<refs/main>` when that snapshot has a `config.json`, else the first entry of `snapshots/` (directory order, unspecified) that has one.

Errors:

* `Error::Io("no HF cache directory")` when none of the three variables is set.
* `Error::Io("{model} is neither a model directory nor in {hub}")` when nothing was found.

Nothing is downloaded. A split GGUF file is resolved by naming any of its shards (see [Formats: GGUF](formats.md#split-files)). A GGUF Hub repository is not resolved: snapshots are only accepted with a `config.json`.

```rust
let dir = bellows_model::resolve("Qwen/Qwen3.5-0.8B")?;            // ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/<rev>
let file = bellows_model::resolve("/models/Qwen3.5-9B-IQ4_XS.gguf")?; // returned as given
# Ok::<(), bellows_model::Error>(())
```
