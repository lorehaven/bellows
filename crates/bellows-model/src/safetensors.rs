//! `.safetensors` checkpoints, single file or sharded with `model.safetensors.index.json`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use bellows_core::{DType, bf16_to_f32, f8e4m3_to_f32};
use quench_serde::Value;

use crate::gguf::{GgmlType, Gguf};
use crate::gguf_model::{Mapped, Transform};
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    file: usize,
    /// Absolute byte range in the file.
    start: u64,
    end: u64,
    /// GGUF tensors: the stored type and how it becomes the HF tensor.
    gguf: Option<(GgmlType, Transform)>,
}

impl TensorInfo {
    pub fn len_bytes(&self) -> usize {
        (self.end - self.start) as usize
    }

    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// How [`Linear`] weights are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearFormat {
    Bf16,
    /// float8 e4m3 with a scale per `bn x bk` block.
    Fp8 {
        bn: usize,
        bk: usize,
    },
    /// Unsigned 4-bit, eight per little-endian u32 along k (k = 8j + i at bits 4i), with a
    /// scale and a zero point per row and group of `group` along k: `w = (q - zero) * scale`.
    Int4 {
        group: usize,
    },
    /// GGUF blocks, each row `k / block_elems` blocks in 4-byte slots
    /// ([`GgmlType::slot_bytes`]).
    Gguf(GgmlType),
}

/// A linear layer's weight read from a checkpoint (see [`Checkpoint::linear`]).
#[derive(Debug, Clone)]
pub struct Linear {
    pub bytes: Vec<u8>,
    pub shape: Vec<usize>,
    /// Row-major `[ceil(n / bn), ceil(k / bk)]` for float8; `[n, k / group, 2]` (scale, zero)
    /// for int4.
    pub scales: Option<Vec<f32>>,
    pub format: LinearFormat,
}

impl Linear {
    /// Stacks weights with the same input size along the output dimension (q/k/v, gate/up).
    /// float8 parts must share their block shape, with each part's rows a whole number of
    /// blocks; per-tensor scales are spread per channel to make that so.
    pub fn stack(parts: Vec<Linear>) -> Result<Linear> {
        let Some(first) = parts.first() else {
            return Err(Error::Format("stack of no weights".into()));
        };
        let k = first.shape.get(1).copied().unwrap_or(0);
        if parts.iter().any(|p| p.shape.len() != 2 || p.shape[1] != k) {
            return Err(Error::Format("stacked weights differ in input size".into()));
        }
        let n: usize = parts.iter().map(|p| p.shape[0]).sum();
        let quantized = parts.iter().any(|p| p.format != LinearFormat::Bf16);
        if let format @ LinearFormat::Gguf(_) = first.format {
            if parts.iter().any(|p| p.format != format) {
                return Err(Error::Unsupported(
                    "stacked GGUF weights of different types (see stack_runs)".into(),
                ));
            }
            let bytes = parts.into_iter().flat_map(|p| p.bytes).collect();
            return Ok(Linear {
                bytes,
                shape: vec![n, k],
                scales: None,
                format,
            });
        }
        if !quantized {
            let bytes = parts.into_iter().flat_map(|p| p.bytes).collect();
            return Ok(Linear {
                bytes,
                shape: vec![n, k],
                scales: None,
                format: LinearFormat::Bf16,
            });
        }
        if parts.iter().any(|p| p.format == LinearFormat::Bf16) {
            return Err(Error::Unsupported(
                "stacking quantized with bf16 weights".into(),
            ));
        }
        let parts: Vec<Linear> = parts
            .into_iter()
            .map(Linear::per_channel_if_tensor)
            .collect();
        let format = parts[0].format;
        // Rows per scale block: int4 scales are per row.
        let bn = match format {
            LinearFormat::Fp8 { bn, .. } => bn,
            _ => 1,
        };
        let last = parts.len() - 1;
        if parts
            .iter()
            .enumerate()
            .any(|(i, p)| p.format != format || (i < last && p.shape[0] % bn != 0))
        {
            return Err(Error::Unsupported(
                "stacked quantized weights with different blocks".into(),
            ));
        }
        let mut bytes = Vec::with_capacity(n * k);
        let mut scales = Vec::new();
        for p in parts {
            bytes.extend(p.bytes);
            scales.extend(p.scales.unwrap_or_default());
        }
        Ok(Linear {
            bytes,
            shape: vec![n, k],
            scales: Some(scales),
            format,
        })
    }

    /// [`stack`](Self::stack) where GGUF parts may differ in type (a GGUF file picks the type
    /// per tensor): consecutive parts of one type are stacked, giving one weight per run.
    pub fn stack_runs(parts: Vec<Linear>) -> Result<Vec<Linear>> {
        if !parts
            .iter()
            .any(|p| matches!(p.format, LinearFormat::Gguf(_)))
        {
            return Ok(vec![if parts.len() == 1 {
                parts.into_iter().next().expect("one part")
            } else {
                Self::stack(parts)?
            }]);
        }
        let mut runs: Vec<Vec<Linear>> = Vec::new();
        for p in parts {
            match runs.last_mut() {
                Some(run) if run[0].format == p.format => run.push(p),
                _ => runs.push(vec![p]),
            }
        }
        runs.into_iter()
            .map(|r| {
                if r.len() == 1 {
                    Ok(r.into_iter().next().expect("one part"))
                } else {
                    Self::stack(r)
                }
            })
            .collect()
    }

    /// The weight as f32 `[n, k]` (dequantized).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let [n, k] = self.shape[..] else {
            return Err(Error::Format(format!("linear of shape {:?}", self.shape)));
        };
        let scales = self.scales.as_deref().unwrap_or_default();
        Ok(match self.format {
            LinearFormat::Bf16 => self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            LinearFormat::Fp8 { bn, bk } => {
                let kblocks = k.div_ceil(bk);
                self.bytes
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| f8e4m3_to_f32(b) * scales[(i / k / bn) * kblocks + (i % k) / bk])
                    .collect()
            }
            LinearFormat::Int4 { group } => {
                let groups = k / group;
                (0..n * k)
                    .map(|i| {
                        let (r, c) = (i / k, i % k);
                        let word = u32::from_le_bytes(
                            self.bytes[4 * (i / 8)..][..4]
                                .try_into()
                                .unwrap_or_default(),
                        );
                        let q = ((word >> (4 * (c % 8))) & 15) as f32;
                        let at = 2 * (r * groups + c / group);
                        (q - scales[at + 1]) * scales[at]
                    })
                    .collect()
            }
            LinearFormat::Gguf(ty) => {
                let (bb, sb) = (ty.block_bytes(), ty.slot_bytes());
                let raw: Vec<u8> = self
                    .bytes
                    .chunks_exact(sb)
                    .flat_map(|s| s[..bb].iter().copied())
                    .collect();
                ty.dequantize(&raw)?
            }
        })
    }

    /// Output rows `start..start + len` (float8 blocks must not be cut).
    pub fn rows(&self, start: usize, len: usize) -> Result<Linear> {
        let [n, k] = self.shape[..] else {
            return Err(Error::Format(format!("linear of shape {:?}", self.shape)));
        };
        if start + len > n || len == 0 {
            return Err(Error::Format(format!(
                "rows {start}..{} of {n}",
                start + len
            )));
        }
        let me = self.clone().per_channel_if_tensor();
        let row_bytes = me.bytes.len() / n;
        let bytes = me.bytes[start * row_bytes..(start + len) * row_bytes].to_vec();
        let scales = match (me.format, &me.scales) {
            (LinearFormat::Bf16 | LinearFormat::Gguf(_), _) | (_, None) => None,
            (LinearFormat::Fp8 { bn, bk }, Some(sc)) => {
                if !start.is_multiple_of(bn) || (!len.is_multiple_of(bn) && start + len != n) {
                    return Err(Error::Unsupported(format!(
                        "rows {start}..{} cut float8 blocks of {bn}",
                        start + len
                    )));
                }
                let kb = k.div_ceil(bk);
                Some(sc[start / bn * kb..(start + len).div_ceil(bn) * kb].to_vec())
            }
            (LinearFormat::Int4 { .. }, Some(sc)) => {
                let per_row = sc.len() / n;
                Some(sc[start * per_row..(start + len) * per_row].to_vec())
            }
        };
        Ok(Linear {
            bytes,
            shape: vec![len, k],
            scales,
            format: me.format,
        })
    }

    fn per_channel_if_tensor(self) -> Linear {
        match (self.format, &self.scales) {
            (LinearFormat::Fp8 { bn, bk }, Some(s))
                if s.len() == 1 && self.shape.len() == 2 && bn == self.shape[0] =>
            {
                let n = self.shape[0];
                Linear {
                    scales: Some(vec![s[0]; n]),
                    format: LinearFormat::Fp8 { bn: 1, bk },
                    ..self
                }
            }
            _ => self,
        }
    }
}

/// The tensors of a checkpoint, by name.
#[derive(Debug)]
pub struct Checkpoint {
    files: Vec<PathBuf>,
    tensors: HashMap<String, TensorInfo>,
    /// `quantization_config.weight_block_size` of `config.json` (FP8 block checkpoints).
    fp8_block: Option<(usize, usize)>,
    /// Names of the tensors read so far (see [`Checkpoint::unread`]).
    read: Mutex<HashSet<String>>,
}

/// `.<digits>.` written as `.N.`: one name per layer- or expert-numbered pattern.
fn number_pattern(name: &str) -> String {
    name.split('.')
        .map(|p| {
            if !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()) {
                "N"
            } else {
                p
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Experts stored fused (transformers 5: `<p>.experts.gate_up_proj [E, 2I, H]`, gate rows
/// first, and `<p>.experts.down_proj [E, H, I]`, unquantized) become the per-expert tensors
/// the loaders read (`<p>.experts.<e>.gate_proj.weight [I, H]`, `up_proj`, `down_proj`):
/// byte ranges of the fused ones, no copy. Quantized fused experts stay as they are (and are
/// refused as unread).
fn split_fused_experts(tensors: &mut HashMap<String, TensorInfo>) {
    let fused: Vec<String> = tensors
        .keys()
        .filter(|n| n.ends_with(".experts.gate_up_proj") || n.ends_with(".experts.down_proj"))
        .cloned()
        .collect();
    for name in fused {
        let t = &tensors[&name];
        let es = match t.dtype {
            DType::BF16 | DType::F16 => 2u64,
            DType::F32 => 4,
            _ => continue,
        };
        let [experts, rows, cols] = t.shape[..] else {
            continue;
        };
        // `<p>.experts.`
        let prefix = &name[..=name
            .rfind('.')
            .expect("ends with .gate_up_proj or .down_proj")];
        let gate_up = name.ends_with("gate_up_proj");
        if gate_up && !rows.is_multiple_of(2) {
            continue;
        }
        let each = (rows * cols) as u64 * es;
        if t.end - t.start != each * experts as u64 {
            continue;
        }
        let parts: Vec<(&str, u64, usize)> = if gate_up {
            let half = rows / 2;
            vec![
                ("gate_proj", 0, half),
                ("up_proj", (half * cols) as u64 * es, half),
            ]
        } else {
            vec![("down_proj", 0, rows)]
        };
        let t = tensors.remove(&name).expect("listed above");
        for e in 0..experts {
            for &(part, off, n) in &parts {
                let start = t.start + e as u64 * each + off;
                tensors.insert(
                    format!("{prefix}{e}.{part}.weight"),
                    TensorInfo {
                        dtype: t.dtype,
                        shape: vec![n, cols],
                        file: t.file,
                        start,
                        end: start + (n * cols) as u64 * es,
                        gguf: None,
                    },
                );
            }
        }
    }
}

fn io(path: &Path, e: &std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

impl Checkpoint {
    /// Opens `model.safetensors`, or every shard named by `model.safetensors.index.json`; or,
    /// when `dir` is a `.gguf` file, that file (and its shards) under HF tensor names.
    pub fn open(dir: &Path) -> Result<Self> {
        if crate::gguf_model::is_gguf(dir) {
            return Self::open_gguf(dir);
        }
        let single = dir.join("model.safetensors");
        let files = if single.is_file() {
            vec![single]
        } else {
            let index = dir.join("model.safetensors.index.json");
            let text = std::fs::read_to_string(&index).map_err(|e| io(&index, &e))?;
            let v = quench_serde::json::parse(&text)
                .map_err(|e| Error::Format(format!("{}: {e}", index.display())))?;
            let mut names: Vec<String> = v
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| Error::Format("index without weight_map".into()))?
                .values()
                .filter_map(|f| f.as_str().map(String::from))
                .collect();
            names.sort();
            names.dedup();
            names.into_iter().map(|n| dir.join(n)).collect()
        };
        let mut tensors = HashMap::new();
        for (fi, path) in files.iter().enumerate() {
            read_header(path, fi, &mut tensors)?;
        }
        split_fused_experts(&mut tensors);
        let config = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|t| quench_serde::json::parse(&t).ok());
        let fp8_block = config
            .as_ref()
            .and_then(|c| c.pointer("/quantization_config/weight_block_size"))
            .and_then(Value::as_array)
            .and_then(|b| match b[..] {
                [ref n, ref k] => Some((n.as_u64()? as usize, k.as_u64()? as usize)),
                _ => None,
            })
            .filter(|&(n, k)| n > 0 && k > 0);
        Ok(Self {
            files,
            tensors,
            fp8_block,
            read: Mutex::default(),
        })
    }

    /// The tensors not read since the checkpoint was opened, named once per pattern (layer
    /// and expert numbers as `N`) and sorted; `skip` leaves out names a load did not want
    /// (an unloaded vision tower, say). A model loader calls this last: a tensor it did not
    /// read is a part of the model it does not run.
    pub fn unread(&self, skip: impl Fn(&str) -> bool) -> Vec<String> {
        let read = self
            .read
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut left: Vec<String> = self
            .tensors
            .keys()
            .filter(|n| !read.contains(n.as_str()) && !skip(n))
            .map(|n| number_pattern(n))
            .collect();
        left.sort();
        left.dedup();
        left
    }

    /// Total size of the checkpoint's files (an upper bound on its weights' device memory).
    pub fn file_bytes(&self) -> u64 {
        self.files
            .iter()
            .filter_map(|f| f.metadata().ok())
            .map(|m| m.len())
            .sum()
    }

    fn open_gguf(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let mut tensors = HashMap::new();
        for (hf, Mapped { gguf, transform }) in crate::gguf_model::tensor_map(&g)? {
            let t = &g.tensors[&gguf];
            let mut shape = t.shape();
            let (mut start, mut end) = (t.start, t.start + t.bytes as u64);
            if let Transform::Expert(e) = transform {
                let experts = shape.remove(0);
                let each = t.bytes as u64 / experts as u64;
                start += e as u64 * each;
                end = start + each;
            }
            if transform == Transform::AsRow && shape.len() == 1 {
                shape.insert(0, 1);
            }
            let dtype = if t.ty == GgmlType::BF16 {
                DType::BF16
            } else {
                DType::F32
            };
            tensors.insert(
                hf,
                TensorInfo {
                    dtype,
                    shape,
                    file: t.file,
                    start,
                    end,
                    gguf: Some((t.ty, transform)),
                },
            );
        }
        Ok(Self {
            files: g.files,
            tensors,
            fp8_block: None,
            read: Mutex::default(),
        })
    }

    /// Bytes of a GGUF tensor as the HF tensor's rows (reordered when the transform says so).
    fn gguf_raw(&self, name: &str) -> Result<(Vec<u8>, GgmlType, Transform)> {
        let t = &self.tensors[name];
        let Some((ty, transform)) = t.gguf.clone() else {
            return Err(Error::Format(format!("{name} is not a GGUF tensor")));
        };
        let mut raw = self.bytes(name)?;
        if let Transform::Rows(perm) = &transform {
            let row = raw.len() / perm.len().max(1);
            raw = perm
                .iter()
                .flat_map(|&r| raw[r * row..(r + 1) * row].iter().copied())
                .collect();
        }
        Ok((raw, ty, transform))
    }

    /// A GGUF tensor decoded to f32 with its value transform applied.
    fn gguf_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (raw, ty, transform) = self.gguf_raw(name)?;
        let mut v = ty.dequantize(&raw)?;
        match transform {
            Transform::NegExpToLog => v.iter_mut().for_each(|x| *x = (-*x).ln()),
            Transform::MinusOne => v.iter_mut().for_each(|x| *x -= 1.0),
            Transform::None | Transform::Rows(_) | Transform::Expert(_) | Transform::AsRow => {}
        }
        Ok(v)
    }

    /// The block-quantized GGUF types (ggml ids) among the tensors (empty for safetensors).
    pub fn gguf_types(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .tensors
            .values()
            .filter_map(|t| t.gguf.as_ref())
            .filter(|(ty, _)| ty.quantized())
            .map(|(ty, _)| ty.id())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The bias next to a linear weight (`<prefix>.bias` for `<prefix>.weight`), as f32.
    pub fn bias_of(&self, weight: &str) -> Result<Option<Vec<f32>>> {
        let name = format!("{}.bias", weight.strip_suffix(".weight").unwrap_or(weight));
        if self.has(&name) {
            self.f32(&name).map(Some)
        } else {
            Ok(None)
        }
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Raw little-endian bytes of a tensor.
    pub fn bytes(&self, name: &str) -> Result<Vec<u8>> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Format(format!("checkpoint has no tensor {name}")))?;
        self.read
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name.to_string());
        let path = &self.files[t.file];
        let mut f = File::open(path).map_err(|e| io(path, &e))?;
        f.seek(SeekFrom::Start(t.start)).map_err(|e| io(path, &e))?;
        let mut buf = vec![0u8; t.len_bytes()];
        f.read_exact(&mut buf).map_err(|e| io(path, &e))?;
        Ok(buf)
    }

    /// A tensor as bf16 bytes (converted from f32/f16 if needed), with its shape.
    pub fn bf16(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>)> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Format(format!("checkpoint has no tensor {name}")))?;
        if t.gguf.is_some() {
            let bytes = self
                .gguf_f32(name)?
                .into_iter()
                .flat_map(|v| bellows_core::f32_to_bf16(v).to_le_bytes())
                .collect();
            return Ok((bytes, t.shape.clone()));
        }
        let raw = self.bytes(name)?;
        let bytes = match t.dtype {
            DType::BF16 => raw,
            DType::F32 | DType::F16 => bellows_core::dtype::to_f32(t.dtype, &raw)
                .unwrap_or_default()
                .into_iter()
                .flat_map(|v| bellows_core::f32_to_bf16(v).to_le_bytes())
                .collect(),
            other => {
                return Err(Error::Unsupported(format!(
                    "{name}: {other:?} weights (supported: bf16, f16, f32, FP8 with scales, int4 pack-quantized or AWQ)"
                )));
            }
        };
        Ok((bytes, t.shape.clone()))
    }

    /// A tensor as f32 values (for the CPU reference); float8 weights are dequantized with
    /// their scales.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        match self.tensors.get(name) {
            Some(t) if t.gguf.is_some() => self.gguf_f32(name),
            Some(t) if t.dtype != DType::F8E4M3 => {
                bellows_core::dtype::to_f32(t.dtype, &self.bytes(name)?)
                    .ok_or_else(|| Error::Unsupported(format!("{name}: {:?} to f32", t.dtype)))
            }
            _ => self.linear(name)?.to_f32(),
        }
    }

    /// A linear layer's weight `[n, k]` as the GPU kernels take it: bf16 bytes (converted from
    /// f32/f16), float8 bytes with f32 scales from `<name>_scale` (compressed-tensors) or
    /// `<name>_scale_inv` (block-quantized FP8 checkpoints), or 4-bit weights from
    /// compressed-tensors `pack-quantized` (`<name>_packed`) or AWQ (`<prefix>.qweight`).
    #[allow(clippy::too_many_lines)]
    pub fn linear(&self, name: &str) -> Result<Linear> {
        if !self.tensors.contains_key(name)
            && let Some(prefix) = name.strip_suffix(".weight")
        {
            if self.tensors.contains_key(&format!("{name}_packed")) {
                return self.int4_compressed(name);
            }
            if self.tensors.contains_key(&format!("{prefix}.qweight")) {
                // GPTQ shares the tensor names but packs along the other axis.
                if self.tensors.contains_key(&format!("{prefix}.g_idx")) {
                    return Err(Error::Unsupported(format!(
                        "{prefix}: GPTQ weights are not supported (AWQ and compressed-tensors int4 are)"
                    )));
                }
                return self.int4_awq(prefix);
            }
        }
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Format(format!("checkpoint has no tensor {name}")))?;
        if let Some((ty, _)) = &t.gguf
            && ty.quantized()
        {
            let [n, k] = t.shape[..] else {
                return Err(Error::Format(format!(
                    "{name}: GGUF linear of shape {:?}",
                    t.shape
                )));
            };
            if !k.is_multiple_of(ty.block_elems()) {
                return Err(Error::Format(format!(
                    "{name}: {k} columns are not whole {ty:?} blocks"
                )));
            }
            let (raw, ty, _) = self.gguf_raw(name)?;
            return Ok(Linear {
                bytes: ty.to_slots(&raw),
                shape: vec![n, k],
                scales: None,
                format: LinearFormat::Gguf(ty),
            });
        }
        if t.dtype != DType::F8E4M3 || t.gguf.is_some() {
            let (bytes, shape) = self.bf16(name)?;
            return Ok(Linear {
                bytes,
                shape,
                scales: None,
                format: LinearFormat::Bf16,
            });
        }
        let [n, k] = t.shape[..] else {
            return Err(Error::Format(format!(
                "{name}: float8 tensor of shape {:?}",
                t.shape
            )));
        };
        let scale_name = [format!("{name}_scale"), format!("{name}_scale_inv")]
            .into_iter()
            .find(|s| self.tensors.contains_key(s))
            .ok_or_else(|| {
                Error::Format(format!("{name}: float8 weight without a scale tensor"))
            })?;
        let st = &self.tensors[&scale_name];
        let scales = bellows_core::dtype::to_f32(st.dtype, &self.bytes(&scale_name)?)
            .ok_or_else(|| Error::Unsupported(format!("{scale_name}: {:?} scales", st.dtype)))?;
        let (bn, bk) = match scales.len() {
            1 => (n, k),
            c if c == n && st.shape.iter().skip(1).all(|&d| d == 1) => (1, k),
            _ => match st.shape[..] {
                // Blocks: `weight_block_size` from config.json, else 128 x 128 (every FP8 block
                // checkpoint seen) when the grid fits it. The grid alone is ambiguous when a
                // dimension is not a multiple of the block (300 rows in 128-row blocks is a grid
                // of 3, the same as 100-row blocks), so another size is refused.
                [gn, gk] if gn > 0 && gk > 0 => {
                    let fits =
                        |(bn, bk): (usize, usize)| n.div_ceil(bn) == gn && k.div_ceil(bk) == gk;
                    match self.fp8_block {
                        Some(b) if fits(b) => b,
                        Some((bn, bk)) => {
                            return Err(Error::Format(format!(
                                "{scale_name}: a {gn} x {gk} scale grid does not fit {n} x {k} in the configured {bn} x {bk} blocks"
                            )));
                        }
                        None if fits((128, 128)) => (128, 128),
                        None => {
                            return Err(Error::Unsupported(format!(
                                "{scale_name}: a {gn} x {gk} scale grid for {n} x {k} and no quantization_config.weight_block_size"
                            )));
                        }
                    }
                }
                _ => {
                    return Err(Error::Format(format!(
                        "{scale_name}: scale shape {:?} for {n} x {k}",
                        st.shape
                    )));
                }
            },
        };
        if bk % 8 != 0 || n.div_ceil(bn) * k.div_ceil(bk) != scales.len() {
            return Err(Error::Unsupported(format!(
                "{name}: float8 blocks {bn} x {bk} for {n} x {k}"
            )));
        }
        Ok(Linear {
            bytes: self.bytes(name)?,
            shape: t.shape.clone(),
            scales: Some(scales),
            format: LinearFormat::Fp8 { bn, bk },
        })
    }
}

impl Checkpoint {
    /// Little-endian 32-bit words of an I32 tensor, with its shape.
    fn words(&self, name: &str) -> Result<(Vec<u32>, Vec<usize>)> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Format(format!("checkpoint has no tensor {name}")))?;
        if t.dtype != DType::I32 {
            return Err(Error::Format(format!(
                "{name}: {:?}, expected packed int32",
                t.dtype
            )));
        }
        let bytes = self.bytes(name)?;
        Ok((
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect(),
            t.shape.clone(),
        ))
    }

    fn floats(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Format(format!("checkpoint has no tensor {name}")))?;
        let v = bellows_core::dtype::to_f32(t.dtype, &self.bytes(name)?)
            .ok_or_else(|| Error::Unsupported(format!("{name}: {:?} scales", t.dtype)))?;
        Ok((v, t.shape.clone()))
    }

    /// compressed-tensors `pack-quantized`: `_packed` i32 `[n, k / 8]` (k = 8j + i at bits 4i,
    /// values offset by 8), `_scale` `[n, groups]`, and for asymmetric schemes `_zero_point` i32
    /// `[n / 8, groups]` packed along n with the same offset (the offsets cancel). Symmetric
    /// weights have zero 8. Activation-ordered groups (`_g_idx`) are not supported.
    fn int4_compressed(&self, name: &str) -> Result<Linear> {
        if self.tensors.contains_key(&format!("{name}_g_idx")) {
            return Err(Error::Unsupported(format!(
                "{name}: activation-ordered groups (g_idx)"
            )));
        }
        let (packed, pshape) = self.words(&format!("{name}_packed"))?;
        let [n, k8] = pshape[..] else {
            return Err(Error::Format(format!("{name}_packed: shape {pshape:?}")));
        };
        let k = k8 * 8;
        let (scales, sshape) = self.floats(&format!("{name}_scale"))?;
        let groups = match sshape[..] {
            [sn, g] if sn == n && g > 0 && k.is_multiple_of(g) => g,
            _ => {
                return Err(Error::Format(format!(
                    "{name}_scale: shape {sshape:?} for {n} x {k}"
                )));
            }
        };
        let group = k / groups;
        if !group.is_multiple_of(8) {
            return Err(Error::Unsupported(format!("{name}: int4 group {group}")));
        }
        let zp_name = format!("{name}_zero_point");
        let zp = if self.tensors.contains_key(&zp_name) {
            Some(self.words(&zp_name)?)
        } else {
            None
        };
        let mut sz = Vec::with_capacity(2 * n * groups);
        for r in 0..n {
            for g in 0..groups {
                let z = match &zp {
                    Some((w, shape)) => {
                        if shape[..] != [n.div_ceil(8), groups] {
                            return Err(Error::Format(format!(
                                "{name}_zero_point: shape {shape:?}"
                            )));
                        }
                        ((w[(r / 8) * groups + g] >> (4 * (r % 8))) & 15) as f32
                    }
                    None => 8.0,
                };
                sz.push(scales[r * groups + g]);
                sz.push(z);
            }
        }
        let bytes = packed.iter().flat_map(|w| w.to_le_bytes()).collect();
        Ok(Linear {
            bytes,
            shape: vec![n, k],
            scales: Some(sz),
            format: LinearFormat::Int4 { group },
        })
    }

    /// AWQ (GEMM version): `qweight` i32 `[k, n / 8]` and `qzeros` i32 `[groups, n / 8]` packed
    /// along n in the order 0, 2, 4, 6, 1, 3, 5, 7 (nibble i holds column 8c + ORDER[i]),
    /// `scales` `[groups, n]`. Repacked along k for the kernels.
    fn int4_awq(&self, prefix: &str) -> Result<Linear> {
        const ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
        let (qw, qshape) = self.words(&format!("{prefix}.qweight"))?;
        let [k, n8] = qshape[..] else {
            return Err(Error::Format(format!("{prefix}.qweight: shape {qshape:?}")));
        };
        let n = n8 * 8;
        let (qz, zshape) = self.words(&format!("{prefix}.qzeros"))?;
        let (scales, sshape) = self.floats(&format!("{prefix}.scales"))?;
        let groups = zshape.first().copied().unwrap_or(0);
        if groups == 0
            || !k.is_multiple_of(groups)
            || zshape[..] != [groups, n8]
            || sshape[..] != [groups, n]
        {
            return Err(Error::Format(format!(
                "{prefix}: AWQ shapes {qshape:?} {zshape:?} {sshape:?}"
            )));
        }
        let group = k / groups;
        if !group.is_multiple_of(8) || !k.is_multiple_of(8) {
            return Err(Error::Unsupported(format!("{prefix}: int4 group {group}")));
        }
        // Nibble position of column n within its packed word.
        let mut slot = [0usize; 8];
        for (i, &c) in ORDER.iter().enumerate() {
            slot[c] = i;
        }
        let nib = |w: u32, col: usize| (w >> (4 * slot[col % 8])) & 15;
        let mut packed = vec![0u32; n * k / 8];
        for kk in 0..k {
            for c in 0..n8 {
                let w = qw[kk * n8 + c];
                for j in 0..8 {
                    let col = 8 * c + j;
                    packed[col * (k / 8) + kk / 8] |= nib(w, col) << (4 * (kk % 8));
                }
            }
        }
        let mut sz = Vec::with_capacity(2 * n * groups);
        for col in 0..n {
            for g in 0..groups {
                sz.push(scales[g * n + col]);
                sz.push(nib(qz[g * n8 + col / 8], col) as f32);
            }
        }
        let bytes = packed.iter().flat_map(|w| w.to_le_bytes()).collect();
        Ok(Linear {
            bytes,
            shape: vec![n, k],
            scales: Some(sz),
            format: LinearFormat::Int4 { group },
        })
    }
}

fn read_header(path: &Path, file: usize, out: &mut HashMap<String, TensorInfo>) -> Result<()> {
    let mut f = File::open(path).map_err(|e| io(path, &e))?;
    let size = f.metadata().map_err(|e| io(path, &e))?.len();
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(|e| io(path, &e))?;
    let len = u64::from_le_bytes(len);
    if len > 100 << 20 || 8 + len > size {
        return Err(Error::Format(format!(
            "{}: bad header length {len}",
            path.display()
        )));
    }
    let mut header = vec![0u8; len as usize];
    f.read_exact(&mut header).map_err(|e| io(path, &e))?;
    let v = quench_serde::json::parse_slice(&header)
        .map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
    let base = 8 + len;
    for (name, t) in v
        .as_object()
        .ok_or_else(|| Error::Format("header is not an object".into()))?
    {
        if name == "__metadata__" {
            continue;
        }
        let bad = || Error::Format(format!("{}: bad entry {name}", path.display()));
        let dtype_name = t.get("dtype").and_then(Value::as_str).ok_or_else(bad)?;
        let dtype = DType::from_safetensors(dtype_name)
            .ok_or_else(|| Error::Unsupported(format!("{name}: dtype {dtype_name}")))?;
        let shape: Vec<usize> = t
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(bad)?
            .iter()
            .map(|d| d.as_u64().map(|d| d as usize).ok_or_else(bad))
            .collect::<Result<_>>()?;
        let offsets = t
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(bad)?;
        let (Some(s), Some(e)) = (
            offsets.first().and_then(Value::as_u64),
            offsets.get(1).and_then(Value::as_u64),
        ) else {
            return Err(bad());
        };
        // Checked: offsets and shapes come from the file, and a wrapped sum or product would
        // pass the bounds check.
        let bytes = shape
            .iter()
            .try_fold(dtype.size() as u64, |n, &d| n.checked_mul(d as u64));
        if e < s || base.checked_add(e).is_none_or(|end| end > size) || bytes != Some(e - s) {
            return Err(bad());
        }
        out.insert(
            name.clone(),
            TensorInfo {
                dtype,
                shape,
                file,
                start: base + s,
                end: base + e,
                gguf: None,
            },
        );
    }
    Ok(())
}
