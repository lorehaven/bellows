//! GGUF files (llama.cpp's format): the header, metadata and tensor table, single file or split
//! into `-NNNNN-of-NNNNN.gguf` shards, and the block formats bellows decodes.
//!
//! A quantized tensor is rows of blocks along k (`ne[0]`); every block holds `block_elems`
//! weights in `block_bytes`. For the GPU the blocks are copied into 4-byte aligned slots
//! ([`GgmlType::slot_bytes`]) so the kernels read whole words; nothing else changes.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use bellows_core::{bf16_to_f32, f16_to_f32};

use crate::{Error, Result};
use bellows_kernels::gguf_tables::{IQ2XXS_GRID, IQ3XXS_GRID, IQ4NL_VALUES};

/// The tensor types bellows reads. Other types (`Q2_K`, `Q3_K`, `IQ1/IQ2_XS/IQ2_S/IQ3_S`, ...) are
/// refused with their name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_NL,
    IQ4_XS,
    IQ3_XXS,
    IQ2_XXS,
}

/// ggml's names for the type ids, for error messages about types bellows lacks.
const TYPE_NAMES: [&str; 40] = [
    "F32",
    "F16",
    "Q4_0",
    "Q4_1",
    "Q4_2",
    "Q4_3",
    "Q5_0",
    "Q5_1",
    "Q8_0",
    "Q8_1",
    "Q2_K",
    "Q3_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q8_K",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ3_XXS",
    "IQ1_S",
    "IQ4_NL",
    "IQ3_S",
    "IQ2_S",
    "IQ4_XS",
    "I8",
    "I16",
    "I32",
    "I64",
    "F64",
    "IQ1_M",
    "BF16",
    "Q4_0_4_4",
    "Q4_0_4_8",
    "Q4_0_8_8",
    "TQ1_0",
    "TQ2_0",
    "IQ4_NL_4_4",
    "IQ4_NL_4_8",
    "IQ4_NL_8_8",
    "MXFP4",
];

impl GgmlType {
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            18 => Self::IQ3_XXS,
            16 => Self::IQ2_XXS,
            20 => Self::IQ4_NL,
            23 => Self::IQ4_XS,
            30 => Self::BF16,
            other => {
                let name = TYPE_NAMES.get(other as usize).copied().unwrap_or("unknown");
                return Err(Error::Unsupported(format!(
                    "GGUF tensor type {name} (id {other})"
                )));
            }
        })
    }

    /// The ggml type id.
    pub const fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::IQ2_XXS => 16,
            Self::IQ3_XXS => 18,
            Self::IQ4_NL => 20,
            Self::IQ4_XS => 23,
            Self::BF16 => 30,
        }
    }

    /// Weights per block.
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::IQ4_XS | Self::IQ3_XXS | Self::IQ2_XXS => {
                256
            }
        }
    }

    /// Bytes per block in the file.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 | Self::IQ4_NL => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ4_XS => 136,
            Self::IQ3_XXS => 98,
            Self::IQ2_XXS => 66,
        }
    }

    /// Bytes per block on the GPU: the block padded to a whole number of 4-byte words.
    pub const fn slot_bytes(self) -> usize {
        self.block_bytes().div_ceil(4) * 4
    }

    /// Whether the type is block-quantized (decoded by the kernels) rather than plain floats.
    pub const fn quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// Bytes of `elems` weights in the file.
    pub fn bytes_of(self, elems: usize) -> Result<usize> {
        if !elems.is_multiple_of(self.block_elems()) {
            return Err(Error::Format(format!(
                "{elems} weights are not whole {self:?} blocks"
            )));
        }
        (elems / self.block_elems())
            .checked_mul(self.block_bytes())
            .ok_or_else(|| Error::Format(format!("{elems} {self:?} weights overflow")))
    }

    /// Copies file blocks into 4-byte slots (zero padding).
    pub fn to_slots(self, raw: &[u8]) -> Vec<u8> {
        let (bb, sb) = (self.block_bytes(), self.slot_bytes());
        if bb == sb {
            return raw.to_vec();
        }
        let mut out = vec![0u8; raw.len() / bb * sb];
        for (src, dst) in raw.chunks_exact(bb).zip(out.chunks_exact_mut(sb)) {
            dst[..bb].copy_from_slice(src);
        }
        out
    }

    /// Decodes file bytes (whole blocks) to f32.
    pub fn dequantize(self, raw: &[u8]) -> Result<Vec<f32>> {
        let bb = self.block_bytes();
        if !raw.len().is_multiple_of(bb) {
            return Err(Error::Format(format!(
                "{} bytes are not whole {self:?} blocks",
                raw.len()
            )));
        }
        let mut out = Vec::with_capacity(raw.len() / bb * self.block_elems());
        for b in raw.chunks_exact(bb) {
            decode_block(self, b, &mut out);
        }
        Ok(out)
    }
}

fn h(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// `Q4_K` / `Q5_K`: 6-bit scale and min of sub-block `j` (of 8) from the 12 packed bytes.
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        (f32::from(q[j] & 63), f32::from(q[j + 4] & 63))
    } else {
        (
            f32::from((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4)),
            f32::from((q[j + 4] >> 4) | ((q[j] >> 6) << 4)),
        )
    }
}

/// ggml's `ksigns_iq2xs`: 7 sign bits plus an eighth making the count of minus signs even.
const fn ksign(i: u32) -> u32 {
    let i = i & 127;
    i | ((i.count_ones() & 1) << 7)
}

#[allow(clippy::too_many_lines)]
fn decode_block(t: GgmlType, b: &[u8], out: &mut Vec<f32>) {
    match t {
        GgmlType::F32 => out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        GgmlType::F16 => out.push(h(b, 0)),
        GgmlType::BF16 => out.push(bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))),
        GgmlType::Q4_0 | GgmlType::Q4_1 => {
            let d = h(b, 0);
            let (m, qs, off) = if t == GgmlType::Q4_1 {
                (h(b, 2), &b[4..20], 0.0)
            } else {
                (0.0, &b[2..18], 8.0)
            };
            let start = out.len();
            out.resize(start + 32, 0.0);
            for j in 0..16 {
                out[start + j] = (f32::from(qs[j] & 0xf) - off) * d + m;
                out[start + j + 16] = (f32::from(qs[j] >> 4) - off) * d + m;
            }
        }
        GgmlType::Q5_0 | GgmlType::Q5_1 => {
            let d = h(b, 0);
            let (m, qh, qs, off) = if t == GgmlType::Q5_1 {
                (h(b, 2), u32_at(b, 4), &b[8..24], 0.0)
            } else {
                (0.0, u32_at(b, 2), &b[6..22], 16.0)
            };
            let start = out.len();
            out.resize(start + 32, 0.0);
            for j in 0..16 {
                let h0 = ((qh >> j) & 1) << 4;
                let h1 = ((qh >> (j + 16)) & 1) << 4;
                out[start + j] = ((u32::from(qs[j] & 0xf) | h0) as f32 - off) * d + m;
                out[start + j + 16] = ((u32::from(qs[j] >> 4) | h1) as f32 - off) * d + m;
            }
        }
        GgmlType::Q8_0 => {
            let d = h(b, 0);
            out.extend(b[2..34].iter().map(|&q| f32::from(q.cast_signed()) * d));
        }
        GgmlType::IQ4_NL => {
            let d = h(b, 0);
            let start = out.len();
            out.resize(start + 32, 0.0);
            for j in 0..16 {
                out[start + j] = d * f32::from(IQ4NL_VALUES[usize::from(b[2 + j] & 0xf)]);
                out[start + j + 16] = d * f32::from(IQ4NL_VALUES[usize::from(b[2 + j] >> 4)]);
            }
        }
        GgmlType::Q4_K | GgmlType::Q5_K => {
            let (d, dmin) = (h(b, 0), h(b, 2));
            let scales = &b[4..16];
            let (qh, qs) = if t == GgmlType::Q5_K {
                (Some(&b[16..48]), &b[48..176])
            } else {
                (None, &b[16..144])
            };
            for i in 0..4 {
                for half in 0..2 {
                    let (sc, mn) = scale_min_k4(2 * i + half, scales);
                    let (dl, ml) = (d * sc, dmin * mn);
                    for l in 0..32 {
                        let q = qs[32 * i + l];
                        let mut v = u32::from(if half == 0 { q & 0xf } else { q >> 4 });
                        if let Some(qh) = qh {
                            v |= u32::from((qh[l] >> (2 * i + half)) & 1) << 4;
                        }
                        out.push(dl * v as f32 - ml);
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            let (ql, qh, sc, d) = (&b[0..128], &b[128..192], &b[192..208], h(b, 208));
            for n in 0..2 {
                let (ql, qh, sc) = (&ql[64 * n..], &qh[32 * n..], &sc[8 * n..]);
                let start = out.len();
                out.resize(start + 128, 0.0);
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = i32::from((ql[l] & 0xf) | ((qh[l] & 3) << 4)) - 32;
                    let q2 = i32::from((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    let s = |k: usize| d * f32::from(sc[is + k].cast_signed());
                    out[start + l] = s(0) * q1 as f32;
                    out[start + l + 32] = s(2) * q2 as f32;
                    out[start + l + 64] = s(4) * q3 as f32;
                    out[start + l + 96] = s(6) * q4 as f32;
                }
            }
        }
        GgmlType::IQ4_XS => {
            let d = h(b, 0);
            let scales_h = u32::from(u16::from_le_bytes([b[2], b[3]]));
            let (scales_l, qs) = (&b[4..8], &b[8..136]);
            for ib in 0..8 {
                let ls = u32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
                    | (((scales_h >> (2 * ib)) & 3) << 4);
                let dl = d * (ls as f32 - 32.0);
                let start = out.len();
                out.resize(start + 32, 0.0);
                for j in 0..16 {
                    let q = qs[16 * ib + j];
                    out[start + j] = dl * f32::from(IQ4NL_VALUES[usize::from(q & 0xf)]);
                    out[start + j + 16] = dl * f32::from(IQ4NL_VALUES[usize::from(q >> 4)]);
                }
            }
        }
        GgmlType::IQ3_XXS => {
            let d = h(b, 0);
            let (qs, signs) = (&b[2..66], &b[66..98]);
            for ib in 0..8 {
                let aux = u32_at(signs, 4 * ib);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let s = ksign(aux >> (7 * l));
                    let g1 = IQ3XXS_GRID[usize::from(qs[8 * ib + 2 * l])];
                    let g2 = IQ3XXS_GRID[usize::from(qs[8 * ib + 2 * l + 1])];
                    for (j, g) in [(0, g1), (4, g2)] {
                        for i in 0..4 {
                            let v = ((g >> (8 * i)) & 0xff) as f32;
                            let neg = (s >> (j + i)) & 1 != 0;
                            out.push(db * if neg { -v } else { v });
                        }
                    }
                }
            }
        }
        GgmlType::IQ2_XXS => {
            let d = h(b, 0);
            for ib in 0..8 {
                let (a0, a1) = (u32_at(b, 2 + 8 * ib), u32_at(b, 6 + 8 * ib));
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let g = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xff) as usize];
                    let s = ksign(a1 >> (7 * l));
                    for j in 0..8 {
                        let v = ((g >> (8 * j)) & 0xff) as f32;
                        out.push(db * if (s >> j) & 1 != 0 { -v } else { v });
                    }
                }
            }
        }
    }
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::Int(v) => Some(*v != 0),
            _ => None,
        }
    }
}

/// One tensor of the file: ggml dims (`ne[0]` = row length, fastest first), type and place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    pub dims: Vec<usize>,
    pub ty: GgmlType,
    pub file: usize,
    /// Absolute byte offset in its file.
    pub start: u64,
    pub bytes: usize,
}

impl GgufTensor {
    /// Row-major shape, outermost first (the reverse of the ggml dims), as safetensors gives it.
    pub fn shape(&self) -> Vec<usize> {
        self.dims.iter().rev().copied().collect()
    }

    pub fn elements(&self) -> usize {
        self.dims.iter().product()
    }
}

/// A GGUF model: metadata of the first file, tensors of every shard.
#[derive(Debug)]
pub struct Gguf {
    pub files: Vec<PathBuf>,
    pub meta: HashMap<String, MetaValue>,
    pub tensors: HashMap<String, GgufTensor>,
}

/// `name-00001-of-00004.gguf` -> every shard path, else just the path.
fn shards(path: &Path) -> Vec<PathBuf> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let Some(stem) = name.strip_suffix(".gguf") else {
        return vec![path.to_path_buf()];
    };
    let parts: Vec<&str> = stem.rsplitn(4, '-').collect();
    if let [total, "of", _index, base] = parts[..]
        && let Ok(count) = total.parse::<usize>()
        && total.len() == 5
    {
        return (1..=count)
            .map(|i| path.with_file_name(format!("{base}-{i:05}-of-{total}.gguf")))
            .collect();
    }
    vec![path.to_path_buf()]
}

struct Reader<R> {
    r: R,
    path: PathBuf,
}

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r
            .read_exact(&mut b)
            .map_err(|e| Error::Io(format!("{}: {e}", self.path.display())))?;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > 1 << 26 {
            return Err(Error::Format(format!(
                "{}: string of {n} bytes",
                self.path.display()
            )));
        }
        let mut b = vec![0u8; n as usize];
        self.r
            .read_exact(&mut b)
            .map_err(|e| Error::Io(format!("{}: {e}", self.path.display())))?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::Int(i64::from(self.bytes::<1>()?[0])),
            1 => MetaValue::Int(i64::from(self.bytes::<1>()?[0].cast_signed())),
            2 => MetaValue::Int(i64::from(u16::from_le_bytes(self.bytes()?))),
            3 => MetaValue::Int(i64::from(i16::from_le_bytes(self.bytes()?))),
            4 => MetaValue::Int(i64::from(self.u32()?)),
            5 => MetaValue::Int(i64::from(i32::from_le_bytes(self.bytes()?))),
            6 => MetaValue::Float(f64::from(f32::from_le_bytes(self.bytes()?))),
            7 => MetaValue::Bool(self.bytes::<1>()?[0] != 0),
            8 => MetaValue::Str(self.string()?),
            9 if depth < 4 => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > 1 << 24 {
                    return Err(Error::Format(format!(
                        "{}: array of {n} values",
                        self.path.display()
                    )));
                }
                MetaValue::Array(
                    (0..n)
                        .map(|_| self.value(et, depth + 1))
                        .collect::<Result<_>>()?,
                )
            }
            10 => MetaValue::Int(self.u64()?.cast_signed()),
            11 => MetaValue::Int(i64::from_le_bytes(self.bytes()?)),
            12 => MetaValue::Float(f64::from_le_bytes(self.bytes()?)),
            9 => {
                return Err(Error::Format(format!(
                    "{}: metadata arrays nested more than 4 deep",
                    self.path.display()
                )));
            }
            _ => {
                return Err(Error::Format(format!(
                    "{}: metadata type {ty}",
                    self.path.display()
                )));
            }
        })
    }
}

impl Gguf {
    /// Opens a `.gguf` file and, for a split model, its other shards.
    pub fn open(path: &Path) -> Result<Self> {
        let files = shards(path);
        let mut meta = HashMap::new();
        let mut tensors = HashMap::new();
        for (fi, file) in files.iter().enumerate() {
            let f = File::open(file).map_err(|e| Error::Io(format!("{}: {e}", file.display())))?;
            let size = f
                .metadata()
                .map_err(|e| Error::Io(format!("{}: {e}", file.display())))?
                .len();
            let mut r = Reader {
                r: BufReader::new(f),
                path: file.clone(),
            };
            if &r.bytes::<4>()? != b"GGUF" {
                return Err(Error::Format(format!(
                    "{}: not a GGUF file",
                    file.display()
                )));
            }
            let version = r.u32()?;
            if !(2..=3).contains(&version) {
                return Err(Error::Unsupported(format!(
                    "{}: GGUF version {version}",
                    file.display()
                )));
            }
            let (n_tensors, n_kv) = (r.u64()?, r.u64()?);
            if n_tensors > 1 << 20 || n_kv > 1 << 20 {
                return Err(Error::Format(format!(
                    "{}: {n_tensors} tensors, {n_kv} keys",
                    file.display()
                )));
            }
            let mut kv = HashMap::new();
            for _ in 0..n_kv {
                let key = r.string()?;
                let ty = r.u32()?;
                kv.insert(key, r.value(ty, 0)?);
            }
            let align = kv
                .get("general.alignment")
                .and_then(MetaValue::as_u64)
                .unwrap_or(32)
                .max(1);
            let mut infos = Vec::with_capacity(n_tensors as usize);
            for _ in 0..n_tensors {
                let name = r.string()?;
                let nd = r.u32()?;
                if nd > 4 {
                    return Err(Error::Format(format!("{name}: {nd} dims")));
                }
                let dims: Vec<usize> = (0..nd)
                    .map(|_| r.u64().map(|d| d as usize))
                    .collect::<Result<_>>()?;
                let ty = r.u32()?;
                let offset = r.u64()?;
                infos.push((name, dims, ty, offset));
            }
            let here =
                r.r.stream_position()
                    .map_err(|e| Error::Io(format!("{}: {e}", file.display())))?;
            let data = here.div_ceil(align) * align;
            for (name, dims, ty, offset) in infos {
                let ty = GgmlType::from_id(ty)
                    .map_err(|e| Error::Unsupported(format!("{name}: {e}")))?;
                // Checked: dims and offsets come from the file, and a wrapped product or sum
                // would pass the bounds check.
                let past =
                    || Error::Format(format!("{name}: data past the end of {}", file.display()));
                let elements = dims
                    .iter()
                    .try_fold(1usize, |n, &d| n.checked_mul(d))
                    .ok_or_else(past)?;
                let start = data.checked_add(offset).ok_or_else(past)?;
                let bytes = ty
                    .bytes_of(elements)
                    .map_err(|e| Error::Format(format!("{name}: {e}")))?;
                if start.checked_add(bytes as u64).is_none_or(|end| end > size) {
                    return Err(past());
                }
                let t = GgufTensor {
                    bytes: 0,
                    dims,
                    ty,
                    file: fi,
                    start,
                };
                tensors.insert(name, GgufTensor { bytes, ..t });
            }
            if fi == 0 {
                meta = kv;
            }
        }
        Ok(Self {
            files,
            meta,
            tensors,
        })
    }

    /// Raw file bytes of a tensor.
    pub fn raw(&self, name: &str) -> Result<Vec<u8>> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Format(format!("GGUF has no tensor {name}")))?;
        let path = &self.files[t.file];
        let mut f = File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        f.seek(SeekFrom::Start(t.start))
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let mut buf = vec![0u8; t.bytes];
        f.read_exact(&mut buf)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Ok(buf)
    }

    pub fn arch(&self) -> &str {
        self.meta
            .get("general.architecture")
            .and_then(MetaValue::as_str)
            .unwrap_or_default()
    }

    /// `<arch>.<key>`.
    pub fn arch_key(&self, key: &str) -> Option<&MetaValue> {
        self.meta.get(&format!("{}.{key}", self.arch()))
    }

    pub fn file_bytes(&self) -> u64 {
        self.files
            .iter()
            .filter_map(|f| f.metadata().ok())
            .map(|m| m.len())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ksigns_match_ggml() {
        // The first entries of ggml's ksigns_iq2xs.
        let want = [0u32, 129, 130, 3, 132, 5, 6, 135, 136, 9];
        for (i, w) in want.iter().enumerate() {
            assert_eq!(ksign(i as u32), *w);
        }
    }

    #[test]
    fn shard_names() {
        let p = Path::new("/m/Qwen3-Coder-Next-Q4_K_M-00002-of-00004.gguf");
        let s = shards(p);
        assert_eq!(s.len(), 4);
        assert_eq!(
            s[0],
            Path::new("/m/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf")
        );
        assert_eq!(
            shards(Path::new("/m/model-Q4.gguf")),
            [Path::new("/m/model-Q4.gguf")]
        );
    }

    #[test]
    fn q8_0_and_slots() {
        let mut b = vec![0u8; 34];
        b[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        for (i, q) in b[2..].iter_mut().enumerate() {
            *q = (i as i8 - 16).cast_unsigned();
        }
        let v = GgmlType::Q8_0.dequantize(&b).unwrap();
        assert_eq!(v[0], -8.0);
        assert_eq!(v[31], 7.5);
        let slots = GgmlType::Q8_0.to_slots(&[b.clone(), b].concat());
        assert_eq!(slots.len(), 72);
        assert_eq!(slots[36..70], slots[0..34]);
    }
}
