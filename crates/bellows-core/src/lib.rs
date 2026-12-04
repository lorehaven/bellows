//! Dtypes, byte conversions and CPU reference ops.
//!
//! The reference ops are written for clarity and checked by hand-computed tests; every GPU
//! kernel is tested against them, and `bellows-model` runs whole models with them to check the
//! GPU forward pass layer by layer. [`cpu`] holds the fast CPU kernels of `--device cpu`.

pub mod cpu;
mod cpu_bf16;
pub mod dtype;
pub mod ops;

pub use dtype::{
    DType, bf16_to_f32, f8e4m3_to_f32, f16_to_f32, f32_to_bf16, f32_to_f8e4m3, f32_to_f16,
};

/// f32 values as little-endian bytes.
pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Little-endian bytes as f32 values (a trailing partial value is ignored).
pub fn bytes_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// u32 values as little-endian bytes.
pub fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
