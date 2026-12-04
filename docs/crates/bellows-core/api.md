---
title: "API: root and dtype"
parent: bellows-core
grand_parent: Crates
nav_order: 2
---

Public items of `bellows_core` (`crates/bellows-core/src/lib.rs` and `src/dtype.rs`), in source order. The CPU reference ops are on the next page: [API: `ops`](api-ops.md); the fast CPU kernels of `--device cpu` on [API: `cpu`](api-cpu.md).

All items here are free functions or plain data types: no global state, no I/O, no `unsafe` (the crate's one `unsafe` call is in the CPU kernels, see [API: `cpu`](api-cpu.md#the-one-unsafe-call)). Every type here is `Send + Sync`. None of the functions carries `#[must_use]` (the workspace allows `clippy::must_use_candidate`).

## Crate root

```rust
pub mod cpu;
pub mod dtype;
pub mod ops;

pub use dtype::{DType, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_f8e4m3, f8e4m3_to_f32};
```

The re-exports make `bellows_core::DType` and the six scalar conversions available at the root. `dtype::to_f32` is **not** re-exported; name it as `bellows_core::dtype::to_f32`.

### `f32_bytes`

```rust
pub fn f32_bytes(values: &[f32]) -> Vec<u8>
```

Each value as 4 little-endian bytes (`f32::to_le_bytes`), concatenated. The result has `values.len() * 4` bytes. Bit patterns (NaN payloads, `-0.0`) are kept.

### `bytes_f32`

```rust
pub fn bytes_f32(bytes: &[u8]) -> Vec<f32>
```

The inverse of `f32_bytes`: every complete group of 4 bytes is read with `f32::from_le_bytes`. A trailing partial group (1 to 3 bytes) is ignored, so the result has `bytes.len() / 4` values. Never fails.

```rust
assert_eq!(bellows_core::bytes_f32(&[0, 0, 128, 63, 1]), vec![1.0]);
```

### `u32_bytes`

```rust
pub fn u32_bytes(values: &[u32]) -> Vec<u8>
```

Each value as 4 little-endian bytes, concatenated. Used to build push-constant payloads and index buffers for the kernels.

## Module `dtype`

"Element types of weights and activations." Free functions in source order: `bf16_to_f32`, `f32_to_bf16`, `f16_to_f32`, `f8e4m3_to_f32`, `f32_to_f8e4m3`, `to_f32`, `f32_to_f16`. The bit layouts of each format are in [Internals](internals.md#number-formats).

### `DType`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    F8E4M3,
    I32,
    I64,
    U8,
    I8,
}
```

"Element types found in checkpoints." No `Hash`, `Default`, `Display` or `FromStr`; parse names with `from_safetensors`.

#### `DType::from_safetensors`

```rust
pub fn from_safetensors(name: &str) -> Option<Self>
```

Parses a safetensors dtype name. Exact, case-sensitive matches:

| `name` | Result |
|---|---|
| `"F32"` | `F32` |
| `"F16"` | `F16` |
| `"BF16"` | `BF16` |
| `"F8_E4M3"` | `F8E4M3` |
| `"I32"` | `I32` |
| `"I64"` | `I64` |
| `"U8"` | `U8` |
| `"I8"` | `I8` |
| anything else | `None` |

Other safetensors dtypes (`F64`, `I16`, `U16`, `BOOL`, `F8_E5M2`, ...) are `None`.

#### `DType::size`

```rust
pub fn size(self) -> usize
```

Bytes per element: `F32`, `I32` → 4; `F16`, `BF16` → 2; `F8E4M3`, `U8`, `I8` → 1; `I64` → 8.

### `bf16_to_f32`

```rust
pub fn bf16_to_f32(bits: u16) -> f32
```

Exact: the 16 bits become the upper half of an `f32` (`f32::from_bits(u32::from(bits) << 16)`). NaN, infinities, subnormals and signed zero carry over unchanged.

### `f32_to_bf16`

```rust
pub fn f32_to_bf16(value: f32) -> u16
```

"Rounds to nearest even; NaN stays NaN." Rounding adds `0x7fff + ((bits >> 16) & 1)` to the bits and takes the upper half, so ties go to the even bf16 value and values above the largest finite bf16 round to infinity (`f32::MAX` → `0x7f80`). NaN keeps its sign and upper payload bits and gets the quiet bit `0x40` set (`f32::NAN` → `0x7fc0`).

```rust
use bellows_core::{bf16_to_f32, f32_to_bf16};
assert_eq!(bf16_to_f32(f32_to_bf16(1.0 + 1.0 / 256.0)), 1.0);   // a tie goes to even
```

### `f16_to_f32`

```rust
pub fn f16_to_f32(bits: u16) -> f32
```

Exact IEEE binary16 to binary32 widening, subnormals included (normalised into the `f32` exponent range). Infinity stays infinity; every NaN becomes the canonical quiet NaN `0x7fc0_0000` with the input's sign (the payload is not kept).

### `f8e4m3_to_f32`

```rust
pub fn f8e4m3_to_f32(bits: u8) -> f32
```

"float8 e4m3 ("fn": no infinities, 0x7f / 0xff are NaN) to f32." Exponent bias 7, 3 mantissa bits. Exponent 0 is subnormal (`mant / 8 · 2⁻⁶`). The largest finite value is `0x7e` = 448. Both `0x7f` and `0xff` return `f32::NAN` (positive); every other pattern, including exponent 15 with mantissa 0 to 6, is finite.

### `f32_to_f8e4m3`

```rust
pub fn f32_to_f8e4m3(value: f32) -> u8
```

"f32 to float8 e4m3, rounding to nearest even and saturating at +-448 (NaN becomes 0x7f)." Details:

* Magnitudes are clamped to 448 before rounding, so infinities and anything larger become `0x7e` / `0xfe`.
* Below 2⁻⁶ the result is a subnormal: the magnitude is rounded to a multiple of 2⁻⁹ (ties to even); a value that rounds up to 8 · 2⁻⁹ becomes `0x08`, the smallest normal.
* The sign bit follows `f32::is_sign_negative`, so `-0.0` gives `0x80`.
* NaN gives `0x7f` whatever its sign.
* Computed through `f64`; the tie test compares the fractional part with 0.5 within `f64::EPSILON`.

Every non-NaN e4m3 value survives `f8e4m3_to_f32` → `f32_to_f8e4m3` unchanged (both zeros come back as a zero); this is tested for all 256 patterns.

### `to_f32`

```rust
pub fn to_f32(dtype: DType, bytes: &[u8]) -> Option<Vec<f32>>
```

"Converts raw little-endian tensor bytes of `dtype` to f32 (floating types only)."

| `dtype` | Conversion |
|---|---|
| `F32` | `crate::bytes_f32(bytes)` |
| `BF16` | each little-endian `u16` through `bf16_to_f32` |
| `F16` | each little-endian `u16` through `f16_to_f32` |
| `F8E4M3` | each byte through `f8e4m3_to_f32` |
| `I32`, `I64`, `U8`, `I8` | `None` |

A trailing partial element is dropped silently (`as_chunks`). The result has `bytes.len() / dtype.size()` values.

### `f32_to_f16`

```rust
pub fn f32_to_f16(value: f32) -> u16
```

"Rounds to the nearest f16 (ties to even), as GLSL `packHalf2x16` does on RADV; overflow becomes infinity."

* Infinity → `0x7c00` with the sign; NaN → `0x7e00` with the sign (quiet bit `0x200`, payload not kept).
* Finite values whose biased exponent is 31 or more (magnitude ≥ 65536) → infinity. Values from 65520 up round to infinity through the mantissa carry (`f32_to_f16(65520.0)` = `0x7c00`).
* Subnormal results (magnitude below 2⁻¹⁴) are rounded to nearest even; magnitudes below 2⁻²⁵ flush to a signed zero, exactly 2⁻²⁵ is a tie that rounds to zero.

```rust
use bellows_core::{f16_to_f32, f32_to_f16};
assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00);   // tie to even
assert_eq!(f32_to_f16(1e6), 0x7c00);                  // overflow is infinity
assert_eq!(f16_to_f32(f32_to_f16(65504.0)), 65504.0);
```
