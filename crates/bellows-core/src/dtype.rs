//! Element types of weights and activations.

/// Element types found in checkpoints.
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

impl DType {
    /// Parses a safetensors dtype name.
    pub fn from_safetensors(name: &str) -> Option<Self> {
        Some(match name {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "F8_E4M3" => Self::F8E4M3,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "U8" => Self::U8,
            "I8" => Self::I8,
            _ => return None,
        })
    }

    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::F8E4M3 | Self::U8 | Self::I8 => 1,
            Self::I64 => 8,
        }
    }
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Rounds to nearest even; NaN stays NaN.
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let out = match (exp, frac) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalise.
            let shift = frac.leading_zeros() - 21;
            let frac = (frac << shift) & 0x3ff;
            sign | ((127 - 15 + 1 - shift) << 23) | (frac << 13)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, _) => sign | 0x7fc0_0000,
        _ => sign | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(out)
}

/// float8 e4m3 ("fn": no infinities, 0x7f / 0xff are NaN) to f32.
pub fn f8e4m3_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 3) & 0x0f);
    let mant = f32::from(bits & 0x07);
    if bits & 0x7f == 0x7f {
        return f32::NAN;
    }
    if exp == 0 {
        sign * mant / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + mant / 8.0) * 2f32.powi(exp - 7)
    }
}

/// f32 to float8 e4m3, rounding to nearest even and saturating at +-448 (NaN becomes 0x7f).
pub fn f32_to_f8e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let a = f64::from(value.abs()).min(448.0);
    let round_even = |x: f64| {
        let r = x.round();
        if (x - x.trunc() - 0.5).abs() < f64::EPSILON && r % 2.0 != 0.0 {
            r - 1.0
        } else {
            r
        }
    };
    // Subnormals: multiples of 2^-9 below 2^-6.
    if a < 2f64.powi(-6) {
        let m = round_even(a / 2f64.powi(-9)) as u8;
        return sign | m; // m == 8 is exactly the smallest normal, 0x08
    }
    let mut e = a.log2().floor() as i32;
    let mut m = round_even((a / 2f64.powi(e) - 1.0) * 8.0);
    if m >= 8.0 {
        e += 1;
        m = 0.0;
    }
    let bits = (((e + 7) as u8) << 3) | m as u8;
    sign | bits.min(0x7e)
}

/// Converts raw little-endian tensor bytes of `dtype` to f32 (floating types only).
pub fn to_f32(dtype: DType, bytes: &[u8]) -> Option<Vec<f32>> {
    let pairs = || {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
    };
    Some(match dtype {
        DType::F32 => crate::bytes_f32(bytes),
        DType::BF16 => pairs().map(bf16_to_f32).collect(),
        DType::F16 => pairs().map(f16_to_f32).collect(),
        DType::F8E4M3 => bytes.iter().map(|b| f8e4m3_to_f32(*b)).collect(),
        _ => return None,
    })
}

/// Rounds to the nearest f16 (ties to even), as GLSL `packHalf2x16` does on RADV; overflow
/// becomes infinity.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // Subnormal: shift the implicit-1 mantissa into place, rounding to nearest even.
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1 << (shift - 1);
        let rem = m & ((1 << shift) - 1);
        let mut out = m >> shift;
        if rem > half || (rem == half && out & 1 == 1) {
            out += 1;
        }
        return sign | out as u16;
    }
    let mut out = ((e as u32) << 10) | (frac >> 13);
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && out & 1 == 1) {
        out += 1; // may carry into the exponent, which is correct (up to infinity)
    }
    sign | out as u16
}
