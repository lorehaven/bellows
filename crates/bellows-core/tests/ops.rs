use bellows_core::dtype::{DType, bf16_to_f32, f16_to_f32, f32_to_bf16, to_f32};
use bellows_core::ops;

#[test]
fn bf16_round_trip_and_rounding() {
    for v in [0.0f32, 1.0, -2.5, 3.140_625, 2.0f32.powi(-100), 65536.0] {
        assert_eq!(bf16_to_f32(f32_to_bf16(v)), v, "{v}");
    }
    // 1 + 2^-8 is halfway between two bf16 values; ties go to even (1.0).
    assert_eq!(bf16_to_f32(f32_to_bf16(1.0 + 1.0 / 256.0)), 1.0);
    assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
}

#[test]
fn f16_values() {
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
    assert!(f16_to_f32(0x7c00).is_infinite());
    assert_eq!(to_f32(DType::F16, &[0x00, 0x3c]).unwrap(), vec![1.0]);
}

#[test]
fn matmul_matches_hand_computation() {
    // x [2,3], w [2,3] -> y [2,2]
    let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let w = [1.0, 0.0, -1.0, 0.5, 0.5, 0.5];
    assert_eq!(ops::matmul_t(&x, &w, 2, 2, 3), vec![-2.0, 3.0, -2.0, 7.5]);
}

#[test]
fn rmsnorm_unit_rows() {
    let out = ops::rmsnorm(&[3.0, 4.0], &[1.0, 2.0], 2, 0.0);
    let rms = (12.5f32).sqrt();
    assert!((out[0] - 3.0 / rms).abs() < 1e-6 && (out[1] - 8.0 / rms).abs() < 1e-6);
}

#[test]
fn rope_at_position_zero_is_identity_and_preserves_norm() {
    let table = ops::rope_table(4, 4, 10000.0);
    let mut x = vec![1.0, 2.0, 3.0, 4.0];
    ops::rope(&mut x, &[0], 1, 4, &table);
    assert_eq!(x, vec![1.0, 2.0, 3.0, 4.0]);
    ops::rope(&mut x, &[3], 1, 4, &table);
    let norm: f32 = x.iter().map(|v| v * v).sum();
    assert!((norm - 30.0).abs() < 1e-4);
}

#[test]
fn attention_single_key_returns_value() {
    // One query at position 0 sees only key 0, so the output is v[0].
    let out = ops::attention(&[1.0, 0.0], &[5.0, 5.0], &[7.0, -1.0], 1, 1, 1, 2, 0, 1.0);
    assert_eq!(out, vec![7.0, -1.0]);
}

#[test]
fn small_helpers() {
    assert_eq!(ops::argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    let mut v = vec![3.0, 4.0];
    ops::l2_normalize(&mut v);
    assert_eq!(v, vec![0.6, 0.8]);
    assert!((ops::cosine(&[1.0, 0.0], &[1.0, 1.0]) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    let s = ops::softmax(&[0.0, 0.0]);
    assert_eq!(s, vec![0.5, 0.5]);
    assert_eq!(ops::silu_mul(&[0.0, 2.0], 1), vec![0.0]);
}

#[test]
fn f16_rounding() {
    use bellows_core::f32_to_f16;
    for v in [0.0f32, 1.0, -2.0, 65504.0, 2.0f32.powi(-24), 0.333_251_95] {
        assert_eq!(f16_to_f32(f32_to_f16(v)), v, "{v}");
    }
    assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00, "tie to even");
    assert_eq!(f32_to_f16(1e6), 0x7c00, "overflow is infinity");
    assert!((f16_to_f32(f32_to_f16(0.1)) - 0.1).abs() < 1e-4);
}

/// Inverse frequencies against HF transformers' formulas (`modeling_rope_utils`, float32), for a
/// head of 128 and theta 1e6: `YaRN` factor 4 over 32768 positions, Llama 3.1 factor 8.
#[test]
fn rope_scaling_matches_hf() {
    let at = [0usize, 10, 20, 30, 40, 50, 63];
    let close = |got: &[f64], want: &[f64]| {
        for (i, w) in at.iter().zip(want) {
            assert!(
                (got[*i] - w).abs() <= w.abs() * 1e-5,
                "index {i}: {} vs {w}",
                got[*i]
            );
        }
    };
    let factor = 4.0;
    let yarn = ops::RopeScaling::Yarn {
        factor,
        original_max: 32768.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        attention_factor: ops::RopeScaling::yarn_attention_factor(factor, None, None),
        truncate: true,
    };
    let (freqs, attention) = yarn.inv_freq(128, 1e6);
    assert!((attention - 1.138_629_436_111_989).abs() < 1e-12);
    close(
        &freqs,
        &[
            1.0,
            0.115_478_202_700_614_93,
            0.013_335_214_927_792_55,
            0.001_064_360_956_661_403_2,
            4.445_698_505_151_085_6e-5,
            5.133_812_464_919_174e-6,
            3.102_344_408_034_696e-7,
        ],
    );
    let llama3 = ops::RopeScaling::Llama3 {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max: 8192.0,
    };
    let (freqs, attention) = llama3.inv_freq(128, 1e6);
    assert!((attention - 1.0).abs() < f64::EPSILON);
    close(
        &freqs,
        &[
            1.0,
            0.115_478_202_700_614_93,
            0.013_335_214_927_792_55,
            0.000_645_117_827_345_109_5,
            2.222_849_252_575_542_8e-5,
            2.566_906_232_459_587e-6,
            1.551_172_204_017_348e-7,
        ],
    );
    // The table scales cos/sin by the attention factor.
    let table = ops::rope_table_scaled(2, 128, 1e6, yarn);
    assert!((f64::from(table[0]) - attention_yarn()).abs() < 1e-6);
}

fn attention_yarn() -> f64 {
    ops::RopeScaling::yarn_attention_factor(4.0, None, None)
}

/// Every e4m3 value survives the round trip; midpoints round to even; large values saturate.
#[test]
fn f8e4m3_round_trip() {
    use bellows_core::{f8e4m3_to_f32, f32_to_f8e4m3};
    for b in 0u8..=255 {
        if b & 0x7f == 0x7f {
            assert!(f8e4m3_to_f32(b).is_nan());
            continue;
        }
        let v = f8e4m3_to_f32(b);
        let back = f32_to_f8e4m3(v);
        // -0 and +0 both come back as zero.
        assert!(
            back == b || (v == 0.0 && back.trailing_zeros() >= 7),
            "{b:#04x} -> {v} -> {back:#04x}"
        );
    }
    assert_eq!(f32_to_f8e4m3(1000.0), 0x7e);
    assert_eq!(f32_to_f8e4m3(-1000.0), 0xfe);
    // 1.0625 lies halfway between 1.0 (0x38) and 1.125 (0x39): to even, 0x38.
    assert_eq!(f32_to_f8e4m3(1.0625), 0x38);
    assert_eq!(f32_to_f8e4m3(1.1875), 0x3a);
}

#[test]
fn nan_and_empty_inputs() {
    // A NaN output must never pass a tolerance check.
    assert_eq!(
        ops::max_abs_diff(&[f32::NAN, 1.0], &[0.0, 1.0]),
        f32::INFINITY
    );
    assert_eq!(ops::max_abs_diff(&[0.0], &[f32::NAN]), f32::INFINITY);
    assert_eq!(
        ops::max_abs_diff(&[f32::NAN, f32::INFINITY], &[f32::NAN, f32::INFINITY]),
        0.0
    );
    assert_eq!(ops::max_abs_diff(&[1.0, -2.0], &[1.5, -2.0]), 0.5);
    // argmax passes over NaN, also at index 0.
    assert_eq!(ops::argmax(&[f32::NAN, 1.0, 3.0, 2.0]), 2);
    assert_eq!(ops::argmax(&[1.0, f32::NAN, 0.5]), 0);
    assert_eq!(ops::argmax(&[f32::NAN, f32::NAN]), 0);
    assert_eq!(ops::argmax(&[]), 0);
    assert_eq!(ops::argmax(&[2.0, 2.0, 1.0]), 0);
    // An empty batch is an empty result, not a panic.
    assert_eq!(ops::matmul_t(&[], &[1.0, 2.0], 0, 1, 2), [] as [f32; 0]);
}

#[test]
#[should_panic(expected = "not rows of 4")]
fn rmsnorm_refuses_a_partial_row() {
    let _ = ops::rmsnorm(&[1.0; 6], &[1.0; 4], 4, 1e-6);
}

#[test]
#[should_panic(expected = "groups of")]
fn attention_refuses_mismatched_heads() {
    let _ = ops::attention(
        &[0.0; 3 * 4],
        &[0.0; 2 * 4],
        &[0.0; 2 * 4],
        1,
        3,
        2,
        4,
        0,
        1.0,
    );
}
