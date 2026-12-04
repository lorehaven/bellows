use bellows_engine::{Sampler, SamplingParams};

#[test]
fn greedy_takes_the_maximum() {
    let mut s = Sampler::new(SamplingParams::greedy());
    assert_eq!(s.sample(&[0.1, 3.0, 2.0], &[]), 1);
}

#[test]
fn repetition_penalty_changes_greedy_choice() {
    let params = SamplingParams {
        repetition_penalty: 2.0,
        ..SamplingParams::greedy()
    };
    assert_eq!(Sampler::new(params).sample(&[0.0, 3.0, 2.0], &[1]), 2);
}

#[test]
fn top_k_one_is_greedy_and_seed_repeats() {
    let params = SamplingParams {
        top_k: 1,
        seed: Some(7),
        ..SamplingParams::default()
    };
    assert_eq!(Sampler::new(params).sample(&[0.0, 1.0, 5.0, 4.9], &[]), 2);
    let params = SamplingParams {
        seed: Some(42),
        ..SamplingParams::default()
    };
    let logits: Vec<f32> = (0..50).map(|i| (i % 7) as f32).collect();
    let a: Vec<u32> = {
        let mut s = Sampler::new(params.clone());
        (0..20).map(|_| s.sample(&logits, &[])).collect()
    };
    let b: Vec<u32> = {
        let mut s = Sampler::new(params);
        (0..20).map(|_| s.sample(&logits, &[])).collect()
    };
    assert_eq!(a, b);
    assert!(
        a.iter().collect::<std::collections::HashSet<_>>().len() > 1,
        "sampling should vary"
    );
}

#[test]
fn top_p_and_min_p_cut_the_tail() {
    // Token 0 holds almost all the mass; top_p 0.5 and min_p 0.5 both leave only it.
    let logits = [10.0, 0.0, 0.0, 0.0];
    for params in [
        SamplingParams {
            top_p: 0.5,
            seed: Some(1),
            ..SamplingParams::default()
        },
        SamplingParams {
            min_p: 0.5,
            seed: Some(1),
            ..SamplingParams::default()
        },
    ] {
        let mut s = Sampler::new(params);
        assert!((0..100).all(|_| s.sample(&logits, &[]) == 0));
    }
}
