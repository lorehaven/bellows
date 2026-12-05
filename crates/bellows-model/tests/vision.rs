//! The Qwen3.5 vision encoder against HF transformers (`tests/data/qwen35_vision.json`, made from
//! `picture.png` with Qwen/Qwen3.5-0.8B): preprocessing, the CPU tower, the GPU tower, and the
//! 3D positions. Needs Qwen/Qwen3.5-0.8B in the HF cache; skipped otherwise.

use bellows_core::ops;
use bellows_model::vision::{
    ReferenceVision, VisionConfig, VisionTower, mrope_positions, preprocess, smart_resize,
};
use quench_serde::Value;

/// A missing model or tokenizer skips the test, unless `BELLOWS_REQUIRE_MODELS` is set (CI with
/// the models): then it fails, so a run without them cannot pass silently.
fn missing<T>(what: &str) -> Option<T> {
    assert!(
        std::env::var_os("BELLOWS_REQUIRE_MODELS").is_none(),
        "{what} is not available and BELLOWS_REQUIRE_MODELS is set"
    );
    eprintln!("skipped: {what} is not available");
    None
}

fn model_dir() -> Option<std::path::PathBuf> {
    bellows_model::resolve("Qwen/Qwen3.5-0.8B")
        .ok()
        .or_else(|| missing("Qwen/Qwen3.5-0.8B"))
}

fn want() -> Value {
    quench_serde::json::parse(include_str!("data/qwen35_vision.json")).unwrap()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{what}[{i}]: {g} vs {w}");
    }
}

#[test]
fn smart_resize_matches_hf_rules() {
    // Already multiples of 32 and inside the budget.
    assert_eq!(
        smart_resize(256, 320, 32, 65_536, 16_777_216).unwrap(),
        (256, 320)
    );
    // Rounded (ties to even), raised to the minimum, lowered to the maximum.
    assert_eq!(
        smart_resize(1000, 700, 32, 65_536, 16_777_216).unwrap(),
        (992, 704)
    );
    assert_eq!(
        smart_resize(100, 150, 32, 65_536, 16_777_216).unwrap(),
        (224, 320)
    );
    assert_eq!(
        smart_resize(4000, 3000, 32, 65_536, 1_048_576).unwrap(),
        (1152, 864)
    );
    assert!(smart_resize(10, 3000, 32, 65_536, 16_777_216).is_err());
}

#[test]
fn vision_matches_transformers() {
    let Some(dir) = model_dir() else { return };
    let want = want();
    let config = VisionConfig::from_dir(&dir).unwrap().unwrap();
    let img = quench_image::decode(include_bytes!("data/picture.png")).unwrap();
    let input = preprocess(&img.rgba, img.width, img.height, &config).unwrap();

    // Preprocessing: same grid and pixels.
    let grid: Vec<u32> = want["grid"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(input.grid.to_vec(), grid);
    let plen = config.patch_len();
    close(
        &input.patches[..16],
        &floats(&want["pixels_head"]),
        1e-5,
        "pixels head",
    );
    let row7: Vec<f32> = input.patches[7 * plen..8 * plen]
        .iter()
        .step_by(97)
        .copied()
        .collect();
    close(&row7, &floats(&want["pixels_row7"]), 1e-5, "pixels row 7");
    let sum: f64 = input.patches.iter().map(|&v| f64::from(v)).sum();
    assert!(
        (sum - want["pixels_sum"].as_f64().unwrap()).abs() < 1e-2,
        "pixel sum {sum}"
    );

    // The CPU tower against transformers.
    let reference = ReferenceVision::load(&dir).unwrap();
    let cpu = reference.encode(&input).unwrap();
    let out = config.out_hidden;
    assert_eq!(cpu.len(), input.tokens(config.merge) * out);
    let tol = want["vision_abs_mean"].as_f64().unwrap() as f32 * 1e-2;
    close(&cpu[..8], &floats(&want["vision_head"]), tol, "vision head");
    let row5: Vec<f32> = cpu[5 * out..6 * out].iter().step_by(101).copied().collect();
    close(&row5, &floats(&want["vision_row5"]), tol, "vision row 5");

    // The GPU tower against the CPU one.
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let ctx = bellows_vk::Context::new(None).unwrap();
    let kernels = bellows_kernels::Kernels::new(&ctx).unwrap();
    let ckpt = bellows_model::safetensors::Checkpoint::open(&dir).unwrap();
    let tower = VisionTower::load(&ctx, &ckpt, config.clone()).unwrap();
    let gpu = tower.encode(&kernels, &input).unwrap();
    let cos = ops::cosine(&gpu, &cpu);
    let d = ops::max_abs_diff(&gpu, &cpu) / cpu.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(
        cos > 0.9999 && d < 1e-2,
        "GPU tower: cosine {cos}, relative difference {d}"
    );
}

#[test]
fn mrope_positions_of_the_prompt() {
    let Some(dir) = model_dir() else { return };
    let want = want();
    let config = VisionConfig::from_dir(&dir).unwrap().unwrap();
    let ids: Vec<u32> = want["input_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let (pos, delta) =
        mrope_positions(&ids, config.image_token, &[[1, 16, 20]], config.merge).unwrap();
    assert_eq!(pos.len(), ids.len());
    let first = ids.iter().position(|&t| t == config.image_token).unwrap();
    // Text before the image counts up; the image is an 8 x 10 grid from there; text after it
    // continues from the larger side.
    assert_eq!(pos[first - 1], [first as u32 - 1; 3]);
    let p = first as u32;
    assert_eq!(pos[first], [p, p, p]);
    assert_eq!(pos[first + 11], [p, p + 1, p + 1]);
    assert_eq!(pos[first + 79], [p, p + 7, p + 9]);
    assert_eq!(pos[first + 80], [p + 10; 3]);
    assert_eq!(
        delta,
        i64::from(pos[ids.len() - 1][0]) + 1 - ids.len() as i64
    );
    assert!(mrope_positions(&ids, config.image_token, &[], config.merge).is_err());
}

/// The whole prompt with the image: the CPU text model (CPU tower embeddings, 3D positions)
/// against transformers' logits, and the GPU model (its own tower, in two chunks) against that.
#[test]
fn image_prompt_matches_transformers() {
    use bellows_model::dense::{Batch, DenseModel, ModelOptions, Output, Row};
    use bellows_model::reference::ReferenceModel;
    let Some(dir) = model_dir() else { return };
    let want = want();
    let config = VisionConfig::from_dir(&dir).unwrap().unwrap();
    let ids: Vec<u32> = want["input_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let img = quench_image::decode(include_bytes!("data/picture.png")).unwrap();
    let input = preprocess(&img.rgba, img.width, img.height, &config).unwrap();
    let embeds = ReferenceVision::load(&dir).unwrap().encode(&input).unwrap();
    let first = ids.iter().position(|&t| t == config.image_token).unwrap();
    let (pos, _) = mrope_positions(&ids, config.image_token, &[input.grid], config.merge).unwrap();
    let reference = ReferenceModel::load(&dir).unwrap();
    let cpu = reference
        .forward_with(&ids, &[(first, embeds)], Some(&pos))
        .unwrap();
    drop(reference);
    let top: Vec<usize> = want["top_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let vals = floats(&want["top_vals"]);
    assert_eq!(ops::argmax(&cpu.logits), top[0]);
    for (&id, &v) in top.iter().zip(&vals) {
        assert!(
            (cpu.logits[id] - v).abs() < 5e-2,
            "logit {id}: {} vs {v}",
            cpu.logits[id]
        );
    }

    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let ctx = bellows_vk::Context::new(None).unwrap();
    let options = ModelOptions {
        max_model_len: 256,
        max_batch_tokens: 128,
        max_seqs: 2,
        block_size: 16,
        kv_blocks: Some(20),
        ..ModelOptions::default()
    };
    let model = DenseModel::load(&ctx, &dir, options).unwrap();
    let mm = model
        .prepare_images(&ids, std::slice::from_ref(&input))
        .unwrap();
    assert_eq!(mm.positions, pos);
    // Two passes split inside the image.
    let split = first + 30;
    let table: Vec<u32> = (0..7).collect();
    let pass = |from: usize, to: usize, out: bool| {
        let rows: Vec<Row> = (from..to)
            .map(|p| Row {
                token: ids[p],
                position: p as u32,
                seq: 0,
            })
            .collect();
        let mut embeds = Vec::new();
        for (f, e) in &mm.embeds {
            let n = e.len() / 1024;
            let (lo, hi) = ((*f).max(from), (f + n).min(to));
            if lo < hi {
                embeds.push((
                    (lo - from) as u32,
                    e[(lo - f) * 1024..(hi - f) * 1024].to_vec(),
                ));
            }
        }
        let batch = Batch {
            rows,
            tables: vec![table.clone()],
            outputs: if out {
                vec![((to - from - 1) as u32, Output::Logits)]
            } else {
                vec![]
            },
            states: vec![0],
            rope3: (from..to).map(|p| mm.position(p)).collect(),
            embeds,
            drafts: vec![],
            keep_hidden: false,
        };
        model.forward(&batch).unwrap()
    };
    pass(0, split, false);
    let out = pass(split, ids.len(), true);
    assert_eq!(ops::argmax(&out.logits), top[0]);
    let d = ops::max_abs_diff(&out.logits, &cpu.logits)
        / cpu.logits.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(d < 1e-2, "GPU logits relative difference {d}");
}
