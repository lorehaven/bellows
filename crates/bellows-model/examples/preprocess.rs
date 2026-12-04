//! Decodes and preprocesses an image as the server does, and writes the decoded RGBA and the
//! patches (f32 little-endian) next to `<out>`, for comparison with HF's processor.
//! `cargo run --release -p bellows-model --example preprocess -- <model dir> <image> <out prefix>`

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, dir, image, out] = &args[..] else {
        return Err("usage: preprocess <model dir> <image> <out prefix>".into());
    };
    let config = bellows_model::vision::VisionConfig::from_dir(std::path::Path::new(dir))?
        .ok_or("no vision config")?;
    let img = quench_image::decode(&std::fs::read(image)?).map_err(|e| format!("{e:?}"))?;
    std::fs::write(format!("{out}.rgba"), &img.rgba)?;
    let input = bellows_model::vision::preprocess(&img.rgba, img.width, img.height, &config)?;
    let bytes: Vec<u8> = input.patches.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(format!("{out}.patches"), bytes)?;
    println!("{}x{} grid {:?}", img.width, img.height, input.grid);
    Ok(())
}
