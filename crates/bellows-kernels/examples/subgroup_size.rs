//! Prints the subgroup size the driver uses for compute (with and without cooperative matrices).
//! `cargo run --release -p bellows-kernels --example subgroup_size -- <shader.spv>`.
use bellows_vk::{Context, MemoryKind};

fn main() {
    let path = std::env::args().nth(1).expect("path to sgsize.spv");
    let spirv = std::fs::read(path).unwrap();
    let ctx = Context::new(None).unwrap();
    for coop in [0u32, 1] {
        let k = ctx.kernel("sgsize", &spirv, 1, 0, &[coop]).unwrap();
        let out = ctx.buffer(16, MemoryKind::Readback).unwrap();
        let mut rec = ctx.record().unwrap();
        rec.dispatch(&k, &[out.all()], &[], [1, 1, 1]).unwrap();
        rec.submit().unwrap();
        let b = ctx.download(&out, 0, 16).unwrap();
        let v: Vec<u32> = b
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        println!(
            "coop={coop}: subgroup size {}, subgroups {}, (coop) size {}, A fragment length {}",
            v[0], v[1], v[2], v[3]
        );
    }
}
