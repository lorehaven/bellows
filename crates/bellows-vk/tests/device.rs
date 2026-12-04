//! Tests against the real Vulkan device. They need a GPU with RADV (or any driver with
//! `VK_KHR_push_descriptor`); set `BELLOWS_SKIP_GPU=1` to skip them on machines without one.

use bellows_vk::{Context, MemoryKind};

fn context() -> Option<Context> {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return None;
    }
    Some(Context::new(None).expect("a Vulkan device"))
}

#[test]
fn lists_devices() {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let devices = bellows_vk::devices().unwrap();
    assert_ne!(devices, [] as [bellows_vk::DeviceInfo; 0]);
    for d in &devices {
        assert_ne!(d.name, "");
        assert!(d.max_push_constants >= 128);
    }
}

#[test]
fn upload_and_download_round_trip() {
    let Some(ctx) = context() else { return };
    let data: Vec<u8> = (0..1_000_003u32).map(|i| (i * 7 % 251) as u8).collect();
    let buf = ctx.buffer_from(&data).unwrap();
    assert!(buf.size() >= data.len() as u64);
    assert_eq!(ctx.download(&buf, 0, data.len() as u64).unwrap(), data);
    assert_eq!(ctx.download(&buf, 1000, 10).unwrap(), &data[1000..1010]);
}

#[test]
fn fill_and_copy() {
    let Some(ctx) = context() else { return };
    let a = ctx.buffer(64, MemoryKind::Device).unwrap();
    let b = ctx.buffer(64, MemoryKind::Readback).unwrap();
    let mut rec = ctx.record().unwrap();
    rec.fill(a.all(), 0xdead_beef).unwrap();
    rec.copy(a.slice(0, 32).unwrap(), b.slice(32, 32).unwrap())
        .unwrap();
    rec.fill(b.slice(0, 32).unwrap(), 0x0102_0304).unwrap();
    assert_eq!(rec.len(), 3);
    rec.submit().unwrap();
    let out = ctx.download(&b, 0, 64).unwrap();
    assert_eq!(&out[..4], &0x0102_0304u32.to_le_bytes());
    assert_eq!(&out[32..36], &0xdead_beefu32.to_le_bytes());

    // Overlapping ranges of one buffer are refused; disjoint ranges of one buffer are fine.
    let mut rec = ctx.record().unwrap();
    let e = rec
        .copy(a.slice(0, 32).unwrap(), a.slice(16, 32).unwrap())
        .unwrap_err();
    assert!(e.to_string().contains("overlapping"), "{e}");
    rec.copy(a.slice(0, 32).unwrap(), a.slice(32, 32).unwrap())
        .unwrap();
    rec.submit().unwrap();
    // More storage buffers than Vulkan guarantees push descriptors for.
    let mut magic = vec![0u8; 20];
    magic[..4].copy_from_slice(&[0x03, 0x02, 0x23, 0x07]);
    let e = ctx.kernel("too_many", &magic, 33, 0, &[]).unwrap_err();
    assert!(e.to_string().contains("32 at most"), "{e}");
}

#[test]
fn rejects_out_of_range_and_bad_spirv() {
    let Some(ctx) = context() else { return };
    let a = ctx.buffer(16, MemoryKind::Device).unwrap();
    assert!(a.slice(8, 16).is_err());
    assert!(a.slice(0, 0).is_err());
    assert!(ctx.upload(&a, 12, &[0; 8]).is_err());
    assert!(ctx.kernel("bad", &[0; 64], 1, 0, &[]).is_err());
}

#[test]
fn a_submission_past_the_timeout_marks_the_device_lost() {
    if std::env::var_os("BELLOWS_SKIP_GPU").is_some() {
        return;
    }
    let ctx = Context::with_options(bellows_vk::ContextOptions {
        timeout: std::time::Duration::from_nanos(1),
        ..bellows_vk::ContextOptions::default()
    })
    .unwrap();
    assert!(!ctx.is_lost());
    let data = vec![7u8; 256 << 20];
    let buf = ctx.buffer(data.len() as u64, MemoryKind::Device).unwrap();
    let err = ctx.upload(&buf, 0, &data).unwrap_err();
    assert!(matches!(err, bellows_vk::Error::Timeout(_)), "{err}");
    assert!(err.is_fatal());
    assert!(ctx.is_lost());
}

#[test]
fn the_memory_budget_counts_our_buffers() {
    let Some(ctx) = context() else { return };
    let Some(before) = ctx.memory_budget() else {
        return;
    };
    assert!(before.budget <= before.heap);
    let buf = ctx.buffer(512 << 20, MemoryKind::Device).unwrap();
    let after = ctx.memory_budget().unwrap();
    assert!(
        after.usage >= before.usage + (500 << 20),
        "{before:?} -> {after:?}"
    );
    drop(buf);
}
