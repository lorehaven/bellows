//! Prints the device, its queue priority and the live memory budget.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = bellows_vk::Context::with_options(bellows_vk::ContextOptions::default())?;
    let i = ctx.info();
    println!(
        "{} priority {:?} memory_budget ext {}",
        i.name, i.priority, i.memory_budget
    );
    if let Some(b) = ctx.memory_budget() {
        let g = |v: u64| v as f64 / f64::from(1u32 << 30);
        println!(
            "heap {:.2} GiB, budget {:.2} GiB, used by us {:.2} GiB, available {:.2} GiB",
            g(b.heap),
            g(b.budget),
            g(b.usage),
            g(b.available())
        );
    }
    Ok(())
}
