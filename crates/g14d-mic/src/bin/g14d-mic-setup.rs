//! Build DPDFNet2's NPU designs once, at install time (`aiecc` + Peano are build-time tools; the plugin only loads
//! what is built here).
//!
//!   g14d-mic-setup [model.onnx] [design dir]     (defaults: g14d_denoise::rt::Config::default_paths)
//!
//! Then opens them on the NPU and runs one hop as a check.
fn main() {
    let (dm, dc) = g14d_denoise::rt::Config::default_paths();
    let mut a = std::env::args_os().skip(1);
    let model = a.next().map(std::path::PathBuf::from).unwrap_or(dm);
    let cache = a.next().map(std::path::PathBuf::from).unwrap_or(dc);
    if let Err(e) = run(&model, &cache) {
        eprintln!("g14d-mic-setup: {e}");
        std::process::exit(1);
    }
}

#[cfg(feature = "npu")]
fn run(model: &std::path::Path, cache: &std::path::Path) -> Result<(), String> {
    let mut m = g14d_denoise::dpdf::Dpdfnet::load(model)?;
    println!("model {} loaded", model.display());
    let tc = g14d_npu_toolchain()?;
    std::fs::create_dir_all(cache).map_err(|e| format!("{}: {e}", cache.display()))?;
    let t = std::time::Instant::now();
    m.open_npu(&g14d_denoise::dpdf::Builds {
        cache,
        tc: Some(&tc),
    })?;
    println!(
        "NPU designs ready in {} ({:.0} s)",
        cache.display(),
        t.elapsed().as_secs_f64()
    );
    let (x, mut y) = ([0f32; 480], [0f32; 480]);
    m.hop(&x, &mut y)?;
    println!("one hop on the NPU: ok");
    Ok(())
}

#[cfg(feature = "npu")]
fn g14d_npu_toolchain() -> Result<g14d_denoise::NpuToolchain, String> {
    g14d_denoise::NpuToolchain::discover()
}

#[cfg(not(feature = "npu"))]
fn run(_: &std::path::Path, _: &std::path::Path) -> Result<(), String> {
    Err("built without NPU support".into())
}
