//! Time each NPU hop of DPDFNet2 when hops come like PipeWire's (two or three every 21.3 ms block), split into the
//! dispatch and the host work (`G14D_NPU_VERBOSE=1`).
//!
//!   G14D_NPU_CACHE=… cargo run --release -p g14d-denoise --features npu --example npu-pace [seconds]
use std::time::{Duration, Instant};

fn main() {
    let secs: f64 = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(10.0);
    let (model, cache) = g14d_denoise::rt::Config::default_paths();
    let mut m = g14d_denoise::dpdf::Dpdfnet::load(&model).expect("model");
    m.open_npu(&g14d_denoise::dpdf::Builds {
        cache: &cache,
        tc: None,
    })
    .expect("NPU");
    let (x, mut y) = ([0.01f32; 480], [0f32; 480]);
    let block = 1024usize;
    let mut times = Vec::new();
    let start = Instant::now();
    let (mut fed, mut pos) = (0usize, 0usize);
    while start.elapsed().as_secs_f64() < secs {
        pos += block;
        // hops the block completes
        while (fed + 1) * 480 <= pos {
            let t = Instant::now();
            m.hop(&x, &mut y).expect("hop");
            times.push((start.elapsed().as_secs_f64(), t.elapsed()));
            fed += 1;
        }
        let due = start + Duration::from_secs_f64(pos as f64 / 48_000.0);
        if let Some(d) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }
    }
    let mut d: Vec<Duration> = times.iter().map(|t| t.1).collect();
    d.sort();
    let q = |p: f64| d[((d.len() - 1) as f64 * p) as usize].as_secs_f64() * 1e3;
    println!(
        "{} hops: p50 {:.2} p99 {:.2} p99.9 {:.2} max {:.2} ms",
        d.len(),
        q(0.5),
        q(0.99),
        q(0.999),
        q(1.0)
    );
    for (at, t) in &times {
        if t.as_secs_f64() > 0.012 {
            println!("slow hop at {at:.3} s: {:.2} ms", t.as_secs_f64() * 1e3);
        }
    }
}
