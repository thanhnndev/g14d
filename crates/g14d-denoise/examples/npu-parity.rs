//! DPDFNet2 in one NPU dispatch against the same network as three designs (how it ran before): the output must be the
//! same bit for bit.
//!
//!   cargo run --release -p g14d-denoise --features npu --example npu-parity -- [hops] [--build]
//!
//! The designs are taken from the cache (`G14D_NPU_CACHE`, else the installed one); `--build` builds missing ones.
use g14d_denoise::dpdf::{Builds, Dpdfnet};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let hops: usize = a.iter().find_map(|s| s.parse().ok()).unwrap_or(2000);
    let (model, cache) = g14d_denoise::rt::Config::default_paths();
    let tc = a
        .iter()
        .any(|s| s == "--build")
        .then(|| g14d_denoise::NpuToolchain::discover().expect("mlir-aie and Peano"));
    let b = Builds {
        cache: &cache,
        tc: tc.as_ref(),
    };
    let t = Instant::now();
    let (mut one, mut three) = (
        Dpdfnet::load(&model).unwrap(),
        Dpdfnet::load(&model).unwrap(),
    );
    one.open_npu(&b).expect("one dispatch");
    three.open_npu_parts(&b).expect("three designs");
    println!("opened in {:.2} s", t.elapsed().as_secs_f64());
    // speech-like bursts of a swept harmonic tone in noise, so that gates, masks and states all move
    let noise = || {
        let mut r = 0x1234_5678u32;
        move |i: usize| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            let t = i as f32 / 48_000.0;
            let f = 140.0 + 60.0 * (2.1 * t).sin();
            let v: f32 = (1..12)
                .map(|h| (std::f32::consts::TAU * f * h as f32 * t).sin() / h as f32)
                .sum();
            let on = if (3.3 * t).sin() > -0.2 { 0.12 } else { 0.0 };
            on * v + 0.05 * (r as f32 / u32::MAX as f32 - 0.5)
        }
    };
    let mut sig = noise();
    let (mut before, mut reset_ok) = (vec![], true); // the second half repeats the first after a reset
    let (mut x, mut y, mut z) = ([0f32; 480], [0f32; 480], [0f32; 480]);
    let (mut first, mut last) = (None, 0);
    let (mut differ, mut worst, mut peak) = (0usize, 0f32, 0f32);
    for h in 0..hops {
        if h == hops / 2 {
            one.reset();
            three.reset();
            sig = noise();
        }
        x.iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = sig(h % (hops / 2) * 480 + i));
        one.hop(&x, &mut y).expect("one dispatch");
        three.hop(&x, &mut z).expect("three designs");
        if h < hops / 2 {
            before.push(y);
        } else if h < hops / 2 * 2 {
            reset_ok &= y == before[h - hops / 2];
        }
        if y != z {
            first.get_or_insert(h);
            last = h;
        }
        for (a, b) in y.iter().zip(&z) {
            differ += usize::from(a.to_bits() != b.to_bits());
            worst = worst.max((a - b).abs());
            peak = peak.max(b.abs());
        }
    }
    if let Some(f) = first {
        println!("hops that differ: {f} to {last}");
    }
    println!(
        "{hops} hops, one reset: {differ} of {} samples differ, max |difference| {worst:e} (peak {peak:.3})",
        hops * 480
    );
    println!("after the reset the same input gives the same output: {reset_ok}");
    std::process::exit(i32::from(differ > 0 || !reset_ok));
}
