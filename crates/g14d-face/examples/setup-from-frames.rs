//! Research check of the install path without the camera: `runtime::setup` on recorded IR frames (GREY 640×400 raw,
//! dark frames skipped), then the NPU recognizer it built against the fp32 CPU one on the same frames, with timing.
//! Usage: setup-from-frames <models_dir> <frames.raw> <out_dir>   (frames and out_dir hold face data: keep private)
use g14d_face::camera::{H, W};
use g14d_face::runtime::{self, Cpu, Npu, Recognizer};
use g14d_face::sface;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let a: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    let raw = std::fs::read(&a[1]).expect("frames");
    let lit: Vec<Vec<u8>> = raw
        .as_chunks::<{ W * H }>()
        .0
        .iter()
        .filter(|f| f.iter().map(|&v| v as u64).sum::<u64>() / (W * H) as u64 > 20)
        .map(|f| f.to_vec())
        .collect();
    let tc = g14d_npu::toolchain::Toolchain::discover().expect("toolchain");
    let t = Instant::now();
    runtime::setup(&a[0], &lit, &a[2], &tc, &mut |m| eprintln!("{m}")).expect("setup");
    eprintln!("setup {:.1} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let mut npu = Npu::load(&a[2]).expect("npu");
    eprintln!("npu load {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let mut cpu = Cpu::load(&a[0]).expect("cpu");
    let (mut cos, mut ts) = (vec![], vec![]);
    for _ in 0..3 {
        for f in &lit {
            let t = Instant::now();
            let n = npu.analyse(f, 0.8).expect("npu analyse");
            ts.push(t.elapsed().as_secs_f64() * 1e3);
            if let (Some(n), Ok(Some(c))) = (n, cpu.analyse(f, 0.8)) {
                cos.push(sface::cosine(&n.embedding, &c.embedding));
            }
        }
    }
    cos.sort_by(|x, y| x.partial_cmp(y).unwrap());
    ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let q = |v: &[f32], p: f64| v[((v.len() - 1) as f64 * p) as usize];
    let qd = |v: &[f64], p: f64| v[((v.len() - 1) as f64 * p) as usize];
    println!("{} frames x3; faces compared {}", lit.len(), cos.len());
    if !cos.is_empty() {
        println!(
            "NPU vs CPU cosine: min {:.3} median {:.3}",
            cos[0],
            q(&cos, 0.5)
        );
    }
    println!(
        "NPU analyse per frame: p50 {:.2} ms p99 {:.2} ms",
        qd(&ts, 0.5),
        qd(&ts, 0.99)
    );
}
