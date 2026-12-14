//! Runs a face NPU design built by `face-npu-design` (SFace) or `face-yunet-npu-design` (YuNet): one dispatch of
//! <dir>/design.elf per image through `g14d_npu::host::Design` (buffers in, params, out, scratch), compares the output
//! buffer with the Rust integer reference (expect_<k>.bin, only bytes where mask.bin is 1), and times input sync +
//! dispatch + output sync.
//! Usage: face-npu-run <dir> [runs]
use g14d_npu::host::Design;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let d = std::path::PathBuf::from(&args[1]);
    let runs: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(300);
    let meta = std::fs::read_to_string(d.join("meta.txt")).unwrap();
    let mut lines = meta.lines();
    let v: Vec<usize> = lines
        .next()
        .unwrap()
        .split(' ')
        .map(|s| s.parse().unwrap())
        .collect();
    let tests: Vec<usize> = lines.map(|l| l.parse().unwrap()).collect();
    let mask = std::fs::read(d.join("mask.bin")).unwrap();

    let t = Instant::now();
    let mut npu = Design::full_elf(&d.join("design.elf"), "main:run").expect("open");
    for &n in &v[..4] {
        npu.add_buffer(n).expect("buffer");
    }
    let prm = std::fs::read(d.join("params.bin")).unwrap();
    npu.buffer_mut(1)[..prm.len()].copy_from_slice(&prm);
    println!("open + buffers: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    const IN: u64 = 1 << 0;
    const PRM: u64 = 1 << 1;
    const OUT: u64 = 1 << 2;
    let mut first = true;
    let mut bad_total = 0;
    for &k in &tests {
        let x = std::fs::read(d.join(format!("input_{k}.bin"))).unwrap();
        npu.buffer_mut(0)[..x.len()].copy_from_slice(&x);
        let t = Instant::now();
        npu.dispatch(if first { IN | PRM } else { IN }, OUT, 5000)
            .expect("dispatch");
        let us = t.elapsed().as_secs_f64() * 1e6;
        first = false;
        let exp = std::fs::read(d.join(format!("expect_{k}.bin"))).unwrap();
        let out = npu.buffer(2);
        let idx: Vec<usize> = (0..exp.len()).filter(|&i| mask[i] != 0).collect();
        let bad: Vec<usize> = idx.iter().cloned().filter(|&i| out[i] != exp[i]).collect();
        bad_total += bad.len();
        println!(
            "image {k}: {} / {} values differ, run {us:.0} us",
            bad.len(),
            idx.len()
        );
        if let Some(&i) = bad.first() {
            println!(
                "  first at byte {i}: npu {} expected {}",
                out[i] as i8, exp[i] as i8
            );
        }
    }
    let mut ts = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        npu.dispatch(IN, OUT, 5000).expect("dispatch");
        ts.push(t.elapsed().as_secs_f64() * 1e6);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| ts[((ts.len() as f64 - 1.0) * p) as usize];
    println!(
        "{runs} runs (input sync + dispatch + output sync): p50 {:.0} us  p99 {:.0} us  min {:.0}  max {:.0}",
        pct(0.5),
        pct(0.99),
        ts[0],
        ts[ts.len() - 1]
    );
    println!(
        "{}",
        if bad_total == 0 {
            "bit-exact on all test images"
        } else {
            "MISMATCH"
        }
    );
}
