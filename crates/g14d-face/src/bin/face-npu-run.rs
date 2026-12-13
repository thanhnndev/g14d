//! Runs the SFace NPU design built by `face-npu-design`: one dispatch of the full ELF per image through
//! `g14d_npu::xrt::Design`, compares the last layer's int8 output with the Rust integer reference (expect_<k>.bin,
//! padding columns excluded), and times input sync + dispatch + output sync.
//! Usage: face-npu-run <dir> [runs]
use g14d_npu::xrt::Design;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let d = std::path::PathBuf::from(&args[1]);
    let runs: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(300);
    let meta = std::fs::read_to_string(d.join("meta.txt")).unwrap();
    let mut lines = meta.lines();
    let v: Vec<usize> = lines.next().unwrap().split(' ').map(|s| s.parse().unwrap()).collect();
    let (inb, prmb, outb, scr, h) = (v[0], v[1], v[2], v[3], v[5]);
    let wp = h.div_ceil(8) * 8;
    let real = |i: usize| (i / 8) % wp < h;
    let tests: Vec<usize> = lines.map(|l| l.parse().unwrap()).collect();

    let t = Instant::now();
    let mut npu = Design::full_elf(&d.join("sface.elf"), "main:run").expect("open");
    for n in [inb, prmb, outb, scr, scr] {
        npu.add_buffer(n).expect("buffer");
    }
    npu.buffer_mut(1).copy_from_slice(&std::fs::read(d.join("params.bin")).unwrap());
    println!("open + buffers: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    const IN: u64 = 1 << 0;
    const PRM: u64 = 1 << 1;
    const OUT: u64 = 1 << 2;
    let mut first = true;
    let mut bad_total = 0;
    for &k in &tests {
        npu.buffer_mut(0).copy_from_slice(&std::fs::read(d.join(format!("input_{k}.bin"))).unwrap());
        let t = Instant::now();
        npu.dispatch(if first { IN | PRM } else { IN }, OUT, 5000).expect("dispatch");
        let us = t.elapsed().as_secs_f64() * 1e6;
        first = false;
        let exp = std::fs::read(d.join(format!("expect_{k}.bin"))).unwrap();
        let out = npu.buffer(2);
        let cmp: Vec<(i8, i8)> = (0..exp.len()).filter(|&i| real(i)).map(|i| (out[i] as i8, exp[i] as i8)).collect();
        let bad = cmp.iter().filter(|(a, b)| a != b).count();
        bad_total += bad;
        println!("image {k}: {bad} / {} values differ, run {us:.0} us", cmp.len());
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
    println!("{}", if bad_total == 0 { "bit-exact on all test images" } else { "MISMATCH" });
}
