//! `g14d-bench-npu`: run kernels on the XDNA2 NPU from Rust via XRT and time each dispatch.
//! Artifacts: AMD's `xrt_smi_strx.a` (xrt-smi validate archive), extracted into `data/strx/`
//! (git-ignored). See docs/npu-rust.md.
mod xrt;

use std::path::PathBuf;
use std::time::Instant;
use xrt::{COMPLETED, Npu};

fn dir() -> PathBuf {
    std::env::var("G14D_NPU_ARTIFACTS")
        .map(Into::into)
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/data/strx").into())
}

fn stats(label: &str, mut t: Vec<f64>) {
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| t[((t.len() - 1) as f64 * q).round() as usize];
    let mean = t.iter().sum::<f64>() / t.len() as f64;
    println!(
        "| {label} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
        t.len(),
        t[0],
        p(0.5),
        p(0.99),
        p(0.999),
        t[t.len() - 1],
        mean
    );
}

fn header() {
    println!("| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |");
    println!("|---|---|---|---|---|---|---|---|");
}

/// No-op control code: pure dispatch round trip (host → firmware → host).
fn nop(iters: usize) -> Result<(), String> {
    nop_paced(iters, 0)
}

/// `period_us` = 0: back to back. Otherwise one dispatch per period (sleeping in between), as an
/// audio node would do once per hop; shows whether NPU idle power states add wake-up latency.
fn nop_paced(iters: usize, period_us: u64) -> Result<(), String> {
    let d = dir();
    let t0 = Instant::now();
    let npu = Npu::open(&d.join("validate.xclbin"), &d.join("nop.elf"), "DPU")?;
    let open_ms = t0.elapsed().as_secs_f64() * 1e3;
    let bos: Vec<_> = (0..5).map(|_| npu.bo(20)).collect::<Result<_, _>>()?;
    let run = npu.run()?;
    run.set_u32(0, 3)?; // opcode 3: transaction / control-code run
    for (i, b) in bos.iter().enumerate() {
        run.set_bo(3 + i as i32, b)?;
    }
    let mut cold = Vec::new();
    for _ in 0..5 {
        let s = Instant::now();
        let st = run.exec(1000)?;
        cold.push(s.elapsed().as_secs_f64() * 1e6);
        if st != COMPLETED {
            return Err(format!("nop state {st}"));
        }
    }
    let mut t = Vec::with_capacity(iters);
    let mut ctl = Vec::with_capacity(iters);
    let start = Instant::now();
    for i in 0..iters {
        if period_us > 0 {
            let due = start + std::time::Duration::from_micros(period_us * i as u64);
            if let Some(d) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(d);
            }
        }
        // Control: a fixed CPU-only workload right after waking, to tell host wake-up/clock
        // ramp apart from NPU latency.
        let c = Instant::now();
        let mut x = 0u64;
        for k in 0..20_000u64 {
            x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(k));
        }
        std::hint::black_box(x);
        ctl.push(c.elapsed().as_secs_f64() * 1e6);
        let s = Instant::now();
        let st = run.exec(1000)?;
        t.push(s.elapsed().as_secs_f64() * 1e6);
        if st != COMPLETED {
            return Err(format!("nop state {st}"));
        }
    }
    println!("open (device + xclbin + hw context + elf + kernel): {open_ms:.1} ms");
    println!(
        "first 5 runs (µs): {}\n",
        cold.iter()
            .map(|v| format!("{v:.0}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    header();
    let label = if period_us == 0 {
        "nop back-to-back".to_string()
    } else {
        format!("nop every {} ms", period_us as f64 / 1000.0)
    };
    stats(&label, t);
    stats("control: same CPU work each time", ctl);
    Ok(())
}

fn read_skip(path: &PathBuf, skip: usize) -> Vec<u8> {
    let v = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    v[skip..].to_vec()
}

/// AMD's "sanity" network for Strix: real weights, real input, output checked bit-exact.
fn sanity(iters: usize) -> Result<(), String> {
    let d = dir();
    let t0 = Instant::now();
    let npu = Npu::open(
        &d.join("design_sanity_strix.xclbin"),
        &d.join("ctrl_sanity_strix.elf"),
        "DPU",
    )?;
    let open_ms = t0.elapsed().as_secs_f64() * 1e3;
    let w = read_skip(&d.join("wts32_hw_sanity_strix.bin"), 8);
    let ifm = read_skip(&d.join("ifm_hw_sanity_strix.bin"), 8);
    let want = read_skip(&d.join("ofm_hw_sanity_strix.bin"), 8);
    let mut bw = npu.bo(53_591_040)?;
    let mut bi = npu.bo(401_408)?;
    let spills = npu.bo(33_958_912)?;
    let mut bo = npu.bo(2048)?;
    bw.as_mut_slice()[..w.len()].copy_from_slice(&w);
    bi.as_mut_slice()[..ifm.len()].copy_from_slice(&ifm);
    bw.sync_to_device()?;
    bi.sync_to_device()?;
    let run = npu.run()?;
    run.set_u32(0, 3)?;
    run.set_u32(1, 0)?;
    run.set_u32(2, 0)?;
    run.set_bo(3, &bw)?;
    run.set_bo(4, &bi)?;
    run.set_bo(5, &spills)?;
    run.set_u32(6, 0)?;
    run.set_bo(7, &bo)?;
    let mut t = Vec::new();
    let mut ok = 0;
    for _ in 0..iters {
        bo.as_mut_slice().fill(0);
        bo.sync_to_device()?;
        let s = Instant::now();
        let st = run.exec(5000)?;
        t.push(s.elapsed().as_secs_f64() * 1e6);
        if st != COMPLETED {
            return Err(format!("sanity state {st}"));
        }
        bo.sync_from_device()?;
        if bo.as_mut_slice()[..want.len()] == want[..] {
            ok += 1;
        }
    }
    println!(
        "open: {open_ms:.1} ms; weights {} B, input {} B, output {} B",
        w.len(),
        ifm.len(),
        want.len()
    );
    println!("output bit-exact vs AMD's reference: {ok} of {iters} runs\n");
    header();
    stats("sanity net start+wait", t);
    Ok(())
}

/// IRON-built artifacts (xclbin + insts.bin, kernel `MLIR_AIE`): args are
/// (opcode 3, instruction bo, instruction words, buffers...), buffers in the kernel's arg groups.
pub struct Iron {
    pub npu: Npu,
    pub instr: xrt::Bo,
    pub n_instr: u32,
}

impl Iron {
    pub fn open(xclbin: &std::path::Path, insts: &std::path::Path) -> Result<Iron, String> {
        let npu = Npu::open_xclbin(xclbin, "MLIR_AIE")?;
        let words = std::fs::read(insts).map_err(|e| e.to_string())?;
        let mut instr = npu.bo_group(words.len(), 1, true)?;
        instr.as_mut_slice().copy_from_slice(&words);
        instr.sync_to_device()?;
        Ok(Iron { npu, instr, n_instr: (words.len() / 4) as u32 })
    }
    /// A run with opcode, instructions and the given buffers at args 3.. already set.
    pub fn run(&self, bufs: &[&xrt::Bo]) -> Result<xrt::Run, String> {
        let r = self.npu.run()?;
        r.set_u32(0, 3)?;
        r.set_bo(1, &self.instr)?;
        r.set_u32(2, self.n_instr)?;
        for (i, b) in bufs.iter().enumerate() {
            r.set_bo(3 + i as i32, b)?;
        }
        Ok(r)
    }
}

fn iron_dir() -> PathBuf {
    concat!(env!("CARGO_MANIFEST_DIR"), "/data/iron").into()
}

/// IRON `matrix_vector` (M = K = 288, int16 in, int32 out) built for npu2, run from Rust.
fn mv(iters: usize, period_us: u64) -> Result<(), String> {
    const M: usize = 288;
    const K: usize = 288;
    let d = iron_dir();
    let t0 = Instant::now();
    let ir = Iron::open(&d.join("mv_288.xclbin"), &d.join("mv_288_insts.bin"))?;
    let open_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut seed = 1u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) % 2000) as i16 - 1000
    };
    let a: Vec<i16> = (0..M * K).map(|_| rnd()).collect();
    let b: Vec<i16> = (0..K).map(|_| rnd()).collect();
    let want: Vec<i32> = (0..M)
        .map(|r| (0..K).map(|c| a[r * K + c] as i64 * b[c] as i64).sum::<i64>() as i32)
        .collect();
    let mut ba = ir.npu.bo_group(M * K * 2, 3, false)?;
    let mut bb = ir.npu.bo_group(K * 2, 4, false)?;
    let mut bc = ir.npu.bo_group(M * 4, 5, false)?;
    let le = |v: &[i16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    ba.as_mut_slice().copy_from_slice(&le(&a));
    bb.as_mut_slice().copy_from_slice(&le(&b));
    ba.sync_to_device()?;
    bb.sync_to_device()?;
    let run = ir.run(&[&ba, &bb, &bc])?;
    let mut t = Vec::with_capacity(iters);
    let mut ok = 0;
    let start = Instant::now();
    for i in 0..iters {
        if period_us > 0 {
            let due = start + std::time::Duration::from_micros(period_us * i as u64);
            if let Some(dl) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(dl);
            }
        }
        bc.as_mut_slice().fill(0);
        bc.sync_to_device()?;
        let s = Instant::now();
        let st = run.exec(1000)?;
        t.push(s.elapsed().as_secs_f64() * 1e6);
        if st != COMPLETED {
            return Err(format!("mv state {st}"));
        }
        bc.sync_from_device()?;
        let got: Vec<i32> =
            bc.as_mut_slice().chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if got == want {
            ok += 1;
        }
    }
    println!("open (xclbin + hw context + instructions): {open_ms:.1} ms");
    println!("output == CPU A·b (exact, int32): {ok} of {iters} runs\n");
    header();
    let label = if period_us == 0 { "mv 288×288 back-to-back".to_string() } else { format!("mv 288×288 every {} ms", period_us as f64 / 1000.0) };
    stats(&label, t);
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |d: usize| a.get(1).map_or(d, |v| v.parse().unwrap());
    let r = match a.first().map(String::as_str) {
        Some("nop") => nop(n(10_000)),
        Some("nop-paced") => nop_paced(n(2_000), a.get(2).map_or(8_000, |v| v.parse().unwrap())),
        Some("sanity") => sanity(n(50)),
        Some("mv") => mv(n(1000), a.get(2).map_or(0, |v| v.parse().unwrap())),
        _ => {
            eprintln!(
                "usage: g14d-bench-npu nop [iters] | nop-paced [iters] [period_us] | sanity [iters]"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
