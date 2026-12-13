//! `g14d-bench-npu`: run kernels on the XDNA2 NPU from Rust via XRT and time each dispatch.
//! Artifacts: AMD's `xrt_smi_strx.a` (xrt-smi validate archive), extracted into `data/strx/`
//! (git-ignored). See docs/npu-rust.md.
#![allow(clippy::chunks_exact_to_as_chunks)]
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
        Ok(Iron {
            npu,
            instr,
            n_instr: (words.len() / 4) as u32,
        })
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
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) % 2000) as i16 - 1000
    };
    let a: Vec<i16> = (0..M * K).map(|_| rnd()).collect();
    let b: Vec<i16> = (0..K).map(|_| rnd()).collect();
    let want: Vec<i32> = (0..M)
        .map(|r| {
            (0..K)
                .map(|c| a[r * K + c] as i64 * b[c] as i64)
                .sum::<i64>() as i32
        })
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
        let got: Vec<i32> = bc
            .as_mut_slice()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if got == want {
            ok += 1;
        }
    }
    println!("open (xclbin + hw context + instructions): {open_ms:.1} ms");
    println!("output == CPU A·b (exact, int32): {ok} of {iters} runs\n");
    header();
    let label = if period_us == 0 {
        "mv 288×288 back-to-back".to_string()
    } else {
        format!("mv 288×288 every {} ms", period_us as f64 / 1000.0)
    };
    stats(&label, t);
    Ok(())
}

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16 // round to nearest even
}
fn from_bf16(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}
fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// ONNX LSTM cell update from gate pre-activations (gate order i, o, f, c), in place.
fn lstm_update(g: &[f32], h: &mut [f32], c: &mut [f32]) {
    let n = h.len();
    for j in 0..n {
        let (i, o, f, cc) = (
            sigm(g[j]),
            sigm(g[n + j]),
            sigm(g[2 * n + j]),
            g[3 * n + j].tanh(),
        );
        c[j] = f * c[j] + i * cc;
        h[j] = o * c[j].tanh();
    }
}

/// DTLN `model_1` first LSTM (257 -> 128): gate mat-vec on the NPU (IRON, bf16), cell update on the CPU,
/// against an all-f32 CPU reference over a sequence of 512-point magnitude spectra, hop 128 (DTLN's input).
fn lstm(steps: usize, period_us: u64) -> Result<(), String> {
    const M: usize = 512;
    const K: usize = 448;
    const IN: usize = 257;
    const H: usize = 128;
    let d = iron_dir();
    let w: Vec<f32> = std::fs::read(d.join("lstm1_wcat_f32.bin"))
        .map_err(|e| format!("lstm1_wcat_f32.bin: {e} (run iron/lstm_gates.py export)"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ir = Iron::open(
        &d.join("lstm_gates.xclbin"),
        &d.join("lstm_gates_insts.bin"),
    )?;
    let mut ba = ir.npu.bo_group(M * K * 2, 3, false)?;
    let mut bb = ir.npu.bo_group(K * 2, 4, false)?;
    let mut bc = ir.npu.bo_group(M * 2, 5, false)?;
    for (dst, v) in ba.as_mut_slice().chunks_exact_mut(2).zip(&w) {
        dst.copy_from_slice(&bf16(*v).to_le_bytes());
    }
    ba.sync_to_device()?;
    let run = ir.run(&[&ba, &bb, &bc])?;

    // Speech-like test input: harmonics of a gliding f0 with syllable envelope plus noise, 16 kHz.
    let n = 128 * steps + 512;
    let mut seed = 7u64;
    let sig: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / 16000.0;
            let f0 = 140.0 + 30.0 * (2.0 * std::f32::consts::PI * 0.5 * t).sin();
            let env = (0.5 - 0.5 * (2.0 * std::f32::consts::PI * 4.0 * t).cos()).powf(0.7);
            let mut v = 0.0;
            for k in 1..20 {
                v += (2.0 * std::f32::consts::PI * f0 * k as f32 * t).sin() / k as f32;
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            0.05 * env * v + 0.003 * (((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
        })
        .collect();
    let (cosv, sinv): (Vec<f32>, Vec<f32>) = (0..IN * 512)
        .map(|q| {
            let (k, j) = (q / 512, q % 512);
            let a = 2.0 * std::f32::consts::PI * (k * j) as f32 / 512.0;
            (a.cos(), a.sin())
        })
        .unzip();

    let (mut h_ref, mut c_ref) = (vec![0f32; H], vec![0f32; H]);
    let (mut h_npu, mut c_npu) = (vec![0f32; H], vec![0f32; H]);
    let mut z = vec![0f32; K];
    let mut g = vec![0f32; M];
    let (mut t_exec, mut t_step, mut t_cpu) = (Vec::new(), Vec::new(), Vec::new());
    let (mut max_err, mut sum_err, mut max_h) = (0f32, 0f64, 0f32);
    let start = Instant::now();
    for s in 0..steps {
        if period_us > 0 {
            let due = start + std::time::Duration::from_micros(period_us * s as u64);
            if let Some(dl) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(dl);
            }
        }
        let blk = &sig[s * 128..s * 128 + 512];
        let mut x = [0f32; IN];
        for (k, xv) in x.iter_mut().enumerate() {
            let (mut re, mut im) = (0f32, 0f32);
            for j in 0..512 {
                re += blk[j] * cosv[k * 512 + j];
                im -= blk[j] * sinv[k * 512 + j];
            }
            *xv = re.hypot(im);
        }
        // CPU f32 reference step
        let c0 = Instant::now();
        z[..IN].copy_from_slice(&x);
        z[IN..IN + H].copy_from_slice(&h_ref);
        z[IN + H] = 1.0;
        for (r, gv) in g.iter_mut().enumerate() {
            *gv = w[r * K..(r + 1) * K]
                .iter()
                .zip(&z)
                .map(|(a, b)| a * b)
                .sum();
        }
        lstm_update(&g, &mut h_ref, &mut c_ref);
        t_cpu.push(c0.elapsed().as_secs_f64() * 1e6);
        // NPU step
        let s0 = Instant::now();
        z[IN..IN + H].copy_from_slice(&h_npu);
        for (dst, v) in bb.as_mut_slice().chunks_exact_mut(2).zip(&z) {
            dst.copy_from_slice(&bf16(*v).to_le_bytes());
        }
        bb.sync_to_device()?;
        let e0 = Instant::now();
        let st = run.exec(1000)?;
        t_exec.push(e0.elapsed().as_secs_f64() * 1e6);
        if st != COMPLETED {
            return Err(format!("lstm state {st}"));
        }
        bc.sync_from_device()?;
        for (gv, src) in g.iter_mut().zip(bc.as_mut_slice().chunks_exact(2)) {
            *gv = from_bf16(u16::from_le_bytes([src[0], src[1]]));
        }
        lstm_update(&g, &mut h_npu, &mut c_npu);
        t_step.push(s0.elapsed().as_secs_f64() * 1e6);
        for j in 0..H {
            let e = (h_npu[j] - h_ref[j]).abs();
            max_err = max_err.max(e);
            sum_err += e as f64;
            max_h = max_h.max(h_ref[j].abs());
        }
    }
    println!(
        "{steps} LSTM steps (DTLN model_1 layer 1, 257->128), NPU bf16 gates vs CPU f32: h max |err| {max_err:.4}, mean |err| {:.5}, max |h| {max_h:.3}\n",
        sum_err / (steps * H) as f64
    );
    header();
    let tag = if period_us == 0 {
        "back-to-back".to_string()
    } else {
        format!("every {} ms", period_us as f64 / 1000.0)
    };
    stats(&format!("NPU exec (start+wait), {tag}"), t_exec);
    stats(
        &format!("NPU whole step (bf16 pack, sync, exec, sync, cell update), {tag}"),
        t_step,
    );
    stats("CPU f32 reference step (naive Rust mat-vec)", t_cpu);
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |d: usize| a.get(1).map_or(d, |v| v.parse().unwrap());
    let r = match a.first().map(String::as_str) {
        Some("nop") => nop(n(10_000)),
        Some("nop-paced") => nop_paced(n(2_000), a.get(2).map_or(8_000, |v| v.parse().unwrap())),
        Some("sanity") => sanity(n(50)),
        Some("lstm") => lstm(n(1000), a.get(2).map_or(0, |v| v.parse().unwrap())),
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
