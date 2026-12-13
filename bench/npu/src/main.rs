//! `g14d-bench-npu`: run kernels on the XDNA2 NPU from Rust via XRT and time each dispatch.
//! Artifacts: AMD's `xrt_smi_strx.a` (xrt-smi validate archive), extracted into `data/strx/`
//! (git-ignored). See docs/npu-rust.md.
#![allow(clippy::chunks_exact_to_as_chunks)]
#[allow(dead_code)] // reset() is used by bench/mic, which shares this file
mod dtln;
mod onnx_pb;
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
/// Speech-like test signal at 16 kHz: harmonics of a gliding f0, syllable envelope, plus noise.
fn speechy(n: usize, noise: f32) -> Vec<f32> {
    let mut seed = 7u64;
    (0..n)
        .map(|i| {
            let t = i as f32 / 16000.0;
            let f0 = 140.0 + 30.0 * (2.0 * std::f32::consts::PI * 0.5 * t).sin();
            let env = (0.5 - 0.5 * (2.0 * std::f32::consts::PI * 4.0 * t).cos()).powf(0.7);
            let mut v = 0.0;
            for k in 1..20 {
                v += (2.0 * std::f32::consts::PI * f0 * k as f32 * t).sin() / k as f32;
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            0.05 * env * v + noise * (((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
        })
        .collect()
}

#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}
unsafe extern "C" {
    fn clock_gettime(clk: i32, ts: *mut Timespec) -> i32;
}
/// CPU time (user + system) of the calling thread or the whole process, up to now.
/// (/proc/thread-self/schedstat is not current for a running thread: it lags until the next reschedule.)
fn cpu_s(clock: i32) -> f64 {
    let mut t = Timespec { sec: 0, nsec: 0 };
    unsafe { clock_gettime(clock, &mut t) };
    t.sec as f64 + t.nsec as f64 * 1e-9
}
fn thread_cpu_s() -> f64 {
    cpu_s(3) // CLOCK_THREAD_CPUTIME_ID
}
fn process_cpu_s() -> f64 {
    cpu_s(2) // CLOCK_PROCESS_CPUTIME_ID
}

/// The NPU engine alone, paced like a live stream (one hop every 8 ms): CPU time of the whole process
/// (all XRT threads included) over the wall time.
fn dtln_pace(hops: usize) -> Result<(), String> {
    let mut npu = dtln::Npu::open(&dtln_dir())?;
    let sig = speechy(128 * hops, 0.02);
    let mut y = vec![0f32; 128 * hops];
    let mut t_hop = Vec::new();
    let (c0, w0) = (process_cpu_s(), Instant::now());
    for h in 0..hops {
        let due = w0 + std::time::Duration::from_micros(8000 * h as u64);
        if let Some(dl) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(dl);
        }
        let r = h * 128..(h + 1) * 128;
        let t = Instant::now();
        npu.hop(&sig[r.clone()], &mut y[r])?;
        t_hop.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let (cpu, wall) = (process_cpu_s() - c0, w0.elapsed().as_secs_f64());
    println!(
        "{hops} hops paced at 8 ms ({wall:.1} s): process CPU {cpu:.3} s = {:.2} % of one core; {:.1} µs CPU per hop\n",
        100.0 * cpu / wall,
        1e6 * cpu / hops as f64
    );
    header();
    stats(
        "NPU DTLN hop (FFT, pack, sync, dispatch + wait, sync, OLA), every 8 ms",
        t_hop,
    );
    Ok(())
}

fn dtln_dir() -> PathBuf {
    concat!(env!("CARGO_MANIFEST_DIR"), "/data/dtln").into()
}
fn models_dir() -> PathBuf {
    concat!(env!("CARGO_MANIFEST_DIR"), "/../mic/data/models/dtln").into()
}

/// Whole DTLN on the NPU vs the f32 CPU reference, hop by hop on the same input.
fn dtln_cmp(hops: usize, period_us: u64) -> Result<(), String> {
    let wts = dtln::Weights::load(&models_dir())?;
    let mut cpu_b = dtln::Cpu::new(wts.rounded_bf16());
    let mut emu = dtln::Emu::new(&wts);
    let mut emu_f = dtln::Emu::new(&wts);
    emu_f.round_z = false;
    let (mut ye, mut yf) = (vec![0f32; 128 * hops], vec![0f32; 128 * hops]);
    let mut cpu = dtln::Cpu::new(wts);
    let mut npu = dtln::Npu::open(&dtln_dir())?;
    let sig = speechy(128 * hops, 0.02);
    let (mut yc, mut yn) = (vec![0f32; 128 * hops], vec![0f32; 128 * hops]);
    let mut yb = vec![0f32; 128 * hops];
    let (mut t_exec, mut t_hop) = (Vec::new(), Vec::new());
    let start = Instant::now();
    let mut cpu_npu = 0.0;
    for h in 0..hops {
        if period_us > 0 {
            let due = start + std::time::Duration::from_micros(period_us * h as u64);
            if let Some(dl) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(dl);
            }
        }
        let r = h * 128..(h + 1) * 128;
        let c0 = thread_cpu_s();
        let t = Instant::now();
        npu.hop(&sig[r.clone()], &mut yn[r.clone()])?;
        t_hop.push(t.elapsed().as_secs_f64() * 1e6);
        cpu_npu += thread_cpu_s() - c0;
        t_exec.push(npu.last_exec_us);
        cpu.hop(&sig[r.clone()], &mut yc[r.clone()]);
        cpu_b.hop(&sig[r.clone()], &mut yb[r.clone()]);
        emu.hop(&sig[r.clone()], &mut ye[r.clone()]);
        emu_f.hop(&sig[r.clone()], &mut yf[r]);
    }
    let seg = |y: &[f32]| -> String {
        yc.chunks(16000)
            .zip(y.chunks(16000))
            .map(|(a, b)| {
                let e: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
                let p: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
                format!("{:.0}", 10.0 * (p / e).log10())
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!("SNR vs CPU f32 per second (dB): NPU          {}", seg(&yn));
    println!(
        "SNR vs CPU f32 per second (dB): CPU, bf16 weights {}",
        seg(&yb)
    );
    println!(
        "SNR vs CPU f32 per second (dB): emu, packed bf16 w, f32 z {}",
        seg(&yf)
    );
    println!(
        "SNR vs CPU f32 per second (dB): emu, packed bf16 w, bf16 z {}",
        seg(&ye)
    );
    let lev: Vec<String> = yc
        .chunks(16000)
        .map(|a| {
            format!(
                "{:.0}",
                10.0 * (a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / 16000.0).log10()
            )
        })
        .collect();
    println!("CPU f32 output level per second (dBFS): {}", lev.join(" "));
    let wall = hops as f64 * 0.008;
    println!(
        "CPU time spent in the NPU engine's hop (this thread, incl. waiting in XRT): {:.3} s per {wall:.1} s of audio = {:.2} % of one core",
        cpu_npu,
        100.0 * cpu_npu / wall
    );
    let e: f64 = yc
        .iter()
        .zip(&yn)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    let p: f64 = yc.iter().map(|a| (*a as f64).powi(2)).sum();
    let pin: f64 = sig.iter().map(|a| (*a as f64).powi(2)).sum();
    let maxd = yc
        .iter()
        .zip(&yn)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    println!(
        "{hops} hops ({:.1} s audio): NPU vs CPU f32 reference SNR {:.1} dB, max |diff| {maxd:.5}; output/input energy {:.2} dB\n",
        hops as f64 * 0.008,
        10.0 * (p / e).log10(),
        10.0 * (p / pin).log10()
    );
    header();
    let tag = if period_us == 0 {
        "back-to-back".to_string()
    } else {
        format!("every {} ms", period_us as f64 / 1000.0)
    };
    stats(
        &format!("NPU exec (one dispatch = whole DTLN hop), {tag}"),
        t_exec,
    );
    stats(
        &format!("NPU hop incl. DFT (naive f64 here), pack, sync, OLA, {tag}"),
        t_hop,
    );
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |d: usize| a.get(1).map_or(d, |v| v.parse().unwrap());
    let r = match a.first().map(String::as_str) {
        Some("nop") => nop(n(10_000)),
        Some("nop-paced") => nop_paced(n(2_000), a.get(2).map_or(8_000, |v| v.parse().unwrap())),
        Some("sanity") => sanity(n(50)),
        Some("build-dtln") => dtln::build(&models_dir(), &dtln_dir()),
        Some("dtln-pace") => dtln_pace(n(1250)),
        Some("dtln") => dtln_cmp(n(1000), a.get(2).map_or(0, |v| v.parse().unwrap())),
        Some("onnx-dump") => {
            let t = onnx_pb::float_tensors(&std::fs::read(&a[1]).unwrap());
            let mut k: Vec<_> = t.iter().collect();
            k.sort_by_key(|(n, _)| n.as_str());
            for (n, v) in k {
                let head: Vec<_> = v.data.iter().take(4).collect();
                println!("{n} {:?} {head:?}", v.dims);
            }
            Ok(())
        }
        _ => {
            eprintln!(
                "usage: g14d-bench-npu nop [iters] | nop-paced [iters] [period_us] | sanity [iters]\n\
                 \x20      | build-dtln          (ONNX -> xclbin + insts + bf16 weights; Peano + aiecc, no Python)\n\
                 \x20      | dtln [hops] [period_us]   (NPU vs Rust f32 reference, bf16 emulation, timing)\n\
                 \x20      | dtln-pace [hops]    (NPU engine alone, live-paced, process CPU %)\n\
                 \x20      | onnx-dump model.onnx"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
