//! `g14d-bench-mic`: offline benchmark of microphone noise-suppression engines.
//! See docs/mic-benchmark.md for the design and what each number means.
#![allow(clippy::chunks_exact_to_as_chunks)]
mod dfn;
mod dnsmos;
// Shared with bench/npu: an ONNX weight reader, DTLN on the CPU (f32 reference) and on the NPU (via g14d-npu).
mod dsp;
#[path = "../../npu/src/dtln.rs"]
#[allow(dead_code)]
mod dtln;
mod engines;
mod metrics;
mod onnx;
mod onnx_engines;
#[path = "../../npu/src/onnx_pb.rs"]
#[allow(dead_code)]
mod onnx_pb;
/// The DPDFNet2 model and its NPU designs live in the shipping crate.
mod dpdf {
    pub use g14d_denoise::dpdf::model::*;
}
#[path = "../../npu/src/onnx_run.rs"]
#[allow(dead_code)]
mod onnx_run;
mod signals;
mod wav;


use engines::{FRAME, NAMES, RATE, make, run_all};
use std::{path::PathBuf, time::Instant};

fn pin_to_cpu(cpu: usize) {
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    let mut mask = [0u64; 16];
    mask[cpu / 64] |= 1 << (cpu % 64);
    let rc = unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) };
    if rc != 0 {
        eprintln!("warning: could not pin to CPU {cpu}");
    }
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Smallest output pre-fill (samples) that lets a FIFO adapter feed frames of `f` from
/// callbacks of `q` without underrun: max over callbacks of (k*q mod f) = f - gcd(f, q).
fn adapter_latency(f: usize, q: usize) -> usize {
    if q.is_multiple_of(f) {
        0
    } else {
        f - gcd(f, q)
    }
}

fn cmd_latency() {
    println!(
        "| engine | declared (samples) | measured lag (samples) | measured lag (ms) | xcorr peak |"
    );
    println!("|---|---|---|---|---|");
    let n = RATE as usize * 10;
    let mut x = signals::voiced(n, RATE, 7);
    let bg = signals::pink(n, -55.0, 8);
    x.iter_mut().zip(&bg).for_each(|(a, b)| *a += b);
    for name in NAMES {
        let mut e = make(name).unwrap();
        let y = run_all(e.as_mut(), &x);
        let h = n / 2;
        let (lag, r) = metrics::best_lag(&x[h..], &y[h..], 4800);
        println!(
            "| {name} | {} | {lag} | {:.2} | {r:.3} |",
            e.latency_samples(),
            lag as f64 * 1000.0 / RATE as f64
        );
    }
}

fn cmd_timing(seconds: usize) {
    pin_to_cpu(2);
    let n = RATE as usize * seconds;
    let mut x = signals::voiced(n, RATE, 11);
    let bg = signals::pink(n, -45.0, 12);
    x.iter_mut().zip(&bg).for_each(|(a, b)| *a += b);
    let budget_frame = FRAME as f64 / RATE as f64 * 1e6;
    println!(
        "Per 10 ms frame ({seconds} s of audio, pinned to CPU 2, first 100 frames skipped). Times in µs.\n"
    );
    println!("| engine | p50 | p99 | p99.9 | max | mean | CPU % of one core |");
    println!("|---|---|---|---|---|---|---|");
    let mut per_engine = Vec::new();
    for name in NAMES {
        let mut e = make(name).unwrap();
        let mut out = vec![0.0f32; FRAME];
        let mut t = Vec::with_capacity(n / FRAME);
        for fr in x.chunks_exact(FRAME) {
            let s = Instant::now();
            e.process(fr, &mut out);
            t.push(s.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(&out);
        }
        let mut s = t[100..].to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = s.iter().sum::<f64>() / s.len() as f64;
        println!(
            "| {name} | {:.1} | {:.1} | {:.1} | {:.1} | {mean:.1} | {:.2} |",
            pct(&s, 0.5),
            pct(&s, 0.99),
            pct(&s, 0.999),
            s[s.len() - 1],
            mean / budget_frame * 100.0
        );
        per_engine.push(name);
    }
    println!(
        "\nPer PipeWire-sized callback through a FIFO frame adapter (offline simulation, not a live graph)."
    );
    println!(
        "Adapter latency = extra delay the adapter needs on top of the engine's own latency.\n"
    );
    println!(
        "| engine | quantum | budget µs | adapter latency (samples / ms) | p99 µs | max µs | p99 % of budget | over budget |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for name in per_engine {
        for q in [1024usize, 256, 128, 64] {
            let mut e = make(name).unwrap();
            let lat = adapter_latency(FRAME, q);
            let mut fifo_in: Vec<f32> = Vec::with_capacity(q + FRAME);
            let mut frame_out = vec![0.0f32; FRAME];
            let mut fifo_out: std::collections::VecDeque<f32> =
                std::iter::repeat_n(0.0, lat).collect();
            fifo_out.reserve(q + 2 * FRAME);
            let mut cb_out = vec![0.0f32; q];
            let mut t = Vec::with_capacity(n / q);
            let mut underrun = false;
            for block in x.chunks_exact(q) {
                let s = Instant::now();
                fifo_in.extend_from_slice(block);
                let mut used = 0;
                while fifo_in.len() - used >= FRAME {
                    e.process(&fifo_in[used..used + FRAME], &mut frame_out);
                    fifo_out.extend(frame_out.iter().copied());
                    used += FRAME;
                }
                fifo_in.drain(..used);
                if fifo_out.len() < q {
                    underrun = true;
                }
                for o in cb_out.iter_mut() {
                    *o = fifo_out.pop_front().unwrap_or(0.0);
                }
                t.push(s.elapsed().as_secs_f64() * 1e6);
                std::hint::black_box(&cb_out);
            }
            assert!(!underrun, "adapter underrun: latency formula wrong");
            let budget = q as f64 / RATE as f64 * 1e6;
            let skip = (100 * FRAME / q).max(1);
            let mut s = t[skip..].to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let over = s.iter().filter(|&&v| v > budget).count();
            println!(
                "| {name} | {q} | {budget:.0} | {lat} / {:.2} | {:.1} | {:.1} | {:.1} | {over} of {} |",
                lat as f64 * 1000.0 / RATE as f64,
                pct(&s, 0.99),
                s[s.len() - 1],
                pct(&s, 0.99) / budget * 100.0,
                s.len()
            );
        }
    }
}

fn cmd_noise() {
    let n = RATE as usize * 10;
    let h = n / 2;
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("pink −45 dBFS", signals::pink(n, -45.0, 21)),
        ("fan-like −45 dBFS", signals::fan(n, -45.0, 22, RATE)),
        ("pink −30 dBFS", signals::pink(n, -30.0, 23)),
        (
            "voiced synthetic −26 dBFS (not speech)",
            signals::voiced(n, RATE, 24),
        ),
    ];
    println!(
        "Level change, last 5 s of 10 s, output minus input (dB). Noise rows: more negative = more removed."
    );
    println!(
        "The voiced row is a synthetic signal, not speech: a large negative value only flags that an engine"
    );
    println!("treats it as noise; it is not a quality score.\n");
    print!("| engine |");
    for (c, _) in &cases {
        print!(" {c} |");
    }
    println!();
    println!("|---|{}", "---|".repeat(cases.len()));
    for name in NAMES {
        print!("| {name} |");
        for (_, x) in &cases {
            let mut e = make(name).unwrap();
            let y = run_all(e.as_mut(), x);
            print!(
                " {:+.1} |",
                metrics::rms_db(&y[h..]) - metrics::rms_db(&x[h..])
            );
        }
        println!();
    }
}

fn cmd_selftest() {
    let n = RATE as usize * 6;
    let x = signals::voiced(n, RATE, 31);
    println!(
        "STOI(x, x) = {:.4} (expect 1.0000)",
        metrics::stoi(&x, &x, RATE).unwrap()
    );
    for snr in [20.0f32, 10.0, 5.0, 0.0, -5.0] {
        let mut y = x.clone();
        let nz = signals::pink(n, -26.0 - snr, 32);
        y.iter_mut().zip(&nz).for_each(|(a, b)| *a += b);
        println!(
            "pink at {snr:>5} dB SNR: SI-SDR {:6.2} dB (expect ≈ SNR), STOI {:.3} (expect falling)",
            metrics::si_sdr(&x, &y),
            metrics::stoi(&x, &y, RATE).unwrap()
        );
    }
    let sine: Vec<f32> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48000.0).sin())
        .collect();
    let down = metrics::resample(&sine, 48_000, 10_000);
    let back = metrics::resample(&down, 10_000, 48_000);
    let m = back.len().min(sine.len());
    let mid = m / 4..3 * m / 4;
    println!(
        "resampler 1 kHz sine 48k→10k→48k: SI-SDR {:.1} dB, level {:+.3} dB",
        metrics::si_sdr(&sine[mid.clone()], &back[mid.clone()]),
        metrics::rms_db(&back[mid.clone()]) - metrics::rms_db(&sine[mid])
    );
}

fn load_mono48(path: &str, channel: &str) -> Vec<f32> {
    let w = wav::read(&PathBuf::from(path)).unwrap_or_else(|e| panic!("{e}"));
    let x: Vec<f32> = match channel {
        "mix" => (0..w.channels[0].len())
            .map(|i| w.channels.iter().map(|c| c[i]).sum::<f32>() / w.channels.len() as f32)
            .collect(),
        c => w.channels[c.parse::<usize>().expect("--channel 0|1|mix")].clone(),
    };
    metrics::resample(&x, w.rate, RATE)
}

fn arg<'a>(a: &'a [String], k: &str) -> Option<&'a str> {
    a.iter()
        .position(|v| v == k)
        .and_then(|i| a.get(i + 1))
        .map(String::as_str)
}

fn cmd_eval(a: &[String]) {
    let ch = arg(a, "--channel").unwrap_or("0");
    let clean = load_mono48(arg(a, "--clean").expect("--clean"), ch);
    // Either a paired noisy file (e.g. VCTK-DEMAND) or a noise file mixed at each --snr.
    let paired = arg(a, "--noisy").map(|p| load_mono48(p, ch));
    let noise = match &paired {
        Some(_) => Vec::new(),
        None => load_mono48(arg(a, "--noise").expect("--noise or --noisy"), ch),
    };
    let snrs: Vec<f32> = match &paired {
        Some(_) => vec![f32::NAN],
        None => arg(a, "--snr")
            .unwrap_or("0,5,10,20")
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect(),
    };
    let out = arg(a, "--out").map(PathBuf::from);
    let c_db = metrics::rms_db(&clean) as f32;
    println!(
        "SNR uses whole-file RMS of the clean file. Outputs aligned by cross-correlation (≤ 100 ms).\n"
    );
    println!("| SNR dB | engine | lag (samples) | SI-SDR dB | ΔSI-SDR | STOI | ΔSTOI |");
    println!("|---|---|---|---|---|---|---|");
    for snr in snrs {
        let noisy: Vec<f32> = match &paired {
            Some(p) => p[..p.len().min(clean.len())].to_vec(),
            None => {
                let mut nz: Vec<f32> = noise.iter().cycle().take(clean.len()).copied().collect();
                signals::scale_to(&mut nz, c_db - snr);
                clean.iter().zip(&nz).map(|(a, b)| a + b).collect()
            }
        };
        let base_sdr = metrics::si_sdr(&clean, &noisy);
        let base_stoi = metrics::stoi(&clean, &noisy, RATE).unwrap_or(f64::NAN);
        println!("| {snr} | noisy | 0 | {base_sdr:.2} | — | {base_stoi:.3} | — |");
        if let Some(d) = &out {
            std::fs::create_dir_all(d).unwrap();
            wav::write_mono_f32(&d.join(format!("snr{snr}_noisy.wav")), RATE, &noisy).unwrap();
        }
        for name in NAMES.iter().filter(|n| **n != "passthrough") {
            let mut e = make(name).unwrap();
            let y = run_all(e.as_mut(), &noisy);
            let (lag, _) = metrics::best_lag(&noisy, &y, 4800);
            let ya = &y[lag..];
            let ca = &clean[..ya.len()];
            let sdr = metrics::si_sdr(ca, ya);
            let st = metrics::stoi(ca, ya, RATE).unwrap_or(f64::NAN);
            println!(
                "| {snr} | {name} | {lag} | {sdr:.2} | {:+.2} | {st:.3} | {:+.3} |",
                sdr - base_sdr,
                st - base_stoi
            );
            if let Some(d) = &out {
                wav::write_mono_f32(&d.join(format!("snr{snr}_{name}.wav")), RATE, &y).unwrap();
            }
        }
    }
}

/// VCTK-DEMAND test set (Valentini-Botinhao et al. 2017; 824 pairs, 48 kHz): every engine on the noisy files of
/// the chosen noise types, scored against the clean file (SI-SDR, STOI) and blind (DNSMOS). Engine output is
/// aligned by its declared latency (checked by `latency`). Means per engine and per SNR; WAVs of a few files to --out.
fn cmd_vctk(a: &[String]) {
    let dir = PathBuf::from(arg(a, "--dir").unwrap_or("data/vctk-demand"));
    let noises: Vec<String> = arg(a, "--noise").unwrap_or("cafe").split(',').map(str::to_owned).collect();
    let names: Vec<String> = arg(a, "--engines")
        .unwrap_or("rnnoise,webrtc-ns-moderate,webrtc-ns-high,gtcrn,dtln,dtln-npu")
        .split(',')
        .map(str::to_owned)
        .collect();
    let limit: usize = arg(a, "--limit").map_or(usize::MAX, |v| v.parse().unwrap());
    let keep: usize = arg(a, "--keep").map_or(4, |v| v.parse().unwrap());
    let out = arg(a, "--out").map(PathBuf::from);
    let log = std::fs::read_to_string(dir.join("log_testset.txt")).expect("log_testset.txt");
    let files: Vec<(String, String, f32)> = log
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (f.len() == 3 && noises.iter().any(|n| n == f[1])).then(|| (f[0].to_owned(), f[1].to_owned(), f[2].parse().unwrap()))
        })
        .take(limit)
        .collect();
    println!("{} files ({}), engines {:?}\n", files.len(), noises.join(","), names);
    // rows: (engine, snr) -> sums of [si_sdr, stoi, sig, bak, ovrl, p808], count
    let mut acc: std::collections::BTreeMap<(usize, i32), ([f64; 6], usize)> = Default::default();
    let mut engines: Vec<_> = names.iter().map(|n| make(n).unwrap()).collect();
    let mut scorers: Vec<dnsmos::Dnsmos> = (0..=names.len()).map(|_| dnsmos::Dnsmos::new()).collect();
    let all: Vec<String> = std::iter::once("noisy".to_string()).chain(names.iter().cloned()).collect();
    if let Some(o) = &out {
        std::fs::create_dir_all(o).unwrap();
    }
    let t0 = Instant::now();
    for (fi, (id, _noise, snr)) in files.iter().enumerate() {
        let clean = load_mono48(dir.join("clean_testset_wav").join(format!("{id}.wav")).to_str().unwrap(), "0");
        let noisy = load_mono48(dir.join("noisy_testset_wav").join(format!("{id}.wav")).to_str().unwrap(), "0");
        let snr_k = (*snr * 10.0).round() as i32;
        // Engines run in turn (fast); the scoring (STOI, DNSMOS) of the outputs runs in parallel, one thread each.
        let ys: Vec<Vec<f32>> = (0..all.len())
            .map(|ei| {
                if ei == 0 {
                    return noisy.clone();
                }
                let e = engines[ei - 1].as_mut();
                e.reset();
                let lat = e.latency_samples();
                let mut padded = noisy.clone();
                padded.extend(std::iter::repeat_n(0.0, lat + e.frame_len()));
                let y = engines::run_named(&all[ei], e, &padded);
                y[lat..lat + clean.len()].to_vec()
            })
            .collect();
        let scores: Vec<[f64; 6]> = std::thread::scope(|sc| {
            let hs: Vec<_> = ys
                .iter()
                .zip(scorers.iter_mut())
                .map(|(y, d)| {
                    let clean = &clean;
                    sc.spawn(move || {
                        let m = d.score(y, RATE);
                        [
                            metrics::si_sdr(clean, y),
                            metrics::stoi(clean, y, RATE).unwrap_or(f64::NAN),
                            m.sig,
                            m.bak,
                            m.ovrl,
                            m.p808,
                        ]
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (ei, (name, (y, sc))) in all.iter().zip(ys.iter().zip(&scores)).enumerate() {
            for key in [(ei, snr_k), (ei, i32::MAX)] {
                let e = acc.entry(key).or_insert(([0.0; 6], 0));
                for (s, v) in e.0.iter_mut().zip(sc) {
                    *s += v;
                }
                e.1 += 1;
            }
            if let (Some(o), true) = (&out, fi < keep) {
                wav::write_mono_f32(&o.join(format!("{id}_{name}.wav")), RATE, y).unwrap();
                if ei == 0 {
                    wav::write_mono_f32(&o.join(format!("{id}_clean.wav")), RATE, &clean).unwrap();
                }
            }
        }
        if fi % 20 == 19 {
            eprintln!("{} / {} files, {:.0} s", fi + 1, files.len(), t0.elapsed().as_secs_f64());
        }
    }
    println!("| SNR dB | engine | n | SI-SDR dB | STOI | DNSMOS SIG | BAK | OVRL | P.808 |");
    println!("|---|---|---|---|---|---|---|---|---|");
    let by_snr: std::collections::BTreeMap<(i32, usize), ([f64; 6], usize)> =
        acc.iter().map(|(&(e, k), v)| ((k, e), *v)).collect();
    for ((snr_k, ei), (s, n)) in by_snr {
        let nn = n as f64;
        let snr = if snr_k == i32::MAX { "all".to_string() } else { format!("{}", snr_k as f64 / 10.0) };
        println!(
            "| {snr} | {} | {n} | {:.2} | {:.3} | {:.2} | {:.2} | {:.2} | {:.2} |",
            all[ei],
            s[0] / nn,
            s[1] / nn,
            s[2] / nn,
            s[3] / nn,
            s[4] / nn,
            s[5] / nn
        );
    }
}

#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}
unsafe extern "C" {
    fn clock_gettime(clk: i32, ts: *mut Timespec) -> i32;
}
fn process_cpu_s() -> f64 {
    let mut t = Timespec { sec: 0, nsec: 0 };
    unsafe { clock_gettime(2, &mut t) }; // CLOCK_PROCESS_CPUTIME_ID
    t.sec as f64 + t.nsec as f64 * 1e-9
}

/// Each engine paced like a live 48 kHz stream (one 10 ms frame every 10 ms): CPU time of the whole
/// process (all threads: ONNX Runtime's, XRT's) over wall time, and per-frame call time.
fn cmd_pace(a: &[String]) {
    let secs: f64 = arg(a, "--seconds").map_or(10.0, |v| v.parse().unwrap());
    let names: Vec<String> = match arg(a, "--engines") {
        Some(v) => v.split(',').map(str::to_owned).collect(),
        None => NAMES.iter().map(|s| s.to_string()).collect(),
    };
    let n = (secs * 100.0) as usize;
    let mut x = signals::voiced(n * FRAME, RATE, 1);
    signals::scale_to(&mut x, -26.0);
    println!(
        "| engine | CPU % of one core (process) | CPU µs per 10 ms | call p50 µs | p99 µs | max µs |"
    );
    println!("|---|---|---|---|---|---|");
    for name in names {
        let mut e = make(&name).unwrap();
        let mut out = vec![0f32; FRAME];
        for f in x.chunks_exact(FRAME).take(20) {
            e.process(f, &mut out); // warm-up
        }
        let mut t = Vec::with_capacity(n);
        let (c0, w0) = (process_cpu_s(), Instant::now());
        for (i, f) in x.chunks_exact(FRAME).enumerate() {
            let due = w0 + std::time::Duration::from_micros(10_000 * i as u64);
            if let Some(dl) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(dl);
            }
            let t0 = Instant::now();
            e.process(f, &mut out);
            t.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let (cpu, wall) = (process_cpu_s() - c0, w0.elapsed().as_secs_f64());
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |p: f64| t[((t.len() - 1) as f64 * p) as usize];
        println!(
            "| {name} | {:.2} | {:.0} | {:.0} | {:.0} | {:.0} |",
            100.0 * cpu / wall,
            1e6 * cpu / n as f64,
            q(0.5),
            q(0.99),
            t[t.len() - 1]
        );
    }
}

/// DTLN three ways on the same input: ONNX Runtime (`dtln`), plain Rust f32 (`dtln-rs`), NPU (`dtln-npu`).
/// Prints how far each output is from the ONNX Runtime one, DNSMOS of each, and the NPU engine's timing.
fn cmd_dtln_cmp(a: &[String]) {
    let x: Vec<f32> = match arg(a, "--in") {
        Some(p) => load_mono48(p, arg(a, "--channel").unwrap_or("0")),
        None => {
            // synthetic: voiced + pink noise at 5 dB SNR, 20 s (not speech; for equivalence, not quality)
            let n = 20 * RATE as usize;
            let mut v = signals::voiced(n, RATE, 1);
            signals::scale_to(&mut v, -26.0);
            let p = signals::pink(n, -31.0, 2);
            v.iter().zip(&p).map(|(a, b)| a + b).collect()
        }
    };
    let names = ["dtln", "dtln-rs", "dtln-npu"];
    let mut outs = Vec::new();
    for n in names {
        let mut e = make(n).unwrap();
        let t = Instant::now();
        let y = run_all(e.as_mut(), &x);
        println!(
            "{n}: {:.2} s for {:.1} s of audio",
            t.elapsed().as_secs_f64(),
            x.len() as f64 / RATE as f64
        );
        outs.push(y);
    }
    let snr = |r: &[f32], y: &[f32]| {
        let e: f64 = r.iter().zip(y).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let p: f64 = r.iter().map(|a| (*a as f64).powi(2)).sum();
        10.0 * (p / e).log10()
    };
    println!("\n| engine | SNR vs dtln (ORT) dB | DNSMOS SIG | BAK | OVRL | P.808 |");
    println!("|---|---|---|---|---|---|");
    let mut d = dnsmos::Dnsmos::new();
    let s = d.score(&x, RATE);
    println!(
        "| input | — | {:.2} | {:.2} | {:.2} | {:.2} |",
        s.sig, s.bak, s.ovrl, s.p808
    );
    for (n, y) in names.iter().zip(&outs) {
        let s = d.score(y, RATE);
        let r = if *n == "dtln" {
            "—".to_string()
        } else {
            format!("{:.1}", snr(&outs[0], y))
        };
        println!(
            "| {n} | {r} | {:.2} | {:.2} | {:.2} | {:.2} |",
            s.sig, s.bak, s.ovrl, s.p808
        );
    }
    if let Some(o) = arg(a, "--out") {
        let o = PathBuf::from(o);
        std::fs::create_dir_all(&o).unwrap();
        for (n, y) in names.iter().zip(&outs) {
            wav::write_mono_f32(&o.join(format!("{n}.wav")), RATE, y).unwrap();
        }
    }
}

fn cmd_run(a: &[String]) {
    let name = arg(a, "--engine").expect("--engine");
    let x = load_mono48(
        arg(a, "--in").expect("--in"),
        arg(a, "--channel").unwrap_or("0"),
    );
    let mut e = make(name).unwrap_or_else(|| panic!("unknown engine {name}; known: {NAMES:?}"));
    let y = run_all(e.as_mut(), &x);
    wav::write_mono_f32(&PathBuf::from(arg(a, "--out").expect("--out")), RATE, &y).unwrap();
}

/// Every engine on one real recording, scored by DNSMOS (no reference exists).
fn cmd_real(a: &[String]) {
    let path = arg(a, "--in").expect("--in");
    let x = load_mono48(path, arg(a, "--channel").unwrap_or("0"));
    let out = arg(a, "--out").map(PathBuf::from);
    let mut d = dnsmos::Dnsmos::new();
    println!("DNSMOS P.835 (SIG, BAK, OVRL; 1–5, higher is better) and P.808, {path}\n");
    println!("| engine | SIG | BAK | OVRL | P.808 | 9 s segments |");
    println!("|---|---|---|---|---|---|");
    let names: Vec<&str> = match arg(a, "--engines") {
        Some(l) => std::iter::once("passthrough").chain(l.split(',')).collect(),
        None => NAMES.iter().copied().filter(|n| *n != "dfn3").collect(),
    };
    for name in &names {
        let mut e = make(name).unwrap();
        // Output aligned to the input (latency removed) so the files line up when compared.
        let lat = e.latency_samples();
        let mut padded = x.clone();
        padded.extend(std::iter::repeat_n(0.0, lat));
        let y = engines::run_named(name, e.as_mut(), &padded)[lat..].to_vec();
        let s = d.score(&y, RATE);
        let label = if *name == "passthrough" {
            "unprocessed"
        } else {
            name
        };
        println!(
            "| {label} | {:.3} | {:.3} | {:.3} | {:.3} | {} |",
            s.sig, s.bak, s.ovrl, s.p808, s.segments
        );
        if let Some(dir) = &out {
            std::fs::create_dir_all(dir).unwrap();
            wav::write_mono_f32(&dir.join(format!("{name}.wav")), RATE, &y).unwrap();
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("selftest") => cmd_selftest(),
        Some("latency") => cmd_latency(),
        Some("timing") => cmd_timing(arg(&a, "--seconds").map_or(120, |v| v.parse().unwrap())),
        Some("noise") => cmd_noise(),
        Some("eval") => cmd_eval(&a),
        Some("run") => cmd_run(&a),
        Some("dtln-cmp") => cmd_dtln_cmp(&a),
        Some("pace") => cmd_pace(&a),
        Some("vctk") => cmd_vctk(&a),
        Some("real") => cmd_real(&a),
        Some("dnsmos") => {
            let mut d = dnsmos::Dnsmos::new();
            for f in &a[1..] {
                let w = wav::read(&PathBuf::from(f)).unwrap();
                let s = d.score(&w.channels[0], w.rate);
                println!(
                    "{f}: SIG {:.3} BAK {:.3} OVRL {:.3} P808 {:.3} ({} segments)",
                    s.sig, s.bak, s.ovrl, s.p808, s.segments
                );
            }
        }
        Some("onnx-macs") => {
            let rel = a.get(1).expect("model (relative to data/models)");
            let b = std::fs::read(onnx::models_dir().join(rel)).unwrap();
            let g = onnx_run::Graph::load(&b);
            let mut d = dfn::Dpdfnet::new(rel);
            let feeds = d.initial_feeds();
            let env = g.run(&feeds.iter().map(|(k, v)| (k.as_str(), v.clone())).collect::<Vec<_>>());
            let (mut tm, mut tp) = (0, 0);
            for (op, name, m, p) in g.macs(&env) {
                println!("{op:<5} {:>9} MAC {:>8} w  {name}", m, p);
                tm += m;
                tp += p;
            }
            println!("total {tm} MAC per 10 ms frame, {tp} weights in compute nodes");
            if let Some(pat) = a.get(2) {
                let mut k: Vec<_> = env.iter().filter(|(n, _)| n.contains(pat.as_str())).collect();
                k.sort_by_key(|(n, _)| n.as_str());
                for (n, v) in k {
                    println!("{n} {:?}", v.dims());
                }
            }
            let _ = &mut d;
        }
        Some("probe") => {
            for m in &a[1..] {
                onnx::probe(m);
            }
        }
        Some("gen-synth") => {
            // Synthetic WAVs to smoke-test `eval` end to end. Not speech; numbers from them mean nothing.
            let d = PathBuf::from(arg(&a, "--out").expect("--out"));
            std::fs::create_dir_all(&d).unwrap();
            let n = RATE as usize * 8;
            wav::write_mono_f32(&d.join("voiced.wav"), RATE, &signals::voiced(n, RATE, 41))
                .unwrap();
            wav::write_mono_f32(&d.join("fan.wav"), RATE, &signals::fan(n, -30.0, 42, RATE))
                .unwrap();
        }
        _ => {
            eprintln!(
                "usage: g14d-bench-mic selftest | latency | timing [--seconds N] | noise\n\
                 \x20      | eval --clean c.wav (--noise n.wav [--snr 0,5,10,20] | --noisy y.wav) [--channel 0|1|mix] [--out dir]\n\
                 \x20      | run --engine NAME --in x.wav --out y.wav [--channel 0|1|mix]\n\
                 \x20      | real --in rec.wav [--channel 0|1|mix] [--out dir]   (all engines, DNSMOS)\n\
                 \x20      | dnsmos a.wav b.wav ...   | probe model.onnx ...\n\
                 engines: {NAMES:?}"
            );
            std::process::exit(2);
        }
    }
}
