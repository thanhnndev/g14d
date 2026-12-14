//! Mic and face on the NPU at the same time: DPDFNet2 through `g14d_denoise::rt::Threaded` fed like PipeWire
//! (1024-sample blocks every 21.3 ms, from a SCHED_FIFO thread when allowed), and face recognition (YuNet + SFace on
//! the NPU, `g14d_face::runtime::Npu`) on one IR frame in a loop.
//!
//!   cargo run --release --bin share -- <mic|face|both> [seconds] [face fps, 0 = back to back]
//!
//! Prints the mic's late hops (after the first second, when the NPU contexts are open), its active engine (an NPU
//! error switches to the CPU), and the face time per frame. Uses the user's built designs:
//! `~/.local/share/g14d/npu/designs` (mic) and `~/.local/share/g14d/face/npu` (face). The IR frame is taken from the
//! camera once and kept in memory only; without a camera a flat frame is used (YuNet only, no SFace).
use g14d_denoise::rt::{Active, Config, Engine, Threaded};
use g14d_face::runtime::Recognizer;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const BLOCK: usize = 1024;

fn q(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn fifo(prio: i32) -> bool {
    let p = libc::sched_param {
        sched_priority: prio,
    };
    unsafe { libc::sched_setscheduler(0, libc::SCHED_FIFO, &p) == 0 }
}

fn ir_frame() -> (Vec<u8>, bool) {
    use g14d_face::camera;
    let Some(path) = camera::find() else {
        return (vec![128; 640 * 400], false);
    };
    let Ok(mut cam) = camera::Camera::open(&path) else {
        return (vec![128; 640 * 400], false);
    };
    let mut got = None;
    let mut n = 0;
    let _ = camera::pairs(&mut cam, Instant::now() + Duration::from_secs(3), |p| {
        n += 1;
        if n >= 6 {
            got = Some(p.lit.clone());
            return false;
        }
        true
    });
    match got {
        Some(f) => (f, true),
        None => (vec![128; 640 * 400], false),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(String::as_str).unwrap_or("both");
    let secs: f64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(30.0);
    let fps: f64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(7.5);
    if mode == "idle" {
        return idle(secs);
    }
    let (mic, face) = (mode != "face", mode != "mic");
    let stop = Arc::new(AtomicBool::new(false));

    let face_t = face.then(|| {
        let stop = stop.clone();
        std::thread::spawn(move || {
            let (frame, real) = ir_frame();
            let dir = std::path::PathBuf::from(std::env::var("HOME").unwrap())
                .join(".local/share/g14d/face/npu");
            let mut r = g14d_face::runtime::Npu::load(&dir).expect("face NPU designs");
            let (mut t, mut faces) = (Vec::new(), 0usize);
            let period = (fps > 0.0).then(|| Duration::from_secs_f64(1.0 / fps));
            let reload = std::env::var("G14D_SHARE_RELOAD")
                .ok()
                .and_then(|v| v.parse::<f64>().ok());
            let (mut loaded, mut loads) = (Instant::now(), Vec::new());
            let mut next = Instant::now();
            // G14D_SHARE_BURST=s: back to back from 5 s to 5 + s after the mic starts (a burst of contention), paced after
            let burst = std::env::var("G14D_SHARE_BURST")
                .ok()
                .and_then(|v| v.parse::<f64>().ok());
            let t0 = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                if reload.is_some_and(|r| loaded.elapsed().as_secs_f64() >= r) {
                    drop(r);
                    let s = Instant::now();
                    r = g14d_face::runtime::Npu::load(&dir).expect("face NPU designs");
                    loads.push(s.elapsed().as_secs_f64() * 1e3);
                    loaded = Instant::now();
                }
                let s = Instant::now();
                if r.analyse(&frame, 0.6).expect("face").is_some() {
                    faces += 1;
                }
                t.push(s.elapsed().as_secs_f64() * 1e3);
                let at = t0.elapsed().as_secs_f64();
                if burst.is_some_and(|b| at >= 5.0 && at < 5.0 + b) {
                    next = Instant::now();
                } else if let Some(p) = period {
                    next += p;
                    if let Some(d) = next.checked_duration_since(Instant::now()) {
                        std::thread::sleep(d);
                    }
                }
            }
            (t, faces, real, loads)
        })
    });

    let mut mic_out = None;
    if mic {
        let (model, npu_cache) = Config::default_paths();
        let engine = match std::env::var("G14D_SHARE_ENGINE").as_deref() {
            Ok("cpu") => Engine::Cpu,
            _ => Engine::Npu,
        };
        // the live plugin's worker runs at nice -12 (PipeWire's main thread); -11 is what RLIMIT_NICE allows the user here when allowed
        let nice = std::env::var("G14D_SHARE_NICE")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-11);
        let niced = unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) == 0 };
        if !niced {
            eprintln!("mic: cannot set nice {nice}, worker at nice 0");
        }
        let mut th = Threaded::new(Config {
            model,
            npu_cache,
            engine,
            enabled: true,
            strength: 1.0,
        });
        let rt = fifo(20);
        // speech-like input: noise with a slow envelope
        let mut seed = 1u32;
        let mut x = vec![0f32; BLOCK];
        let mut y = vec![0f32; BLOCK];
        let start = Instant::now();
        let (mut k, mut warm) = (0u64, None);
        let mut cb = Vec::new();
        let mut late_at: Vec<f64> = Vec::new();
        loop {
            let at = start.elapsed().as_secs_f64();
            if at >= secs + 1.0 {
                break;
            }
            for (i, v) in x.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let env = 0.5 + 0.5 * ((k as f64 * BLOCK as f64 + i as f64) / 48000.0 * 3.0).sin();
                *v = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.1 * env as f32;
            }
            let s = Instant::now();
            let before = th.status().late_hops();
            th.run(&x, &mut y);
            cb.push(s.elapsed().as_secs_f64() * 1e6);
            if warm.is_some() && th.status().late_hops() > before {
                late_at.push(at);
            }
            if warm.is_none() && at >= 1.0 {
                warm = Some(th.status().late_hops());
            }
            k += 1;
            let due = start + Duration::from_secs_f64(k as f64 * BLOCK as f64 / 48000.0);
            if let Some(d) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(d);
            }
        }
        let st = th.status();
        let late = st.late_hops() - warm.unwrap_or(0);
        let hops = (secs * 48000.0 / 480.0) as u64;
        if !late_at.is_empty() {
            // spans of callbacks with a late hop (gaps under 0.1 s joined)
            let mut spans: Vec<(f64, f64, usize)> = Vec::new();
            for &t in &late_at {
                match spans.last_mut() {
                    Some(s) if t - s.1 < 0.1 => {
                        s.1 = t;
                        s.2 += 1;
                    }
                    _ => spans.push((t, t, 1)),
                }
            }
            let s: Vec<String> = spans
                .iter()
                .map(|(a, b, n)| format!("{a:.2}-{b:.2} s ({n})"))
                .collect();
            println!("mic: late in {}", s.join(", "));
        }
        mic_out = Some((late, hops, st.active(), st.error(), rt, q(&mut cb, 0.99)));
    } else {
        std::thread::sleep(Duration::from_secs_f64(secs));
    }
    stop.store(true, Ordering::Relaxed);
    if let Some((late, hops, active, err, rt, cb99)) = mic_out {
        println!(
            "mic: {late} late of {hops} hops ({:.2} %), active {}{}, audio thread {} , callback p99 {cb99:.0} µs",
            100.0 * late as f64 / hops as f64,
            active.id(),
            if err.is_empty() {
                String::new()
            } else {
                format!(" ({err})")
            },
            if rt { "SCHED_FIFO 20" } else { "SCHED_OTHER" },
        );
        if active != Active::Npu && std::env::var("G14D_SHARE_ENGINE").as_deref() != Ok("cpu") {
            println!("mic: fell back from the NPU");
        }
    }
    if let Some(h) = face_t {
        let (mut t, faces, real, loads) = h.join().unwrap();
        let n = t.len();
        println!(
            "face: {n} frames ({} with a face, {} frame), ms per frame p50 {:.2} p99 {:.2} max {:.2}",
            faces,
            if real { "camera" } else { "flat" },
            q(&mut t, 0.5),
            q(&mut t, 0.99),
            q(&mut t, 1.0)
        );
        if !loads.is_empty() {
            let s: Vec<String> = loads.iter().map(|t| format!("{t:.0}")).collect();
            println!("face: {} reloads, ms: {}", loads.len(), s.join(" "));
        }
    }
}

/// Voluntary context switches of the worker thread(s) named `g14d-denoise` in this process.
fn worker_switches() -> u64 {
    let mut n = 0;
    for t in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
        let comm = std::fs::read_to_string(t.path().join("comm")).unwrap_or_default();
        if comm.trim() != "g14d-denoise" {
            continue;
        }
        let st = std::fs::read_to_string(t.path().join("status")).unwrap_or_default();
        for l in st.lines() {
            if let Some(v) = l.strip_prefix("voluntary_ctxt_switches:") {
                n += v.trim().parse::<u64>().unwrap_or(0);
            }
        }
    }
    n
}

/// `share idle [seconds]`: audio for 2 s, then none (the worker goes to sleep after `NPU_IDLE`), then disabled;
/// counts the worker's wakeups per second in each idle phase, then feeds audio again and reports how long the
/// engine took to come back and the late hops of the first second.
fn idle(secs: f64) {
    let (model, npu_cache) = Config::default_paths();
    let mut th = Threaded::new(Config {
        model,
        npu_cache,
        engine: Engine::Npu,
        enabled: true,
        strength: 1.0,
    });
    let (x, mut y) = (vec![0.01f32; BLOCK], vec![0f32; BLOCK]);
    let feed = |th: &mut Threaded, y: &mut Vec<f32>, s: f64| {
        let start = Instant::now();
        let mut k = 0u64;
        while start.elapsed().as_secs_f64() < s {
            th.run(&x, y);
            k += 1;
            let due = start + Duration::from_secs_f64(k as f64 * BLOCK as f64 / 48000.0);
            if let Some(d) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(d);
            }
        }
    };
    let rate = |s: f64| {
        let a = worker_switches();
        std::thread::sleep(Duration::from_secs_f64(s));
        (worker_switches() - a) as f64 / s
    };
    feed(&mut th, &mut y, 2.0);
    println!("running: active {}", th.status().active().id());
    std::thread::sleep(g14d_denoise::rt::NPU_IDLE + Duration::from_millis(500));
    println!(
        "asleep (enabled, no audio, active {}): {:.2} wakeups/s",
        th.status().active().id(),
        rate(secs)
    );
    th.status().set_enabled(false);
    std::thread::sleep(Duration::from_millis(200));
    println!("disabled: {:.2} wakeups/s", rate(secs));
    th.status().set_enabled(true);
    let l0 = th.status().late_hops();
    let t = Instant::now();
    let mut back = None;
    let start = Instant::now();
    let mut k = 0u64;
    while start.elapsed().as_secs_f64() < 2.0 {
        th.run(&x, &mut y);
        if back.is_none() && th.status().active() == Active::Npu {
            back = Some(t.elapsed());
        }
        k += 1;
        let due = start + Duration::from_secs_f64(k as f64 * BLOCK as f64 / 48000.0);
        if let Some(d) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }
    }
    println!(
        "woken by audio: NPU back in {:?}, late hops in the first 2 s {}",
        back,
        th.status().late_hops() - l0
    );
}
