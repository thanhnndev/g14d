//! `rt::Threaded` against the plain model: paced blocks of several sizes in, the same samples out (shifted by the
//! reported latency), with no late hops. Needs the model file (`G14D_MIC_MODEL`, else the bench's copy); skipped
//! without it.
#![allow(clippy::chunks_exact_to_as_chunks)]
use g14d_denoise::dpdf::{Dpdfnet, FRAME, LATENCY};
use g14d_denoise::rt::{Active, Config, Engine, Threaded};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn model() -> Option<PathBuf> {
    let p = std::env::var_os("G14D_MIC_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench/mic/data/models/dpdfnet/dpdfnet2_48khz_hr.onnx")
        });
    p.is_file().then_some(p)
}

fn signal(n: usize) -> Vec<f32> {
    // a voiced-like tone with harmonics plus pseudo-random noise
    let mut r = 0x1234_5678u32;
    (0..n)
        .map(|i| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            let t = i as f32 / 48_000.0;
            let v = (0..5)
                .map(|h| {
                    (2.0 * std::f32::consts::PI * 180.0 * (h + 1) as f32 * t).sin() / (h + 1) as f32
                })
                .sum::<f32>();
            0.1 * v * (1.0 + (2.0 * std::f32::consts::PI * 3.0 * t).sin())
                + 0.02 * (r as f32 / u32::MAX as f32 - 0.5)
        })
        .collect()
}

fn check(block: usize) {
    let Some(path) = model() else {
        eprintln!("skipped: no model file");
        return;
    };
    let secs = 3;
    let x = signal(48_000 * secs);
    // reference: the model hop by hop
    let mut m = Dpdfnet::load(&path).unwrap();
    let mut refy = vec![0f32; x.len()];
    for (a, b) in x
        .as_chunks::<FRAME>()
        .0
        .iter()
        .zip(refy.chunks_exact_mut(FRAME))
    {
        m.hop(a, b).unwrap();
    }
    let (_, cache) = Config::default_paths();
    let mut t = Threaded::new(Config {
        model: path,
        npu_cache: cache,
        engine: Engine::Cpu,
        enabled: true,
        strength: 1.0,
    });
    // wait for the worker to load the model
    let t0 = Instant::now();
    while t.status().active() != Active::Cpu {
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "worker did not start: {}",
            t.status().error()
        );
        let mut o = vec![0f32; block];
        t.run(&vec![0f32; block], &mut o);
        std::thread::sleep(Duration::from_millis(5));
    }
    // restart the stream so sample 0 of `x` is sample 0 of a fresh model state: a larger block restarts it
    let block_r = block + 1;
    let mut y = vec![0f32; x.len()];
    let start = Instant::now();
    let mut pos = 0;
    let late0 = t.status().late_hops();
    while pos < x.len() {
        let n = block_r.min(x.len() - pos);
        t.run(&x[pos..pos + n], &mut y[pos..pos + n]);
        pos += n;
        // pace like a sound card
        let due = start + Duration::from_secs_f64(pos as f64 / 48_000.0);
        if let Some(d) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }
    }
    let late = t.status().late_hops() - late0;
    let lat = t.latency();
    assert_eq!(lat, Threaded::latency_for(block_r));
    assert!(lat > LATENCY);
    let extra = lat - LATENCY;
    // y[i] = refy[i - extra] once the stream is running
    let mut worst = 0f32;
    for i in extra + 4 * FRAME..x.len() {
        worst = worst.max((y[i] - refy[i - extra]).abs());
    }
    eprintln!(
        "block {block_r}: latency {lat} samples, late hops {late}, max |threaded - model| {worst:e}"
    );
    assert_eq!(late, 0, "late hops");
    assert!(worst < 1e-6, "output differs from the model: {worst}");
}

#[test]
fn threaded_matches_model_small_blocks() {
    check(255);
}

#[test]
fn threaded_matches_model_large_blocks() {
    check(1023);
}

/// The NPU engine through `Threaded`, paced with PipeWire's default quantum: no late hops, output close to the f32
/// model (bf16 on the NPU). Needs prebuilt designs in `G14D_NPU_CACHE`; skipped otherwise.
#[cfg(feature = "npu")]
#[test]
fn threaded_npu_keeps_up() {
    let (Some(path), Some(cache)) = (
        model(),
        std::env::var_os("G14D_NPU_CACHE").map(PathBuf::from),
    ) else {
        eprintln!("skipped: no model file or G14D_NPU_CACHE");
        return;
    };
    let block = 1024;
    let x = signal(48_000 * 5);
    let mut m = Dpdfnet::load(&path).unwrap();
    let mut f32y = vec![0f32; x.len()];
    for (a, b) in x
        .as_chunks::<FRAME>()
        .0
        .iter()
        .zip(f32y.chunks_exact_mut(FRAME))
    {
        m.hop(a, b).unwrap();
    }
    // the same model on the NPU, hop by hop
    m.open_npu(&g14d_denoise::dpdf::Builds {
        cache: &cache,
        tc: None,
    })
    .unwrap();
    let mut refy = vec![0f32; x.len()];
    for (a, b) in x
        .as_chunks::<FRAME>()
        .0
        .iter()
        .zip(refy.chunks_exact_mut(FRAME))
    {
        m.hop(a, b).unwrap();
    }
    drop(m);
    let snr = |a: &[f32], b: &[f32]| {
        let (e, s) = a.iter().zip(b).fold((0f64, 0f64), |(e, s), (x, y)| {
            (e + ((x - y) as f64).powi(2), s + (*y as f64).powi(2))
        });
        10.0 * (s / e).log10()
    };
    eprintln!("offline: NPU vs f32 model {:.1} dB", snr(&refy, &f32y));
    let mut t = Threaded::new(Config {
        model: path,
        npu_cache: cache,
        engine: Engine::Npu,
        enabled: true,
        strength: 1.0,
    });
    let t0 = Instant::now();
    while t.status().active() != Active::Npu {
        assert!(
            t0.elapsed() < Duration::from_secs(20),
            "NPU did not start: {:?} {}",
            t.status().active(),
            t.status().error()
        );
        let mut o = vec![0f32; 256];
        t.run(&[0f32; 256], &mut o);
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut y = vec![0f32; x.len()];
    let start = Instant::now();
    let late0 = t.status().late_hops();
    let mut pos = 0;
    while pos < x.len() {
        let n = block.min(x.len() - pos);
        let l0 = t.status().late_hops();
        t.run(&x[pos..pos + n], &mut y[pos..pos + n]);
        if t.status().late_hops() != l0 && std::env::var_os("G14D_DEBUG_LATE").is_some() {
            eprintln!(
                "late at {:.3} s (+{})",
                pos as f64 / 48_000.0,
                t.status().late_hops() - l0
            );
        }
        pos += n;
        let due = start + Duration::from_secs_f64(pos as f64 / 48_000.0);
        if let Some(d) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }
    }
    let late = t.status().late_hops() - late0;
    let extra = t.latency() - LATENCY;
    let (mut e, mut s) = (0f64, 0f64);
    for i in extra + 8 * FRAME..x.len() {
        e += ((y[i] - refy[i - extra]) as f64).powi(2);
        s += (refy[i - extra] as f64).powi(2);
    }
    let snr = 10.0 * (s / e).log10();
    eprintln!(
        "NPU via Threaded: late hops {late}, vs the NPU model offline {snr:.1} dB, error '{}'",
        t.status().error()
    );
    assert_eq!(t.status().active(), Active::Npu);
    assert_eq!(late, 0);
    assert!(snr > 60.0, "{snr}");
}

/// With no audio for longer than `NPU_IDLE` the worker releases the NPU (status off); the next audio reopens it.
#[cfg(feature = "npu")]
#[test]
fn npu_released_when_idle_and_reopened() {
    let (Some(path), Some(cache)) = (
        model(),
        std::env::var_os("G14D_NPU_CACHE").map(PathBuf::from),
    ) else {
        eprintln!("skipped: no model file or G14D_NPU_CACHE");
        return;
    };
    let mut t = Threaded::new(Config {
        model: path,
        npu_cache: cache,
        engine: Engine::Auto,
        enabled: true,
        strength: 1.0,
    });
    let mut o = vec![0f32; 512];
    let feed = |t: &mut Threaded, o: &mut Vec<f32>, until: Active| {
        let t0 = Instant::now();
        while t.status().active() != until {
            assert!(
                t0.elapsed() < Duration::from_secs(20),
                "not {until:?}: {:?} {}",
                t.status().active(),
                t.status().error()
            );
            t.run(&[0.01f32; 512], o);
            std::thread::sleep(Duration::from_micros(10_667));
        }
        t0.elapsed()
    };
    feed(&mut t, &mut o, Active::Npu);
    // silence on the audio side: no run() calls
    let t0 = Instant::now();
    while t.status().active() != Active::Off {
        assert!(
            t0.elapsed() < g14d_denoise::rt::NPU_IDLE + Duration::from_secs(2),
            "NPU not released"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    eprintln!("released after {:?} idle", t0.elapsed());
    let reopen = feed(&mut t, &mut o, Active::Npu);
    eprintln!(
        "reopened in {reopen:?}, late hops {}",
        t.status().late_hops()
    );
    assert!(reopen < Duration::from_secs(2), "{reopen:?}");
}

/// The worker parks with no timeout while disabled: enabling (and switching the engine) must wake it, and audio must
/// start being processed again within a few hops.
#[test]
fn setters_wake_the_parked_worker() {
    let Some(path) = model() else {
        eprintln!("skipped: no model file");
        return;
    };
    let mut t = Threaded::new(Config {
        model: path,
        npu_cache: PathBuf::from("/nonexistent"),
        engine: Engine::Cpu,
        enabled: false,
        strength: 1.0,
    });
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(t.status().active(), Active::Off);
    let wait_for = |t: &mut Threaded, want: Active| {
        let t0 = Instant::now();
        let mut o = vec![0f32; 480];
        while t.status().active() != want {
            assert!(t0.elapsed() < Duration::from_secs(5), "worker not woken");
            t.run(&[0f32; 480], &mut o);
            std::thread::sleep(Duration::from_millis(10));
        }
        t0.elapsed()
    };
    t.status().set_enabled(true);
    let on = wait_for(&mut t, Active::Cpu);
    // engine switch while running restarts the engine on the next hop
    t.status().set_engine(Engine::Auto);
    let sw = wait_for(&mut t, Active::Cpu);
    t.status().set_enabled(false);
    let off = wait_for(&mut t, Active::Off);
    eprintln!("enabled → running {on:?}, engine switch {sw:?}, disabled → off {off:?}");
}

/// A failed open (bad model path) is not retried on every hop while audio flows: only a setting change retries it.
#[test]
fn failed_open_not_retried_per_hop() {
    let mut t = Threaded::new(Config {
        model: PathBuf::from("/nonexistent/model.onnx"),
        npu_cache: PathBuf::from("/nonexistent"),
        engine: Engine::Auto,
        enabled: true,
        strength: 1.0,
    });
    let x = vec![0.01f32; 1024];
    let mut y = vec![0f32; 1024];
    let start = Instant::now();
    let mut k = 0u64;
    while start.elapsed() < Duration::from_secs(2) {
        t.run(&x, &mut y);
        k += 1;
        let due = start + Duration::from_secs_f64(k as f64 * 1024.0 / 48_000.0);
        if let Some(d) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }
    }
    let n = t.status().open_attempts();
    eprintln!(
        "open attempts over 2 s of hops: {n}, active {:?}",
        t.status().active()
    );
    assert_eq!(t.status().active(), Active::Failed);
    assert!(n <= 3, "{n}");
    // output is the delayed input meanwhile
    assert!(y.iter().any(|v| *v != 0.0));
    // a setting change retries once
    t.status().set_engine(Engine::Cpu);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(t.status().open_attempts(), n + 1);
}

/// Hops that come back late are played at the level the model left, not as a burst of the noise it removes.
#[test]
fn late_hops_stay_quiet() {
    let Some(path) = model() else {
        eprintln!("skipped: no model file");
        return;
    };
    let mut t = Threaded::new(Config {
        model: path,
        npu_cache: PathBuf::from("/nonexistent"),
        engine: Engine::Cpu,
        enabled: true,
        strength: 1.0,
    });
    let mut r = 0x1234_5678u32;
    let mut noise = || -> [f32; FRAME] {
        std::array::from_fn(|_| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            0.1 * (r as f32 / u32::MAX as f32 - 0.5)
        })
    };
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    let mut o = [0f32; FRAME];
    for _ in 0..300 {
        t.run(&noise(), &mut o);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(t.status().active(), Active::Cpu);
    // 8 hops at once: the worker cannot have the last ones back
    let (late0, mut out) = (t.status().late_hops(), Vec::new());
    for _ in 0..8 {
        t.run(&noise(), &mut o);
        out.extend_from_slice(&o);
    }
    let late = t.status().late_hops() - late0;
    let (out, input) = (rms(&out), rms(&noise()));
    eprintln!("late hops {late}, level {out:.5} (input {input:.5})");
    assert!(late >= 3, "{late}");
    assert!(out < 0.5 * input, "late hops let the noise through");
}
