//! Behaviour tests with synthetic signals: static curve, timing, ceiling, and the LADSPA ABI as a host sees it.

use g14d_core::filter_chain::dsp;
use g14d_core::leveler::LevelerParams;
use g14d_core::measured::{LEVELS_DBFS, find};
use g14d_dsp::ladspa;
use g14d_dsp::leveler::Leveler;
use g14d_dsp::limiter::Limiter;
use std::ffi::CStr;

const FS: f32 = 48_000.0;

fn sine(level_dbfs: f32, freq: f32, secs: f32) -> Vec<f32> {
    let a = 10f32.powf(level_dbfs / 20.0);
    (0..(secs * FS) as usize)
        .map(|n| a * (2.0 * std::f32::consts::PI * freq * n as f32 / FS).sin())
        .collect()
}

fn rms_db(x: &[f32]) -> f32 {
    let p = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64;
    10.0 * p.log10() as f32
}

/// Deterministic noise in [-1, 1).
fn noise(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn leveler_follows_measured_static_curve() {
    for label in ["dynamic", "game_perf", "movie_balanced", "music_balanced"] {
        let p = LevelerParams::from_measured(find(label).unwrap());
        for &level in &LEVELS_DBFS[..5] {
            let mut lev = Leveler::new(FS);
            // Release up to 0.7 s: settle for 8 time constants before measuring the last second.
            let input = sine(level, 1000.0, 7.0);
            let (mut l, mut r) = (input.clone(), input.clone());
            lev.process(&p, &mut l, &mut r);
            let tail = (6.0 * FS) as usize..;
            let gain = rms_db(&l[tail.clone()]) - rms_db(&input[tail]);
            let want = p.gain_at(level);
            assert!(
                (gain - want).abs() < 0.5,
                "{label} at {level} dBFS: gain {gain:.2} dB, curve {want:.2} dB"
            );
        }
    }
}

#[test]
fn leveler_does_not_lift_silence() {
    let p = LevelerParams::from_measured(find("movie_balanced").unwrap());
    let mut lev = Leveler::new(FS);
    let (mut l, mut r) = (vec![0.0f32; 48_000], vec![0.0f32; 48_000]);
    lev.process(&p, &mut l, &mut r);
    assert!(
        lev.gain_db().abs() < 0.01,
        "gain on silence {}",
        lev.gain_db()
    );
    assert!(l.iter().all(|v| *v == 0.0));
}

#[test]
fn leveler_attack_is_faster_than_release() {
    let p = LevelerParams::from_measured(find("game_balanced").unwrap()); // attack 0.06 s, release 0.53 s
    let mut lev = Leveler::new(FS);
    let quiet = sine(-40.0, 1000.0, 2.0);
    let loud = sine(-16.0, 1000.0, 2.0);
    let (mut l, mut r) = (quiet.clone(), quiet.clone());
    lev.process(&p, &mut l, &mut r);
    let g_quiet = lev.gain_db();
    // Time to move 63 % of the way after a step up, then after a step down.
    let settle_time = |lev: &mut Leveler, sig: &[f32], from: f32, to: f32| {
        let target = from + 0.63 * (to - from);
        for (i, chunk) in sig.chunks(48).enumerate() {
            let (mut l, mut r) = (chunk.to_vec(), chunk.to_vec());
            lev.process(&p, &mut l, &mut r);
            if (to < from && lev.gain_db() <= target) || (to > from && lev.gain_db() >= target) {
                return (i + 1) as f32 * 48.0 / FS;
            }
        }
        f32::INFINITY
    };
    let mut probe = Leveler::new(FS);
    let (mut a, mut b) = (loud.clone(), loud.clone());
    probe.process(&p, &mut a, &mut b);
    let g_loud = probe.gain_db();
    let attack = settle_time(&mut lev, &loud, g_quiet, g_loud);
    let release = settle_time(&mut lev, &quiet, g_loud, g_quiet);
    assert!(attack < 0.15, "attack {attack} s");
    assert!(release > 0.3 && release < 1.0, "release {release} s");
    assert!(release > 3.0 * attack);
}

#[test]
fn limiter_never_exceeds_ceiling() {
    for ceiling_db in [-0.3f32, -3.0] {
        let ceiling = 10f32.powf(ceiling_db / 20.0);
        let mut lim = Limiter::new(FS);
        // Noise up to +12 dBFS with sudden bursts.
        let mut l = noise(96_000, 1);
        let mut r = noise(96_000, 2);
        for (i, (a, b)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
            let burst = if (i / 4_000) % 3 == 0 { 4.0 } else { 0.3 };
            *a *= burst;
            *b *= burst;
        }
        lim.process(ceiling_db, 1.0, &mut l, &mut r);
        let peak = l.iter().chain(r.iter()).fold(0f32, |m, v| m.max(v.abs()));
        assert!(
            peak <= ceiling * (1.0 + 1e-5),
            "ceiling {ceiling_db} dB: peak {peak} > {ceiling}"
        );
    }
}

#[test]
fn limiter_is_transparent_below_ceiling_apart_from_latency() {
    let mut lim = Limiter::new(FS);
    let input = sine(-12.0, 440.0, 0.5);
    let (mut l, mut r) = (input.clone(), input.clone());
    lim.process(-0.3, 1.0, &mut l, &mut r);
    let d = lim.latency();
    for i in d..input.len() {
        assert!((l[i] - input[i - d]).abs() < 1e-6, "sample {i}");
    }
}

#[test]
fn limiter_fades_out_and_in_without_steps() {
    // A loud 1 kHz tone; fade out in one block, back in two blocks later. The ramp must be smooth (no sample step much
    // larger than the tone's own) and reach silence within FADE_S.
    use g14d_dsp::limiter::FADE_S;
    let mut lim = Limiter::new(FS);
    let input = sine(-3.0, 1000.0, 0.5);
    let (mut l, mut r) = (input.clone(), input.clone());
    let block = 1024;
    let mut levels = Vec::new();
    for (i, (cl, cr)) in l.chunks_mut(block).zip(r.chunks_mut(block)).enumerate() {
        let level = if (4..8).contains(&i) { 0.0 } else { 1.0 };
        lim.process(-0.3, level, cl, cr);
        levels.push(lim.output_level());
    }
    let own_step = input
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0f32, f32::max);
    let step = l
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0f32, f32::max);
    assert!(
        step <= own_step * 1.05,
        "fade step {step} vs tone {own_step}"
    );
    let fade = (FADE_S * FS) as usize;
    let silent_from = 4 * block + fade + lim.latency() + 1;
    assert!(
        l[silent_from..8 * block].iter().all(|v| v.abs() < 1e-6),
        "not silent after the fade"
    );
    assert_eq!(levels[5], 0.0);
    assert_eq!(*levels.last().unwrap(), 1.0);
}

#[test]
fn ladspa_descriptors_match_generated_presets() {
    let lev = unsafe { &*g14d_dsp::ladspa_descriptor(0) };
    let lim = unsafe { &*g14d_dsp::ladspa_descriptor(1) };
    let steer = unsafe { &*g14d_dsp::ladspa_descriptor(2) };
    assert!(g14d_dsp::ladspa_descriptor(3).is_null());
    let label = |d: &ladspa::Descriptor| {
        unsafe { CStr::from_ptr(d.label) }
            .to_str()
            .unwrap()
            .to_string()
    };
    let names = |d: &ladspa::Descriptor| {
        (0..d.port_count as usize)
            .map(|i| {
                unsafe { CStr::from_ptr(*d.port_names.add(i)) }
                    .to_str()
                    .unwrap()
                    .to_string()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(label(lev), dsp::LEVELER_LABEL);
    assert_eq!(label(lim), dsp::LIMITER_LABEL);
    let lev_names = names(lev);
    for level in LEVELS_DBFS {
        assert!(lev_names.contains(&dsp::leveler_gain_port(level)));
    }
    for p in [
        dsp::IN_L,
        dsp::IN_R,
        dsp::OUT_L,
        dsp::OUT_R,
        dsp::ATTACK,
        dsp::RELEASE,
    ] {
        assert!(lev_names.iter().any(|n| n == p), "leveler port {p}");
    }
    assert!(names(lim).iter().any(|n| n == dsp::CEILING));
    assert!(names(lim).iter().any(|n| n == dsp::OUTPUT_LEVEL));
    // Every control the graph sets exists, in the order the plugin reads them.
    let chain = g14d_core::preset::SpeakerPreset::Dynamic.chain().unwrap();
    let lev_controls: Vec<String> = g14d_core::filter_chain::leveler_controls(&chain.leveler)
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(lev_names[4..], lev_controls[..]);
    assert_eq!(label(steer), dsp::STEER_LABEL);
    let steer_controls: Vec<String> = g14d_core::filter_chain::steer_controls(&chain.steer)
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    let steer_names = names(steer);
    assert_eq!(steer_names[4..6], [dsp::DRY_L, dsp::DRY_R]);
    assert_eq!(steer_names[6..], steer_controls[..]);
}

#[test]
fn steer_folds_anti_phase_and_keeps_panned_sources() {
    use g14d_core::preset::SteerParams;
    use g14d_dsp::steer::Steer;
    let p = SteerParams {
        fold: 1.0,
        fold_db: -4.0,
        keep_panned: 1.0,
        dry_above_hz: 0.0,
    };
    let n = (0.5 * FS) as usize;
    let x = noise(n, 1);
    let y = noise(n, 2);
    let tail = |v: &[f32]| rms_db(&v[n / 2..]);
    // "Widened" stand-in: anything different from the dry signal.
    let widen = |a: &[f32], b: &[f32]| -> (Vec<f32>, Vec<f32>) {
        (
            a.iter().zip(b).map(|(a, b)| 2.0 * a - b).collect(),
            a.iter().zip(b).map(|(a, b)| 2.0 * b - a).collect(),
        )
    };

    // Anti-phase: in phase on both channels, `fold_db` below the input.
    let r: Vec<f32> = x.iter().map(|v| -v).collect();
    let (mut wl, mut wr) = widen(&x, &r);
    Steer::new(FS).process(&p, &x, &r, &mut wl, &mut wr);
    let diff: Vec<f32> = wl.iter().zip(&wr).map(|(a, b)| a - b).collect();
    assert!(tail(&diff) < tail(&wl) - 40.0, "folded output is in phase");
    assert!(
        (tail(&wl) - tail(&x) + 4.0).abs() < 0.5,
        "{} vs {}",
        tail(&wl),
        tail(&x)
    );

    // Left only: the right channel stays silent.
    let z = vec![0.0f32; n];
    let (mut wl, mut wr) = widen(&x, &z);
    Steer::new(FS).process(&p, &x, &z, &mut wl, &mut wr);
    assert!(
        tail(&wr) < tail(&wl) - 60.0,
        "right {} left {}",
        tail(&wr),
        tail(&wl)
    );

    // Uncorrelated, balanced: the widened signal passes untouched.
    let (wl0, wr0) = widen(&x, &y);
    let (mut wl, mut wr) = (wl0.clone(), wr0.clone());
    Steer::new(FS).process(&p, &x, &y, &mut wl, &mut wr);
    // After the detector settles (its first few ms read noise power from a handful of samples).
    let from = (0.1 * FS) as usize;
    let dev = wl[from..]
        .iter()
        .zip(&wl0[from..])
        .chain(wr[from..].iter().zip(&wr0[from..]))
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(dev < 1e-6, "uncorrelated input changed by {dev}");
}

#[test]
fn ladspa_host_round_trip() {
    // Drive the limiter exactly like a host: instantiate, connect, activate, run, cleanup.
    let d = unsafe { &*g14d_dsp::ladspa_descriptor(1) };
    let h = unsafe { (d.instantiate.unwrap())(d, 48_000) };
    assert!(!h.is_null());
    let n = 1024usize;
    let mut in_l = vec![2.0f32; n];
    let mut in_r = vec![-2.0f32; n];
    let (mut out_l, mut out_r) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut ceiling = -1.0f32;
    unsafe {
        (d.connect_port.unwrap())(h, 0, in_l.as_mut_ptr());
        (d.connect_port.unwrap())(h, 1, in_r.as_mut_ptr());
        (d.connect_port.unwrap())(h, 2, out_l.as_mut_ptr());
        (d.connect_port.unwrap())(h, 3, out_r.as_mut_ptr());
        (d.connect_port.unwrap())(h, 4, &mut ceiling);
        (d.activate.unwrap())(h);
        (d.run.unwrap())(h, n as _);
        (d.cleanup.unwrap())(h);
    }
    let c = 10f32.powf(-1.0 / 20.0);
    assert!(
        out_l
            .iter()
            .chain(out_r.iter())
            .all(|v| v.abs() <= c * (1.0 + 1e-5))
    );
    assert!(
        (out_l[n - 1] - c).abs() < 1e-4,
        "settles at the ceiling: {}",
        out_l[n - 1]
    );
}
