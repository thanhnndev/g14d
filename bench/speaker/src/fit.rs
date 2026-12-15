//! Fit the leveler (static curve, timing, detector) of one preset to the Windows run of the test program.
//!
//! The objective uses fast time-domain features, the same blocks as `analyze`: the 1 kHz gain of each level sweep
//! (output / input RMS over the 20 ms around the instant the sweep passes 1 kHz), the broadband gain of each steady
//! pink-noise block, the level steps (low, high, and the tail after the step down), and the speech blocks. The linear
//! part (EQ, widener) is run once; each evaluation runs only the leveler model and the limiter.

use crate::sim::{self, Bq};
use g14d_core::leveler::detector_bands;
use g14d_core::leveler::{LevelerParams, smoothing_coeff};
use g14d_dsp::limiter::Limiter;
use serde_json::Value;

const FS: f64 = 48_000.0;
const LEVELS: [i32; 10] = [-60, -50, -40, -30, -24, -18, -12, -6, -3, -1];
/// The frequencies of `analyze`'s `level_gain`.
const SWEEP_F: [f64; 6] = [50.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0];
/// Feature groups: sweeps, settles, steps, speech, correlated pink, tones.
const GROUPS: [(usize, usize); 6] = [(0, 60), (60, 70), (70, 76), (76, 79), (79, 83), (83, 89)];
const FRAME: usize = 16;

/// Leveler model being fitted.
#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub g: [f64; 6],
    pub att: f64,
    pub rel: f64,
    /// Band-loudness summation exponent of the detector (1 = plain power).
    pub alpha: f64,
    /// Detector release in seconds (0 = follows the level at once).
    pub drel: f64,
    /// Gain moves at `att` / `rel` while within `thr` dB of the target; further away it moves at the fast times.
    pub thr: f64,
    pub fatt: f64,
    pub frel: f64,
    /// Detector weight of each octave band in dB (31.5 Hz .. 16 kHz).
    pub w: [f64; 10],
}

pub struct Setup {
    l: Vec<f32>,
    r: Vec<f32>,
    /// Plain power and octave-band powers per frame, 10 ms smoothing.
    pow: Vec<f64>,
    bands: Vec<[f32; 10]>,
    cal: Vec<f64>,
    ceiling: f32,
    prog_l: std::sync::Arc<Vec<f32>>,
    prog_r: std::sync::Arc<Vec<f32>>,
    segs: Vec<Value>,
    target: Vec<f64>,
    /// Added to the sweep features: `analyze`'s value minus this module's, both on the shipped chain.
    offset: Vec<f64>,
    pub names: Vec<String>,
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

fn db(x: f64) -> f64 {
    20.0 * (x + 1e-12).log10()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

impl Setup {
    pub fn new(preset: &str, prog: &[f32], segs: Vec<Value>, win: &Value) -> Self {
        let pl = std::sync::Arc::new(prog.iter().step_by(2).copied().collect::<Vec<f32>>());
        let pr = std::sync::Arc::new(
            prog.iter()
                .skip(1)
                .step_by(2)
                .copied()
                .collect::<Vec<f32>>(),
        );
        Self::with_program(preset, prog, pl, pr, segs, win, None)
    }

    pub fn with_program(
        preset: &str,
        prog: &[f32],
        prog_l: std::sync::Arc<Vec<f32>>,
        prog_r: std::sync::Arc<Vec<f32>>,
        segs: Vec<Value>,
        win: &Value,
        base: Option<&Value>,
    ) -> Self {
        let (l, r, chain) = sim::linear(preset, prog);
        let c = smoothing_coeff(g14d_dsp::leveler::DETECTOR_S, FS as f32) as f64;
        let ks = detector_bands(FS);
        let mut bl: Vec<Bq> = ks
            .iter()
            .map(|&k| Bq {
                k,
                z1: 0.0,
                z2: 0.0,
            })
            .collect();
        let mut br = bl.clone();
        let (mut p, mut pb) = (1e-14, [1e-14f64; 10]);
        let (mut pow, mut bands) = (Vec::new(), Vec::new());
        for i in 0..l.len() {
            let (a, b) = (l[i] as f64, r[i] as f64);
            p += c * (0.5 * (a * a + b * b) - p);
            for k in 0..10 {
                let (ya, yb) = (bl[k].run(a), br[k].run(b));
                pb[k] += c * (0.5 * (ya * ya + yb * yb) - pb[k]);
            }
            if i % FRAME == 0 {
                pow.push(p);
                bands.push(pb.map(|v| v as f32));
            }
        }
        let cal = ks
            .iter()
            .map(|k| 10f64.powf(k.magnitude_db(1000.0, FS) / 10.0))
            .collect();
        let mut s = Self {
            l,
            r,
            pow,
            bands,
            cal,
            ceiling: chain.limiter_ceiling_dbfs,
            prog_l,
            prog_r,
            segs,
            target: vec![],
            offset: vec![],
            names: vec![],
        };
        let (t, n) = s.windows_features(win);
        s.target = t;
        s.names = n;
        s.offset = vec![0.0; s.target.len()];
        if let Some(b) = base {
            let (lb, _) = s.windows_features(b);
            let (ol, or) = s.render(&Self::chain_model(preset));
            let own = s.features(&ol, &or, 72);
            for i in 0..60 {
                s.offset[i] = lb[i] - own[i];
            }
        }
        s
    }

    pub fn chain_model(preset: &str) -> Model {
        let ch = g14d_core::preset::SpeakerPreset::from_id(preset)
            .unwrap()
            .chain_or_flat();
        let lv = ch.leveler;
        Model {
            g: lv.gain_db.map(|v| v as f64),
            att: lv.attack_s as f64,
            rel: lv.release_s as f64,
            alpha: 1.0,
            drel: 0.0,
            thr: 100.0,
            fatt: 0.05,
            frel: 0.5,
            w: [0.0; 10],
        }
    }

    /// Run the leveler model and the limiter; returns the two output channels.
    pub fn render(&self, m: &Model) -> (Vec<f32>, Vec<f32>) {
        let prm = LevelerParams::plain(m.g.map(|v| v as f32), m.att as f32, m.rel as f32);
        let a = m.alpha.clamp(0.05, 5.0);
        let wl: Vec<f64> = m.w.iter().map(|v| 10f64.powf(v / 10.0)).collect();
        let cal_db = 10.0 / a
            * self
                .cal
                .iter()
                .zip(&wl)
                .map(|(g, w): (&f64, &f64)| (g * w).powf(a))
                .sum::<f64>()
                .log10();
        let plain = (a - 1.0).abs() < 1e-9 && m.w.iter().all(|v| *v == 0.0);
        let (ac, rc) = (
            smoothing_coeff(m.att as f32, FS as f32) as f64,
            smoothing_coeff(m.rel as f32, FS as f32) as f64,
        );
        let (fac, frc) = (
            smoothing_coeff(m.fatt as f32, FS as f32) as f64,
            smoothing_coeff(m.frel as f32, FS as f32) as f64,
        );
        let dc = if m.drel > 0.0 {
            1.0 - (-(FRAME as f64) / (m.drel * FS)).exp()
        } else {
            1.0
        };
        let (mut l, mut r) = (self.l.clone(), self.r.clone());
        let (mut env, mut gain) = (-100.0f64, 0.0f64);
        for (f, (&p, pb)) in self.pow.iter().zip(&self.bands).enumerate() {
            let level = if plain {
                10.0 * (2.0 * p + 1e-12).log10()
            } else {
                10.0 / a
                    * pb.iter()
                        .zip(&wl)
                        .map(|(v, w)| (*v as f64 * w + 1e-14).powf(a))
                        .sum::<f64>()
                        .log10()
                    - cal_db
                    + 3.0103
            };
            env = if level >= env {
                level
            } else {
                env + dc * (level - env)
            };
            let target = prm.gain_at(env as f32) as f64;
            for i in f * FRAME..((f + 1) * FRAME).min(l.len()) {
                let d = target - gain;
                let k = match (d < 0.0, d.abs() > m.thr) {
                    (true, false) => ac,
                    (true, true) => fac,
                    (false, false) => rc,
                    (false, true) => frc,
                };
                gain += k * d;
                let g = 10f64.powf(gain / 20.0) as f32;
                l[i] *= g;
                r[i] *= g;
            }
        }
        let mut lim = Limiter::new(FS as f32);
        for (a, b) in l.chunks_mut(2048).zip(r.chunks_mut(2048)) {
            lim.process(self.ceiling, 1.0, a, b);
        }
        (l, r)
    }

    /// Features of an output (latency `lat` samples), in the order of `names`.
    fn features(&self, ol: &[f32], or: &[f32], lat: usize) -> Vec<f64> {
        let mut v = Vec::new();
        let seg = |name: &str| self.segs.iter().find(|s| s["name"] == name).unwrap();
        let st = |s: &Value| s["start"].as_u64().unwrap() as usize;
        let ln = |s: &Value| s["len"].as_u64().unwrap() as usize;
        for f in SWEEP_F {
            for lv in LEVELS {
                let s = seg(&format!("lvl_{lv}"));
                let t = 3.0 * (f / 20.0).ln() / (1000f64).ln();
                let c = st(s) + (t * FS) as usize;
                let h = (FS * 4.0 / f).max(480.0) as usize;
                v.push(db(
                    rms(&ol[c - h + lat..c + h + lat]) / rms(&self.prog_l[c - h..c + h])
                ));
            }
        }
        for lv in [-60, -50, -40, -30, -24, -18, -12, -6, -3, -1] {
            let s = seg(&format!("settle_{lv}"));
            let (a, b) = (st(s) + 38400, st(s) + ln(s));
            v.push(db(rms(&ol[a + lat..b + lat]) / rms(&self.prog_l[a..b])));
        }
        for name in ["step_40_16", "step_30_20"] {
            let s = seg(name);
            let n = 480;
            let k = ln(s) / n;
            let g: Vec<f64> = (0..k)
                .map(|j| {
                    let a = st(s) + j * n;
                    let e = |x: &[f32], y: &[f32], o: usize| {
                        10.0 * ((x[a + o..a + o + n]
                            .iter()
                            .zip(&y[a + o..a + o + n])
                            .map(|(p, q)| ((p + q) as f64).powi(2))
                            .sum::<f64>()
                            / n as f64)
                            + 1e-20)
                            .log10()
                    };
                    e(ol, or, lat) - e(&self.prog_l, &self.prog_r, 0)
                })
                .collect();
            let gs: Vec<f64> = (0..k)
                .map(|i| {
                    (i.saturating_sub(2)..(i + 3).min(k))
                        .map(|j| g[j])
                        .sum::<f64>()
                        / 5.0
                })
                .collect();
            let pick = |a: f64, b: f64| {
                let mut x: Vec<f64> = (0..k)
                    .filter(|&i| i as f64 * 0.01 > a && (i as f64 * 0.01) < b)
                    .map(|i| gs[i])
                    .collect();
                median(&mut x)
            };
            v.push(pick(1.5, 3.0));
            v.push(pick(5.0, 6.0));
            v.push(pick(8.0, 11.0));
        }
        let sp = |name: &str| {
            let s = seg(name);
            let (a, b) = (st(s), st(s) + ln(s));
            let sum = |x: &[f32], y: &[f32], o: usize| {
                x[a + o..b + o]
                    .iter()
                    .zip(&y[a + o..b + o])
                    .map(|(p, q)| p + q)
                    .collect::<Vec<f32>>()
            };
            db(rms(&sum(ol, or, lat)) / rms(&sum(&self.prog_l, &self.prog_r, 0)))
        };
        let (so, ssn, sb, bo) = (
            sp("speech_only"),
            sp("ssn"),
            sp("speech_bed"),
            sp("bed_only"),
        );
        v.extend([so, ssn, sb - bo]);
        // long broadband blocks (4 s pink at −20 dBFS RMS): left-channel gain, as `analyze` (L_gain_db)
        for name in ["corr_+1.0", "corr_+0.5", "corr_+0.0", "corr_-1.0"] {
            let s = seg(name);
            let (a, b) = (st(s), st(s) + ln(s));
            v.push(db(rms(&ol[a + lat..b + lat]) / rms(&self.prog_l[a..b])));
        }
        // loud low tones (−12 dBFS, 1.5 s), fundamental level as `analyze` (RMS of 0.3 s .. end − 0.1 s)
        for f in [35, 50, 70, 100, 150, 220] {
            let s = seg(&format!("tone_{f}"));
            let (a, b) = (st(s) + 14400, st(s) + ln(s) - 4800);
            v.push(db(rms(&ol[a + lat..b + lat])) - (-12.0 - 3.0103));
        }
        v
    }

    fn windows_features(&self, w: &Value) -> (Vec<f64>, Vec<String>) {
        let (mut v, mut n) = (Vec::new(), Vec::new());
        for (k, f) in SWEEP_F.iter().enumerate() {
            for lv in LEVELS {
                v.push(w["level_gain"][lv.to_string()][k].as_f64().unwrap());
                n.push(format!("sweep{f}@{lv}"));
            }
        }
        for lv in LEVELS {
            let s = &w["settle"][format!("settle_{lv}")];
            v.push(s["out_db"].as_f64().unwrap() - s["in_db"].as_f64().unwrap());
            n.push(format!("settle{lv}"));
        }
        for name in ["step_40_16", "step_30_20"] {
            let s = &w["steps"][name];
            v.push(s["gain_lo_db"].as_f64().unwrap());
            v.push(s["gain_hi_db"].as_f64().unwrap());
            let c: Vec<f64> = s["gain_curve"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap_or(f64::NAN))
                .collect();
            let mut tail: Vec<f64> = c
                .iter()
                .enumerate()
                .filter(|(i, _)| *i as f64 * 0.05 > 8.0 && (*i as f64 * 0.05) < 11.0)
                .map(|(_, x)| *x)
                .collect();
            v.push(median(&mut tail));
            n.extend([
                format!("{name}.lo"),
                format!("{name}.hi"),
                format!("{name}.tail"),
            ]);
        }
        let sg = |k: &str| w["speech"][k]["gain_db"].as_f64().unwrap();
        v.extend([
            sg("speech_only"),
            sg("ssn"),
            sg("speech_bed") - sg("bed_only"),
        ]);
        n.extend(["speech".into(), "ssn".into(), "duck".into()]);
        for name in ["corr_+1.0", "corr_+0.5", "corr_+0.0", "corr_-1.0"] {
            v.push(w["corr"][name]["L_gain_db"].as_f64().unwrap());
            n.push(name.into());
        }
        for f in [35, 50, 70, 100, 150, 220] {
            v.push(
                w["tones"][format!("tone_{f}")]["fund_gain_db"]
                    .as_f64()
                    .unwrap(),
            );
            n.push(format!("tone{f}"));
        }
        (v, n)
    }

    /// Linux − Windows per feature, for a model.
    pub fn diffs(&self, m: &Model) -> Vec<f64> {
        let (l, r) = self.render(m);
        let f = self.features(&l, &r, 72);
        let mut d: Vec<f64> = f
            .iter()
            .zip(&self.offset)
            .zip(&self.target)
            .map(|((a, o), b)| a + o - b)
            .collect();
        // anti-phase pink is the widener's business (Windows folds it to in-phase), not the leveler's
        d[GROUPS[4].0 + 3] = 0.0;
        d
    }
}

/// Per-group RMS: sweeps, settles, steps, speech.
pub fn summary(d: &[f64]) -> String {
    let r = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    format!(
        "sweep1k {:.2}  sweep10k {:.2}  sweeps {:.2}  settle {:.2}  steps {:.2}  speech {:.2}  corr {:.2}  tones {:.2}",
        r(&d[30..40]),
        r(&d[50..60]),
        r(&d[0..60]),
        r(&d[60..70]),
        r(&d[70..76]),
        r(&d[76..79]),
        r(&d[79..83]),
        r(&d[83..89])
    )
}

/// Mean over the feature groups of each group's mean square, so the 60 sweep points weigh as one group.
///
/// The 1 kHz sweep row (what the measured curve was built from) counts as a group of its own on top.
pub fn cost(d: &[f64]) -> f64 {
    let ms = |a: usize, b: usize| d[a..b].iter().map(|v| v * v).sum::<f64>() / (b - a) as f64;
    (GROUPS.iter().map(|&(a, b)| ms(a, b)).sum::<f64>() + ms(30, 40)) / (GROUPS.len() + 1) as f64
}

/// Ranges the fit may use. The fast attack stays short so a loud onset after a quiet passage is pulled down within
/// a tenth of a second (the limiter is not a leveler); the slow times stay within what a listener tolerates.
pub struct Bounds {
    pub att: (f64, f64),
    pub rel: (f64, f64),
    pub alpha: (f64, f64),
    pub drel: (f64, f64),
    pub thr: (f64, f64),
    pub fatt: (f64, f64),
    pub frel: (f64, f64),
}

pub const BOUNDS: Bounds = Bounds {
    att: (0.05, 3.0),
    rel: (0.1, 10.0),
    alpha: (0.4, 2.0),
    drel: (0.0, 5.0),
    thr: (2.0, 15.0),
    fatt: (0.005, 0.1),
    frel: (0.05, 2.0),
};

fn get(m: &Model, i: usize) -> f64 {
    match i {
        0..=5 => m.g[i],
        6 => m.att.ln(),
        7 => m.rel.ln(),
        8 => m.alpha.ln(),
        9 => m.drel,
        10 => m.thr,
        11 => m.fatt.ln(),
        12 => m.frel.ln(),
        _ => m.w[i - 13],
    }
}

fn set(m: &mut Model, i: usize, v: f64) {
    match i {
        0..=5 => m.g[i] = v,
        6 => m.att = v.exp().clamp(BOUNDS.att.0, BOUNDS.att.1),
        7 => m.rel = v.exp().clamp(BOUNDS.rel.0, BOUNDS.rel.1),
        8 => m.alpha = v.exp().clamp(BOUNDS.alpha.0, BOUNDS.alpha.1),
        9 => m.drel = v.clamp(BOUNDS.drel.0, BOUNDS.drel.1),
        10 => m.thr = v.clamp(BOUNDS.thr.0, BOUNDS.thr.1),
        11 => m.fatt = v.exp().clamp(BOUNDS.fatt.0, BOUNDS.fatt.1),
        12 => m.frel = v.exp().clamp(BOUNDS.frel.0, BOUNDS.frel.1),
        _ => m.w[i - 13] = v.clamp(-20.0, 10.0),
    }
}

pub const NPAR: usize = 23;

const STEP0: [f64; NPAR] = [
    2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.7, 0.7, 0.4, 1.0, 3.0, 0.7, 0.7, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0,
];

/// Joint fit: timing and detector (parameters 6..12) shared by every preset, a static curve per preset.
/// Alternates a few curve passes per preset (in parallel) with one pass over the shared parameters.
pub fn optimise_all(setups: &[Setup], mut ms: Vec<Model>, rounds: usize) -> Vec<Model> {
    let total = |ms: &[Model]| -> f64 {
        std::thread::scope(|sc| {
            let h: Vec<_> = setups
                .iter()
                .zip(ms)
                .map(|(s, m)| sc.spawn(move || cost(&s.diffs(m))))
                .collect();
            h.into_iter().map(|h| h.join().unwrap()).sum::<f64>() / setups.len() as f64
        })
    };
    let mut gstep: Vec<f64> = STEP0[6..].to_vec();
    let mut best = total(&ms);
    eprintln!("start {best:.3}");
    for round in 0..rounds {
        // curves, each preset on its own thread
        ms = std::thread::scope(|sc| {
            let h: Vec<_> = setups
                .iter()
                .zip(ms.clone())
                .map(|(s, m)| {
                    sc.spawn(move || {
                        let mut free = [false; NPAR];
                        free[..6].fill(true);
                        free[13..].fill(true);
                        optimise_quiet(s, m, free, 120)
                    })
                })
                .collect();
            h.into_iter().map(|h| h.join().unwrap()).collect()
        });
        best = total(&ms);
        // shared parameters
        for (j, i) in (6..13).enumerate() {
            for dir in [1.0, -1.0] {
                let mut t = ms.clone();
                let v = get(&t[0], i) + dir * gstep[j];
                t.iter_mut().for_each(|m| set(m, i, v));
                let c = total(&t);
                if c < best {
                    best = c;
                    ms = t;
                    break;
                }
                if dir < 0.0 {
                    gstep[j] *= 0.6;
                }
            }
        }
        let m = &ms[0];
        eprintln!(
            "round {round}: cost {best:.3}  att {:.3} rel {:.3} alpha {:.3} drel {:.3} thr {:.2} fatt {:.3} frel {:.3}",
            m.att, m.rel, m.alpha, m.drel, m.thr, m.fatt, m.frel
        );
    }
    ms
}

fn optimise_quiet(s: &Setup, mut m: Model, free: [bool; NPAR], evals: usize) -> Model {
    let mut step = STEP0;
    let mut best = cost(&s.diffs(&m));
    let mut n = 0;
    while n < evals && step.iter().zip(free).any(|(s, f)| f && *s > 0.05) {
        let mut improved = false;
        for i in (0..NPAR).filter(|&i| free[i]) {
            for dir in [1.0, -1.0] {
                let mut t = m;
                set(&mut t, i, get(&m, i) + dir * step[i]);
                let c = cost(&s.diffs(&t));
                n += 1;
                if c < best {
                    best = c;
                    m = t;
                    improved = true;
                    break;
                }
            }
        }
        if !improved {
            step.iter_mut().for_each(|v| *v *= 0.5);
        }
    }
    m
}

/// Coordinate descent over the model. `free` masks which parameters move (g0..g5, att, rel, alpha, drel, thr, fatt,
/// frel, w0..w9).
pub fn optimise(s: &Setup, m: Model, free: [bool; NPAR], evals: usize) -> Model {
    let m = optimise_quiet(s, m, free, evals);
    eprintln!("cost {:.3}", cost(&s.diffs(&m)));
    m
}
