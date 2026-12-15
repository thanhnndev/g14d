//! Replay of the Windows speaker test program (`program2`) through the Linux chain.
//!
//! ```text
//! g14d-bench-speaker gen     <program2.json> <speech.f32> <out.raw>
//! g14d-bench-speaker analyze <program2.json> <program.raw> <rec.raw> <label> <features.json>
//! g14d-bench-speaker compare <linux.json> <windows.json>
//! g14d-bench-speaker lag     <rec4.raw> [channels]
//! g14d-bench-speaker noise   <seconds> <out.raw>
//! g14d-bench-speaker sim     <preset> <in.raw> <out.raw>      (offline chain, see sim.rs)
//! ```
//!
//! `gen` rebuilds the program from the segment list the Windows run used (same blocks, same start samples, same
//! levels; the noise realisation and the speech recording differ, so only statistics are comparable).
//! `speech.f32` is mono float at 48 kHz (any speech recording, as on Windows).
//! `analyze` is a port of `dolby-capture/analyze2.py`: it writes `features.json` in the same format, so the Linux
//! recording and the Windows loopback compare key for key. `compare` prints the per-feature differences as Markdown.
//! `lag` reads a 4-channel recording (processed L R, direct L R) and prints the chain's added latency.
//! Raw files are interleaved f32 little-endian at 48 kHz.

mod fit;
mod sim;

use rustfft::{FftPlanner, num_complex::Complex};
use serde_json::{Value, json};
use std::f64::consts::PI;
use std::{env, fs, process};

const FS: f64 = 48000.0;
const FSU: usize = 48000;
const OCT3: [f64; 29] = [
    25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0,
    630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0,
    10000.0, 12500.0, 16000.0,
];

type C = Complex<f64>;

fn db(x: f64) -> f64 {
    10f64.powf(x / 20.0)
}

fn freqs() -> Vec<f64> {
    (0..300)
        .map(|i| 20.0 * 1000f64.powf(i as f64 / 299.0))
        .collect()
}

// ---------------------------------------------------------------- FFT helpers

struct Fft(FftPlanner<f64>);

impl Fft {
    fn forward(&mut self, x: &[f64], n: usize) -> Vec<C> {
        let mut b: Vec<C> = (0..n)
            .map(|i| C::new(*x.get(i).unwrap_or(&0.0), 0.0))
            .collect();
        self.0.plan_fft_forward(n).process(&mut b);
        b
    }
    fn inverse(&mut self, mut b: Vec<C>) -> Vec<f64> {
        let n = b.len();
        self.0.plan_fft_inverse(n).process(&mut b);
        b.iter().map(|c| c.re / n as f64).collect()
    }
    fn convolve(&mut self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let len = a.len() + b.len() - 1;
        let n = len.next_power_of_two();
        let (fa, fb) = (self.forward(a, n), self.forward(b, n));
        let mut y = self.inverse(fa.iter().zip(&fb).map(|(x, y)| x * y).collect());
        y.truncate(len);
        y
    }
}

// ---------------------------------------------------------------- signals

/// xoshiro256** with Box–Muller: deterministic Gaussian noise without a rand crate.
struct Rng([u64; 4], Option<f64>);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut s = [0u64; 4];
        for v in &mut s {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            *v = x ^ (x >> 31);
        }
        Rng(s, None)
    }
    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        if let Some(v) = self.1.take() {
            return v;
        }
        let (u, v) = (self.uniform(), self.uniform());
        let r = (-2.0 * u.ln()).sqrt();
        self.1 = Some(r * (2.0 * PI * v).sin());
        r * (2.0 * PI * v).cos()
    }
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

fn rms_db(x: &[f64]) -> f64 {
    20.0 * (rms(x) + 1e-12).log10()
}

/// Pink noise, RMS 1, nothing below 15 Hz (as `gen_program.pink`).
fn pink(fft: &mut Fft, rng: &mut Rng, n: usize) -> Vec<f64> {
    let g: Vec<f64> = (0..n).map(|_| rng.gauss()).collect();
    let mut x = fft.forward(&g, n);
    for (k, v) in x.iter_mut().enumerate() {
        let f = k.min(n - k) as f64 * FS / n as f64;
        *v = if f < 15.0 {
            C::new(0.0, 0.0)
        } else {
            *v / f.sqrt()
        };
    }
    let y = fft.inverse(x);
    let r = rms(&y);
    y.iter().map(|v| v / r).collect()
}

fn sweep(t_len: f64) -> Vec<f64> {
    let (f1, f2) = (20.0f64, 20000.0f64);
    let n = (t_len * FS) as usize;
    let r = (f2 / f1).ln();
    let mut s: Vec<f64> = (0..n)
        .map(|i| (2.0 * PI * f1 * t_len / r * ((i as f64 / FS * r / t_len).exp() - 1.0)).sin())
        .collect();
    let nf = (0.05 * FS) as usize;
    for i in 0..nf {
        let a = PI / 2.0 * i as f64 / (nf - 1) as f64;
        s[i] *= a.sin().powi(2);
        s[n - nf + i] *= a.cos().powi(2);
    }
    s
}

fn fade(x: &mut [f64]) {
    let n = (0.02 * FS) as usize;
    let len = x.len();
    for i in 0..n {
        let w = (PI / 2.0 * i as f64 / (n - 1) as f64).sin().powi(2);
        x[i] *= w;
        x[len - 1 - i] *= w;
    }
}

fn read_f32(path: &str) -> Vec<f64> {
    let b = fs::read(path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c) as f64)
        .collect()
}

fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    process::exit(1)
}

fn segments(path: &str) -> Vec<Value> {
    let v: Value = serde_json::from_str(
        &fs::read_to_string(path).unwrap_or_else(|e| die(&format!("{path}: {e}"))),
    )
    .unwrap_or_else(|e| die(&format!("{path}: {e}")));
    v["segments"].as_array().cloned().unwrap_or_default()
}

fn us(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

fn generate(prog_json: &str, speech_path: &str, out: &str) {
    let segs = segments(prog_json);
    let total = segs
        .iter()
        .map(|s| us(&s["start"]) + us(&s["len"]))
        .max()
        .unwrap()
        + FSU;
    let mut l = vec![0.0; total];
    let mut r = vec![0.0; total];
    let mut fft = Fft(FftPlanner::new());
    let mut rng = Rng::new(20261211);
    let put = |l: &mut [f64], r: &mut [f64], s: &Value, a: &[f64], b: &[f64]| {
        let (st, len) = (us(&s["start"]), us(&s["len"]));
        assert_eq!(a.len(), len, "{}", s["name"]);
        l[st..st + len].copy_from_slice(a);
        r[st..st + len].copy_from_slice(b);
    };

    // speech: trim, voiced RMS = 1, cut to the Windows block length
    let speech_len = segs
        .iter()
        .find(|s| s["type"] == "speech")
        .map(|s| us(&s["len"]))
        .unwrap();
    let sp = read_f32(speech_path);
    let first = sp.iter().position(|v| v.abs() > 1e-4).unwrap_or(0);
    let last = sp
        .iter()
        .rposition(|v| v.abs() > 1e-4)
        .unwrap_or(sp.len() - 1);
    let mut sp = sp[first..=last].to_vec();
    if sp.len() < speech_len {
        die(&format!(
            "speech is {} samples, need {speech_len}",
            sp.len()
        ));
    }
    sp.truncate(speech_len);
    let peak = sp.iter().fold(0f64, |m, v| m.max(v.abs()));
    let voiced: Vec<f64> = sp
        .iter()
        .copied()
        .filter(|v| v.abs() > 0.01 * peak)
        .collect();
    let k = rms(&voiced);
    sp.iter_mut().for_each(|v| *v /= k);
    let bed = pink(&mut fft, &mut rng, speech_len);
    let ssn = {
        let s = fft.forward(&sp, speech_len);
        let n = speech_len;
        let mut x = vec![C::new(0.0, 0.0); n];
        for kk in 0..=n / 2 {
            let ph = 2.0 * PI * rng.uniform();
            x[kk] = C::from_polar(s[kk].norm(), ph);
            if kk > 0 && kk < n - kk {
                x[n - kk] = x[kk].conj();
            }
        }
        let y = fft.inverse(x);
        let r = rms(&y);
        y.iter().map(|v| v / r).collect::<Vec<_>>()
    };

    for s in &segs {
        let name = s["name"].as_str().unwrap();
        let len = us(&s["len"]);
        match s["type"].as_str().unwrap() {
            "sweep" => {
                let lv = db(s["level_db"].as_f64().unwrap());
                let sw: Vec<f64> = sweep(s["T"].as_f64().unwrap())
                    .iter()
                    .map(|v| v * lv)
                    .collect();
                let z = vec![0.0; len];
                let (a, b) = match name {
                    "ref_left" => (&sw, &z),
                    "ref_right" => (&z, &sw),
                    _ => (&sw, &sw),
                };
                put(&mut l, &mut r, s, a, b);
            }
            "settle" => {
                let lvl: i32 = name.trim_start_matches("settle_").parse().unwrap();
                let lvl = lvl as f64;
                let nz = pink(&mut fft, &mut rng, len);
                let pk = nz.iter().fold(0f64, |m, v| m.max(v.abs()));
                let g = db(lvl - 3.0).min(db(lvl.min(-1.0)) / pk);
                let mut x: Vec<f64> = nz.iter().map(|v| v * g).collect();
                fade(&mut x);
                put(&mut l, &mut r, s, &x, &x);
            }
            "step" => {
                let (lo, hi) = (
                    db(s["lo_db"].as_f64().unwrap()),
                    db(s["hi_db"].as_f64().unwrap()),
                );
                let nz = pink(&mut fft, &mut rng, len);
                let mut x: Vec<f64> = nz
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        v * if (3 * FSU..6 * FSU).contains(&i) {
                            hi
                        } else {
                            lo
                        }
                    })
                    .collect();
                fade(&mut x);
                put(&mut l, &mut r, s, &x, &x);
            }
            "speech" => {
                let mut x: Vec<f64> = match name {
                    "speech_only" => sp.iter().map(|v| v * db(-20.0)).collect(),
                    "speech_bed" => sp
                        .iter()
                        .zip(&bed)
                        .map(|(a, b)| a * db(-20.0) + b * db(-30.0))
                        .collect(),
                    "bed_only" => bed.iter().map(|v| v * db(-30.0)).collect(),
                    _ => ssn.iter().map(|v| v * db(-23.0)).collect(),
                };
                fade(&mut x);
                put(&mut l, &mut r, s, &x, &x);
            }
            "corr" => {
                let rho = s["rho"].as_f64().unwrap();
                let a = pink(&mut fft, &mut rng, len);
                let b = pink(&mut fft, &mut rng, len);
                let mut xl: Vec<f64> = a.iter().map(|v| v * db(-20.0)).collect();
                let mut xr: Vec<f64> = a
                    .iter()
                    .zip(&b)
                    .map(|(a, b)| (rho * a + (1.0 - rho * rho).max(0.0).sqrt() * b) * db(-20.0))
                    .collect();
                fade(&mut xl);
                fade(&mut xr);
                put(&mut l, &mut r, s, &xl, &xr);
            }
            "tone" => {
                let f = s["freq"].as_f64().unwrap();
                let mut x: Vec<f64> = (0..len)
                    .map(|i| (2.0 * PI * f * i as f64 / FS).sin() * db(-12.0))
                    .collect();
                fade(&mut x);
                put(&mut l, &mut r, s, &x, &x);
            }
            t => die(&format!("unknown segment type {t}")),
        }
    }
    let peak = l.iter().chain(&r).fold(0f64, |m, v| m.max(v.abs()));
    let mut b = Vec::with_capacity(total * 8);
    for i in 0..total {
        b.extend_from_slice(&(l[i] as f32).to_le_bytes());
        b.extend_from_slice(&(r[i] as f32).to_le_bytes());
    }
    fs::write(out, b).unwrap_or_else(|e| die(&format!("{out}: {e}")));
    eprintln!(
        "program: {:.1} s, {} blocks, peak {:.1} dBFS",
        total as f64 / FS,
        segs.len(),
        20.0 * peak.log10()
    );
}

// ---------------------------------------------------------------- analysis (port of analyze2.py)

fn inv_sweep(t_len: f64, level_db: f64) -> (Vec<f64>, usize) {
    let s = sweep(t_len);
    let n = s.len();
    let r = (20000f64 / 20.0).ln();
    let inv: Vec<f64> = (0..n)
        .map(|i| s[n - 1 - i] * (-(i as f64) / FS * r / t_len).exp())
        .collect();
    // |H| of s * inv at bin 21845 of 2^20 (1 kHz), as the Python does with a 2^20 FFT
    let w = 2.0 * PI * ((1000.0 / FS * (1 << 20) as f64) as usize) as f64 / (1 << 20) as f64;
    let dtft = |x: &[f64]| {
        x.iter()
            .enumerate()
            .map(|(i, v)| C::from_polar(*v, -w * i as f64))
            .sum::<C>()
            .norm()
    };
    let h = dtft(&s) * dtft(&inv);
    let k = db(-level_db) / h;
    (inv.iter().map(|v| v * k).collect(), n)
}

fn smooth_db(fft: &mut Fft, ir: &[f64], fr: &[f64]) -> Vec<f64> {
    let n = 1usize << 18;
    let x = fft.forward(ir, n);
    let mut cum = vec![0.0; n / 2 + 2];
    for k in 0..=n / 2 {
        cum[k + 1] = cum[k] + x[k].norm_sqr();
    }
    fr.iter()
        .map(|fc| {
            let lo = (fc * 2f64.powf(-1.0 / 24.0) * n as f64 / FS).ceil() as usize;
            let hi = ((fc * 2f64.powf(1.0 / 24.0) * n as f64 / FS).floor() as usize).min(n / 2);
            if hi < lo {
                return f64::NAN;
            }
            let m = (cum[hi + 1] - cum[lo]) / (hi + 1 - lo) as f64;
            20.0 * (m.sqrt() + 1e-12).log10()
        })
        .collect()
}

fn band_rms_db(fft: &mut Fft, x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let s = fft.forward(x, n);
    OCT3.iter()
        .map(|fc| {
            let mut sum = 0.0;
            for (k, v) in s.iter().enumerate().take(n / 2 + 1) {
                let f = k as f64 * FS / n as f64;
                if f >= fc / 2f64.powf(1.0 / 6.0) && f < fc * 2f64.powf(1.0 / 6.0) {
                    sum += v.norm_sqr();
                }
            }
            10.0 * (sum / (n as f64).powi(2) * 2.0 + 1e-20).log10()
        })
        .collect()
}

fn env_db(x: &[f64]) -> Vec<f64> {
    let n = (0.01 * FS) as usize;
    x.chunks_exact(n)
        .map(|c| 10.0 * (c.iter().map(|v| v * v).sum::<f64>() / n as f64 + 1e-20).log10())
        .collect()
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

fn time_to(c: &[f64], t: &[f64]) -> (f64, f64) {
    let a = median(&c[..5]);
    let b = median(&c[c.len() - 20..]);
    if (b - a).abs() < 0.5 {
        return (0.0, b - a);
    }
    let target = a + 0.9 * (b - a);
    let sg = (b - a).signum();
    let i = c.iter().position(|v| (v - target) * sg >= 0.0);
    (i.map(|i| t[i]).unwrap_or(f64::NAN), b - a)
}

fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn analyze(prog_json: &str, prog_raw: &str, rec_raw: &str, label: &str, out: &str) {
    let segs = segments(prog_json);
    let p = read_f32(prog_raw);
    let rc = read_f32(rec_raw);
    let (pl, pr): (Vec<f64>, Vec<f64>) = (
        p.iter().step_by(2).copied().collect(),
        p.iter().skip(1).step_by(2).copied().collect(),
    );
    let (rl, rr): (Vec<f64>, Vec<f64>) = (
        rc.iter().step_by(2).copied().collect(),
        rc.iter().skip(1).step_by(2).copied().collect(),
    );
    let mut fft = Fft(FftPlanner::new());
    let fr = freqs();

    // latency from ref_both
    let rb = segs.iter().find(|s| s["name"] == "ref_both").unwrap();
    let (rbs, rbl) = (us(&rb["start"]), us(&rb["len"]));
    let na = (rbs + rbl + 3 * FSU).min(rl.len());
    let a: Vec<f64> = (0..na).map(|i| rl[i] + rr[i]).collect();
    let b: Vec<f64> = (rbs..rbs + rbl).rev().map(|i| pl[i] + pr[i]).collect();
    let c = fft.convolve(&a, &b);
    let imax = c
        .iter()
        .enumerate()
        .fold(
            (0, 0.0),
            |m, (i, v)| if v.abs() > m.1 { (i, v.abs()) } else { m },
        )
        .0;
    let lag = imax as i64 - (rbl as i64 - 1) - rbs as i64;
    eprintln!("{label}: lag {lag} samples");
    let lag = lag.max(0) as usize;

    let rec = |s: &Value, pad: usize| -> (Vec<f64>, Vec<f64>) {
        let st = us(&s["start"]) + lag;
        let e = (st + us(&s["len"]) + pad).min(rl.len());
        (rl[st..e].to_vec(), rr[st..e].to_vec())
    };
    let prg = |s: &Value| -> (Vec<f64>, Vec<f64>) {
        let st = us(&s["start"]);
        let e = st + us(&s["len"]);
        (pl[st..e].to_vec(), pr[st..e].to_vec())
    };
    let sum = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x + y).collect::<Vec<_>>();

    // sweeps
    let mut tf = serde_json::Map::new();
    let mut tfv = std::collections::HashMap::new();
    for s in segs.iter().filter(|s| s["type"] == "sweep") {
        let (inv, n) = inv_sweep(s["T"].as_f64().unwrap(), s["level_db"].as_f64().unwrap());
        let (yl, yr) = rec(s, FSU / 2);
        for (y, ch) in [(&yl, "L"), (&yr, "R")] {
            let full = fft.convolve(y, &inv);
            let ir = &full[n - 1 - 2048..(n - 1 + (0.45 * FS) as usize).min(full.len())];
            let curve = smooth_db(&mut fft, ir, &fr);
            let key = format!("{}>{ch}", s["name"].as_str().unwrap());
            tf.insert(key.clone(), json!(curve));
            tfv.insert(key, curve);
        }
    }
    let mut levels: Vec<i64> = segs
        .iter()
        .filter_map(|s| {
            s["name"]
                .as_str()
                .unwrap()
                .strip_prefix("lvl_")
                .map(|v| v.parse().unwrap())
        })
        .collect();
    levels.sort();
    let fi: Vec<usize> = [50.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
        .iter()
        .map(|f: &f64| {
            (0..fr.len())
                .min_by(|&a, &b| (fr[a] - f).abs().partial_cmp(&(fr[b] - f).abs()).unwrap())
                .unwrap()
        })
        .collect();
    let mut level_gain = serde_json::Map::new();
    for lv in &levels {
        let c = &tfv[&format!("lvl_{lv}>L")];
        level_gain.insert(
            lv.to_string(),
            json!(fi.iter().map(|&i| c[i]).collect::<Vec<_>>()),
        );
    }

    // settle
    let mut settle = serde_json::Map::new();
    let skip = (0.8 * FS) as usize;
    for s in segs.iter().filter(|s| s["type"] == "settle") {
        let x = prg(s).0[skip..].to_vec();
        let y = rec(s, 0).0[skip..].to_vec();
        settle.insert(
            s["name"].as_str().unwrap().into(),
            json!({"in_db": rms_db(&x), "out_db": rms_db(&y),
                   "band_gain": sub(&band_rms_db(&mut fft, &y), &band_rms_db(&mut fft, &x))}),
        );
    }

    // steps
    let mut steps = serde_json::Map::new();
    for s in segs.iter().filter(|s| s["type"] == "step") {
        let (xl, xr) = prg(s);
        let (yl, yr) = rec(s, 0);
        let g = sub(&env_db(&sum(&yl, &yr)), &env_db(&sum(&xl, &xr)));
        let t: Vec<f64> = (0..g.len()).map(|i| i as f64 * 0.01).collect();
        let gs: Vec<f64> = (0..g.len())
            .map(|i| {
                (i as i64 - 2..=i as i64 + 2)
                    .filter(|&j| j >= 0 && (j as usize) < g.len())
                    .map(|j| g[j as usize])
                    .sum::<f64>()
                    / 5.0
            })
            .collect();
        let (tu, td) = (s["t_up"].as_f64().unwrap(), s["t_down"].as_f64().unwrap());
        let pick = |f: &dyn Fn(f64) -> bool| -> (Vec<f64>, Vec<f64>) {
            t.iter()
                .zip(&gs)
                .filter(|(t, _)| f(**t))
                .map(|(t, g)| (*t, *g))
                .unzip()
        };
        let (tup, gup) = pick(&|x| x >= tu && x < td);
        let (tdn, gdn) = pick(&|x| x >= td);
        let (ta, da) = time_to(&gup, &tup.iter().map(|v| v - tu).collect::<Vec<_>>());
        let (trl, dr) = time_to(&gdn, &tdn.iter().map(|v| v - td).collect::<Vec<_>>());
        let lo = median(&pick(&|x| x > 1.5 && x < tu).1);
        let hi = median(&pick(&|x| x > td - 1.0 && x < td).1);
        steps.insert(
            s["name"].as_str().unwrap().into(),
            json!({"attack_s": ta, "attack_delta_db": da, "release_s": trl, "release_delta_db": dr,
                   "gain_lo_db": lo, "gain_hi_db": hi,
                   "gain_curve": gs.iter().step_by(5).map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>()}),
        );
    }

    // speech
    let mut sp = serde_json::Map::new();
    let mut spb = std::collections::HashMap::new();
    for s in segs.iter().filter(|s| s["type"] == "speech") {
        let (xl, xr) = prg(s);
        let (yl, yr) = rec(s, 0);
        let (x, y) = (sum(&xl, &xr), sum(&yl, &yr));
        let bg = sub(&band_rms_db(&mut fft, &y), &band_rms_db(&mut fft, &x));
        spb.insert(s["name"].as_str().unwrap().to_string(), bg.clone());
        sp.insert(
            s["name"].as_str().unwrap().into(),
            json!({"gain_db": rms_db(&y) - rms_db(&x), "band_gain": bg}),
        );
    }
    if let (Some(a), Some(b)) = (spb.get("speech_only"), spb.get("ssn")) {
        sp.insert("dialog_effect".into(), json!(sub(a, b)));
    }

    // correlation
    let mut co = serde_json::Map::new();
    for s in segs.iter().filter(|s| s["type"] == "corr") {
        let (xl, xr) = prg(s);
        let (yl, yr) = rec(s, 0);
        let half = |a: &[f64], b: &[f64], sg: f64| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x + sg * y) / 2.0)
                .collect::<Vec<_>>()
        };
        let (mi, si, mo, so) = (
            half(&xl, &xr, 1.0),
            half(&xl, &xr, -1.0),
            half(&yl, &yr, 1.0),
            half(&yl, &yr, -1.0),
        );
        let n = yl.len() as f64;
        let (ml, mr) = (yl.iter().sum::<f64>() / n, yr.iter().sum::<f64>() / n);
        let cov: f64 = yl.iter().zip(&yr).map(|(a, b)| (a - ml) * (b - mr)).sum();
        let vl: f64 = yl.iter().map(|a| (a - ml).powi(2)).sum();
        let vr: f64 = yr.iter().map(|b| (b - mr).powi(2)).sum();
        let side = if s["rho"].as_f64().unwrap() < 1.0 {
            json!(sub(
                &band_rms_db(&mut fft, &so),
                &band_rms_db(&mut fft, &si)
            ))
        } else {
            Value::Null
        };
        co.insert(
            s["name"].as_str().unwrap().into(),
            json!({"rho_out": cov / (vl * vr).sqrt(),
                   "mid_gain": sub(&band_rms_db(&mut fft, &mo), &band_rms_db(&mut fft, &mi)),
                   "side_gain": side, "L_gain_db": rms_db(&yl) - rms_db(&xl)}),
        );
    }

    // low tones
    let mut tn = serde_json::Map::new();
    for s in segs.iter().filter(|s| s["type"] == "tone") {
        let yl = rec(s, 0).0;
        let y = &yl[(0.3 * FS) as usize..yl.len() - (0.1 * FS) as usize];
        let n = y.len();
        let w: Vec<f64> = y
            .iter()
            .enumerate()
            .map(|(i, v)| v * (0.5 - 0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos()))
            .collect();
        let spec = fft.forward(&w, n);
        let amp = |f: f64| -> f64 {
            let m = (0..=n / 2)
                .filter(|&k| {
                    let fk = k as f64 * FS / n as f64;
                    fk > f * 0.97 && fk < f * 1.03
                })
                .map(|k| spec[k].norm())
                .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v))));
            m.map_or(-200.0, |v| 20.0 * (v + 1e-12).log10())
        };
        let f = s["freq"].as_f64().unwrap();
        let a1 = amp(f);
        let h: Vec<f64> = [2.0, 3.0, 4.0, 5.0]
            .iter()
            .map(|k| amp(k * f) - a1)
            .collect();
        tn.insert(
            s["name"].as_str().unwrap().into(),
            json!({"fund_gain_db": rms_db(y) - (s["level_db"].as_f64().unwrap() - 3.01),
                   "h_rel_db": h}),
        );
    }

    let feat = json!({"label": label, "lag": lag, "freqs": fr, "oct3": OCT3, "tf": tf, "levels": levels,
        "level_gain": level_gain, "settle": settle, "steps": steps, "speech": sp, "corr": co, "tones": tn});
    fs::write(out, serde_json::to_string(&feat).unwrap())
        .unwrap_or_else(|e| die(&format!("{out}: {e}")));
}

// ---------------------------------------------------------------- comparison

fn arr(v: &Value) -> Vec<f64> {
    v.as_array()
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect())
        .unwrap_or_default()
}

fn rms_max(d: &[f64]) -> (f64, f64) {
    let d: Vec<f64> = d.iter().copied().filter(|v| v.is_finite()).collect();
    (rms(&d), d.iter().fold(0f64, |m, v| m.max(v.abs())))
}

fn load(path: &str) -> Value {
    // Python's json writes NaN as a bare token; serde_json does not read it
    let s = fs::read_to_string(path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
    serde_json::from_str(&s.replace("NaN", "null")).unwrap_or_else(|e| die(&format!("{path}: {e}")))
}

fn compare(lin_path: &str, win_path: &str) {
    let (l, w) = (load(lin_path), load(win_path));
    let fr = freqs();
    let oct = OCT3;
    let at = |f: f64| {
        (0..fr.len())
            .min_by(|&a, &b| (fr[a] - f).abs().partial_cmp(&(fr[b] - f).abs()).unwrap())
            .unwrap()
    };
    let oi = |f: f64| oct.iter().position(|v| *v == f).unwrap();
    let fr2 = &fr;
    let band = |lo: f64, hi: f64| {
        (0..fr2.len())
            .filter(|&i| fr2[i] >= lo && fr2[i] <= hi)
            .collect::<Vec<_>>()
    };
    let tfm = |v: &Value, k: &str| {
        let (a, b) = (
            arr(&v["tf"][format!("{k}>L")]),
            arr(&v["tf"][format!("{k}>R")]),
        );
        a.iter()
            .zip(&b)
            .map(|(x, y)| (x + y) / 2.0)
            .collect::<Vec<_>>()
    };
    println!(
        "# {} (Linux) vs {} (Windows)\n",
        l["label"].as_str().unwrap_or("?"),
        w["label"].as_str().unwrap_or("?")
    );

    // EQ
    let (lr, wr) = (tfm(&l, "ref_both"), tfm(&w, "ref_both"));
    let idx = band(50.0, 16000.0);
    let d: Vec<f64> = idx.iter().map(|&i| lr[i] - wr[i]).collect();
    let k1 = at(1000.0);
    let ds: Vec<f64> = idx
        .iter()
        .map(|&i| (lr[i] - lr[k1]) - (wr[i] - wr[k1]))
        .collect();
    let (ar, am) = rms_max(&d);
    let (sr, sm) = rms_max(&ds);
    println!("## EQ (mono sweep −20 dBFS, 50 Hz–16 kHz, 1/12 oct)\n");
    println!(
        "| | RMS | max | 100 Hz | 300 Hz | 1 kHz | 3 kHz | 10 kHz |\n|---|---|---|---|---|---|---|---|"
    );
    let cols = |c: &[f64]| {
        [100.0, 300.0, 1000.0, 3000.0, 10000.0]
            .iter()
            .map(|f| format!("{:+.1}", c[at(*f)]))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    println!("| Windows gain | | | {} |", cols(&wr));
    println!("| Linux gain | | | {} |", cols(&lr));
    println!(
        "| Linux − Windows | {ar:.2} | {am:.2} | {} |",
        cols(&sub(&lr, &wr))
    );
    println!("| shape (re 1 kHz) | {sr:.2} | {sm:.2} | |\n");

    // Level-dependent response
    println!("## Level series (sweep per level, Linux − Windows, dB)\n");
    println!(
        "| Level | 1 kHz gain W / L | Δ 1 kHz | shape RMS / max (100 Hz–10 kHz, re 1 kHz) |\n|---|---|---|---|"
    );
    let idx2 = band(100.0, 10000.0);
    let mut d1 = vec![];
    for lv in l["levels"].as_array().unwrap() {
        let k = format!("lvl_{lv}");
        let (a, b) = (tfm(&l, &k), tfm(&w, &k));
        let dd: Vec<f64> = idx2
            .iter()
            .map(|&i| (a[i] - a[k1]) - (b[i] - b[k1]))
            .collect();
        let (r, m) = rms_max(&dd);
        d1.push(a[k1] - b[k1]);
        println!(
            "| {lv} dBFS | {:+.1} / {:+.1} | {:+.2} | {r:.2} / {m:.2} |",
            b[k1],
            a[k1],
            a[k1] - b[k1]
        );
    }
    let (r, m) = rms_max(&d1);
    println!("\nLeveler + limiter at 1 kHz over all levels: RMS {r:.2}, max {m:.2} dB\n");

    // settle
    println!("## Steady pink noise per level (out − in, broadband RMS, dB)\n");
    println!("| Block | Windows | Linux | Δ |\n|---|---|---|---|");
    let mut ds = vec![];
    for lv in l["levels"].as_array().unwrap() {
        let k = format!("settle_{lv}");
        let g = |v: &Value| {
            v["settle"][&k]["out_db"].as_f64().unwrap() - v["settle"][&k]["in_db"].as_f64().unwrap()
        };
        ds.push(g(&l) - g(&w));
        println!(
            "| {k} | {:+.1} | {:+.1} | {:+.2} |",
            g(&w),
            g(&l),
            g(&l) - g(&w)
        );
    }
    let (r, m) = rms_max(&ds);
    println!("\nRMS {r:.2}, max {m:.2} dB\n");

    // spectrum on steady pink noise against the sweep: shows a signal-adaptive EQ
    println!("## Steady pink noise at −24 dBFS peak, gain per 1/3-octave band (dB)\n");
    let bands = [
        63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12500.0,
    ];
    println!(
        "| | {} | Linux − Windows RMS / max |",
        bands
            .iter()
            .map(|f| format!("{f}"))
            .collect::<Vec<_>>()
            .join(" | ")
    );
    println!("|---|{}---|", "---|".repeat(bands.len()));
    let sb = |v: &Value| arr(&v["settle"]["settle_-24"]["band_gain"]);
    let (pa, pb) = (sb(&l), sb(&w));
    let row = |c: &[f64]| {
        bands
            .iter()
            .map(|f| format!("{:+.1}", c[oi(*f)]))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    let dd: Vec<f64> = bands.iter().map(|f| pa[oi(*f)] - pb[oi(*f)]).collect();
    let (r, m) = rms_max(&dd);
    println!("| Windows, pink noise | {} | |", row(&pb));
    println!("| Linux, pink noise | {} | {r:.2} / {m:.2} |", row(&pa));
    let sw = |v: &Value| arr(&v["tf"]["lvl_-24>L"]);
    let row2 = |c: &[f64]| {
        bands
            .iter()
            .map(|f| format!("{:+.1}", c[at(*f)]))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    println!("| Windows, sweep −24 dBFS | {} | |", row2(&sw(&w)));
    println!("| Linux, sweep −24 dBFS | {} | |\n", row2(&sw(&l)));

    // steps
    println!("## Level steps (pink noise, leveler time constants)\n");
    println!(
        "| Step | gain low W / L | gain high W / L | attack s W / L | release s W / L |\n|---|---|---|---|---|"
    );
    for k in ["step_40_16", "step_30_20"] {
        let g = |v: &Value, f: &str| v["steps"][k][f].as_f64().unwrap_or(f64::NAN);
        println!(
            "| {k} | {:+.1} / {:+.1} | {:+.1} / {:+.1} | {:.2} ({:+.1} dB) / {:.2} ({:+.1} dB) | {:.2} ({:+.1} dB) / {:.2} ({:+.1} dB) |",
            g(&w, "gain_lo_db"),
            g(&l, "gain_lo_db"),
            g(&w, "gain_hi_db"),
            g(&l, "gain_hi_db"),
            g(&w, "attack_s"),
            g(&w, "attack_delta_db"),
            g(&l, "attack_s"),
            g(&l, "attack_delta_db"),
            g(&w, "release_s"),
            g(&w, "release_delta_db"),
            g(&l, "release_s"),
            g(&l, "release_delta_db")
        );
    }

    // speech / dialog
    println!("\n## Dialog enhancer (speech − speech-shaped noise, dB)\n");
    println!(
        "| | 250 Hz | 500 Hz | 1 kHz | 2 kHz | 4 kHz | bed ducking |\n|---|---|---|---|---|---|---|"
    );
    for (n, v) in [("Windows", &w), ("Linux", &l)] {
        let de = arr(&v["speech"]["dialog_effect"]);
        let duck = v["speech"]["speech_bed"]["gain_db"].as_f64().unwrap()
            - v["speech"]["bed_only"]["gain_db"].as_f64().unwrap();
        println!(
            "| {n} | {} | {duck:+.1} |",
            [250.0, 500.0, 1000.0, 2000.0, 4000.0]
                .iter()
                .map(|f| format!("{:+.1}", de[oi(*f)]))
                .collect::<Vec<_>>()
                .join(" | ")
        );
    }
    let sg = |v: &Value, k: &str| v["speech"][k]["gain_db"].as_f64().unwrap();
    println!(
        "\nBroadband gain speech_only / ssn: Windows {:+.1} / {:+.1}, Linux {:+.1} / {:+.1} dB\n",
        sg(&w, "speech_only"),
        sg(&w, "ssn"),
        sg(&l, "speech_only"),
        sg(&l, "ssn")
    );

    // virtualizer
    println!("## Virtualizer / widener\n");
    println!(
        "| Input ρ | ρ out W / L | L gain W / L (dB) | side − mid RMS / max vs W (100 Hz–10 kHz, 1/3 oct) |\n|---|---|---|---|"
    );
    for k in ["corr_+1.0", "corr_+0.5", "corr_+0.0", "corr_-1.0"] {
        let g = |v: &Value, f: &str| v["corr"][k][f].as_f64().unwrap_or(f64::NAN);
        let sm = |v: &Value| {
            let (m, s) = (
                arr(&v["corr"][k]["mid_gain"]),
                arr(&v["corr"][k]["side_gain"]),
            );
            if s.is_empty() { vec![] } else { sub(&s, &m) }
        };
        let (a, b) = (sm(&l), sm(&w));
        let txt = if a.is_empty() || k == "corr_-1.0" {
            "—".to_string()
        } else {
            let dd: Vec<f64> = (0..oct.len())
                .filter(|&i| oct[i] >= 100.0 && oct[i] <= 10000.0)
                .map(|i| a[i] - b[i])
                .collect();
            let (r, m) = rms_max(&dd);
            format!("{r:.2} / {m:.2}")
        };
        println!(
            "| {k} | {:+.2} / {:+.2} | {:+.1} / {:+.1} | {txt} |",
            g(&w, "rho_out"),
            g(&l, "rho_out"),
            g(&w, "L_gain_db"),
            g(&l, "L_gain_db")
        );
    }
    // crosstalk from a left-only sweep
    let ct = |v: &Value| sub(&arr(&v["tf"]["ref_left>R"]), &arr(&v["tf"]["ref_left>L"]));
    let (cl, cw) = (ct(&l), ct(&w));
    println!(
        "\nLeft-only sweep, R − L (crosstalk) at 100 / 300 / 1k / 3k / 10k Hz: Windows {}, Linux {}\n",
        [100.0, 300.0, 1000.0, 3000.0, 10000.0]
            .iter()
            .map(|f| format!("{:+.1}", cw[at(*f)]))
            .collect::<Vec<_>>()
            .join(" / "),
        [100.0, 300.0, 1000.0, 3000.0, 10000.0]
            .iter()
            .map(|f| format!("{:+.1}", cl[at(*f)]))
            .collect::<Vec<_>>()
            .join(" / ")
    );

    // limiter: loudest sweeps and tones
    println!("## Limiter and loud low tones\n");
    println!("| Block | Windows | Linux | Δ |\n|---|---|---|---|");
    for lv in ["-3", "-1"] {
        let g = |v: &Value| arr(&v["level_gain"][lv]);
        let (a, b) = (g(&l), g(&w));
        for (i, f) in ["50", "1k", "10k"].iter().enumerate() {
            let j = [0, 3, 5][i];
            println!(
                "| sweep {lv} dBFS @ {f} | {:+.1} | {:+.1} | {:+.2} |",
                b[j],
                a[j],
                a[j] - b[j]
            );
        }
    }
    for f in [35, 50, 70, 100, 150, 220] {
        let k = format!("tone_{f}");
        let g = |v: &Value| v["tones"][&k]["fund_gain_db"].as_f64().unwrap();
        let h = |v: &Value| arr(&v["tones"][&k]["h_rel_db"])[0];
        println!(
            "| tone {f} Hz −12 dBFS (H2) | {:+.1} ({:.0}) | {:+.1} ({:.0}) | {:+.2} |",
            g(&w),
            h(&w),
            g(&l),
            h(&l),
            g(&l) - g(&w)
        );
    }
    println!();
}

/// 1 s of silence, then independent pink noise per channel at −20 dBFS RMS (latency and CPU runs).
fn noise(secs: f64, out: &str) {
    let mut fft = Fft(FftPlanner::new());
    let mut rng = Rng::new(7);
    let n = (secs * FS) as usize;
    let (mut a, mut b) = (pink(&mut fft, &mut rng, n), pink(&mut fft, &mut rng, n));
    for x in [&mut a, &mut b] {
        x.iter_mut().for_each(|v| *v *= db(-20.0));
        fade(x);
    }
    let mut buf = vec![0u8; FSU * 8];
    for i in 0..n {
        buf.extend_from_slice(&(a[i] as f32).to_le_bytes());
        buf.extend_from_slice(&(b[i] as f32).to_le_bytes());
    }
    fs::write(out, buf).unwrap_or_else(|e| die(&format!("{out}: {e}")));
}

/// Added latency of the chain: 4-channel recording, channels 0/1 processed, 2/3 direct.
fn lag(path: &str, ch: usize) {
    let x = read_f32(path);
    let p: Vec<f64> = x.chunks_exact(ch).map(|f| f[0] + f[1]).collect();
    let d: Vec<f64> = x.chunks_exact(ch).map(|f| f[2] + f[3]).collect();
    let mut fft = Fft(FftPlanner::new());
    let n = (p.len() * 2).next_power_of_two();
    let (fp, fd) = (fft.forward(&p, n), fft.forward(&d, n));
    // impulse response of the chain (processed / direct), regularised where the direct signal has no energy
    let eps = fd.iter().map(|v| v.norm_sqr()).fold(0f64, f64::max) * 1e-6;
    let h = fft.inverse(
        fp.iter()
            .zip(&fd)
            .map(|(a, b)| a * b.conj() / (b.norm_sqr() + eps))
            .collect(),
    );
    let (i, _) = h.iter().enumerate().fold(
        (0, 0.0),
        |m, (i, v)| if v.abs() > m.1 { (i, v.abs()) } else { m },
    );
    let i = if i > n / 2 {
        i as i64 - n as i64
    } else {
        i as i64
    };
    // group delay of the chain at a few frequencies, from the IR around its peak (8192-point window)
    let m = 8192usize;
    let seg: Vec<f64> = (0..m)
        .map(|j| h[((i - 1024 + j as i64).rem_euclid(n as i64)) as usize])
        .collect();
    let hs = fft.forward(&seg, m);
    let gd = |f: f64| {
        let k = (f * m as f64 / FS).round() as usize;
        let mut d = hs[k + 1].arg() - hs[k - 1].arg();
        while d > PI {
            d -= 2.0 * PI;
        }
        while d < -PI {
            d += 2.0 * PI;
        }
        (-d / (2.0 * 2.0 * PI / m as f64) - 1024.0 + i as f64) / FS * 1e3
    };
    println!(
        "ir_peak {i} samples ({:.2} ms); group delay ms @100 Hz {:.2}, @1 kHz {:.2}, @5 kHz {:.2}; direct rms {:.1} dBFS",
        i as f64 / FS * 1e3,
        gd(100.0),
        gd(1000.0),
        gd(5000.0),
        rms_db(&d)
    );
}

fn main() {
    let a: Vec<String> = env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("gen") if a.len() == 5 => generate(&a[2], &a[3], &a[4]),
        Some("analyze") if a.len() == 7 => analyze(&a[2], &a[3], &a[4], &a[5], &a[6]),
        Some("compare") if a.len() == 4 => compare(&a[2], &a[3]),
        Some("sim") if a.len() == 5 => {
            let x: Vec<f32> = read_f32(&a[3]).iter().map(|v| *v as f32).collect();
            let y = sim::run(&a[2], &x);
            fs::write(
                &a[4],
                y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            )
            .unwrap_or_else(|e| die(&format!("{}: {e}", a[4])));
        }
        Some("fit") if a.len() >= 6 => {
            // fit <preset> <program2.json> <program.raw> <windows features.json> [free mask, e.g. 1111111100] [evals]
            let x: Vec<f32> = read_f32(&a[4]).iter().map(|v| *v as f32).collect();
            let w = load(&a[5]);
            let s = fit::Setup::new(&a[2], &x, segments(&a[3]), &w);
            let m0 = fit::Setup::chain_model(&a[2]);
            let d0 = s.diffs(&m0);
            // start from other timing / detector values: G14_INIT="att,rel,alpha,drel,thr,fatt,frel"
            let mut m1 = m0;
            if let Ok(v) = std::env::var("G14_INIT") {
                let p: Vec<f64> = v.split(',').map(|x| x.parse().unwrap()).collect();
                (m1.att, m1.rel, m1.alpha, m1.drel, m1.thr, m1.fatt, m1.frel) =
                    (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
            }
            println!("before {:?}\n  {}", m0, fit::summary(&d0));
            let mask = a.get(6).map(String::as_str).unwrap_or("1111111111111");
            let mut free = [false; fit::NPAR];
            for (i, c) in mask.chars().enumerate().take(fit::NPAR) {
                free[i] = c == '1';
            }
            let m = fit::optimise(&s, m1, free, a.get(7).map_or(600, |v| v.parse().unwrap()));
            let d = s.diffs(&m);
            println!("after  {:?}\n  {}", m, fit::summary(&d));
            for (n, (a, b)) in s.names.iter().zip(d0.iter().zip(&d)) {
                println!("  {n:16} {a:+6.1} -> {b:+6.1}");
            }
        }
        Some("fitall") if a.len() >= 6 => {
            // fitall <program2.json> <program.raw> <data2 dir> <presets.txt: id state per line> [rounds] [init]
            // G14_BASE=<dir>: `analyze` output of the shipped chain per preset (<dir>/base-<id>.json), to calibrate sweeps
            let x: Vec<f32> = read_f32(&a[3]).iter().map(|v| *v as f32).collect();
            let pl = std::sync::Arc::new(x.iter().step_by(2).copied().collect::<Vec<f32>>());
            let pr =
                std::sync::Arc::new(x.iter().skip(1).step_by(2).copied().collect::<Vec<f32>>());
            let pairs: Vec<(String, String)> = fs::read_to_string(&a[5])
                .unwrap()
                .lines()
                .filter_map(|l| {
                    l.split_once(' ')
                        .map(|(p, s)| (p.to_string(), s.trim().to_string()))
                })
                .filter(|(_, s)| s != "-")
                .collect();
            let segs = segments(&a[2]);
            let setups: Vec<fit::Setup> = std::thread::scope(|sc| {
                let h: Vec<_> = pairs
                    .iter()
                    .map(|(p, st)| {
                        let (x, pl, pr, segs) = (&x, pl.clone(), pr.clone(), segs.clone());
                        let w = load(&format!("{}/{st}/features.json", a[4]));
                        let b = std::env::var("G14_BASE")
                            .ok()
                            .map(|d| load(&format!("{d}/base-{p}.json")));
                        sc.spawn(move || {
                            fit::Setup::with_program(p, x, pl, pr, segs, &w, b.as_ref())
                        })
                    })
                    .collect();
                h.into_iter().map(|h| h.join().unwrap()).collect()
            });
            drop(x);
            let m0: Vec<fit::Model> = pairs
                .iter()
                .map(|(p, _)| fit::Setup::chain_model(p))
                .collect();
            let mut m1 = m0.clone();
            let init = a
                .get(7)
                .cloned()
                .unwrap_or("1.0,3.0,0.7,0.5,6,0.03,0.4".into());
            let v: Vec<f64> = init.split(',').map(|x| x.parse().unwrap()).collect();
            for m in &mut m1 {
                (m.att, m.rel, m.alpha, m.drel, m.thr, m.fatt, m.frel) =
                    (v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
            }
            // G14_START=<file>: per-preset start, lines "id att rel alpha drel thr fatt frel g0..g5 w0..w9"
            if let Ok(f) = std::env::var("G14_START") {
                let t = fs::read_to_string(f).unwrap();
                for ((p, _), m) in pairs.iter().zip(&mut m1) {
                    let l = t
                        .lines()
                        .find(|l| l.split(' ').next() == Some(p.as_str()))
                        .unwrap();
                    let v: Vec<f64> = l.split(' ').skip(1).map(|x| x.parse().unwrap()).collect();
                    (m.att, m.rel, m.alpha, m.drel, m.thr, m.fatt, m.frel) =
                        (v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
                    m.g.copy_from_slice(&v[7..13]);
                    m.w.copy_from_slice(&v[13..23]);
                }
            }
            let mut ms =
                fit::optimise_all(&setups, m1, a.get(6).map_or(12, |v| v.parse().unwrap()));
            // G14_PER=<evals>: then every preset on its own, timing and detector included
            if let Some(n) = std::env::var("G14_PER")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
            {
                ms = std::thread::scope(|sc| {
                    let h: Vec<_> = setups
                        .iter()
                        .zip(ms.clone())
                        .map(|(s, m)| sc.spawn(move || fit::optimise(s, m, [true; fit::NPAR], n)))
                        .collect();
                    h.into_iter().map(|h| h.join().unwrap()).collect()
                });
            }
            for (((p, st), s), (b, m)) in pairs.iter().zip(&setups).zip(m0.iter().zip(&ms)) {
                println!(
                    "{p} ({st})\n  before {}\n  after  {}\n  curve {:?}",
                    fit::summary(&s.diffs(b)),
                    fit::summary(&s.diffs(m)),
                    m.g.map(|v| (v * 100.0).round() / 100.0)
                );
            }
            let m = &ms[0];
            for (p, m) in pairs.iter().zip(&ms) {
                println!(
                    "weights {} {:?}",
                    p.0,
                    m.w.map(|v| (v * 10.0).round() / 10.0)
                );
            }
            for (p, m) in pairs.iter().zip(&ms) {
                let v: Vec<String> = [m.att, m.rel, m.alpha, m.drel, m.thr, m.fatt, m.frel]
                    .iter()
                    .chain(&m.g)
                    .chain(&m.w)
                    .map(|x| format!("{x:.4}"))
                    .collect();
                println!("model {} {}", p.0, v.join(" "));
            }
            println!(
                "shared: att {} rel {} alpha {} drel {} thr {} fatt {} frel {}",
                m.att, m.rel, m.alpha, m.drel, m.thr, m.fatt, m.frel
            );
        }
        Some("noise") if a.len() == 4 => noise(a[2].parse().unwrap(), &a[3]),
        Some("lag") if a.len() >= 3 => lag(&a[2], a.get(3).map_or(4, |v| v.parse().unwrap())),
        _ => die(
            "usage: gen <program2.json> <speech.f32> <out.raw> | analyze <program2.json> <program.raw> <rec.raw> <label> <out.json> | compare <linux.json> <windows.json> | lag <rec4.raw> [channels]",
        ),
    }
}
