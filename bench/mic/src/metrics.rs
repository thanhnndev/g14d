//! Reference-based quality metrics, written here because no Python/numpy stack is installed.
//! SI-SDR (Le Roux et al. 2019) and STOI (Taal et al. 2011). The STOI port follows the
//! reference algorithm (and pystoi's layout) but has not yet been cross-checked against
//! pystoi: see docs/mic-benchmark.md.
#![allow(clippy::needless_range_loop)]
use std::f64::consts::PI;

/// Scale-invariant SDR in dB. Inputs must be time-aligned and the same length.
pub fn si_sdr(reference: &[f32], estimate: &[f32]) -> f64 {
    let n = reference.len().min(estimate.len());
    let mr = reference[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let me = estimate[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let (mut dot, mut rr) = (0.0, 0.0);
    for i in 0..n {
        let r = reference[i] as f64 - mr;
        dot += r * (estimate[i] as f64 - me);
        rr += r * r;
    }
    let a = dot / (rr + 1e-12);
    let (mut t, mut e) = (0.0, 0.0);
    for i in 0..n {
        let tv = a * (reference[i] as f64 - mr);
        let ev = estimate[i] as f64 - me - tv;
        t += tv * tv;
        e += ev * ev;
    }
    10.0 * (t / (e + 1e-12)).log10()
}

/// Band-limited rational resampler (Kaiser-windowed sinc, evaluated directly).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let r = to as f64 / from as f64;
    let fc = r.min(1.0) * 0.94; // cutoff as a fraction of the input Nyquist
    let hw = 24.0 / fc; // half width in input samples
    let beta = 8.6;
    let i0 = |v: f64| {
        let (mut s, mut t) = (1.0, 1.0);
        for k in 1..30 {
            t *= (v / 2.0) / k as f64;
            s += t * t;
        }
        s
    };
    let i0b = i0(beta);
    let tap = |d: f64| -> f64 {
        let u = d / hw;
        if u.abs() >= 1.0 {
            return 0.0;
        }
        let s = if d.abs() < 1e-12 { 1.0 } else { (PI * fc * d).sin() / (PI * fc * d) };
        fc * s * i0(beta * (1.0 - u * u).sqrt()) / i0b
    };
    let n_out = (x.len() as f64 * r).floor() as usize;
    let mut y = Vec::with_capacity(n_out);
    // Output n sits at input time t = n * down / up: integer part i, phase (n * down) % up. The taps of each
    // phase are computed once (same formula as per sample).
    let g = {
        let (mut a, mut b) = (from as u64, to as u64);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (up, down) = (to as u64 / g, from as u64 / g);
    let kw = hw.ceil() as i64 + 1;
    let table: Vec<Vec<f64>> = (0..up)
        .map(|p| {
            let frac = p as f64 / up as f64;
            (-kw..=kw).map(|j| tap(frac - j as f64)).collect()
        })
        .collect();
    for n in 0..n_out as u64 {
        let (i, p) = ((n * down / up) as i64, (n * down % up) as usize);
        let row = &table[p];
        let mut acc = 0.0;
        for (jj, c) in row.iter().enumerate() {
            let k = i + jj as i64 - kw;
            if k >= 0 && (k as usize) < x.len() && *c != 0.0 {
                acc += x[k as usize] as f64 * c;
            }
        }
        y.push(acc as f32);
    }
    y
}

/// In-place iterative radix-2 FFT on (re, im).
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        for s in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (s + k, s + k + len / 2);
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

const FS: u32 = 10_000;
const FL: usize = 256;
const NFFT: usize = 512;
const NB: usize = 15;
const N_SEG: usize = 30;
const BETA_DB: f64 = -15.0;
const DYN: f64 = 40.0;

fn hann() -> Vec<f64> {
    // np.hanning(FL + 2)[1:-1]
    (1..=FL)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (FL + 1) as f64).cos())
        .collect()
}

fn remove_silent(x: &[f64], y: &[f64], w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let hop = FL / 2;
    let starts: Vec<usize> = (0..x.len().saturating_sub(FL)).step_by(hop).collect();
    let en: Vec<f64> = starts
        .iter()
        .map(|&s| {
            20.0 * ((0..FL)
                .map(|i| (x[s + i] * w[i]).powi(2))
                .sum::<f64>()
                .sqrt()
                + 1e-12)
                .log10()
        })
        .collect();
    let mx = en.iter().cloned().fold(f64::MIN, f64::max);
    let keep: Vec<usize> = starts
        .iter()
        .zip(&en)
        .filter(|(_, e)| **e > mx - DYN)
        .map(|(s, _)| *s)
        .collect();
    let n = (keep.len().saturating_sub(1)) * hop + FL;
    let (mut xo, mut yo) = (vec![0.0; n], vec![0.0; n]);
    for (k, &s) in keep.iter().enumerate() {
        for i in 0..FL {
            xo[k * hop + i] += x[s + i] * w[i];
            yo[k * hop + i] += y[s + i] * w[i];
        }
    }
    (xo, yo)
}

fn third_oct(x: &[f64], w: &[f64], obm: &[(usize, usize)]) -> Vec<[f64; NB]> {
    let hop = FL / 2;
    let mut out = Vec::new();
    let (mut re, mut im) = (vec![0.0; NFFT], vec![0.0; NFFT]);
    let mut s = 0;
    while s + FL <= x.len() {
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..FL {
            re[i] = x[s + i] * w[i];
        }
        fft(&mut re, &mut im);
        let mut b = [0.0; NB];
        for (k, &(lo, hi)) in obm.iter().enumerate() {
            b[k] = (lo..hi)
                .map(|j| re[j] * re[j] + im[j] * im[j])
                .sum::<f64>()
                .sqrt();
        }
        out.push(b);
        s += hop;
    }
    out
}

fn bands() -> Vec<(usize, usize)> {
    let f: Vec<f64> = (0..=NFFT / 2)
        .map(|i| i as f64 * FS as f64 / NFFT as f64)
        .collect();
    let near = |v: f64| {
        (0..f.len())
            .min_by(|&a, &b| (f[a] - v).abs().partial_cmp(&(f[b] - v).abs()).unwrap())
            .unwrap()
    };
    (0..NB)
        .map(|k| {
            let k = k as f64;
            (
                near(150.0 * 2f64.powf((2.0 * k - 1.0) / 6.0)),
                near(150.0 * 2f64.powf((2.0 * k + 1.0) / 6.0)),
            )
        })
        .collect()
}

/// Short-time objective intelligibility, 0..1. `rate` is the rate of both inputs.
pub fn stoi(clean: &[f32], processed: &[f32], rate: u32) -> Option<f64> {
    let n = clean.len().min(processed.len());
    let x: Vec<f64> = resample(&clean[..n], rate, FS)
        .iter()
        .map(|&v| v as f64)
        .collect();
    let y: Vec<f64> = resample(&processed[..n], rate, FS)
        .iter()
        .map(|&v| v as f64)
        .collect();
    let w = hann();
    let (x, y) = remove_silent(&x, &y, &w);
    let obm = bands();
    let (xt, yt) = (third_oct(&x, &w, &obm), third_oct(&y, &w, &obm));
    if xt.len() < N_SEG {
        return None;
    }
    let c = 10f64.powf(-BETA_DB / 20.0);
    let mut acc = 0.0;
    let mut cnt = 0usize;
    for m in N_SEG..=xt.len() {
        for b in 0..NB {
            let xs: Vec<f64> = (m - N_SEG..m).map(|j| xt[j][b]).collect();
            let ys: Vec<f64> = (m - N_SEG..m).map(|j| yt[j][b]).collect();
            let nx = xs.iter().map(|v| v * v).sum::<f64>().sqrt();
            let ny = ys.iter().map(|v| v * v).sum::<f64>().sqrt();
            let a = nx / (ny + 1e-12);
            let yp: Vec<f64> = ys
                .iter()
                .zip(&xs)
                .map(|(yv, xv)| (yv * a).min(xv * (1.0 + c)))
                .collect();
            let mxs = xs.iter().sum::<f64>() / N_SEG as f64;
            let mys = yp.iter().sum::<f64>() / N_SEG as f64;
            let (mut d, mut sx, mut sy) = (0.0, 0.0, 0.0);
            for j in 0..N_SEG {
                let (u, v) = (xs[j] - mxs, yp[j] - mys);
                d += u * v;
                sx += u * u;
                sy += v * v;
            }
            acc += d / (sx.sqrt() * sy.sqrt() + 1e-12);
            cnt += 1;
        }
    }
    Some(acc / cnt as f64)
}

/// Lag (in samples, 0..=max_lag) that maximises normalised cross-correlation of `y` against `x`,
/// and the correlation value there.
pub fn best_lag(x: &[f32], y: &[f32], max_lag: usize) -> (usize, f64) {
    let n = x.len().min(y.len()) - max_lag;
    let ex: f64 = x[..n].iter().map(|&v| (v as f64).powi(2)).sum();
    let mut best = (0, f64::MIN);
    for lag in 0..=max_lag {
        let (mut d, mut ey) = (0.0, 0.0);
        for i in 0..n {
            let yv = y[i + lag] as f64;
            d += x[i] as f64 * yv;
            ey += yv * yv;
        }
        let r = d / ((ex * ey).sqrt() + 1e-12);
        if r > best.1 {
            best = (lag, r);
        }
    }
    best
}

pub fn rms_db(x: &[f32]) -> f64 {
    let e = x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64;
    10.0 * (e + 1e-20).log10()
}
