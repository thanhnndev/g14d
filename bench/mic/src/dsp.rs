//! Streaming building blocks for the 16 kHz models: a 48k↔16k FIR resampler pair and real FFTs.
//! Everything here is allocation-free after construction.
use crate::metrics::fft;
use std::f64::consts::PI;

pub const TAPS: usize = 97; // linear phase: delay (TAPS-1)/2 = 48 samples at 48 kHz per stage

fn lowpass() -> Vec<f32> {
    // Cutoff 7.6 kHz at 48 kHz (passband to ~7 kHz for 16 kHz models), Kaiser β = 8.
    let fc = 7600.0 / 24000.0;
    let i0 = |v: f64| {
        let (mut s, mut t) = (1.0, 1.0);
        for k in 1..30 {
            t *= (v / 2.0) / k as f64;
            s += t * t;
        }
        s
    };
    let m = (TAPS - 1) as f64 / 2.0;
    let h: Vec<f64> = (0..TAPS)
        .map(|k| {
            let d = k as f64 - m;
            let s = if d == 0.0 {
                1.0
            } else {
                (PI * fc * d).sin() / (PI * fc * d)
            };
            fc * s * i0(8.0 * (1.0 - (d / m).powi(2)).max(0.0).sqrt()) / i0(8.0)
        })
        .collect();
    let g: f64 = h.iter().sum();
    h.iter().map(|v| (v / g) as f32).collect()
}

/// 48 kHz → 16 kHz, 480 in → 160 out per call.
pub struct Down3 {
    h: Vec<f32>,
    hist: Vec<f32>,
}
impl Down3 {
    pub fn new() -> Self {
        Down3 {
            h: lowpass(),
            hist: vec![0.0; TAPS - 1 + 480],
        }
    }
    pub fn process(&mut self, inp: &[f32], out: &mut [f32]) {
        self.hist[TAPS - 1..].copy_from_slice(inp);
        for (j, o) in out.iter_mut().enumerate() {
            let n = TAPS - 1 + 3 * j;
            *o = (0..TAPS).map(|k| self.h[k] * self.hist[n - k]).sum();
        }
        self.hist.copy_within(480.., 0);
    }
    pub fn reset(&mut self) {
        self.hist.fill(0.0);
    }
}

/// 16 kHz → 48 kHz, 160 in → 480 out per call (zero-stuffing + the same low-pass, gain 3).
pub struct Up3 {
    h: Vec<f32>,
    hist: Vec<f32>,
}
impl Up3 {
    pub fn new() -> Self {
        Up3 {
            h: lowpass(),
            hist: vec![0.0; TAPS - 1 + 480],
        }
    }
    pub fn process(&mut self, inp: &[f32], out: &mut [f32]) {
        let z = &mut self.hist[TAPS - 1..];
        z.fill(0.0);
        for (j, v) in inp.iter().enumerate() {
            z[3 * j] = 3.0 * v;
        }
        for (i, o) in out.iter_mut().enumerate() {
            let n = TAPS - 1 + i;
            *o = (0..TAPS).map(|k| self.h[k] * self.hist[n - k]).sum();
        }
        self.hist.copy_within(480.., 0);
    }
    pub fn reset(&mut self) {
        self.hist.fill(0.0);
    }
}

/// Real FFT of `x` (len n, power of two) into the first n/2+1 bins of (re, im). Scratch len n.
pub fn rfft(x: &[f32], re: &mut [f64], im: &mut [f64]) {
    for (r, v) in re.iter_mut().zip(x) {
        *r = *v as f64;
    }
    im.fill(0.0);
    fft(re, im);
}

/// Inverse of `rfft` (numpy/torch convention, 1/n), from bins 0..=n/2 already in re/im[..=n/2].
/// Overwrites the upper half with the conjugate mirror. Result in `out`.
pub fn irfft(re: &mut [f64], im: &mut [f64], out: &mut [f32]) {
    let n = re.len();
    im[0] = 0.0;
    im[n / 2] = 0.0;
    for k in 1..n / 2 {
        re[n - k] = re[k];
        im[n - k] = -im[k];
    }
    // ifft(x) = conj(fft(conj(x))) / n
    for v in im.iter_mut() {
        *v = -*v;
    }
    fft(re, im);
    for (o, r) in out.iter_mut().zip(re.iter()) {
        *o = (*r / n as f64) as f32;
    }
}

pub fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
