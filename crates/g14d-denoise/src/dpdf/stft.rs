//! DPDFNet's STFT: window 960 (Vorbis), hop 480, unscaled rfft, overlap-add with the same window (Vorbis at 50 %
//! overlap sums w² to 1). 960 is not a power of two, so the DFT is Bluestein (chirp-z) on a 2048-point FFT with
//! precomputed twiddles. Allocation-free after `new`.
use std::f64::consts::PI;

pub const N: usize = 960;
pub const HOP: usize = 480;
pub const NB: usize = N / 2 + 1;

/// Radix-2 in-place FFT of size m (a power of two) with a precomputed table.
struct Fft {
    m: usize,
    cos: Vec<f64>,
    sin: Vec<f64>,
    rev: Vec<usize>,
}

impl Fft {
    fn new(m: usize) -> Fft {
        let bits = m.trailing_zeros();
        let rev = (0..m)
            .map(|i| {
                if bits == 0 {
                    0
                } else {
                    i.reverse_bits() >> (usize::BITS - bits)
                }
            })
            .collect();
        let (cos, sin) = (0..m / 2)
            .map(|k| (-2.0 * PI * k as f64 / m as f64).sin_cos())
            .map(|(s, c)| (c, s))
            .unzip();
        Fft { m, cos, sin, rev }
    }
    fn run(&self, re: &mut [f64], im: &mut [f64]) {
        let m = self.m;
        for i in 0..m {
            let j = self.rev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= m {
            let step = m / len;
            for s in (0..m).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = (self.cos[k * step], self.sin[k * step]);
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
}

/// DFT of any length n via Bluestein on a power-of-two FFT.
pub struct Dft {
    n: usize,
    fft: Fft,
    wr: Vec<f64>, // chirp e^{-iπ k²/n}
    wi: Vec<f64>,
    br: Vec<f64>, // FFT of the conjugate chirp
    bi: Vec<f64>,
    ar: Vec<f64>,
    ai: Vec<f64>,
}

impl Dft {
    pub fn new(n: usize) -> Dft {
        let m = (2 * n - 1).next_power_of_two();
        let fft = Fft::new(m);
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        for k in 0..n {
            let a = PI * ((k * k) % (2 * n)) as f64 / n as f64;
            wr[k] = a.cos();
            wi[k] = -a.sin();
        }
        let (mut br, mut bi) = (vec![0.0; m], vec![0.0; m]);
        for k in 0..n {
            br[k] = wr[k];
            bi[k] = -wi[k];
            if k > 0 {
                br[m - k] = wr[k];
                bi[m - k] = -wi[k];
            }
        }
        fft.run(&mut br, &mut bi);
        Dft {
            n,
            fft,
            wr,
            wi,
            br,
            bi,
            ar: vec![0.0; m],
            ai: vec![0.0; m],
        }
    }

    /// In-place complex forward DFT of (re, im), each of length n.
    pub fn forward(&mut self, re: &mut [f64], im: &mut [f64]) {
        let (n, m) = (self.n, self.fft.m);
        self.ar.fill(0.0);
        self.ai.fill(0.0);
        for k in 0..n {
            self.ar[k] = re[k] * self.wr[k] - im[k] * self.wi[k];
            self.ai[k] = re[k] * self.wi[k] + im[k] * self.wr[k];
        }
        self.fft.run(&mut self.ar, &mut self.ai);
        for k in 0..m {
            let (a, b) = (self.ar[k], self.ai[k]);
            // multiply, then conjugate so the next forward FFT acts as an inverse
            self.ar[k] = a * self.br[k] - b * self.bi[k];
            self.ai[k] = -(a * self.bi[k] + b * self.br[k]);
        }
        self.fft.run(&mut self.ar, &mut self.ai);
        for k in 0..n {
            let (a, b) = (self.ar[k] / m as f64, -self.ai[k] / m as f64);
            re[k] = a * self.wr[k] - b * self.wi[k];
            im[k] = a * self.wi[k] + b * self.wr[k];
        }
    }
}

/// Real STFT frame helpers for length N.
pub struct Stft {
    dft: Dft,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Default for Stft {
    fn default() -> Self {
        Self::new()
    }
}

impl Stft {
    pub fn new() -> Stft {
        Stft {
            dft: Dft::new(N),
            re: vec![0.0; N],
            im: vec![0.0; N],
        }
    }
    /// x (len N) → bins 0..=N/2 interleaved (re, im) into `out` (len 2·NB), unscaled.
    pub fn rfft(&mut self, x: &[f32], out: &mut [f32]) {
        for (r, v) in self.re.iter_mut().zip(x) {
            *r = *v as f64;
        }
        self.im.fill(0.0);
        self.dft.forward(&mut self.re, &mut self.im);
        for k in 0..NB {
            out[2 * k] = self.re[k] as f32;
            out[2 * k + 1] = self.im[k] as f32;
        }
    }
    /// Interleaved bins (len 2·NB) → real frame (len N), 1/N scaling (numpy convention).
    pub fn irfft(&mut self, spec: &[f32], out: &mut [f32]) {
        for k in 0..NB {
            self.re[k] = spec[2 * k] as f64;
            self.im[k] = -(spec[2 * k + 1] as f64); // conj for the inverse-by-forward trick
        }
        self.im[0] = 0.0;
        self.im[N / 2] = 0.0;
        for k in 1..N / 2 {
            self.re[N - k] = self.re[k];
            self.im[N - k] = -self.im[k];
        }
        self.dft.forward(&mut self.re, &mut self.im);
        for (o, r) in out.iter_mut().zip(&self.re) {
            *o = (*r / N as f64) as f32;
        }
    }
}

pub fn vorbis(n: usize) -> Vec<f32> {
    let h = n as f64 / 2.0;
    (0..n)
        .map(|i| {
            let s = (0.5 * PI * (i as f64 + 0.5) / h).sin();
            (0.5 * PI * s * s).sin() as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rfft_matches_naive_and_inverts() {
        let x: Vec<f32> = (0..N)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let mut st = Stft::new();
        let mut spec = vec![0.0; 2 * NB];
        st.rfft(&x, &mut spec);
        for k in [0, 1, 7, 240, 480] {
            let (mut re, mut im) = (0f64, 0f64);
            for (i, v) in x.iter().enumerate() {
                let a = -2.0 * PI * (k * i) as f64 / N as f64;
                re += *v as f64 * a.cos();
                im += *v as f64 * a.sin();
            }
            assert!(
                (spec[2 * k] as f64 - re).abs() < 1e-3
                    && (spec[2 * k + 1] as f64 - im).abs() < 1e-3,
                "bin {k}"
            );
        }
        let mut y = vec![0.0; N];
        st.irfft(&spec, &mut y);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-4);
        }
    }
}
