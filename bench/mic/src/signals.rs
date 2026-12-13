//! Deterministic synthetic signals. None of these is speech: they exist to measure delay,
//! cost and noise-only attenuation, never quality.
use std::f32::consts::PI;

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    pub fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Pink-ish noise (Paul Kellet's filter), scaled to `dbfs` RMS.
pub fn pink(n: usize, dbfs: f32, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let mut b = [0.0f32; 7];
    let mut x: Vec<f32> = (0..n)
        .map(|_| {
            let w = r.next_f32();
            b[0] = 0.99886 * b[0] + w * 0.0555179;
            b[1] = 0.99332 * b[1] + w * 0.0750759;
            b[2] = 0.96900 * b[2] + w * 0.153_852;
            b[3] = 0.86650 * b[3] + w * 0.310_485_6_f32;
            b[4] = 0.55000 * b[4] + w * 0.5329522;
            b[5] = -0.7616 * b[5] - w * 0.0168980;
            let p = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + w * 0.5362;
            b[6] = w * 0.115926;
            p
        })
        .collect();
    scale_to(&mut x, dbfs);
    x
}

/// Fan-like noise: pink noise plus a blade tone and harmonics (180 Hz base).
pub fn fan(n: usize, dbfs: f32, seed: u64, rate: u32) -> Vec<f32> {
    let mut x = pink(n, 0.0, seed);
    for (i, v) in x.iter_mut().enumerate() {
        let t = i as f32 / rate as f32;
        *v += 0.4 * (2.0 * PI * 180.0 * t).sin()
            + 0.2 * (2.0 * PI * 360.0 * t).sin()
            + 0.1 * (2.0 * PI * 540.0 * t).sin();
    }
    scale_to(&mut x, dbfs);
    x
}

/// Voiced, speech-like test signal: jittered glottal pulse train (110–190 Hz) through three
/// formant resonators, gated at a syllable rate with short pauses. Used only for delay.
pub fn voiced(n: usize, rate: u32, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let fs = rate as f32;
    let mut out = vec![0.0f32; n];
    let mut phase = 0.0f32;
    // Resonator state per formant.
    let formants = [(700.0f32, 90.0f32), (1220.0, 110.0), (2600.0, 160.0)];
    let mut st = [[0.0f32; 2]; 3];
    for (i, o) in out.iter_mut().enumerate() {
        let t = i as f32 / fs;
        let f0 = 150.0 + 40.0 * (2.0 * PI * 0.7 * t).sin() + 3.0 * r.next_f32();
        phase += f0 / fs;
        let pulse = if phase >= 1.0 {
            phase -= 1.0;
            1.0
        } else {
            0.0
        };
        let mut s = 0.0;
        for (k, &(fc, bw)) in formants.iter().enumerate() {
            let rr = (-PI * bw / fs).exp();
            let a1 = 2.0 * rr * (2.0 * PI * fc / fs).cos();
            let a2 = -rr * rr;
            let y = pulse + a1 * st[k][0] + a2 * st[k][1];
            st[k][1] = st[k][0];
            st[k][0] = y;
            s += y / (k + 1) as f32;
        }
        // 4 Hz syllables, with a 150 ms pause every 1.2 s.
        let syl = (0.5 - 0.5 * (2.0 * PI * 4.0 * t).cos()).powf(0.7);
        let gate = if (t % 1.2) > 1.05 { 0.0 } else { 1.0 };
        *o = s * syl * gate;
    }
    scale_to(&mut out, -26.0);
    out
}

pub fn scale_to(x: &mut [f32], dbfs: f32) {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    let g = 10f32.powf(dbfs / 20.0) / (rms + 1e-12);
    x.iter_mut().for_each(|v| *v *= g);
}
