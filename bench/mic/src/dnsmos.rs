//! DNSMOS P.835 (SIG, BAK, OVRL) and P.808, ported from microsoft/DNS-Challenge
//! `DNSMOS/dnsmos_local.py` (non-personalized). No reference needed.
//! The P.835 model takes raw 16 kHz audio, so that path is exact up to resampling. The P.808
//! model takes a librosa mel spectrogram; that is re-implemented here (n_fft 321, hop 160,
//! 120 Slaney mels, centre padding with reflection) and not cross-checked against librosa.
use crate::metrics::resample;
use crate::onnx::session;
use ort::{inputs, session::Session, value::Tensor};
use std::f64::consts::PI;

const FS: usize = 16_000;
const LEN: usize = 144_160; // 9.01 s

pub struct Dnsmos {
    p835: Session,
    p808: Session,
    mel: Vec<Vec<f64>>, // 120 × 161
    cos: Vec<f64>,      // 161 × 321
    sin: Vec<f64>,
    win: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Score {
    pub sig: f64,
    pub bak: f64,
    pub ovrl: f64,
    pub p808: f64,
    pub segments: usize,
}

fn poly(c: [f64; 3], x: f64) -> f64 {
    c[0] * x * x + c[1] * x + c[2]
}

fn hz_to_mel(f: f64) -> f64 {
    let (f_sp, min_log_hz, min_log_mel, step) = (200.0 / 3.0, 1000.0, 15.0, (6.4f64).ln() / 27.0);
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / step
    } else {
        f / f_sp
    }
}
fn mel_to_hz(m: f64) -> f64 {
    let (f_sp, min_log_hz, min_log_mel, step) = (200.0 / 3.0, 1000.0, 15.0, (6.4f64).ln() / 27.0);
    if m >= min_log_mel {
        min_log_hz * (step * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

impl Dnsmos {
    pub fn new() -> Self {
        let (n_fft, n_mels, nb) = (321usize, 120usize, 161usize);
        let fft_f: Vec<f64> = (0..nb)
            .map(|k| k as f64 * FS as f64 / n_fft as f64)
            .collect();
        let (m0, m1) = (hz_to_mel(0.0), hz_to_mel(FS as f64 / 2.0));
        let mel_f: Vec<f64> = (0..n_mels + 2)
            .map(|i| mel_to_hz(m0 + (m1 - m0) * i as f64 / (n_mels + 1) as f64))
            .collect();
        let mel = (0..n_mels)
            .map(|i| {
                let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
                fft_f
                    .iter()
                    .map(|&f| {
                        let lower = (f - mel_f[i]) / (mel_f[i + 1] - mel_f[i]);
                        let upper = (mel_f[i + 2] - f) / (mel_f[i + 2] - mel_f[i + 1]);
                        lower.min(upper).max(0.0) * enorm
                    })
                    .collect()
            })
            .collect();
        let mut cos = vec![0.0; nb * n_fft];
        let mut sin = vec![0.0; nb * n_fft];
        for k in 0..nb {
            for n in 0..n_fft {
                let a = 2.0 * PI * (k * n) as f64 / n_fft as f64;
                cos[k * n_fft + n] = a.cos();
                sin[k * n_fft + n] = a.sin();
            }
        }
        let win = (0..n_fft)
            .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / n_fft as f64).cos())
            .collect();
        Dnsmos {
            p835: session("dnsmos/sig_bak_ovr.onnx"),
            p808: session("dnsmos/model_v8.onnx"),
            mel,
            cos,
            sin,
            win,
        }
    }

    /// (frames=900) × 120 features, as `audio_melspec(audio_seg[:-160])`.
    fn melspec(&self, x: &[f32]) -> Vec<f32> {
        let (n_fft, hop, pad) = (321usize, 160usize, 160usize);
        let n = x.len();
        let at = |i: isize| -> f64 {
            // reflect padding (numpy 'reflect')
            let mut j = i;
            if j < 0 {
                j = -j;
            }
            if j as usize >= n {
                j = 2 * (n as isize - 1) - j;
            }
            x[j as usize] as f64
        };
        let frames = 1 + (n + 2 * pad - n_fft) / hop;
        let mut s = vec![0.0f64; frames * 120];
        let mut fr = vec![0.0f64; n_fft];
        let mut p = vec![0.0f64; 161];
        for t in 0..frames {
            for (i, v) in fr.iter_mut().enumerate() {
                *v = at((t * hop + i) as isize - pad as isize) * self.win[i];
            }
            for k in 0..161 {
                let (c, sn) = (
                    &self.cos[k * n_fft..(k + 1) * n_fft],
                    &self.sin[k * n_fft..(k + 1) * n_fft],
                );
                let (mut re, mut im) = (0.0, 0.0);
                for i in 0..n_fft {
                    re += fr[i] * c[i];
                    im -= fr[i] * sn[i];
                }
                p[k] = re * re + im * im;
            }
            for m in 0..120 {
                s[t * 120 + m] = self.mel[m].iter().zip(&p).map(|(w, v)| w * v).sum();
            }
        }
        let amin = 1e-10f64;
        let mx = s.iter().cloned().fold(0.0, f64::max).max(amin);
        let mut db: Vec<f64> = s
            .iter()
            .map(|v| 10.0 * v.max(amin).log10() - 10.0 * mx.log10())
            .collect();
        let top = db.iter().cloned().fold(f64::MIN, f64::max) - 80.0;
        db.iter_mut().for_each(|v| *v = v.max(top));
        db.iter().map(|v| ((v + 40.0) / 40.0) as f32).collect()
    }

    /// Score a mono signal at `rate`.
    pub fn score(&mut self, x: &[f32], rate: u32) -> Score {
        let mut a = resample(x, rate, FS as u32);
        while a.len() < LEN {
            let c = a.clone();
            a.extend_from_slice(&c);
        }
        let hops = ((a.len() / FS) as f64 - 9.01).floor() as isize + 1;
        let mut acc = Score::default();
        for i in 0..hops.max(0) as usize {
            let st = i * FS;
            if st + LEN > a.len() {
                continue;
            }
            let seg = &a[st..st + LEN];
            let o = self
                .p835
                .run(
                    inputs![Tensor::from_array((vec![1i64, LEN as i64], seg.to_vec())).unwrap()]
                        .unwrap(),
                )
                .expect("p835");
            let r = o[0].try_extract_raw_tensor::<f32>().unwrap().1.to_vec();
            drop(o);
            let mel = self.melspec(&seg[..LEN - 160]);
            let o = self
                .p808
                .run(inputs![Tensor::from_array((vec![1i64, 900, 120], mel)).unwrap()].unwrap())
                .expect("p808");
            let p808 = o[0].try_extract_raw_tensor::<f32>().unwrap().1[0] as f64;
            acc.sig += poly([-0.08397278, 1.22083953, 0.0052439], r[0] as f64);
            acc.bak += poly([-0.13166888, 1.60915514, -0.39604546], r[1] as f64);
            acc.ovrl += poly([-0.06766283, 1.11546468, 0.04602535], r[2] as f64);
            acc.p808 += p808;
            acc.segments += 1;
        }
        let n = acc.segments.max(1) as f64;
        Score {
            sig: acc.sig / n,
            bak: acc.bak / n,
            ovrl: acc.ovrl / n,
            p808: acc.p808 / n,
            segments: acc.segments,
        }
    }
}
