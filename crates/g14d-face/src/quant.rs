//! int8 quantisation of SFace, simulated exactly as the NPU kernels compute it.
//!
//! Per conv layer: activations int8, symmetric, one scale per tensor; weights int8, symmetric, one scale per output
//! channel; bias int32 in accumulator units. Per output channel `o` the integer pipeline is
//!   acc = b[o] + Σ x·w                                  (int32)
//!   m   = if acc >= 0 { mp[o] } else { mn[o] }          (int16: requant scale, PReLU slope folded into mn)
//!   y   = sat8((acc·m + 2^(S−1)) >> S)                  (S per layer; round half up)
//! so requantisation and PReLU are one multiply and one rounding shift. The final Gemm runs on the CPU in fp32 on
//! the dequantised last activation.

use crate::sface::{Conv, SFace};

#[derive(Debug, Clone)]
pub struct QConv {
    pub conv: Conv,
    /// Input and output activation scales (real = q · scale).
    pub sx: f32,
    pub sy: f32,
    /// Weight scale per output channel.
    pub sw: Vec<f32>,
    pub w: Vec<i8>,
    pub b: Vec<i32>,
    pub shift: i32,
    pub mp: Vec<i16>,
    pub mn: Vec<i16>,
}

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub per_channel_weights: bool,
    /// Fraction of calibration values allowed to clip (0 = use the max).
    pub clip_fraction: f64,
}

pub fn rshift_round(v: i64, sh: i32) -> i64 {
    if sh > 0 {
        (v + (1i64 << (sh - 1))) >> sh
    } else {
        v << (-sh)
    }
}

#[inline]
pub fn requant(acc: i32, mp: i16, mn: i16, shift: i32) -> i8 {
    let m = if acc >= 0 { mp } else { mn } as i64;
    rshift_round(acc as i64 * m, shift).clamp(-128, 127) as i8
}

#[derive(Debug, Clone)]
pub struct QSFace {
    pub layers: Vec<QConv>,
    pub fc_w: Vec<f32>,
    pub fc_b: Vec<f32>,
}

fn act_max(samples: &[&[f32]], clip_fraction: f64) -> f32 {
    let mut all: Vec<f32> = samples
        .iter()
        .flat_map(|s| s.iter().map(|v| v.abs()))
        .collect();
    if clip_fraction <= 0.0 {
        return all.iter().cloned().fold(0f32, f32::max);
    }
    let idx = (((all.len() as f64) * (1.0 - clip_fraction)) as usize).min(all.len() - 1);
    *all.select_nth_unstable_by(idx, |a, b| a.partial_cmp(b).unwrap())
        .1
}

impl QSFace {
    /// `taps[i][l]`: fp32 output of conv layer `l` for calibration image `i`.
    pub fn calibrate(m: &SFace, taps: &[Vec<Vec<f32>>], opt: Options) -> QSFace {
        let mut layers = Vec::new();
        let mut sx = 1.0 / 128.0; // input: (g − 128) / 128
        for (l, c) in m.convs.iter().enumerate() {
            let samples: Vec<&[f32]> = taps.iter().map(|t| t[l].as_slice()).collect();
            let sy = act_max(&samples, opt.clip_fraction).max(1e-6) / 127.0;
            let per = c.w.len() / c.cout;
            let wmax: Vec<f32> = (0..c.cout)
                .map(|o| {
                    c.w[o * per..(o + 1) * per]
                        .iter()
                        .fold(0f32, |a, v| a.max(v.abs()))
                })
                .collect();
            let sw: Vec<f32> = if opt.per_channel_weights {
                wmax.iter().map(|m| m.max(1e-12) / 127.0).collect()
            } else {
                vec![wmax.iter().cloned().fold(0f32, f32::max) / 127.0; c.cout]
            };
            let w: Vec<i8> =
                c.w.iter()
                    .enumerate()
                    .map(|(i, v)| (v / sw[i / per]).round().clamp(-127.0, 127.0) as i8)
                    .collect();
            let mut bf: Vec<f64> = c.b.iter().map(|v| *v as f64).collect();
            if l == 0 {
                // Input is (g − 127.5)/128 = (g − 128)/128 + 1/256: fold the 1/256 into the bias.
                for o in 0..c.cout {
                    bf[o] += c.w[o * per..(o + 1) * per]
                        .iter()
                        .map(|v| *v as f64)
                        .sum::<f64>()
                        / 256.0;
                }
            }
            let b: Vec<i32> = (0..c.cout)
                .map(|o| (bf[o] / (sx as f64 * sw[o] as f64)).round() as i32)
                .collect();
            // Real multipliers per channel for the positive and negative side.
            let rp: Vec<f64> = (0..c.cout)
                .map(|o| sx as f64 * sw[o] as f64 / sy as f64)
                .collect();
            let rn: Vec<f64> = (0..c.cout).map(|o| rp[o] * c.prelu[o] as f64).collect();
            let big = rp.iter().chain(&rn).fold(0f64, |a, v| a.max(v.abs()));
            let shift = ((32767.0 / big).log2().floor() as i32).min(40);
            let q = |r: f64| (r * 2f64.powi(shift)).round().clamp(-32768.0, 32767.0) as i16;
            let mp = rp.iter().map(|r| q(*r)).collect();
            let mn = rn.iter().map(|r| q(*r)).collect();
            layers.push(QConv {
                conv: c.clone(),
                sx,
                sy,
                sw,
                w,
                b,
                shift,
                mp,
                mn,
            });
            sx = sy;
        }
        QSFace {
            layers,
            fc_w: m.fc_w.clone(),
            fc_b: m.fc_b.clone(),
        }
    }

    pub fn input(grey: &[u8]) -> Vec<i8> {
        grey.iter().map(|&g| (g as i16 - 128) as i8).collect()
    }

    /// Integer forward through the convs (CHW), fp32 Gemm. Returns (embedding, every layer's int8 output).
    pub fn forward(&self, grey: &[u8]) -> (Vec<f32>, Vec<Vec<i8>>) {
        let mut x = Self::input(grey);
        let mut outs = Vec::new();
        for q in &self.layers {
            x = conv_i8(q, &x);
            outs.push(x.clone());
        }
        (self.embed(&x), outs)
    }

    /// The CPU part: dequantise the last activation (CHW) and apply the Gemm.
    pub fn embed(&self, last: &[i8]) -> Vec<f32> {
        let sy = self.layers.last().unwrap().sy;
        let xf: Vec<f32> = last.iter().map(|&v| v as f32 * sy).collect();
        crate::sface::fc_f32(&self.fc_w, &self.fc_b, &xf)
    }
}

/// The exact integer computation of one layer, CHW layout.
pub fn conv_i8(q: &QConv, x: &[i8]) -> Vec<i8> {
    let c = &q.conv;
    let (hi, ho, k) = (c.hw_in, c.hw_out(), c.k);
    if k == 1 && c.groups == 1 && c.stride == 1 {
        let n = hi * hi;
        let mut y = vec![0i8; c.cout * n];
        let mut acc = vec![0i32; n];
        for o in 0..c.cout {
            acc.fill(q.b[o]);
            for i in 0..c.cin {
                let w = q.w[o * c.cin + i] as i32;
                for (a, b) in acc.iter_mut().zip(&x[i * n..(i + 1) * n]) {
                    *a += w * *b as i32;
                }
            }
            for (d, &a) in y[o * n..(o + 1) * n].iter_mut().zip(&acc) {
                *d = requant(a, q.mp[o], q.mn[o], q.shift);
            }
        }
        return y;
    }
    let cpg_in = c.cin / c.groups;
    let cpg_out = c.cout / c.groups;
    let mut y = vec![0i8; c.cout * ho * ho];
    for o in 0..c.cout {
        let g = o / cpg_out;
        let wo = &q.w[o * cpg_in * k * k..(o + 1) * cpg_in * k * k];
        for oy in 0..ho {
            for ox in 0..ho {
                let mut acc: i32 = q.b[o];
                for ci in 0..cpg_in {
                    let xc = &x[(g * cpg_in + ci) * hi * hi..];
                    for ky in 0..k {
                        let iy = (oy * c.stride + ky) as isize - c.pad as isize;
                        if iy < 0 || iy >= hi as isize {
                            continue;
                        }
                        for kx in 0..k {
                            let ix = (ox * c.stride + kx) as isize - c.pad as isize;
                            if ix < 0 || ix >= hi as isize {
                                continue;
                            }
                            acc += wo[(ci * k + ky) * k + kx] as i32
                                * xc[iy as usize * hi + ix as usize] as i32;
                        }
                    }
                }
                y[(o * ho + oy) * ho + ox] = requant(acc, q.mp[o], q.mn[o], q.shift);
            }
        }
    }
    y
}
