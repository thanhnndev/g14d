//! YuNet rewritten for the NPU and quantised to int8, with an integer reference that the NPU kernels match bit for
//! bit.
//!
//! Graph rewrite (exact in fp32):
//! - The 12 heads become 3: per level one pointwise 64→16 conv (channels: cls, obj, bbox×4, kps×10) and one
//!   depthwise 3×3 over those 16 channels (the original cls/obj 3×3 convs are 1-channel, bbox/kps are depthwise).
//! - Upsample2 + Add becomes one `UpAdd(low, high)` op: y = up2(low) + high.
//!
//! Quantisation: activations int8 with one scale per tensor, except the head tensors, which get one scale per
//! channel (cls logits, box offsets and landmark offsets have very different ranges). Per-channel input scales of a
//! conv are folded into its weights before the per-output-channel weight quantisation. The input is q = g − 128
//! (scale 1); the +128 is folded into layer 0's bias, and padding pixels are q = −128 (real 0), as OpenCV pads.
//! Requantisation is the SFace scheme: acc·m (m = mp for acc ≥ 0, mn for acc < 0; ReLU is mn = 0, linear is
//! mn = mp), rounding shift S per layer, saturate to int8. `UpAdd` is sat8((a·ma + b·mb + 2^(S−1)) >> S).

use crate::quant::{requant, rshift_round};
use crate::yunet::{Face, Op, T, YConv, YuNet};

/// Channels of the im2col input of layer 0 (9 taps + 7 zero).
pub const IM2COL_C: usize = 16;
pub const HEAD_C: usize = 16;

#[derive(Debug, Clone)]
pub enum NOp {
    Conv(YConv),
    MaxPool2,
    /// inputs [low, high]: up2(low) + high
    UpAdd,
}

#[derive(Debug, Clone)]
pub struct NStep {
    pub op: NOp,
    pub inputs: Vec<usize>,
}

/// The NPU form of YuNet in fp32. Tensor 0 is the grey input, step i writes tensor i + 1.
#[derive(Debug, Clone)]
pub struct NGraph {
    pub steps: Vec<NStep>,
    /// Head tensor per level (stride 8, 16, 32), 16 channels.
    pub heads: [usize; 3],
}

impl NGraph {
    pub fn from_yunet(y: &YuNet) -> NGraph {
        let mut steps: Vec<NStep> = Vec::new();
        let mut map = vec![0usize; y.steps.len() + 1]; // yunet tensor → ngraph tensor
        let head_convs: std::collections::HashSet<usize> = y
            .heads
            .iter()
            .flatten()
            .flat_map(|&t| [t, y.steps[t - 1].inputs[0]])
            .collect();
        let mut pending_up: std::collections::HashMap<usize, usize> = Default::default();
        for (i, s) in y.steps.iter().enumerate() {
            let t = i + 1;
            if head_convs.contains(&t) {
                continue;
            }
            match &s.op {
                Op::Conv(c) => {
                    steps.push(NStep {
                        op: NOp::Conv(c.clone()),
                        inputs: vec![map[s.inputs[0]]],
                    });
                    map[t] = steps.len();
                }
                Op::MaxPool2 => {
                    steps.push(NStep {
                        op: NOp::MaxPool2,
                        inputs: vec![map[s.inputs[0]]],
                    });
                    map[t] = steps.len();
                }
                Op::Upsample2 => {
                    pending_up.insert(t, map[s.inputs[0]]);
                }
                Op::Add => {
                    let (a, b) = (s.inputs[0], s.inputs[1]);
                    let (low, high) = match (pending_up.get(&a), pending_up.get(&b)) {
                        (None, Some(&l)) => (l, map[a]),
                        (Some(&l), None) => (l, map[b]),
                        _ => panic!("Add without exactly one upsampled input"),
                    };
                    steps.push(NStep {
                        op: NOp::UpAdd,
                        inputs: vec![low, high],
                    });
                    map[t] = steps.len();
                }
            }
        }
        let mut heads = [0usize; 3];
        for (l, hs) in y.heads.iter().enumerate() {
            // hs: cls, obj, bbox, kps (each a k3 conv after a pw conv)
            let src = y.steps[y.steps[hs[0] - 1].inputs[0] - 1].inputs[0];
            let (mut pw_w, mut pw_b, mut dw_w, mut dw_b) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for &h in hs {
                let (Op::Conv(dw), Op::Conv(pw)) = (
                    &y.steps[h - 1].op,
                    &y.steps[y.steps[h - 1].inputs[0] - 1].op,
                ) else {
                    panic!("head shape")
                };
                assert!(pw.k == 1 && dw.k == 3 && dw.groups == dw.cin && !pw.relu && !dw.relu);
                pw_w.extend(&pw.w);
                pw_b.extend(&pw.b);
                dw_w.extend(&dw.w);
                dw_b.extend(&dw.b);
            }
            assert_eq!(pw_b.len(), HEAD_C);
            let pw = YConv {
                cin: 64,
                cout: HEAD_C,
                k: 1,
                stride: 1,
                pad: 0,
                groups: 1,
                w: pw_w,
                b: pw_b,
                relu: false,
            };
            let dw = YConv {
                cin: HEAD_C,
                cout: HEAD_C,
                k: 3,
                stride: 1,
                pad: 1,
                groups: HEAD_C,
                w: dw_w,
                b: dw_b,
                relu: false,
            };
            steps.push(NStep {
                op: NOp::Conv(pw),
                inputs: vec![map[src]],
            });
            steps.push(NStep {
                op: NOp::Conv(dw),
                inputs: vec![steps.len()],
            });
            heads[l] = steps.len();
        }
        NGraph { steps, heads }
    }

    pub fn forward(&self, grey: &[f32], h: usize, w: usize) -> Vec<T> {
        let mut ts = vec![T {
            c: 1,
            h,
            w,
            d: grey.to_vec(),
        }];
        for s in &self.steps {
            let x = &ts[s.inputs[0]];
            let y = match &s.op {
                NOp::Conv(c) => crate::yunet::conv(c, x),
                NOp::MaxPool2 => crate::yunet::maxpool2(x),
                NOp::UpAdd => {
                    let u = crate::yunet::upsample2(x);
                    let b = &ts[s.inputs[1]];
                    T {
                        c: b.c,
                        h: b.h,
                        w: b.w,
                        d: u.d.iter().zip(&b.d).map(|(p, q)| p + q).collect(),
                    }
                }
            };
            ts.push(y);
        }
        ts
    }

    /// Decode head maps (CHW, 16 channels) as YuNet does.
    pub fn decode(heads: &[T; 3], min_score: f32) -> Vec<Face> {
        let split = |t: &T, c0: usize, n: usize| T {
            c: n,
            h: t.h,
            w: t.w,
            d: t.d[c0 * t.h * t.w..(c0 + n) * t.h * t.w].to_vec(),
        };
        let dummy = YuNet {
            steps: Vec::new(),
            heads: [[0; 4]; 3],
        };
        dummy.decode(
            |l, k| {
                let (c0, n) = [(0, 1), (1, 1), (2, 4), (6, 10)][k];
                split(&heads[l], c0, n)
            },
            min_score,
        )
    }
}

/// One quantised op.
#[derive(Debug, Clone)]
pub struct QStep {
    pub op: NOp,
    pub inputs: Vec<usize>,
    /// Conv: int8 weights [cout][cin/groups][k][k] (layer 0: [cout][IM2COL_C], taps in channels 0..9).
    pub w: Vec<i8>,
    pub b: Vec<i32>,
    /// Per output channel (UpAdd: ma, mb in mp, mn).
    pub mp: Vec<i16>,
    pub mn: Vec<i16>,
    pub shift: i32,
}

#[derive(Debug, Clone)]
pub struct QYuNet {
    pub steps: Vec<QStep>,
    /// Scale per channel of every tensor (real = q · scale).
    pub scales: Vec<Vec<f32>>,
    pub heads: [usize; 3],
}

fn act_max(samples: &[&[f32]], clip_fraction: f64) -> f32 {
    let mut all: Vec<f32> = samples
        .iter()
        .flat_map(|s| s.iter().map(|v| v.abs()))
        .collect();
    let idx = (((all.len() as f64) * (1.0 - clip_fraction)) as usize).min(all.len() - 1);
    *all.select_nth_unstable_by(idx, |a, b| a.partial_cmp(b).unwrap())
        .1
}

fn multipliers(rp: &[f64], rn: &[f64]) -> (i32, Vec<i16>, Vec<i16>) {
    let big = rp.iter().chain(rn).fold(0f64, |a, v| a.max(v.abs()));
    let shift = ((32767.0 / big).log2().floor() as i32).min(40);
    let q = |r: f64| (r * 2f64.powi(shift)).round().clamp(-32768.0, 32767.0) as i16;
    (
        shift,
        rp.iter().map(|r| q(*r)).collect(),
        rn.iter().map(|r| q(*r)).collect(),
    )
}

impl QYuNet {
    /// `taps[i][t]`: fp32 tensor t of calibration image i (from `NGraph::forward`).
    pub fn calibrate(g: &NGraph, taps: &[Vec<T>], clip_fraction: f64) -> QYuNet {
        let nt = g.steps.len() + 1;
        let head_tensors: Vec<usize> = g.heads.iter().flat_map(|&h| [h - 1, h]).collect();
        let mut scales: Vec<Vec<f32>> = vec![vec![1.0]];
        for t in 1..nt {
            let c = taps[0][t].c;
            let n = taps[0][t].h * taps[0][t].w;
            if head_tensors.contains(&t) {
                scales.push(
                    (0..c)
                        .map(|ch| {
                            let s: Vec<&[f32]> =
                                taps.iter().map(|x| &x[t].d[ch * n..(ch + 1) * n]).collect();
                            act_max(&s, clip_fraction).max(1e-6) / 127.0
                        })
                        .collect(),
                );
            } else if matches!(g.steps[t - 1].op, NOp::MaxPool2) {
                let s = scales[g.steps[t - 1].inputs[0]].clone();
                scales.push(s);
            } else {
                let s: Vec<&[f32]> = taps.iter().map(|x| x[t].d.as_slice()).collect();
                scales.push(vec![act_max(&s, clip_fraction).max(1e-6) / 127.0; c]);
            }
        }
        let mut steps = Vec::new();
        for (i, s) in g.steps.iter().enumerate() {
            let sy = &scales[i + 1];
            let mut q = QStep {
                op: s.op.clone(),
                inputs: s.inputs.clone(),
                w: vec![],
                b: vec![],
                mp: vec![],
                mn: vec![],
                shift: 0,
            };
            match &s.op {
                NOp::Conv(c) => {
                    let sx = &scales[s.inputs[0]];
                    let first = s.inputs[0] == 0;
                    let cpg = c.cin / c.groups;
                    let per = cpg * c.k * c.k;
                    let cpg_out = c.cout / c.groups;
                    // fold the input scale per channel into the weights
                    let wf: Vec<f64> = (0..c.w.len())
                        .map(|j| {
                            let o = j / per;
                            let ci = (o / cpg_out) * cpg + (j % per) / (c.k * c.k);
                            c.w[j] as f64 * sx[if first { 0 } else { ci }] as f64
                        })
                        .collect();
                    let sw: Vec<f64> = (0..c.cout)
                        .map(|o| {
                            wf[o * per..(o + 1) * per]
                                .iter()
                                .fold(0f64, |a, v| a.max(v.abs()))
                                .max(1e-12)
                                / 127.0
                        })
                        .collect();
                    let wq: Vec<i8> = wf
                        .iter()
                        .enumerate()
                        .map(|(j, v)| (v / sw[j / per]).round().clamp(-127.0, 127.0) as i8)
                        .collect();
                    q.b = (0..c.cout)
                        .map(|o| {
                            let mut b = c.b[o] as f64;
                            if first {
                                // input real = q + 128 (scale 1)
                                b += 128.0
                                    * c.w[o * per..(o + 1) * per]
                                        .iter()
                                        .map(|v| *v as f64)
                                        .sum::<f64>();
                            }
                            (b / sw[o]).round() as i32
                        })
                        .collect();
                    q.w = if first {
                        // layer 0 runs as a pointwise conv over the im2col input
                        let mut w = vec![0i8; c.cout * IM2COL_C];
                        for o in 0..c.cout {
                            w[o * IM2COL_C..o * IM2COL_C + 9]
                                .copy_from_slice(&wq[o * 9..o * 9 + 9]);
                        }
                        w
                    } else {
                        wq
                    };
                    let rp: Vec<f64> = (0..c.cout).map(|o| sw[o] / sy[o] as f64).collect();
                    let rn: Vec<f64> = rp.iter().map(|r| if c.relu { 0.0 } else { *r }).collect();
                    (q.shift, q.mp, q.mn) = multipliers(&rp, &rn);
                }
                NOp::MaxPool2 => {}
                NOp::UpAdd => {
                    let (sa, sb) = (&scales[s.inputs[0]], &scales[s.inputs[1]]);
                    let ra: Vec<f64> = (0..sy.len()).map(|o| sa[o] as f64 / sy[o] as f64).collect();
                    let rb: Vec<f64> = (0..sy.len()).map(|o| sb[o] as f64 / sy[o] as f64).collect();
                    // a·ma + b·mb stays far inside int32 (|a|, |b| ≤ 128, |m| < 2^15)
                    (q.shift, q.mp, q.mn) = multipliers(&ra, &rb);
                }
            }
            steps.push(q);
        }
        QYuNet {
            steps,
            scales,
            heads: g.heads,
        }
    }

    /// Integer forward. `x0` is the im2col input of layer 0 (`im2col`). Returns every tensor, CHW int8.
    pub fn forward(&self, x0: &QT) -> Vec<QT> {
        let mut ts = vec![x0.clone()];
        for s in &self.steps {
            let x = &ts[s.inputs[0]];
            let y = match &s.op {
                NOp::Conv(c) if s.inputs[0] == 0 => pw_i8(s, x, c.cout, IM2COL_C),
                NOp::Conv(c) if c.k == 1 => pw_i8(s, x, c.cout, c.cin),
                NOp::Conv(c) => dw_i8(s, x, c),
                NOp::MaxPool2 => maxpool_i8(x),
                NOp::UpAdd => upadd_i8(s, x, &ts[s.inputs[1]]),
            };
            ts.push(y);
        }
        ts
    }

    pub fn dequant_heads(&self, ts: &[QT]) -> [T; 3] {
        self.heads.map(|h| {
            let t = &ts[h];
            let n = t.h * t.w;
            T {
                c: t.c,
                h: t.h,
                w: t.w,
                d: t.d
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| v as f32 * self.scales[h][j / n])
                    .collect(),
            }
        })
    }
}

/// int8 tensor, CHW.
#[derive(Debug, Clone, PartialEq)]
pub struct QT {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub d: Vec<i8>,
}

/// Grey input (h × w, already padded to multiples of 32; values 0..255) → im2col of layer 0 (3×3, stride 2, pad 1)
/// at output resolution, IM2COL_C channels, q = g − 128, padding taps −128.
pub fn im2col(grey: &[f32], h: usize, w: usize) -> QT {
    let (ho, wo) = (h / 2, w / 2);
    let mut d = vec![0i8; IM2COL_C * ho * wo];
    for t in 0..9 {
        let (ky, kx) = (t / 3, t % 3);
        for y in 0..ho {
            for x in 0..wo {
                let (iy, ix) = ((2 * y + ky) as isize - 1, (2 * x + kx) as isize - 1);
                d[(t * ho + y) * wo + x] =
                    if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                        -128
                    } else {
                        (grey[iy as usize * w + ix as usize] as i32 - 128) as i8
                    };
            }
        }
    }
    QT {
        c: IM2COL_C,
        h: ho,
        w: wo,
        d,
    }
}

fn pw_i8(q: &QStep, x: &QT, cout: usize, cin: usize) -> QT {
    let n = x.h * x.w;
    let mut d = vec![0i8; cout * n];
    let mut acc = vec![0i32; n];
    for o in 0..cout {
        acc.fill(q.b[o]);
        for i in 0..cin {
            let w = q.w[o * cin + i] as i32;
            if w == 0 {
                continue;
            }
            for (a, b) in acc.iter_mut().zip(&x.d[i * n..(i + 1) * n]) {
                *a += w * *b as i32;
            }
        }
        for (y, &a) in d[o * n..(o + 1) * n].iter_mut().zip(&acc) {
            *y = requant(a, q.mp[o], q.mn[o], q.shift);
        }
    }
    QT {
        c: cout,
        h: x.h,
        w: x.w,
        d,
    }
}

fn dw_i8(q: &QStep, x: &QT, c: &YConv) -> QT {
    assert!(c.k == 3 && c.pad == 1 && c.groups == c.cin && c.stride == 1);
    let (h, w) = (x.h, x.w);
    let mut d = vec![0i8; c.cout * h * w];
    for o in 0..c.cout {
        let xc = &x.d[o * h * w..(o + 1) * h * w];
        for y in 0..h {
            for xx in 0..w {
                let mut acc = q.b[o];
                for t in 0..9 {
                    let (iy, ix) = (
                        y as isize + (t / 3) as isize - 1,
                        xx as isize + (t % 3) as isize - 1,
                    );
                    if iy >= 0 && ix >= 0 && iy < h as isize && ix < w as isize {
                        acc += q.w[o * 9 + t] as i32 * xc[iy as usize * w + ix as usize] as i32;
                    }
                }
                d[(o * h + y) * w + xx] = requant(acc, q.mp[o], q.mn[o], q.shift);
            }
        }
    }
    QT { c: c.cout, h, w, d }
}

fn maxpool_i8(x: &QT) -> QT {
    let (h, w) = (x.h / 2, x.w / 2);
    let mut d = vec![0i8; x.c * h * w];
    for c in 0..x.c {
        for y in 0..h {
            for xx in 0..w {
                let p = |dy: usize, dx: usize| x.d[(c * x.h + 2 * y + dy) * x.w + 2 * xx + dx];
                d[(c * h + y) * w + xx] = p(0, 0).max(p(0, 1)).max(p(1, 0)).max(p(1, 1));
            }
        }
    }
    QT { c: x.c, h, w, d }
}

fn upadd_i8(q: &QStep, low: &QT, high: &QT) -> QT {
    let (c, h, w) = (high.c, high.h, high.w);
    assert_eq!((low.c, low.h * 2, low.w * 2), (c, h, w));
    let mut d = vec![0i8; c * h * w];
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                let a = low.d[(ch * low.h + y / 2) * low.w + x / 2] as i64;
                let b = high.d[(ch * h + y) * w + x] as i64;
                d[(ch * h + y) * w + x] =
                    rshift_round(a * q.mp[ch] as i64 + b * q.mn[ch] as i64, q.shift)
                        .clamp(-128, 127) as i8;
            }
        }
    }
    QT { c, h, w, d }
}
