//! The part of a segmentation network that runs on the NPU, as a short list of int8-friendly steps: convolutions (with
//! their padding, activation, concatenated inputs and residual folded in) and bilinear ×2 upsampling. Lowered from the
//! ONNX graph, calibrated on images, and run here as the integer reference the NPU design must match bit for bit.
//!
//! * A residual `conv(x) + r` is one convolution over `[x, r]` whose weights for `r` are the identity.
//! * A concatenation is only a list of inputs; each input channel's scale is folded into the weights.
//! * The last "upsample ×2, conv 3×3" is one 3×3 convolution with 4 outputs (phases) per channel, at low resolution.
//! * Images may be transposed (rows ↔ columns): the narrow side then becomes the width, which packs better on the NPU.

use crate::graph::Graph;
use g14d_npu::ops::chain::rshift_round;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Act {
    Linear,
    Relu,
    Relu6,
}

#[derive(Debug, Clone)]
pub struct Conv {
    pub k: usize,
    pub stride: usize,
    /// Top, left, bottom, right.
    pub pad: [usize; 4],
    pub depthwise: bool,
    /// [cout][cin][k][k], or [c][k][k] when depthwise.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub act: Act,
}

#[derive(Debug, Clone)]
pub enum Op {
    Conv(Conv),
    Up2,
}

#[derive(Debug, Clone)]
pub struct Step {
    pub op: Op,
    /// Tensor indices; tensor 0 is the input, step i makes tensor i + 1.
    pub inputs: Vec<usize>,
}

/// (channels, height, width)
pub type Shape = (usize, usize, usize);

#[derive(Debug, Clone)]
pub struct Net {
    pub shapes: Vec<Shape>,
    pub steps: Vec<Step>,
    pub transposed: bool,
}

pub fn transpose<T: Copy + Default>(x: &[T], (c, h, w): Shape) -> Vec<T> {
    let mut y = vec![T::default(); c * h * w];
    for k in 0..c {
        for i in 0..h {
            for j in 0..w {
                y[(k * w + j) * h + i] = x[(k * h + i) * w + j];
            }
        }
    }
    y
}

fn dims3(d: &[usize]) -> Result<Shape, String> {
    match d {
        [1, c, h, w] => Ok((*c, *h, *w)),
        _ => Err(format!("{d:?} is not one image")),
    }
}

impl Net {
    /// Lower steps `first..=last` of the graph. The input is what step `first` reads.
    pub fn lower(g: &Graph, first: usize, last: usize, transposed: bool) -> Result<Net, String> {
        let uses = |name: &str| {
            g.steps[first..=last]
                .iter()
                .filter(|s| s.node.inputs.iter().any(|i| i == name))
                .count()
        };
        let input = &g.steps[first].node.inputs[0];
        let in_dims = g
            .steps
            .iter()
            .find(|s| s.node.outputs[0] == *input)
            .map_or(&g.input_dims, |s| &s.dims);
        let flip = |(c, h, w): Shape| if transposed { (c, w, h) } else { (c, h, w) };
        let mut net = Net {
            shapes: vec![flip(dims3(in_dims)?)],
            steps: Vec::new(),
            transposed,
        };
        // ONNX tensor → our tensors (several when it is a concatenation) and padding waiting for the next conv.
        let mut map: HashMap<&str, (Vec<usize>, [usize; 4])> = HashMap::new();
        map.insert(input, (vec![0], [0; 4]));
        for s in &g.steps[first..=last] {
            let n = &s.node;
            let at = |i: usize| -> Result<(Vec<usize>, [usize; 4]), String> {
                map.get(n.inputs[i].as_str())
                    .cloned()
                    .ok_or_else(|| format!("{}: {} is outside the part", n.op, n.inputs[i]))
            };
            let out = match n.op.as_str() {
                "Pad" => {
                    let p = g.consts[&n.inputs[1]].ints();
                    (at(0)?.0, [p[2], p[3], p[6], p[7]].map(|v| v as usize))
                }
                "Conv" => {
                    let (inputs, pre) = at(0)?;
                    let w = &g.consts[&n.inputs[1]];
                    let [co, cg, kh, kw] = w.dims[..] else {
                        return Err("conv weights".into());
                    };
                    if kh != kw {
                        return Err("conv kernel is not square".into());
                    }
                    let mut pad = pre;
                    for (a, b) in pad.iter_mut().zip(n.ints("pads").unwrap_or(&[0; 4])) {
                        *a += *b as usize;
                    }
                    let groups = n.int("group", 1) as usize;
                    let depthwise = groups > 1;
                    if depthwise && (groups != co || cg != 1) {
                        return Err(format!("conv with {groups} groups"));
                    }
                    let mut wv = w.floats().to_vec();
                    if transposed {
                        pad = [pad[1], pad[0], pad[3], pad[2]];
                        wv = transpose(&wv, (co * cg, kh, kw));
                    }
                    let b = g.consts.get(n.inputs.get(2).map_or("", |v| v));
                    net.steps.push(Step {
                        op: Op::Conv(Conv {
                            k: kh,
                            stride: n.ints("strides").map_or(1, |s| s[0] as usize),
                            pad,
                            depthwise,
                            w: wv,
                            b: b.map_or(vec![0.0; co], |b| b.floats().to_vec()),
                            act: Act::Linear,
                        }),
                        inputs,
                    });
                    net.shapes.push(flip(dims3(&s.dims)?));
                    (vec![net.steps.len()], [0; 4])
                }
                "Clip" | "Relu" => {
                    let act = if n.op == "Relu" {
                        Act::Relu
                    } else {
                        let v = |i: usize| g.consts[&n.inputs[i]].floats()[0];
                        if (v(1), v(2)) != (0.0, 6.0) {
                            return Err(format!("clip to {}..{}", v(1), v(2)));
                        }
                        Act::Relu6
                    };
                    let (t, _) = at(0)?;
                    let step = net.steps.len();
                    match net.steps.last_mut() {
                        Some(Step {
                            op: Op::Conv(c), ..
                        }) if t == [step] && uses(&n.inputs[0]) == 1 => c.act = act,
                        _ => return Err("activation without its own convolution".into()),
                    }
                    (t, [0; 4])
                }
                "Add" => {
                    let (x, r) = (at(0)?.0, at(1)?.0);
                    let step = net.steps.len();
                    let cin = {
                        let Some(s) = net.steps.last() else {
                            return Err("addition first".into());
                        };
                        s.inputs.iter().map(|&t| net.shapes[t].0).sum::<usize>()
                    };
                    match (net.steps.last_mut(), x.as_slice(), r.as_slice()) {
                        (
                            Some(Step {
                                op: Op::Conv(c),
                                inputs,
                            }),
                            [x],
                            [r],
                        ) if *x == step
                            && c.k == 1
                            && c.act == Act::Linear
                            && uses(&n.inputs[0]) == 1 =>
                        {
                            let co = c.b.len();
                            c.w = (0..co)
                                .flat_map(|o| {
                                    let row = c.w[o * cin..(o + 1) * cin].to_vec();
                                    row.into_iter()
                                        .chain((0..co).map(move |i| f32::from(u8::from(i == o))))
                                })
                                .collect();
                            inputs.push(*r);
                        }
                        _ => return Err("addition that is not a residual".into()),
                    }
                    (vec![step], [0; 4])
                }
                "Concat" => {
                    let mut v = Vec::new();
                    for i in 0..n.inputs.len() {
                        v.extend(at(i)?.0);
                    }
                    (v, [0; 4])
                }
                "Resize" => {
                    let (t, _) = at(0)?;
                    let (c, h, w) = flip(dims3(&s.dims)?);
                    if t.len() != 1 || net.shapes[t[0]] != (c, h / 2, w / 2) {
                        return Err("resize that is not x2".into());
                    }
                    net.steps.push(Step {
                        op: Op::Up2,
                        inputs: t,
                    });
                    net.shapes.push((c, h, w));
                    (vec![net.steps.len()], [0; 4])
                }
                op => return Err(format!("{op} has no NPU form")),
            };
            map.insert(&n.outputs[0], out);
        }
        Ok(net)
    }

    /// Turn a final "upsample ×2, conv 3×3" into one 3×3 convolution with 4 outputs per channel: phase (dy, dx) is
    /// output channel `c * 4 + dy * 2 + dx`. Exact away from the two outermost output rows and columns, where the upsampling clamps and the
    /// convolution pads with zeros; `pixels` puts the phases back in place.
    pub fn fuse_last_upsample(&mut self) -> Result<(), String> {
        let n = self.steps.len();
        if n < 2 {
            return Err("network too short".into());
        }
        let (Op::Up2, Op::Conv(c)) = (&self.steps[n - 2].op, &self.steps[n - 1].op) else {
            return Err("the network does not end in upsample + conv".into());
        };
        if c.k != 3 || c.stride != 1 || c.pad != [1; 4] || c.depthwise {
            return Err("the last convolution is not a plain 3x3".into());
        }
        let t = self.steps[n - 2].inputs[0];
        let (ci, h, w) = self.shapes[t];
        let co = c.b.len();
        // High-resolution pixel p (−1..=2) as weights on low-resolution pixels −1, 0, 1.
        let up = [
            [0.75, 0.25, 0.0],
            [0.25, 0.75, 0.0],
            [0.0, 0.75, 0.25],
            [0.0, 0.25, 0.75],
        ];
        let mut v = vec![0.0; co * 4 * ci * 9];
        for o in 0..co {
            for ph in 0..4 {
                for i in 0..ci {
                    let d = &mut v[((o * 4 + ph) * ci + i) * 9..][..9];
                    for (ky, uy) in (0..3).map(|k| (k, up[ph / 2 + k])) {
                        for (kx, ux) in (0..3).map(|k| (k, up[ph % 2 + k])) {
                            let a = c.w[(o * ci + i) * 9 + ky * 3 + kx];
                            for (ly, wy) in uy.iter().enumerate() {
                                for (lx, wx) in ux.iter().enumerate() {
                                    d[ly * 3 + lx] += a * wy * wx;
                                }
                            }
                        }
                    }
                }
            }
        }
        let fused = Conv {
            w: v,
            b: c.b.iter().flat_map(|&b| [b; 4]).collect(),
            ..c.clone()
        };
        self.steps.truncate(n - 2);
        self.shapes.truncate(n - 1);
        self.steps.push(Step {
            op: Op::Conv(fused),
            inputs: vec![t],
        });
        self.shapes.push((co * 4, h, w));
        Ok(())
    }

    pub fn cin(&self, s: &Step) -> usize {
        s.inputs.iter().map(|&t| self.shapes[t].0).sum()
    }

    /// fp32 forward: every tensor, the input included.
    pub fn forward(&self, x: Vec<f32>) -> Vec<Vec<f32>> {
        let mut t = vec![x];
        for (k, s) in self.steps.iter().enumerate() {
            let x = cat(&s.inputs, &t);
            let (_, h, w) = self.shapes[s.inputs[0]];
            let y = match &s.op {
                Op::Up2 => {
                    let one = |p: &[f32]| crate::graph::bilinear(p, h, w, 2 * h, 2 * w);
                    x.chunks(h * w).flat_map(one).collect()
                }
                Op::Conv(c) => conv(c, &x, h, w, self.shapes[k + 1]),
            };
            t.push(y);
        }
        t
    }
}

fn cat<T: Copy>(inputs: &[usize], t: &[Vec<T>]) -> Vec<T> {
    inputs.iter().flat_map(|&i| t[i].iter().copied()).collect()
}

/// Visit every (output row, output column range, input start, kernel tap) of a convolution's plane.
fn taps(
    (k, stride, pad): (usize, usize, [usize; 4]),
    (h, w): (usize, usize),
    (ho, wo): (usize, usize),
    mut f: impl FnMut(usize, usize, std::ops::Range<usize>, usize),
) {
    for tap in 0..k * k {
        let (ky, kx) = (tap / k, tap % k);
        let x0 = pad[1].saturating_sub(kx).div_ceil(stride);
        let x1 = ((w + pad[1] - kx - 1) / stride + 1).min(wo);
        for yo in 0..ho {
            let y = yo * stride + ky;
            if y >= pad[0] && y - pad[0] < h && x0 < x1 {
                f(
                    tap,
                    yo * wo,
                    x0..x1,
                    (y - pad[0]) * w + x0 * stride + kx - pad[1],
                );
            }
        }
    }
}

fn conv(c: &Conv, x: &[f32], h: usize, w: usize, (co, ho, wo): Shape) -> Vec<f32> {
    let hw = ho * wo;
    let mut y = vec![0.0f32; co * hw];
    let cin = x.len() / (h * w);
    let one = |o: usize, out: &mut [f32]| {
        out.fill(c.b[o]);
        let ins = if c.depthwise { o..o + 1 } else { 0..cin };
        for i in ins {
            let plane = &x[i * h * w..][..h * w];
            let kw = if c.depthwise { o } else { o * cin + i } * c.k * c.k;
            taps(
                (c.k, c.stride, c.pad),
                (h, w),
                (ho, wo),
                |tap, row, r, from| {
                    let v = c.w[kw + tap];
                    if v != 0.0 {
                        let src = plane[from..].iter().step_by(c.stride);
                        for (a, b) in out[row + r.start..row + r.end].iter_mut().zip(src) {
                            *a += v * b;
                        }
                    }
                },
            );
        }
        match c.act {
            Act::Linear => {}
            Act::Relu => out.iter_mut().for_each(|v| *v = v.max(0.0)),
            Act::Relu6 => out.iter_mut().for_each(|v| *v = v.clamp(0.0, 6.0)),
        }
    };
    let per = co.div_ceil(8);
    std::thread::scope(|s| {
        for (j, part) in y.chunks_mut(per * hw).enumerate() {
            let one = &one;
            s.spawn(move || {
                for (i, out) in part.chunks_mut(hw).enumerate() {
                    one(j * per + i, out);
                }
            });
        }
    });
    y
}

/// Integer convolution: `y = sat8((acc·m + 2^(S−1)) >> S)`, `m = mp` when `acc ≥ 0`, else `mn`.
#[derive(Debug, Clone, PartialEq)]
pub struct QConv {
    pub k: usize,
    pub stride: usize,
    pub pad: [usize; 4],
    pub depthwise: bool,
    pub w: Vec<i8>,
    pub b: Vec<i32>,
    pub mp: Vec<i16>,
    pub mn: Vec<i16>,
    pub shift: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum QOp {
    Conv(QConv),
    /// `y = (9a + 3b + 3c + d + 8) >> 4`, coordinates clamped.
    Up2,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QStep {
    pub op: QOp,
    pub inputs: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct QNet {
    pub shapes: Vec<Shape>,
    pub steps: Vec<QStep>,
    /// Scale of every channel of every tensor: real = scale · q.
    pub scales: Vec<Vec<f32>>,
    pub transposed: bool,
}

/// How activations are scaled.
#[derive(Debug, Clone, Copy)]
pub struct Calibration {
    /// Fraction of the largest magnitudes that may saturate.
    pub clip: f64,
    /// One scale per channel instead of one per tensor.
    pub per_channel: bool,
}

/// The magnitudes seen in calibration, per tensor and channel, in a fixed histogram.
pub struct Ranges {
    bins: Vec<Vec<Vec<u32>>>,
    max: Vec<f32>,
}

const BINS: usize = 2048;

impl Ranges {
    /// `max[t]`: an upper bound of tensor t (from a first pass).
    pub fn new(net: &Net, max: Vec<f32>) -> Ranges {
        Ranges {
            bins: net
                .shapes
                .iter()
                .map(|s| vec![vec![0; BINS]; s.0])
                .collect(),
            max,
        }
    }
    pub fn add(&mut self, net: &Net, tensors: &[Vec<f32>]) {
        for (t, x) in tensors.iter().enumerate() {
            let (_, h, w) = net.shapes[t];
            let g = (BINS - 1) as f32 / self.max[t].max(1e-9);
            for (c, p) in x.chunks(h * w).enumerate() {
                for v in p {
                    self.bins[t][c][((v.abs() * g) as usize).min(BINS - 1)] += 1;
                }
            }
        }
    }
    /// The largest magnitude to represent, per channel.
    fn limits(&self, t: usize, c: Calibration) -> Vec<f32> {
        let top = |h: &[u32]| -> f32 {
            let total: u64 = h.iter().map(|&v| v as u64).sum();
            let mut left = (total as f64 * c.clip) as u64;
            for (i, &n) in h.iter().enumerate().rev() {
                if (n as u64) > left {
                    return (i + 1) as f32 / (BINS - 1) as f32 * self.max[t];
                }
                left -= n as u64;
            }
            0.0
        };
        let mut all = vec![0u32; BINS];
        for h in &self.bins[t] {
            for (a, b) in all.iter_mut().zip(h) {
                *a += b;
            }
        }
        let whole = top(&all).max(1e-6);
        if c.per_channel {
            // A channel that hardly moves keeps a usable scale.
            self.bins[t]
                .iter()
                .map(|h| top(h).max(whole / 64.0))
                .collect()
        } else {
            vec![whole; self.bins[t].len()]
        }
    }
}

impl QNet {
    pub fn new(net: &Net, r: &Ranges, cal: Calibration) -> QNet {
        let mut scales: Vec<Vec<f32>> = (0..net.shapes.len())
            .map(|t| r.limits(t, cal).iter().map(|v| v / 127.0).collect())
            .collect();
        for (k, s) in net.steps.iter().enumerate() {
            if matches!(s.op, Op::Up2) {
                scales[k + 1] = scales[s.inputs[0]].clone();
            }
        }
        QNet::from_scales(net, scales)
    }

    /// Quantise the weights for the given activation scales.
    pub fn from_scales(net: &Net, scales: Vec<Vec<f32>>) -> QNet {
        let steps = net
            .steps
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let op = match &s.op {
                    Op::Up2 => QOp::Up2,
                    Op::Conv(c) => {
                        let si = cat(&s.inputs, &scales);
                        QOp::Conv(quantise(c, &si, &scales[k + 1]))
                    }
                };
                QStep {
                    op,
                    inputs: s.inputs.clone(),
                }
            })
            .collect();
        QNet {
            shapes: net.shapes.clone(),
            steps,
            scales,
            transposed: net.transposed,
        }
    }

    pub fn input(&self, x: &[f32]) -> Vec<i8> {
        let (_, h, w) = self.shapes[0];
        x.chunks(h * w)
            .zip(&self.scales[0])
            .flat_map(|(p, s)| {
                p.iter()
                    .map(move |v| (v / s).round().clamp(-128.0, 127.0) as i8)
            })
            .collect()
    }

    pub fn output(&self, y: &[i8]) -> Vec<f32> {
        let &(_, h, w) = self.shapes.last().unwrap();
        y.chunks(h * w)
            .zip(self.scales.last().unwrap())
            .flat_map(|(p, s)| p.iter().map(move |&v| v as f32 * s))
            .collect()
    }

    /// Every tensor, the input included.
    pub fn forward(&self, x: Vec<i8>) -> Vec<Vec<i8>> {
        let mut t = vec![x];
        for (k, s) in self.steps.iter().enumerate() {
            let x = cat(&s.inputs, &t);
            let (_, h, w) = self.shapes[s.inputs[0]];
            t.push(match &s.op {
                QOp::Up2 => x.chunks(h * w).flat_map(|p| up2(p, h, w)).collect(),
                QOp::Conv(c) => qconv(c, &x, h, w, self.shapes[k + 1]),
            });
        }
        t
    }
}

fn quantise(c: &Conv, si: &[f32], so: &[f32]) -> QConv {
    let (co, kk) = (c.b.len(), c.k * c.k);
    let per = c.w.len() / co;
    let mut q = QConv {
        k: c.k,
        stride: c.stride,
        pad: c.pad,
        depthwise: c.depthwise,
        w: Vec::with_capacity(c.w.len()),
        b: Vec::with_capacity(co),
        mp: Vec::with_capacity(co),
        mn: Vec::with_capacity(co),
        shift: 0,
    };
    let mut gain = Vec::with_capacity(co);
    for o in 0..co {
        let real: Vec<f32> = c.w[o * per..][..per]
            .iter()
            .enumerate()
            .map(|(j, v)| v * si[if c.depthwise { o } else { j / kk }])
            .collect();
        let sw = real.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1e-12) / 127.0;
        q.w.extend(real.iter().map(|v| (v / sw).round() as i8));
        q.b.push((c.b[o] / sw).round().clamp(-1e9, 1e9) as i32);
        gain.push(sw / so[o]);
    }
    let top = gain.iter().fold(0.0f32, |a, &v| a.max(v));
    // The largest shift that keeps every multiplier in i16.
    q.shift = ((32767.0 / top).log2().floor() as i32).clamp(1, 40);
    for g in gain {
        let m = (g as f64 * (q.shift as f64).exp2()).round() as i16;
        q.mp.push(m);
        q.mn.push(if c.act == Act::Linear { m } else { 0 });
    }
    q
}

pub fn qconv(c: &QConv, x: &[i8], h: usize, w: usize, (co, ho, wo): Shape) -> Vec<i8> {
    let hw = ho * wo;
    let cin = x.len() / (h * w);
    let mut y = vec![0i8; co * hw];
    let one = |o: usize, out: &mut [i8]| {
        let mut acc = vec![c.b[o]; hw];
        let ins = if c.depthwise { o..o + 1 } else { 0..cin };
        for i in ins {
            let plane = &x[i * h * w..][..h * w];
            let kw = if c.depthwise { o } else { o * cin + i } * c.k * c.k;
            taps(
                (c.k, c.stride, c.pad),
                (h, w),
                (ho, wo),
                |tap, row, r, from| {
                    let v = c.w[kw + tap] as i32;
                    if v != 0 {
                        let src = plane[from..].iter().step_by(c.stride);
                        for (a, b) in acc[row + r.start..row + r.end].iter_mut().zip(src) {
                            *a += v * *b as i32;
                        }
                    }
                },
            );
        }
        for (d, a) in out.iter_mut().zip(acc) {
            let m = if a >= 0 { c.mp[o] } else { c.mn[o] } as i64;
            *d = rshift_round(a as i64 * m, c.shift).clamp(-128, 127) as i8;
        }
    };
    let per = co.div_ceil(8);
    std::thread::scope(|s| {
        for (j, part) in y.chunks_mut(per * hw).enumerate() {
            let one = &one;
            s.spawn(move || {
                for (i, out) in part.chunks_mut(hw).enumerate() {
                    one(j * per + i, out);
                }
            });
        }
    });
    y
}

pub fn up2(p: &[i8], h: usize, w: usize) -> Vec<i8> {
    // For output i: the near input (weight 3) and the far one (weight 1).
    let near = |i: usize, n: usize| {
        let a = i / 2;
        let b = if i % 2 == 0 {
            a.saturating_sub(1)
        } else {
            (a + 1).min(n - 1)
        };
        (a, b)
    };
    let mut y = Vec::with_capacity(4 * h * w);
    for i in 0..2 * h {
        let (a, b) = near(i, h);
        for j in 0..2 * w {
            let (c, d) = near(j, w);
            let v = |r: usize, s: usize| p[r * w + s] as i32;
            y.push(((9 * v(a, c) + 3 * v(a, d) + 3 * v(b, c) + v(b, d) + 8) >> 4) as i8);
        }
    }
    y
}

/// Undo [`Net::fuse_last_upsample`]: [c·4][h][w] → [c][2h][2w].
pub fn pixels(x: &[f32], (c4, h, w): Shape) -> Vec<f32> {
    let mut y = vec![0.0; c4 * h * w];
    for (k, p) in x.chunks(h * w).enumerate() {
        let (c, dy, dx) = (k / 4, k / 2 % 2, k % 2);
        for i in 0..h {
            for j in 0..w {
                y[((c * 2 * h) + 2 * i + dy) * 2 * w + 2 * j + dx] = p[i * w + j];
            }
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as f32 / u32::MAX as f32 * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn fused_upsample_is_exact_inside() {
        let mut net = Net {
            shapes: vec![(3, 6, 8), (3, 12, 16), (2, 12, 16)],
            steps: vec![
                Step {
                    op: Op::Up2,
                    inputs: vec![0],
                },
                Step {
                    op: Op::Conv(Conv {
                        k: 3,
                        stride: 1,
                        pad: [1; 4],
                        depthwise: false,
                        w: noise(54, 5),
                        b: vec![0.1, -0.2],
                        act: Act::Linear,
                    }),
                    inputs: vec![1],
                },
            ],
            transposed: false,
        };
        let x = noise(3 * 48, 9);
        let a = net.forward(x.clone()).pop().unwrap();
        net.fuse_last_upsample().unwrap();
        let b = pixels(&net.forward(x).pop().unwrap(), net.shapes[1]);
        for c in 0..2 {
            for i in 2..10 {
                for j in 2..14 {
                    let k = (c * 12 + i) * 16 + j;
                    assert!((a[k] - b[k]).abs() < 1e-5, "{c} {i} {j}: {} {}", a[k], b[k]);
                }
            }
        }
    }

    #[test]
    fn int8_follows_fp32() {
        let c = Conv {
            k: 5,
            stride: 2,
            pad: [1, 1, 2, 2],
            depthwise: true,
            w: noise(4 * 25, 3),
            b: vec![0.3, 0.0, -0.5, 1.0],
            act: Act::Relu6,
        };
        let net = Net {
            shapes: vec![(4, 12, 16), (4, 6, 8)],
            steps: vec![Step {
                op: Op::Conv(c),
                inputs: vec![0],
            }],
            transposed: false,
        };
        let x = noise(4 * 12 * 16, 7);
        let f = net.forward(x.clone());
        let max = f
            .iter()
            .map(|t| t.iter().fold(0.0f32, |a, v| a.max(v.abs())));
        let mut r = Ranges::new(&net, max.collect());
        r.add(&net, &f);
        let q = QNet::new(
            &net,
            &r,
            Calibration {
                clip: 0.0,
                per_channel: true,
            },
        );
        let y = q.output(q.forward(q.input(&x)).last().unwrap());
        for (a, b) in y.iter().zip(&f[1]) {
            assert!((a - b).abs() < 0.12, "{a} {b}");
        }
    }
}
