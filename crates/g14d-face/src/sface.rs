//! SFace (OpenCV zoo `face_recognition_sface_2021dec.onnx`) as a plain layer list with every BatchNormalization
//! folded away, plus an fp32 reference forward pass.
//!
//! The ONNX graph is: (x − 127.5)·0.0078125 → conv3×3 → 13 × (dw3×3, pw1×1), each conv followed by BN + PReLU →
//! BN → Dropout → Flatten → Gemm 50176→128 → BN. For an IR camera the three input channels are the same grey
//! plane, so the first conv is folded to one input channel (sum over input channels; exact).

use crate::onnx::{Graph, Node, Tensor};

pub const INPUT: usize = 112;
pub const EMBED: usize = 128;

#[derive(Debug, Clone)]
pub struct Conv {
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub groups: usize,
    /// [cout][cin/groups][k][k], BN folded in.
    pub w: Vec<f32>,
    /// [cout], BN folded in.
    pub b: Vec<f32>,
    /// PReLU slope per output channel.
    pub prelu: Vec<f32>,
    /// Input spatial size (square).
    pub hw_in: usize,
}

impl Conv {
    pub fn hw_out(&self) -> usize {
        (self.hw_in + 2 * self.pad - self.k) / self.stride + 1
    }
    pub fn macs(&self) -> usize {
        self.cout * (self.cin / self.groups) * self.k * self.k * self.hw_out() * self.hw_out()
    }
    pub fn is_depthwise(&self) -> bool {
        self.groups > 1 && self.groups == self.cin
    }
}

#[derive(Debug, Clone)]
pub struct SFace {
    pub convs: Vec<Conv>,
    /// [EMBED][c·49 + y·7 + x], both trailing BNs folded in.
    pub fc_w: Vec<f32>,
    pub fc_b: Vec<f32>,
    pub fc_in: usize,
}

fn get<'a>(g: &'a Graph, name: &str) -> Result<&'a Tensor, String> {
    g.inits
        .get(name)
        .ok_or_else(|| format!("missing initializer {name}"))
}

/// BN as y = x·s + t.
fn bn(g: &Graph, n: &Node) -> Result<(Vec<f32>, Vec<f32>), String> {
    let eps = n.float("epsilon", 1e-5);
    let (gam, bet, mean, var) = (
        get(g, &n.inputs[1])?,
        get(g, &n.inputs[2])?,
        get(g, &n.inputs[3])?,
        get(g, &n.inputs[4])?,
    );
    let s: Vec<f32> = gam
        .data
        .iter()
        .zip(&var.data)
        .map(|(g, v)| g / (v + eps).sqrt())
        .collect();
    let t = bet
        .data
        .iter()
        .zip(&mean.data)
        .zip(&s)
        .map(|((b, m), s)| b - m * s)
        .collect();
    Ok((s, t))
}

impl SFace {
    pub fn from_onnx(g: &Graph) -> Result<SFace, String> {
        let ops: Vec<&Node> = g.nodes.iter().collect();
        let mut i = 0;
        let expect = |i: usize, op: &str| -> Result<&Node, String> {
            let n = ops.get(i).ok_or("graph ended early")?;
            if n.op != op {
                return Err(format!("node {i}: expected {op}, got {}", n.op));
            }
            Ok(n)
        };
        let sub = get(g, &expect(0, "Sub")?.inputs[1])?.data[0];
        let mul = get(g, &expect(1, "Mul")?.inputs[1])?.data[0];
        if (sub - 127.5).abs() > 1e-6 || (mul - 0.0078125).abs() > 1e-9 {
            return Err(format!("unexpected input normalisation {sub} {mul}"));
        }
        i += 2;
        let mut convs = Vec::new();
        let mut hw = INPUT;
        let mut cin = 3;
        while ops.get(i).map(|n| n.op.as_str()) == Some("Conv") {
            let c = expect(i, "Conv")?;
            let wt = get(g, &c.inputs[1])?;
            let (cout, cpg, k) = (
                wt.dims[0] as usize,
                wt.dims[1] as usize,
                wt.dims[2] as usize,
            );
            let groups = c.int("group", 1) as usize;
            let stride = c.ints("strides").first().copied().unwrap_or(1) as usize;
            let pad = c.ints("pads").first().copied().unwrap_or(0) as usize;
            if c.inputs.len() > 2 {
                return Err("conv with bias not expected".into());
            }
            let (s, t) = bn(g, expect(i + 1, "BatchNormalization")?)?;
            let prelu = get(g, &expect(i + 2, "PRelu")?.inputs[1])?.data.clone();
            let mut w = wt.data.clone();
            let per = cpg * k * k;
            for o in 0..cout {
                for v in &mut w[o * per..(o + 1) * per] {
                    *v *= s[o];
                }
            }
            let mut conv = Conv {
                cin,
                cout,
                k,
                stride,
                pad,
                groups,
                w,
                b: t,
                prelu,
                hw_in: hw,
            };
            if convs.is_empty() {
                // Grey input replicated to 3 channels: fold to one input channel.
                let mut w1 = vec![0f32; cout * k * k];
                for o in 0..cout {
                    for ci in 0..cpg {
                        for p in 0..k * k {
                            w1[o * k * k + p] += conv.w[(o * cpg + ci) * k * k + p];
                        }
                    }
                }
                conv.w = w1;
                conv.cin = 1;
            }
            hw = conv.hw_out();
            cin = cout;
            convs.push(conv);
            i += 3;
        }
        let (s1, t1) = bn(g, expect(i, "BatchNormalization")?)?;
        expect(i + 1, "Dropout")?;
        expect(i + 2, "Flatten")?;
        let gemm = expect(i + 3, "Gemm")?;
        if gemm.int("transB", 0) != 1 {
            return Err("Gemm transB=1 expected".into());
        }
        let (s2, t2) = bn(g, expect(i + 4, "BatchNormalization")?)?;
        let wt = get(g, &gemm.inputs[1])?;
        let bias = get(g, &gemm.inputs[2])?;
        let (nout, nin) = (wt.dims[0] as usize, wt.dims[1] as usize);
        let plane = hw * hw;
        if nout != EMBED || nin != cin * plane {
            return Err(format!("Gemm shape {nout}x{nin}"));
        }
        let mut fc_w = wt.data.clone();
        let mut fc_b = bias.data.clone();
        for o in 0..nout {
            let row = &mut fc_w[o * nin..(o + 1) * nin];
            let mut extra = 0f64;
            for c in 0..cin {
                for p in 0..plane {
                    let w = row[c * plane + p];
                    extra += (w * t1[c]) as f64;
                    row[c * plane + p] = w * s1[c];
                }
            }
            fc_b[o] += extra as f32;
            for v in row.iter_mut() {
                *v *= s2[o];
            }
            fc_b[o] = fc_b[o] * s2[o] + t2[o];
        }
        Ok(SFace {
            convs,
            fc_w,
            fc_b,
            fc_in: nin,
        })
    }

    /// fp32 reference. `grey` is a 112×112 grey image (0..255), row-major. Returns the raw 128-d embedding and,
    /// if `taps` is given, every conv layer's output (after PReLU) for calibration.
    pub fn forward(&self, grey: &[u8], mut taps: Option<&mut Vec<Vec<f32>>>) -> Vec<f32> {
        let mut x: Vec<f32> = grey
            .iter()
            .map(|&v| (v as f32 - 127.5) * 0.0078125)
            .collect();
        for c in &self.convs {
            x = conv_f32(c, &x);
            if let Some(t) = taps.as_deref_mut() {
                t.push(x.clone());
            }
        }
        fc_f32(&self.fc_w, &self.fc_b, &x)
    }
}

/// CHW conv + bias + PReLU in fp32.
pub fn conv_f32(c: &Conv, x: &[f32]) -> Vec<f32> {
    let (hi, ho, k) = (c.hw_in, c.hw_out(), c.k);
    if k == 1 && c.groups == 1 && c.stride == 1 {
        let n = hi * hi;
        let mut y = vec![0f32; c.cout * n];
        for o in 0..c.cout {
            let yo = &mut y[o * n..(o + 1) * n];
            yo.fill(c.b[o]);
            for i in 0..c.cin {
                let w = c.w[o * c.cin + i];
                for (a, b) in yo.iter_mut().zip(&x[i * n..(i + 1) * n]) {
                    *a += w * b;
                }
            }
            for v in yo.iter_mut() {
                if *v < 0.0 {
                    *v *= c.prelu[o];
                }
            }
        }
        return y;
    }
    let cpg_in = c.cin / c.groups;
    let cpg_out = c.cout / c.groups;
    let mut y = vec![0f32; c.cout * ho * ho];
    for o in 0..c.cout {
        let g = o / cpg_out;
        let wo = &c.w[o * cpg_in * k * k..(o + 1) * cpg_in * k * k];
        for oy in 0..ho {
            for ox in 0..ho {
                let mut acc = c.b[o];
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
                            acc += wo[(ci * k + ky) * k + kx] * xc[iy as usize * hi + ix as usize];
                        }
                    }
                }
                y[(o * ho + oy) * ho + ox] = if acc >= 0.0 { acc } else { acc * c.prelu[o] };
            }
        }
    }
    y
}

pub fn fc_f32(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    let n = x.len();
    (0..b.len())
        .map(|o| b[o] + dot(&w[o * n..(o + 1) * n], x))
        .collect()
}

/// Dot product with 16 independent partial sums, so it compiles to SIMD (a plain `sum()` is a serial chain).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ac, bc) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ac
        .remainder()
        .iter()
        .zip(bc.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ac.zip(bc) {
        for k in 0..16 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f32>() + tail
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}
