//! YuNet (OpenCV zoo `face_detection_yunet_2026may.onnx`, MIT; same weights as `2023mar`) as a small graph of convs, max-pools, 2× nearest
//! upsamples and adds, with an fp32 reference forward pass, the OpenCV decode (boxes, 5 landmarks, score =
//! √(cls·obj)), NMS, and the 5-point similarity alignment to SFace's 112×112 input.
//!
//! The network is fully convolutional: any input whose sides are multiples of 32 works (OpenCV pads the image to
//! that). Input is BGR in 0..255 with no normalisation; for the IR camera the three channels are the same grey plane,
//! so the first conv is folded to one input channel (exact).

use crate::onnx::Graph;

#[derive(Debug, Clone)]
pub struct YConv {
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub groups: usize,
    /// [cout][cin/groups][k][k]
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub relu: bool,
}

#[derive(Debug, Clone)]
pub enum Op {
    Conv(YConv),
    MaxPool2,
    Upsample2,
    Add,
}

#[derive(Debug, Clone)]
pub struct Step {
    pub op: Op,
    /// Tensor ids (0 = network input; step i writes tensor i + 1).
    pub inputs: Vec<usize>,
}

/// One feature map, CHW.
#[derive(Debug, Clone)]
pub struct T {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub d: Vec<f32>,
}

pub const STRIDES: [usize; 3] = [8, 16, 32];
/// Head names in output order per stride.
pub const HEADS: [&str; 4] = ["cls", "obj", "bbox", "kps"];

#[derive(Debug, Clone)]
pub struct YuNet {
    pub steps: Vec<Step>,
    /// heads[level][head] = tensor id of that head's output (cls, obj before sigmoid).
    pub heads: [[usize; 4]; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct Face {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub score: f32,
    /// right eye, left eye, nose tip, right mouth corner, left mouth corner (the person's right = image left).
    pub kps: [(f32, f32); 5],
}

impl YuNet {
    pub fn from_onnx(g: &Graph) -> Result<YuNet, String> {
        use std::collections::HashMap;
        let mut id: HashMap<String, usize> = HashMap::new();
        id.insert("input".into(), 0);
        let mut uses: HashMap<&str, usize> = HashMap::new();
        for n in &g.nodes {
            for i in &n.inputs {
                *uses.entry(i.as_str()).or_default() += 1;
            }
        }
        let mut steps: Vec<Step> = Vec::new();
        let mut sigmoid_src: HashMap<String, usize> = HashMap::new();
        let get = |id: &HashMap<String, usize>, k: &str| {
            id.get(k)
                .copied()
                .ok_or_else(|| format!("unknown tensor {k}"))
        };
        for n in &g.nodes {
            match n.op.as_str() {
                "Conv" => {
                    let w = g.inits.get(&n.inputs[1]).ok_or("conv weight")?;
                    let (cout, cpg, k) =
                        (w.dims[0] as usize, w.dims[1] as usize, w.dims[2] as usize);
                    let groups = n.int("group", 1) as usize;
                    let b = match n.inputs.get(2) {
                        Some(b) => g.inits.get(b).ok_or("conv bias")?.data.clone(),
                        None => vec![0.0; cout],
                    };
                    let stride = n.ints("strides").first().copied().unwrap_or(1) as usize;
                    let pad = n.ints("pads").first().copied().unwrap_or(0) as usize;
                    let mut c = YConv {
                        cin: cpg * groups,
                        cout,
                        k,
                        stride,
                        pad,
                        groups,
                        w: w.data.clone(),
                        b,
                        relu: false,
                    };
                    let src = get(&id, &n.inputs[0])?;
                    if src == 0 {
                        // BGR → grey: the three input planes are equal, so sum the weights over input channels.
                        let mut w1 = vec![0f32; cout * k * k];
                        for o in 0..cout {
                            for i in 0..c.cin {
                                for t in 0..k * k {
                                    w1[o * k * k + t] += c.w[(o * c.cin + i) * k * k + t];
                                }
                            }
                        }
                        c.cin = 1;
                        c.w = w1;
                    }
                    steps.push(Step {
                        op: Op::Conv(c),
                        inputs: vec![src],
                    });
                    id.insert(n.outputs[0].clone(), steps.len());
                }
                "Relu" => {
                    let src = get(&id, &n.inputs[0])?;
                    match steps.get_mut(src.wrapping_sub(1)) {
                        Some(Step {
                            op: Op::Conv(c), ..
                        }) if uses.get(n.inputs[0].as_str()) == Some(&1) => c.relu = true,
                        _ => {
                            return Err(format!(
                                "Relu on {} not after a single-use conv",
                                n.inputs[0]
                            ));
                        }
                    }
                    id.insert(n.outputs[0].clone(), src);
                }
                "MaxPool" => {
                    if n.ints("kernel_shape") != [2, 2] || n.ints("strides") != [2, 2] {
                        return Err("MaxPool other than 2×2/2".into());
                    }
                    steps.push(Step {
                        op: Op::MaxPool2,
                        inputs: vec![get(&id, &n.inputs[0])?],
                    });
                    id.insert(n.outputs[0].clone(), steps.len());
                }
                "Resize" => {
                    steps.push(Step {
                        op: Op::Upsample2,
                        inputs: vec![get(&id, &n.inputs[0])?],
                    });
                    id.insert(n.outputs[0].clone(), steps.len());
                }
                "Add" => {
                    let ins = vec![get(&id, &n.inputs[0])?, get(&id, &n.inputs[1])?];
                    steps.push(Step {
                        op: Op::Add,
                        inputs: ins,
                    });
                    id.insert(n.outputs[0].clone(), steps.len());
                }
                "Transpose" | "Reshape" => {
                    let src = get(&id, &n.inputs[0])?;
                    id.insert(n.outputs[0].clone(), src);
                }
                "Sigmoid" => {
                    let src = get(&id, &n.inputs[0])?;
                    sigmoid_src.insert(n.outputs[0].clone(), src);
                    id.insert(n.outputs[0].clone(), src);
                }
                op => return Err(format!("unsupported op {op}")),
            }
        }
        let mut heads = [[0usize; 4]; 3];
        for (l, s) in STRIDES.iter().enumerate() {
            for (h, name) in HEADS.iter().enumerate() {
                heads[l][h] = get(&id, &format!("{name}_{s}"))?;
            }
        }
        Ok(YuNet { steps, heads })
    }

    pub fn macs(&self, h: usize, w: usize) -> usize {
        let mut shapes = vec![(1usize, h, w)];
        let mut total = 0;
        for s in &self.steps {
            let (c, ih, iw) = shapes[s.inputs[0]];
            let out = match &s.op {
                Op::Conv(k) => {
                    let (oh, ow) = (
                        (ih + 2 * k.pad - k.k) / k.stride + 1,
                        (iw + 2 * k.pad - k.k) / k.stride + 1,
                    );
                    total += k.cout * (k.cin / k.groups) * k.k * k.k * oh * ow;
                    (k.cout, oh, ow)
                }
                Op::MaxPool2 => (c, ih / 2, iw / 2),
                Op::Upsample2 => (c, ih * 2, iw * 2),
                Op::Add => (c, ih, iw),
            };
            shapes.push(out);
        }
        total
    }

    /// fp32 forward on a grey image (h, w multiples of 32). Returns every tensor (index 0 = input).
    pub fn forward(&self, grey: &[f32], h: usize, w: usize) -> Vec<T> {
        let mut ts: Vec<T> = vec![T {
            c: 1,
            h,
            w,
            d: grey.to_vec(),
        }];
        for s in &self.steps {
            let x = &ts[s.inputs[0]];
            let y = match &s.op {
                Op::Conv(c) => conv(c, x),
                Op::MaxPool2 => maxpool2(x),
                Op::Upsample2 => upsample2(x),
                Op::Add => {
                    let b = &ts[s.inputs[1]];
                    assert_eq!((x.c, x.h, x.w), (b.c, b.h, b.w));
                    T {
                        c: x.c,
                        h: x.h,
                        w: x.w,
                        d: x.d.iter().zip(&b.d).map(|(p, q)| p + q).collect(),
                    }
                }
            };
            ts.push(y);
        }
        ts
    }

    /// OpenCV's decode: per stride s and grid cell (r, c), score = √(clamp(σ(cls))·clamp(σ(obj))), box centre
    /// ((c + dx)·s, (r + dy)·s), size (e^dw·s, e^dh·s), landmarks ((c + kx)·s, (r + ky)·s). `head` gives a head's
    /// raw (pre-sigmoid) CHW map.
    pub fn decode(&self, head: impl Fn(usize, usize) -> T, min_score: f32) -> Vec<Face> {
        let mut out = Vec::new();
        for (l, &s) in STRIDES.iter().enumerate() {
            let (cls, obj, bb, kp) = (head(l, 0), head(l, 1), head(l, 2), head(l, 3));
            let (rows, cols) = (cls.h, cls.w);
            let n = rows * cols;
            let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
            for r in 0..rows {
                for c in 0..cols {
                    let i = r * cols + c;
                    let score =
                        (sig(cls.d[i]).clamp(0.0, 1.0) * sig(obj.d[i]).clamp(0.0, 1.0)).sqrt();
                    if score < min_score {
                        continue;
                    }
                    let sf = s as f32;
                    let (cx, cy) = ((c as f32 + bb.d[i]) * sf, (r as f32 + bb.d[n + i]) * sf);
                    let (w, h) = (bb.d[2 * n + i].exp() * sf, bb.d[3 * n + i].exp() * sf);
                    let mut kps = [(0f32, 0f32); 5];
                    for (k, p) in kps.iter_mut().enumerate() {
                        *p = (
                            (c as f32 + kp.d[2 * k * n + i]) * sf,
                            (r as f32 + kp.d[(2 * k + 1) * n + i]) * sf,
                        );
                    }
                    out.push(Face {
                        x: cx - w / 2.0,
                        y: cy - h / 2.0,
                        w,
                        h,
                        score,
                        kps,
                    });
                }
            }
        }
        nms(out, 0.3)
    }

    /// Detect on a grey frame of `fw`×`fh`, downscaled by `scale` (box filter) and zero-padded to multiples of 32.
    /// Coordinates are returned in the original frame.
    pub fn detect(
        &self,
        frame: &[u8],
        fw: usize,
        fh: usize,
        scale: usize,
        min_score: f32,
    ) -> Vec<Face> {
        let (img, h, w) = prepare(frame, fw, fh, scale);
        let ts = self.forward(&img, h, w);
        let mut f = self.decode(|l, k| ts[self.heads[l][k]].clone(), min_score);
        for face in &mut f {
            let s = scale as f32;
            face.x *= s;
            face.y *= s;
            face.w *= s;
            face.h *= s;
            for p in &mut face.kps {
                p.0 *= s;
                p.1 *= s;
            }
        }
        f
    }
}

/// Grey frame → (input plane in 0..255, padded h, padded w).
pub fn prepare(frame: &[u8], fw: usize, fh: usize, scale: usize) -> (Vec<f32>, usize, usize) {
    let (w0, h0) = (fw / scale, fh / scale);
    let (w, h) = (w0.div_ceil(32) * 32, h0.div_ceil(32) * 32);
    let mut img = vec![0f32; w * h];
    for y in 0..h0 {
        for x in 0..w0 {
            let mut s = 0u32;
            for dy in 0..scale {
                for dx in 0..scale {
                    s += frame[(y * scale + dy) * fw + x * scale + dx] as u32;
                }
            }
            img[y * w + x] = (s as f32 / (scale * scale) as f32).round();
        }
    }
    (img, h, w)
}

fn iou(a: &Face, b: &Face) -> f32 {
    let (x0, y0) = (a.x.max(b.x), a.y.max(b.y));
    let (x1, y1) = ((a.x + a.w).min(b.x + b.w), (a.y + a.h).min(b.y + b.h));
    let i = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    i / (a.w * a.h + b.w * b.h - i)
}

pub fn nms(mut v: Vec<Face>, thr: f32) -> Vec<Face> {
    v.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut keep: Vec<Face> = Vec::new();
    for f in v {
        if keep.iter().all(|k| iou(k, &f) <= thr) {
            keep.push(f);
        }
    }
    keep
}

fn par_channels(cout: usize, n: usize, f: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
    let mut y = vec![0f32; cout * n];
    let threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(4)
        .min(cout);
    let per = cout.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, chunk) in y.chunks_mut(per * n).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, yo) in chunk.chunks_mut(n).enumerate() {
                    f(t * per + j, yo);
                }
            });
        }
    });
    y
}

/// CHW conv + bias (+ ReLU) in fp32.
pub fn conv(c: &YConv, x: &T) -> T {
    let (ih, iw, k) = (x.h, x.w, c.k);
    let (oh, ow) = (
        (ih + 2 * c.pad - k) / c.stride + 1,
        (iw + 2 * c.pad - k) / c.stride + 1,
    );
    let n = oh * ow;
    let (cpg_in, cpg_out) = (c.cin / c.groups, c.cout / c.groups);
    let d = par_channels(c.cout, n, |o, yo| {
        if k == 1 && c.groups == 1 && c.stride == 1 {
            yo.fill(c.b[o]);
            for i in 0..c.cin {
                let w = c.w[o * c.cin + i];
                for (a, b) in yo.iter_mut().zip(&x.d[i * n..(i + 1) * n]) {
                    *a += w * b;
                }
            }
        } else {
            let g = o / cpg_out;
            let wo = &c.w[o * cpg_in * k * k..(o + 1) * cpg_in * k * k];
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut acc = c.b[o];
                    for ci in 0..cpg_in {
                        let xc = &x.d[(g * cpg_in + ci) * ih * iw..];
                        for ky in 0..k {
                            let iy = (oy * c.stride + ky) as isize - c.pad as isize;
                            if iy < 0 || iy >= ih as isize {
                                continue;
                            }
                            for kx in 0..k {
                                let ix = (ox * c.stride + kx) as isize - c.pad as isize;
                                if ix < 0 || ix >= iw as isize {
                                    continue;
                                }
                                acc +=
                                    wo[(ci * k + ky) * k + kx] * xc[iy as usize * iw + ix as usize];
                            }
                        }
                    }
                    yo[oy * ow + ox] = acc;
                }
            }
        }
        if c.relu {
            for v in yo.iter_mut() {
                *v = v.max(0.0);
            }
        }
    });
    T {
        c: c.cout,
        h: oh,
        w: ow,
        d,
    }
}

pub fn maxpool2(x: &T) -> T {
    let (h, w) = (x.h / 2, x.w / 2);
    let mut d = vec![0f32; x.c * h * w];
    for c in 0..x.c {
        for y in 0..h {
            for xx in 0..w {
                let p = |dy: usize, dx: usize| x.d[(c * x.h + 2 * y + dy) * x.w + 2 * xx + dx];
                d[(c * h + y) * w + xx] = p(0, 0).max(p(0, 1)).max(p(1, 0)).max(p(1, 1));
            }
        }
    }
    T { c: x.c, h, w, d }
}

pub fn upsample2(x: &T) -> T {
    let (h, w) = (x.h * 2, x.w * 2);
    let mut d = vec![0f32; x.c * h * w];
    for c in 0..x.c {
        for y in 0..h {
            for xx in 0..w {
                d[(c * h + y) * w + xx] = x.d[(c * x.h + y / 2) * x.w + xx / 2];
            }
        }
    }
    T { c: x.c, h, w, d }
}

/// SFace's reference landmarks in its 112×112 input (OpenCV `FaceRecognizerSF::alignCrop`).
pub const REF_112: [(f32, f32); 5] = [
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
];

/// Least-squares similarity transform (rotation + uniform scale + shift, no reflection) mapping `src` to `dst`:
/// returns [a, b, tx, ty] with dst ≈ (a·x − b·y + tx, b·x + a·y + ty).
pub fn similarity(src: &[(f32, f32); 5], dst: &[(f32, f32); 5]) -> [f32; 4] {
    let m = |p: &[(f32, f32); 5]| {
        let (sx, sy) = p.iter().fold((0.0, 0.0), |a, q| (a.0 + q.0, a.1 + q.1));
        (sx / 5.0, sy / 5.0)
    };
    let (ms, md) = (m(src), m(dst));
    let (mut num_a, mut num_b, mut den) = (0f32, 0f32, 0f32);
    for (s, d) in src.iter().zip(dst) {
        let (x, y, u, v) = (s.0 - ms.0, s.1 - ms.1, d.0 - md.0, d.1 - md.1);
        num_a += x * u + y * v;
        num_b += x * v - y * u;
        den += x * x + y * y;
    }
    let (a, b) = (num_a / den, num_b / den);
    [
        a,
        b,
        md.0 - (a * ms.0 - b * ms.1),
        md.1 - (b * ms.0 + a * ms.1),
    ]
}

/// The 112×112 SFace input for `face`: similarity-warp the frame (bilinear, zero outside).
pub fn align(frame: &[u8], fw: usize, fh: usize, face: &Face) -> Vec<u8> {
    let [a, b, tx, ty] = similarity(&face.kps, &REF_112);
    // inverse: x = (a(u − tx) + b(v − ty)) / (a² + b²), y = (−b(u − tx) + a(v − ty)) / (a² + b²)
    let r = a * a + b * b;
    let n = crate::sface::INPUT;
    let mut out = vec![0u8; n * n];
    for v in 0..n {
        for u in 0..n {
            let (du, dv) = (u as f32 - tx, v as f32 - ty);
            let (x, y) = ((a * du + b * dv) / r, (-b * du + a * dv) / r);
            let (x0, y0) = (x.floor(), y.floor());
            let (fx, fy) = (x - x0, y - y0);
            let px = |xx: f32, yy: f32| {
                if xx < 0.0 || yy < 0.0 || xx >= fw as f32 || yy >= fh as f32 {
                    0.0
                } else {
                    frame[yy as usize * fw + xx as usize] as f32
                }
            };
            let val = px(x0, y0) * (1.0 - fx) * (1.0 - fy)
                + px(x0 + 1.0, y0) * fx * (1.0 - fy)
                + px(x0, y0 + 1.0) * (1.0 - fx) * fy
                + px(x0 + 1.0, y0 + 1.0) * fx * fy;
            out[v * n + u] = val.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}
