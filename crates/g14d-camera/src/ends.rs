//! The fp32 ends of the segmentation network on one CPU core: what [`crate::segment::Model::front`] and
//! [`crate::segment::Model::back`] compute, written for speed. Planar images, rows of `f32` the compiler vectorises
//! (AVX2 when the CPU has it).

use crate::graph::Graph;
use g14d_npu::ops::cnn::Shape;

/// A convolution with plain weights `[cout][cin][k][k]`.
struct Conv {
    k: usize,
    stride: usize,
    /// Top and left.
    pad: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

/// Zeros around every plane row, enough for the taps of a 3×3.
const EDGE: usize = 2;

macro_rules! wide {
    ($(#[$m:meta])* fn $name:ident / $avx:ident ($($a:ident: $t:ty),*) $body:block) => {
        $(#[$m])*
        fn $name($($a: $t),*) {
            #[inline(always)]
            fn body($($a: $t),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn $avx($($a: $t),*) { body($($a),*) }
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: the CPU has AVX2.
                    return unsafe { $avx($($a),*) };
                }
            }
            body($($a),*)
        }
    };
}

wide! {
    /// out += v · x
    fn axpy / axpy_avx2(out: &mut [f32], x: &[f32], v: f32) {
        for (o, x) in out.iter_mut().zip(x) {
            *o += v * x;
        }
    }
}

#[inline(always)]
fn tanh(x: f32) -> f32 {
    let x = x.clamp(-7.9, 7.9);
    let q = x * x;
    let p = -2.760_768_5e-16;
    let p = p * q + 2.000_188e-13;
    let p = p * q - 8.604_672e-11;
    let p = p * q + 5.122_297e-8;
    let p = p * q + 1.485_722_4e-5;
    let p = p * q + 6.372_619e-4;
    let p = p * q + 4.893_524_6e-3;
    let d = 1.198_258_4e-6;
    let d = d * q + 1.185_347_1e-4;
    let d = d * q + 2.268_434_6e-3;
    let d = d * q + 4.893_525e-3;
    x * p / d
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    0.5 * tanh(0.5 * x) + 0.5
}

wide! {
    /// x + k · sigmoid(gate) · tanh(cand)
    fn gru / gru_avx2(x: &mut [f32], gate: &[f32], cand: &[f32], k: f32) {
        for ((x, g), c) in x.iter_mut().zip(gate).zip(cand) {
            *x += k * sigmoid(*g) * tanh(*c);
        }
    }
}

wide! {
    fn alpha / alpha_avx2(out: &mut [u8], x: &[f32]) {
        for (o, x) in out.iter_mut().zip(x) {
            *o = (255.0 * sigmoid(*x) + 0.5) as i32 as u8;
        }
    }
}

wide! {
    /// Clamp to 0..hi.
    fn relu / relu_avx2(x: &mut [f32], hi: f32) {
        for x in x.iter_mut() {
            *x = x.max(0.0).min(hi);
        }
    }
}

/// Planes with zeros around every row, split into `stride` phases of the columns.
struct Padded {
    data: Vec<f32>,
    stride: usize,
    h: usize,
    /// Floats of one phase of one row.
    line: usize,
}

impl Padded {
    fn new(x: &[f32], (c, h, w): Shape, stride: usize) -> Padded {
        let line = w / stride + 2 * EDGE;
        let mut data = vec![0.0; c * h * stride * line];
        for (row, d) in x.chunks(w).zip(data.chunks_mut(stride * line)) {
            if stride == 1 {
                d[EDGE..EDGE + w].copy_from_slice(row);
            } else {
                let (even, odd) = d.split_at_mut(line);
                for ((p, e), o) in row
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(&mut even[EDGE..])
                    .zip(&mut odd[EDGE..])
                {
                    (*e, *o) = (p[0], p[1]);
                }
            }
        }
        Padded {
            data,
            stride,
            h,
            line,
        }
    }
    /// Columns `x · stride + at` for x = 0.. of row `y` of plane `c`.
    fn row(&self, c: usize, y: usize, at: isize) -> &[f32] {
        let s = self.stride as isize;
        let from = ((c * self.h + y) * self.stride + at.rem_euclid(s) as usize) * self.line;
        &self.data[from..from + self.line][(EDGE as isize + at.div_euclid(s)) as usize..]
    }
}

fn conv(c: &Conv, x: &[f32], shape: Shape) -> Vec<f32> {
    let (ci, h, w) = shape;
    let (ho, wo) = (h / c.stride, w / c.stride);
    let x = Padded::new(x, shape, c.stride);
    let mut y = Vec::with_capacity(c.b.len() * ho * wo);
    for b in &c.b {
        y.resize(y.len() + ho * wo, *b);
    }
    for (o, plane) in y.chunks_mut(ho * wo).enumerate() {
        for i in 0..ci {
            let w = &c.w[(o * ci + i) * c.k * c.k..][..c.k * c.k];
            for (r, out) in plane.chunks_mut(wo).enumerate() {
                for (t, v) in w.iter().enumerate() {
                    let yi = (r * c.stride + t / c.k) as isize - c.pad as isize;
                    if *v != 0.0 && yi >= 0 && (yi as usize) < h {
                        let at = (t % c.k) as isize - c.pad as isize;
                        axpy(out, x.row(i, yi as usize, at), *v);
                    }
                }
            }
        }
    }
    y
}

/// Bilinear ×2 with half-pixel centres, edges clamped.
fn up2(x: &[f32], (c, h, w): Shape) -> Vec<f32> {
    let mut y = vec![0.0; c * 4 * h * w];
    let mut line = vec![0.0; w + 2];
    for (plane, out) in x.chunks(h * w).zip(y.chunks_mut(4 * h * w)) {
        for (r, out) in out.chunks_mut(2 * w).enumerate() {
            let near = r / 2;
            let far = if r % 2 == 0 {
                near.saturating_sub(1)
            } else {
                (near + 1).min(h - 1)
            };
            let (a, b) = (&plane[near * w..][..w], &plane[far * w..][..w]);
            for ((l, a), b) in line[1..=w].iter_mut().zip(a).zip(b) {
                *l = 0.75 * a + 0.25 * b;
            }
            line[0] = line[1];
            line[w + 1] = line[w];
            for (p, l) in out.as_chunks_mut::<2>().0.iter_mut().zip(line.windows(3)) {
                p[0] = 0.75 * l[1] + 0.25 * l[0];
                p[1] = 0.75 * l[1] + 0.25 * l[2];
            }
        }
    }
    y
}

/// The network's ends, taken from its graph.
pub struct Ends {
    size: (usize, usize),
    /// 3→4 (stride 2), 4→3 (1×1), 3→32 (stride 2).
    front: [Conv; 3],
    gates: Conv,
    cand: Conv,
    last: Conv,
    /// Weight of the recurrent branch.
    k: f32,
}

impl Ends {
    pub fn new(g: &Graph, (h, w): (usize, usize)) -> Result<Ends, String> {
        let find = |name: &str, dims: [usize; 4]| -> Result<Conv, String> {
            let s = g
                .steps
                .iter()
                .find(|s| s.node.op == "Conv" && s.node.outputs[0].contains(name))
                .ok_or_else(|| format!("no convolution {name}"))?;
            let w = &g.consts[&s.node.inputs[1]];
            if w.dims != dims {
                return Err(format!("{name}: weights {:?}", w.dims));
            }
            Ok(Conv {
                k: dims[2],
                stride: s.node.ints("strides").map_or(1, |v| v[0] as usize),
                // Padding comes from the node; the stem is padded at the far side only, by a step of its own.
                pad: s.node.ints("pads").map_or(0, |v| v[0] as usize),
                w: w.floats().to_vec(),
                b: g.consts[&s.node.inputs[2]].floats().to_vec(),
            })
        };
        let k = g
            .steps
            .iter()
            .filter(|s| s.node.op == "Mul")
            .find_map(|s| {
                let c = g.consts.get(&s.node.inputs[0])?;
                (c.floats().len() == 1).then(|| c.floats()[0])
            })
            .ok_or("no scale on the recurrent branch")?;
        Ok(Ends {
            size: (h, w),
            front: [
                find("down1", [4, 3, 3, 3])?,
                find("adapter", [3, 4, 1, 1])?,
                find("conv_stem", [32, 3, 3, 3])?,
            ],
            gates: find("gates", [2, 2, 3, 3])?,
            cand: find("cand", [1, 2, 3, 3])?,
            last: find("up_combine", [1, 5, 3, 3])?,
            k,
        })
    }

    /// Image (planar RGB, 0..1) → 32 planes at a quarter of the size.
    pub fn front(&self, rgb: &[f32]) -> Vec<f32> {
        let (h, w) = self.size;
        let mut x = conv(&self.front[0], rgb, (3, h, w));
        relu(&mut x, f32::INFINITY);
        let x = conv(&self.front[1], &x, (4, h / 2, w / 2));
        let mut x = conv(&self.front[2], &x, (3, h / 2, w / 2));
        relu(&mut x, 6.0);
        x
    }

    /// The decoder's two planes at half size, and the image → the mask, 0..255.
    pub fn back(&self, y: &[f32], rgb: &[f32]) -> Vec<u8> {
        let (h, w) = self.size;
        let n = h * w;
        let mut y = up2(y, (2, h / 2, w / 2));
        let state = &mut y[n..];
        // The recurrent state starts at zero for every frame, so only the weights on the input plane count.
        let part = |c: &Conv, o: usize| Conv {
            k: 3,
            stride: 1,
            pad: 1,
            w: c.w[o * 18..o * 18 + 9].to_vec(),
            b: vec![c.b[o]],
        };
        let gate = conv(&part(&self.gates, 1), state, (1, h, w));
        let cand = conv(&part(&self.cand, 0), state, (1, h, w));
        gru(state, &gate, &cand, self.k);
        y.extend_from_slice(rgb);
        let a = conv(&self.last, &y, (5, h, w));
        let mut out = vec![0; n];
        alpha(&mut out, &a);
        out
    }
}
