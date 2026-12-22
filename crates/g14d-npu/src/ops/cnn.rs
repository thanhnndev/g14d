//! Int8 CNNs on the NPU: a plain list of convolutions (1×1, 3×3, depthwise 3×3 / 5×5 at stride 1 or 2) and bilinear
//! or nearest ×2 steps, with skips and residuals, planned as a [`super::chain`] design. Activations: ReLU, HardSwish.
//!
//! * Tensors in DDR are `[H][C/8][WP][8]`, WP = W rounded up to 8. Columns ≥ W hold unspecified values.
//! * A **stage** is one device of one column: up to 4 steps in a row, one core each. Rows stream from core to core, so
//!   the wide tensors inside an inverted residual (expand → depthwise → project) never touch DDR. Every core's weights
//!   come in through one memtile FIFO. A residual whose other side is the stage's own input is a second reader of the
//!   input FIFO.
//! * A step whose weights or rows do not fit a core runs in `nb` channel blocks, its input read once per block.
//! * Concatenated inputs lie next to each other in DDR, row by row, so a concatenation costs nothing.
//!
//! * [`Plan::wide`] runs the network on several inputs at once, one per column.
//!
//! [`conv`], [`up2`] and [`near2`] are the integer reference the kernels match bit for bit (CHW layout).

use super::cache::Object;
use super::chain::{CNN_KERNEL_SOURCES, CNN_SWISH_KERNEL_SOURCES, rshift_round};
use crate::mlir::{Chain, bd, contiguous, core_attrs, memref};
use crate::toolchain::Toolchain;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};

/// (channels, height, width)
pub type Shape = (usize, usize, usize);

/// Integer convolution: `v = sat16((acc + 2^(pre−1)) >> pre)`, `y = sat8((v·m + 2^(shift−1)) >> shift)`, then
/// `max(y, 0)` for a ReLU.
#[derive(Debug, Clone, PartialEq)]
pub struct Conv {
    pub k: usize,
    pub stride: usize,
    pub pad: [usize; 4],
    pub depthwise: bool,
    pub w: Vec<i8>,
    pub b: Vec<i32>,
    pub m: Vec<i16>,
    pub pre: i32,
    pub shift: i32,
    pub relu: bool,
}

/// HardSwish in place of the last step of a [`Conv`]: `z = sat16((v·m + 2^(shift−1)) >> shift)`,
/// `g = max(min(z, t3) + t3, 0)`, `y = sat8((z·g + 2^(shift2−1)) >> shift2 + off)`. The convolution's `relu` is unused.
#[derive(Debug, Clone, PartialEq)]
pub struct Swish {
    /// Three, in z's scale, per output channel.
    pub t3: Vec<i16>,
    pub shift: i32,
    pub off: i8,
}

/// What a [`Conv`] can have besides.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct More {
    pub swish: Option<Swish>,
    /// Depthwise only: the value of the padding per channel, for inputs that do not store zero as 0.
    pub fill: Option<Vec<i8>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Conv(Conv),
    With(Conv, More),
    /// `y = (9a + 3b + 3c + d + 8) >> 4`, coordinates clamped.
    Up2,
    /// Every pixel four times.
    Near2,
}

impl Op {
    fn conv(&self) -> Option<(&Conv, Option<&More>)> {
        match self {
            Op::Conv(c) => Some((c, None)),
            Op::With(c, m) => Some((c, Some(m))),
            Op::Up2 | Op::Near2 => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub op: Op,
    pub inputs: Vec<usize>,
}

/// Visit every (output row, output column range, input start, kernel tap) of a convolution's plane.
pub fn taps(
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

pub fn conv(c: &Conv, x: &[i8], h: usize, w: usize, to: Shape) -> Vec<i8> {
    conv_with(c, &More::default(), x, h, w, to)
}

/// [`conv`] with HardSwish or filled padding.
pub fn conv_with(
    c: &Conv,
    more: &More,
    x: &[i8],
    h: usize,
    w: usize,
    (co, ho, wo): Shape,
) -> Vec<i8> {
    let hw = ho * wo;
    let cin = x.len() / (h * w);
    let mut y = vec![0i8; co * hw];
    let one = |o: usize, out: &mut [i8]| {
        let fill = more.fill.as_ref().map_or(0, |f| f[o] as i32);
        let all: i32 = match fill {
            0 => 0,
            _ => c.w[o * c.k * c.k..][..c.k * c.k]
                .iter()
                .map(|w| *w as i32)
                .sum(),
        };
        // Every tap on padding first; what is there replaces it.
        let mut acc = vec![c.b[o] + all * fill; hw];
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
                            *a += v * (*b as i32 - fill);
                        }
                    }
                },
            );
        }
        let low = if c.relu { 0 } else { -128 };
        for (d, a) in out.iter_mut().zip(acc) {
            let v = rshift_round(a as i64, c.pre).clamp(-32768, 32767);
            let v = rshift_round(v * c.m[o] as i64, c.shift);
            *d = match &more.swish {
                None => v.clamp(low, 127) as i8,
                Some(s) => {
                    let (z, t3) = (v.clamp(-32768, 32767), s.t3[o] as i64);
                    let g = (z.min(t3) + t3).max(0);
                    let y = rshift_round(z * g + ((s.off as i64) << s.shift), s.shift);
                    y.clamp(-128, 127) as i8
                }
            };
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
        let b = if i.is_multiple_of(2) {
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

pub fn near2(p: &[i8], w: usize) -> Vec<i8> {
    p.chunks(w)
        .flat_map(|r| {
            let row: Vec<i8> = r.iter().flat_map(|&v| [v, v]).collect();
            [row.clone(), row].concat()
        })
        .collect()
}

/// Concatenate tensors along the channels.
pub fn cat<T: Copy>(inputs: &[usize], t: &[Vec<T>]) -> Vec<T> {
    inputs.iter().flat_map(|&i| t[i].iter().copied()).collect()
}

/// Every tensor of the network (tensor 0: the input `x`; step i makes tensor i + 1), CHW.
pub fn forward(shapes: &[Shape], steps: &[Step], x: Vec<i8>) -> Vec<Vec<i8>> {
    let mut t = vec![x];
    for (k, s) in steps.iter().enumerate() {
        let x = cat(&s.inputs, &t);
        let (_, h, w) = shapes[s.inputs[0]];
        t.push(match &s.op {
            Op::Up2 => x.chunks(h * w).flat_map(|p| up2(p, h, w)).collect(),
            Op::Near2 => x.chunks(h * w).flat_map(|p| near2(p, w)).collect(),
            Op::Conv(c) => conv(c, &x, h, w, shapes[k + 1]),
            Op::With(c, m) => conv_with(c, m, &x, h, w, shapes[k + 1]),
        });
    }
    t
}

/// aiecc flags. Not `--reconfig-teardown` ([`super::chain::RECONFIG_FLAGS`]): with it the 18-stage segmentation design
/// hung at random within a few dispatches (2026-12-16; its parts of up to 12 stages did not). FIFO indices are kept at
/// run time (`--dynamic-objFifos`), so a row window may end a channel block at any depth.
const FLAGS: &[&str] = &["--expand-load-pdis", "--dynamic-objFifos"];

/// Bytes a core's buffers may use (64 KiB less the stack and kernel statics), and cores per stage (one column).
const CORE_BUDGET: usize = 59 * 1024;
const STACK: i64 = 4096;
const CORES: usize = 4;

pub fn wp(w: usize) -> usize {
    w.div_ceil(8) * 8
}

/// CHW → the DDR layout, padding columns zero.
pub fn to_layout(x: &[i8], (c, h, w): Shape, out: &mut [i8]) {
    let p = wp(w);
    for (ch, plane) in x.chunks(h * w).enumerate() {
        for (r, row) in plane.chunks(w).enumerate() {
            let at = (r * (c / 8) + ch / 8) * p * 8 + ch % 8;
            for (d, v) in out[at..].iter_mut().step_by(8).zip(row) {
                *d = *v;
            }
        }
    }
}

/// The DDR layout → CHW.
pub fn from_layout(y: &[i8], (c, h, w): Shape) -> Vec<i8> {
    let p = wp(w);
    let mut x = Vec::with_capacity(c * h * w);
    for ch in 0..c {
        for r in 0..h {
            let at = (r * (c / 8) + ch / 8) * p * 8 + ch % 8;
            x.extend(y[at..].iter().step_by(8).take(w));
        }
    }
    x
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    /// 1×1; `res`: the last `oc` input channels are a residual from the stage's input FIFO.
    Pw {
        res: bool,
    },
    Conv3,
    Dw {
        k: usize,
        s: usize,
        left: usize,
    },
    Up2,
    Near2,
}

/// One step on its core.
#[derive(Debug, Clone)]
struct Core {
    step: usize,
    kind: Kind,
    /// Input and output channels of one row element (one block).
    ib: usize,
    ob: usize,
    h: usize,
    w: usize,
    ho: usize,
    wo: usize,
    pad_top: usize,
    /// The kernel's packed requantisation numbers.
    post: i32,
    /// Parameter bytes of one block.
    prm: usize,
    swish: bool,
}

impl Core {
    fn window(&self) -> usize {
        match self.kind {
            Kind::Pw { .. } | Kind::Near2 => 1,
            Kind::Conv3 => 3,
            Kind::Dw { k, .. } => k,
            Kind::Up2 => 2,
        }
    }
    fn row_in(&self) -> usize {
        self.ib * wp(self.w)
    }
    fn row_out(&self) -> usize {
        self.ob * wp(self.wo)
    }
    fn res(&self) -> bool {
        self.kind == Kind::Pw { res: true }
    }
    /// Kernel symbol, source and defines.
    fn kernel(&self) -> (String, &'static str, Vec<String>) {
        let (w, wpi, wpo, ib, ob) = (self.w, wp(self.w), wp(self.wo), self.ib, self.ob);
        let d = |v: &[(&str, usize)]| -> Vec<String> {
            v.iter().map(|(k, n)| format!("-DCNN_{k}={n}")).collect()
        };
        let (sym, src, mut defs) = match self.kind {
            Kind::Pw { res } => (
                format!("cnn_pw_{wpi}_{ib}_{ob}_{}", res as u8),
                "cnn_pw.cc",
                d(&[("WP", wpi), ("IC", ib), ("OB", ob), ("RES", res as usize)]),
            ),
            Kind::Conv3 => (
                format!("cnn_c3_{w}_{ib}_{ob}"),
                "cnn_conv3.cc",
                d(&[("W", w), ("WP", wpi), ("IC", ib), ("OB", ob)]),
            ),
            Kind::Dw { k, s, left } => (
                format!("cnn_dw_{w}_{ob}_{k}{s}{left}"),
                "cnn_dw.cc",
                d(&[
                    ("W", w),
                    ("WP", wpi),
                    ("WPO", wpo),
                    ("CB", ob),
                    ("K", k),
                    ("S", s),
                    ("L", left),
                ]),
            ),
            Kind::Up2 => (
                format!("cnn_up_{w}_{ob}"),
                "cnn_up2.cc",
                d(&[("W", w), ("WP", wpi), ("WPO", wpo), ("CB", ob)]),
            ),
            Kind::Near2 => (
                format!("cnn_near_{wpi}_{wpo}_{ob}"),
                "cnn_near2.cc",
                d(&[("WP", wpi), ("WPO", wpo), ("CB", ob)]),
            ),
        };
        let sym = if self.swish {
            defs.push("-DCNN_SWISH".into());
            sym + "_s"
        } else {
            sym
        };
        defs.push(format!("-DCNN_SYMBOL={sym}"));
        (sym, src, defs)
    }
    /// For every output row: the input rows it reads (start..end), the row each pointer argument takes (relative to
    /// start) and the kernel's trailing integers.
    fn schedule(&self) -> Vec<(usize, usize, Vec<usize>, Vec<usize>)> {
        let h = self.h;
        (0..self.ho)
            .map(|y| match self.kind {
                Kind::Pw { .. } => (y, y + 1, vec![0], vec![]),
                Kind::Near2 => (y / 2, y / 2 + 1, vec![0], vec![]),
                Kind::Up2 => {
                    let near = y / 2;
                    let far = if y % 2 == 0 {
                        near.saturating_sub(1)
                    } else {
                        (near + 1).min(h - 1)
                    };
                    let start = near.min(far);
                    let end = near.max(far) + 1;
                    (start, end, vec![near - start, far - start], vec![])
                }
                Kind::Conv3 | Kind::Dw { .. } => {
                    let (k, s, args) = match self.kind {
                        Kind::Dw { k, s, .. } => (k, s, 5),
                        _ => (3, 1, 3),
                    };
                    let top = y * s;
                    let lo = self.pad_top.saturating_sub(top);
                    let hi = k.min(h + self.pad_top - top);
                    let start = top + lo - self.pad_top;
                    let ptr = (0..args)
                        .map(|t| if t >= lo && t < hi { t - lo } else { 0 })
                        .collect();
                    (start, start + hi - lo, ptr, vec![lo, hi])
                }
            })
            .collect()
    }
}

/// Where a tensor's rows lie: buffer, offset of the first and bytes between rows.
#[derive(Debug, Clone, Copy)]
struct Loc {
    buf: usize,
    off: usize,
    stride: usize,
}

#[derive(Debug, Clone)]
struct Stage {
    cores: Vec<Core>,
    /// Channel blocks.
    nb: usize,
    /// Depth of the input FIFO, and of its second reader.
    depth: usize,
    res_depth: usize,
    /// For each FIFO between cores j and j + 1: whether its rows live on core j + 1.
    late: Vec<bool>,
    /// Input tensors (a concatenation), output tensor, parameters.
    src: Vec<usize>,
    dst: usize,
    prm_off: usize,
}

/// The four buffers of the design: input, parameters, output, scratch.
pub const IN: usize = 0;
pub const PRM: usize = 1;
pub const OUT: usize = 2;
pub const SCRATCH: usize = 3;
const ARGS: [&str; 4] = ["%in", "%prm", "%out", "%scr"];

/// A network planned for the NPU.
pub struct Plan {
    stages: Vec<Stage>,
    locs: BTreeMap<usize, Loc>,
    pub params: Vec<u8>,
    /// Bytes of the four buffers, of one column.
    pub sizes: [usize; 4],
    /// Columns: inputs worked on at the same time.
    pub cols: usize,
    swish: bool,
}

fn diagonal(c: &Conv, oc: usize) -> bool {
    let ci = c.w.len() / oc;
    ci > oc
        && (0..oc).all(|o| {
            c.w[o * ci + ci - oc..(o + 1) * ci]
                .iter()
                .enumerate()
                .all(|(i, v)| i == o || *v == 0)
        })
}

fn newer(steps: &[Step]) -> bool {
    steps
        .iter()
        .any(|s| matches!(s.op, Op::With(..) | Op::Near2))
}

struct Planner<'a> {
    shapes: &'a [Shape],
    steps: &'a [Step],
}

impl Planner<'_> {
    /// Whether the newer kernels are used ([`CNN_SWISH_KERNEL_SOURCES`]).
    fn swish(&self) -> bool {
        newer(self.steps)
    }

    fn uses(&self, t: usize) -> usize {
        self.steps.iter().filter(|s| s.inputs.contains(&t)).count()
            + usize::from(t == self.steps.len())
    }

    /// Steps `a..b` as one stage of `nb` channel blocks, if they can be and fit.
    fn stage(&self, a: usize, b: usize, nb: usize) -> Option<Stage> {
        let mut cores: Vec<Core> = Vec::new();
        for i in a..b {
            let s = &self.steps[i];
            let (oc, ho, wo) = self.shapes[i + 1];
            let (_, h, w) = self.shapes[s.inputs[0]];
            let ic: usize = s.inputs.iter().map(|&t| self.shapes[t].0).sum();
            if i > a && (s.inputs[0] != i || self.uses(i) != 1) {
                return None;
            }
            let channelwise = s.op.conv().is_none_or(|(c, _)| c.depthwise);
            if nb > 1 && i > a && !channelwise {
                return None;
            }
            if oc % (nb * 8) != 0 {
                return None;
            }
            let ob = oc / nb;
            let mut ib = if channelwise { ob } else { ic };
            let mut res = false;
            if i > a && s.inputs.len() > 1 {
                let first = &self.steps[a].inputs;
                match s.op.conv() {
                    Some((c, _))
                        if c.k == 1
                            && s.inputs.len() == 2
                            && first.len() == 1
                            && s.inputs[1] == first[0]
                            && diagonal(c, oc) =>
                    {
                        res = true;
                        ib -= oc;
                    }
                    _ => return None,
                }
            }
            let tails = ob * 8;
            let mut swish = false;
            let (kind, pad_top, post, prm) = match &s.op {
                Op::Up2 => (Kind::Up2, 0, 0, 0),
                Op::Near2 => (Kind::Near2, 0, 0, 0),
                Op::Conv(c) | Op::With(c, _) => {
                    let [top, left, _, right] = c.pad;
                    let mut post = c.pre | c.shift << 8 | (c.relu as i32) << 16;
                    let more = s.op.conv().and_then(|c| c.1);
                    if let Some(s) = more.and_then(|m| m.swish.as_ref()) {
                        swish = true;
                        post = c.pre | c.shift << 8 | s.shift << 17 | (s.off as i32) << 24;
                    }
                    match (c.k, c.stride, c.depthwise) {
                        (1, 1, false) => (
                            Kind::Pw { res },
                            0,
                            post,
                            ib * ob + tails * (1 + res as usize),
                        ),
                        (3, 1, false) if left == 1 && right == 1 => {
                            (Kind::Conv3, top, post, ib * ob * 9 + tails)
                        }
                        (k @ (3 | 5), s @ (1 | 2), true) if s == 1 || left <= 1 || self.swish() => {
                            (
                                Kind::Dw { k, s, left },
                                top,
                                post,
                                ob * (k * k).next_multiple_of(8) + tails,
                            )
                        }
                        _ => return None,
                    }
                }
            };
            cores.push(Core {
                step: i,
                kind,
                ib,
                ob,
                h,
                w,
                ho,
                wo,
                pad_top,
                post,
                prm,
                swish,
            });
        }
        // Rows the first core must have read before the residual's core can start, plus two to keep it streaming.
        let lag: usize = cores
            .iter()
            .filter(|c| !c.res())
            .map(|c| c.window() - 1 - c.pad_top)
            .sum();
        let res_depth = lag + 3;
        let n = cores.len();
        let row = cores[0].row_in();
        let win = cores[0].window();
        // One row more than the window lets the input stream ahead; without it if memory is short.
        for depth in [win + 1, win] {
            let mut best: Option<(usize, Vec<bool>)> = None;
            for mask in 0..1usize << (n - 1) {
                let late: Vec<bool> = (0..n - 1).map(|j| mask >> j & 1 == 1).collect();
                let mut use_: Vec<usize> = cores.iter().map(|c| c.prm).collect();
                use_[0] += depth * row;
                use_[n - 1] += 2 * cores[n - 1].row_out();
                for (j, c) in cores.iter().enumerate() {
                    if c.res() {
                        use_[j] += res_depth * row;
                    }
                    if j + 1 < n {
                        use_[j + late[j] as usize] += (cores[j + 1].window() + 1) * c.row_out();
                    }
                }
                let top = *use_.iter().max().unwrap();
                if top <= CORE_BUDGET && best.as_ref().is_none_or(|b| top < b.0) {
                    best = Some((top, late));
                }
            }
            if let Some((_, late)) = best {
                return Some(Stage {
                    cores,
                    nb,
                    depth,
                    res_depth,
                    late,
                    src: self.steps[a].inputs.clone(),
                    dst: b,
                    prm_off: 0,
                });
            }
        }
        None
    }
}

/// Plan the network: the fewest stages, then the fewest blocks. `most` caps the steps per stage (at most 4).
pub fn plan(shapes: &[Shape], steps: &[Step], most: usize) -> Result<Plan, String> {
    let p = Planner { shapes, steps };
    let n = steps.len();
    if let Some((c, ..)) = shapes.iter().find(|s| s.0 % 8 != 0) {
        return Err(format!("{c} channels: not a multiple of 8"));
    }
    // best[b]: cost of steps ..b and its last stage.
    let mut best: Vec<Option<(usize, Option<Stage>)>> = vec![None; n + 1];
    best[0] = Some((0, None));
    for b in 1..=n {
        for a in b.saturating_sub(most.clamp(1, CORES))..b {
            let Some(before) = best[a].as_ref().map(|v| v.0) else {
                continue;
            };
            let Some(s) = [1, 2, 3, 4, 6, 8, 12, 16]
                .iter()
                .find_map(|&nb| p.stage(a, b, nb))
            else {
                continue;
            };
            let cost = before + 100 + s.nb;
            if best[b].as_ref().is_none_or(|v| cost < v.0) {
                best[b] = Some((cost, Some(s)));
            }
        }
        if best[b].is_none() {
            return Err(format!("step {}: no stage fits", b - 1));
        }
    }
    let mut stages = Vec::new();
    let mut b = n;
    while b > 0 {
        let s = best[b].take().unwrap().1.unwrap();
        b = s.cores[0].step;
        stages.push(s);
    }
    stages.reverse();

    let mut params = Vec::new();
    for s in &mut stages {
        s.prm_off = params.len();
        for b in 0..s.nb {
            for c in &s.cores {
                if let Some((q, more)) = steps[c.step].op.conv() {
                    let at = params.len();
                    block_params(c, q, more, b, &mut params);
                    if params.len() - at != c.prm {
                        return Err(format!("step {}: parameter size", c.step));
                    }
                }
            }
        }
    }

    // Tensors: the input and the output have their own buffers; a concatenation's parts share one region.
    let row = |t: usize| shapes[t].0 * wp(shapes[t].2);
    let mut locs = BTreeMap::new();
    let whole = |buf: usize, t: usize| Loc {
        buf,
        off: 0,
        stride: row(t),
    };
    locs.insert(0, whole(IN, 0));
    locs.insert(n, whole(OUT, n));
    let mut scratch = 0;
    for s in stages.iter().filter(|s| s.src.len() > 1) {
        let stride: usize = s.src.iter().map(|&t| row(t)).sum();
        let mut off = scratch;
        for &t in &s.src {
            let l = Loc {
                buf: SCRATCH,
                off,
                stride,
            };
            if locs.insert(t, l).is_some() {
                return Err(format!("tensor {t} is in two places"));
            }
            off += row(t);
        }
        scratch += stride * shapes[s.src[0]].1;
    }
    for s in &stages {
        locs.entry(s.dst).or_insert_with(|| {
            let l = Loc {
                off: scratch,
                ..whole(SCRATCH, s.dst)
            };
            scratch += row(s.dst) * shapes[s.dst].1;
            l
        });
    }
    let sizes = [
        row(0) * shapes[0].1,
        params.len().max(64),
        row(n) * shapes[n].1,
        scratch.max(64),
    ];
    Ok(Plan {
        stages,
        locs,
        params,
        sizes,
        cols: 1,
        swish: newer(steps),
    })
}

/// Parameters of block `b` of a convolution, as its kernel reads them.
fn block_params(c: &Core, q: &Conv, more: Option<&More>, b: usize, out: &mut Vec<u8>) {
    let (ob, first) = (c.ob, b * c.ob);
    let ci = q.w.len() / q.b.len() / (q.k * q.k);
    let kk = q.k * q.k;
    if q.depthwise {
        for g in (first..first + ob).step_by(8) {
            for t in 0..kk {
                out.extend((g..g + 8).map(|o| q.w[o * kk + t] as u8));
            }
            // The first unused tap holds the padding's values.
            match more.and_then(|m| m.fill.as_ref()) {
                Some(f) => out.extend(f[g..g + 8].iter().map(|v| *v as u8)),
                None => out.extend([0; 8]),
            }
            out.resize(out.len() + (kk.next_multiple_of(8) - kk - 1) * 8, 0);
        }
    } else {
        for og in (first..first + ob).step_by(8) {
            for ky in 0..q.k {
                for ig in (0..c.ib).step_by(8) {
                    for kx in 0..q.k {
                        for i in ig..ig + 8 {
                            let at = |o: usize| (o * ci + i) * kk + ky * q.k + kx;
                            out.extend((og..og + 8).map(|o| q.w[at(o)] as u8));
                        }
                    }
                }
            }
        }
    }
    for g in (first..first + ob).step_by(8) {
        (g..g + 8).for_each(|o| out.extend(q.b[o].to_le_bytes()));
        (g..g + 8).for_each(|o| out.extend(q.m[o].to_le_bytes()));
        match more.and_then(|m| m.swish.as_ref()) {
            Some(s) => (g..g + 8).for_each(|o| out.extend(s.t3[o].to_le_bytes())),
            None => out.extend([0; 16]),
        }
    }
    if c.res() {
        for g in (first..first + ob).step_by(8) {
            out.extend((g..g + 8).map(|o| q.w[o * ci + c.ib + o] as u8));
            out.extend([0; 56]);
        }
    }
}

type Dims = ([usize; 4], [usize; 4]);

fn target(cols: usize) -> String {
    match cols {
        8 => "npu2".into(),
        n => format!("npu2_{n}col"),
    }
}

/// Bytes of the four buffers for all columns.
fn total(sizes: &[usize; 4], cols: usize) -> [usize; 4] {
    std::array::from_fn(|i| if i == PRM { sizes[i] } else { sizes[i] * cols })
}

/// Tiles, cores, tasks and FIFOs with `own` added to their names. Kernels and arguments keep theirs, and so does what
/// is named inside a core.
fn rename(text: &str, own: &str) -> String {
    if own.is_empty() {
        return text.into();
    }
    let mut out = String::with_capacity(text.len() * 5 / 4);
    let mut rest = text;
    while let Some(i) = rest.find(['%', '@']) {
        let name = &rest[i + 1..];
        let n = name
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(name.len());
        let (head, name) = (&rest[..i + 1 + n], &name[..n]);
        out += head;
        let digits = |p: &str| {
            name.strip_prefix(p)
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        };
        let ours = match &rest[i..i + 1] {
            "@" => name == "p" || digits("p") || digits("f"),
            _ => name == "shim" || name == "mem" || digits("c") || digits("t") || digits("run"),
        };
        if ours {
            out += own;
        }
        rest = &rest[i + 1 + n..];
    }
    out + rest
}

impl Stage {
    fn prm(&self) -> usize {
        self.cores.iter().map(|c| c.prm).sum()
    }

    /// The device of this stage: `cols` columns doing the same with an input, output and scratch space each.
    fn device(
        &self,
        name: &str,
        locs: &BTreeMap<usize, Loc>,
        sizes: &[usize; 4],
        cols: usize,
    ) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "  aie.device({}) @{name} {{", target(cols));
        let total = total(sizes, cols);
        let args: Vec<String> = ARGS
            .iter()
            .zip(&total)
            .map(|(a, n)| format!("{a}: {}", memref(*n, "i8")))
            .collect();
        let mut declared = Vec::new();
        let (mut start, mut wait, mut free) = (String::new(), String::new(), String::new());
        for col in 0..cols {
            // Names of the other columns end in their number.
            let own = if col == 0 {
                String::new()
            } else {
                format!("_k{col}")
            };
            let (tiles, run) = self.column(col, locs, sizes, &total, &mut declared);
            s += &rename(&tiles, &own);
            start += &rename(&run[0], &own);
            wait += &rename(&run[1], &own);
            free += &rename(&run[2], &own);
        }
        let _ = writeln!(s, "    aie.runtime_sequence @run({}) {{", args.join(", "));
        s + &start + &wait + &free + "    }\n  }\n"
    }

    /// One column: its tiles, FIFOs and cores, and the runtime sequence's parts (start, wait, free).
    fn column(
        &self,
        col: usize,
        locs: &BTreeMap<usize, Loc>,
        sizes: &[usize; 4],
        total: &[usize; 4],
        declared: &mut Vec<String>,
    ) -> (String, [String; 3]) {
        let mut s = String::new();
        let n = self.cores.len();
        let _ = writeln!(
            s,
            "    %shim = aie.tile({col}, 0)\n    %mem = aie.tile({col}, 1)"
        );
        for j in 0..n {
            let _ = writeln!(s, "    %c{j} = aie.tile({col}, {})", j + 2);
        }
        let fifo = |name: &str, from: &str, to: &str, depth: &str, bytes: usize| {
            format!(
                "    aie.objectfifo @{name}({from}, {{{to}}}, {depth}) : !aie.objectfifo<{}>\n",
                memref(bytes, "i8")
            )
        };
        let row = self.cores[0].row_in();
        match self.cores.iter().position(Core::res) {
            Some(r) => {
                let d = format!("[2, {}, {}]", self.depth, self.res_depth);
                s += &fifo("f0", "%shim", &format!("%c0, %c{r}"), &d, row);
            }
            // A single number is raised to the window plus one; two are taken as they are.
            None if self.depth > 1 && self.depth == self.cores[0].window() => {
                s += &fifo("f0", "%shim", "%c0", &format!("[2, {}]", self.depth), row)
            }
            None => s += &fifo("f0", "%shim", "%c0", &format!("{} : i32", self.depth), row),
        }
        for (j, c) in self.cores.iter().enumerate() {
            let (to, depth) = if j + 1 < n {
                (format!("%c{}", j + 1), self.cores[j + 1].window() + 1)
            } else {
                ("%shim".into(), 2)
            };
            let f = format!("f{}", j + 1);
            s += &fifo(
                &f,
                &format!("%c{j}"),
                &to,
                &format!("{depth} : i32"),
                c.row_out(),
            );
            if j + 1 < n {
                let _ = writeln!(
                    s,
                    "    aie.objectfifo.allocate @{f}(%c{})",
                    j + self.late[j] as usize
                );
            }
        }
        let with: Vec<usize> = (0..n).filter(|&j| self.cores[j].prm > 0).collect();
        if let [j] = with[..] {
            s += &fifo(
                &format!("p{j}"),
                "%shim",
                &format!("%c{j}"),
                "1 : i32",
                self.prm(),
            );
        } else if with.len() > 1 {
            s += &fifo("p", "%shim", "%mem", "1 : i32", self.prm());
            let (mut names, mut offs, mut at) = (vec![], vec![], 0);
            for &j in &with {
                let b = self.cores[j].prm;
                s += &fifo(&format!("p{j}"), "%mem", &format!("%c{j}"), "1 : i32", b);
                names.push(format!("@p{j}"));
                offs.push(at.to_string());
                at += b;
            }
            let _ = writeln!(
                s,
                "    aie.objectfifo.link [@p] -> [{}] ([] [{}])",
                names.join(", "),
                offs.join(", ")
            );
        }
        for (j, c) in self.cores.iter().enumerate() {
            s += &self.core(j, c, declared);
        }

        // Runtime sequence.
        let mut run = String::new();
        let mut task = |k: usize, fifo: &str, buf: usize, off: usize, d: Dims, token: bool| {
            let mut a = Vec::new();
            if token {
                a.push("issue_token = true".to_string());
            }
            if d.0[0] > 1 {
                a.push(format!("repeat_count = {} : i32", d.0[0] - 1));
            }
            // The parameters are there once.
            let off = if buf == PRM {
                off
            } else {
                off + col * sizes[buf]
            };
            let _ = writeln!(
                run,
                "      %t{k} = aiex.dma_configure_task_for @{fifo} {{\n        {}\n        aie.end\n      }} {{{}}}\n      aiex.dma_start_task(%t{k})",
                bd(ARGS[buf], total[buf], off, d),
                a.join(", ")
            );
        };
        let first = &self.cores[0];
        let src = locs[&self.src[0]];
        // Channel blocks step through the input, unless the first step reads all of it for each block.
        let step = if matches!(first.kind, Kind::Dw { .. } | Kind::Up2 | Kind::Near2) {
            row
        } else {
            0
        };
        let rows = |nb: usize, h: usize, bytes: usize, stride: usize, step: usize, line: usize| {
            ([nb, h, bytes / line, line], [step, stride, line, 1])
        };
        let line = wp(first.w) * 8;
        task(
            0,
            "f0",
            src.buf,
            src.off,
            rows(self.nb, first.h, row, src.stride, step, line),
            false,
        );
        if !with.is_empty() {
            let p = if let [j] = with[..] {
                format!("p{j}")
            } else {
                "p".into()
            };
            task(
                1,
                &p,
                PRM,
                self.prm_off,
                contiguous(self.prm() * self.nb, 1),
                false,
            );
        }
        let last = self.cores.last().unwrap();
        let dst = locs[&self.dst];
        let out = last.row_out();
        task(
            2,
            &format!("f{n}"),
            dst.buf,
            dst.off,
            rows(self.nb, last.ho, out, dst.stride, out, wp(last.wo) * 8),
            true,
        );
        let mut free = "      aiex.dma_free_task(%t0)\n".to_string();
        if !with.is_empty() {
            free += "      aiex.dma_free_task(%t1)\n";
        }
        free += "      aiex.dma_free_task(%t2)\n";
        (s, [run, "      aiex.dma_await_task(%t2)\n".into(), free])
    }

    fn core(&self, j: usize, c: &Core, declared: &mut Vec<String>) -> String {
        let mut s = String::new();
        let (sym, ..) = c.kernel();
        let in_t = memref(c.row_in(), "i8");
        let out_t = memref(c.row_out(), "i8");
        let prm_t = memref(c.prm, "i8");
        let res_t = memref(self.cores[0].row_in(), "i8");
        let ptrs = match c.kind {
            Kind::Pw { .. } => 1,
            Kind::Conv3 => 3,
            Kind::Dw { .. } => 5,
            Kind::Up2 => 2,
            Kind::Near2 => 1,
        };
        let pw = matches!(c.kind, Kind::Pw { .. });
        let mut types = vec![in_t.clone(); ptrs];
        if pw {
            // Without a residual the kernel gets the input row again and ignores it.
            types.push(if c.res() { res_t.clone() } else { in_t.clone() });
        }
        if c.prm > 0 {
            types.push(prm_t.clone());
        }
        types.push(out_t.clone());
        let ints = match c.kind {
            Kind::Pw { .. } => 1,
            Kind::Up2 | Kind::Near2 => 0,
            _ => 3,
        };
        types.extend(vec!["i32".to_string(); ints]);
        let sig = types.join(", ");
        if !declared.contains(&sym) {
            let _ = writeln!(
                s,
                "    func.func private @{sym}({sig}) attributes {{link_with = \"{sym}.o\"}}"
            );
            declared.push(sym.clone());
        }
        let _ = writeln!(s, "    %run{j} = aie.core(%c{j}) {{");
        s += "      %zero = arith.constant 0 : index\n      %one = arith.constant 1 : index\n";
        let _ = writeln!(
            s,
            "      %nb = arith.constant {} : index\n      %sh = arith.constant {} : i32",
            self.nb, c.post
        );
        for v in 0..=5 {
            let _ = writeln!(s, "      %i{v} = arith.constant {v} : i32");
        }
        s += "      scf.while : () -> () {\n        %true = arith.constant true\n        scf.condition(%true)\n      } do {\n";
        s += "        scf.for %b = %zero to %nb step %one {\n";
        if c.prm > 0 {
            let _ = writeln!(
                s,
                "          %p = aie.objectfifo.acquire @p{j}(Consume, 1) : {prm_t}"
            );
        }
        let sched = c.schedule();
        // (rows held, rows released after, pointer arguments, integers) of every output row.
        let rows: Vec<_> = sched
            .iter()
            .enumerate()
            .map(|(q, (a, e, p, i))| {
                let next = sched.get(q + 1).map_or(c.h, |n| n.0);
                (e - a, next - a, p, i)
            })
            .collect();
        let mut q = 0;
        while q < rows.len() {
            // The longest repetition of one or two rows from here.
            let reps = |p: usize| {
                let mut n = 1;
                while q + (n + 1) * p <= rows.len() && rows[q + n * p..][..p] == rows[q..][..p] {
                    n += 1;
                }
                n
            };
            let (r1, r2) = (reps(1), reps(2));
            let (p, n) = if r1 > 1 || r2 < 2 { (1, r1) } else { (2, r2) };
            let _ = writeln!(
                s,
                "          %n{q} = arith.constant {n} : index\n          scf.for %r{q} = %zero to %n{q} step %one {{"
            );
            for (k, (hold, drop, ptr, ints)) in rows[q..q + p].iter().enumerate() {
                let x = q + k;
                let names: Vec<String> = (0..*hold).map(|h| format!("%x{x}_{h}")).collect();
                let _ = writeln!(
                    s,
                    "            {} = aie.objectfifo.acquire @f{j}(Consume, {hold}) : {}",
                    names.join(", "),
                    vec![in_t.as_str(); *hold].join(", ")
                );
                let mut args: Vec<String> = ptr.iter().map(|&i| names[i].clone()).collect();
                if c.res() {
                    let _ = writeln!(
                        s,
                        "            %res{x} = aie.objectfifo.acquire @f0(Consume, 1) : {res_t}"
                    );
                    args.push(format!("%res{x}"));
                } else if pw {
                    args.push(names[0].clone());
                }
                if c.prm > 0 {
                    args.push("%p".into());
                }
                let _ = writeln!(
                    s,
                    "            %o{x} = aie.objectfifo.acquire @f{}(Produce, 1) : {out_t}",
                    j + 1
                );
                args.push(format!("%o{x}"));
                if !matches!(c.kind, Kind::Up2 | Kind::Near2) {
                    args.push("%sh".into());
                }
                args.extend(ints.iter().map(|i| format!("%i{i}")));
                let _ = writeln!(
                    s,
                    "            func.call @{sym}({}) : ({sig}) -> ()",
                    args.join(", ")
                );
                let _ = writeln!(
                    s,
                    "            aie.objectfifo.release @f{}(Produce, 1)",
                    j + 1
                );
                if c.res() {
                    s += "            aie.objectfifo.release @f0(Consume, 1)\n";
                }
                if *drop > 0 {
                    let _ = writeln!(
                        s,
                        "            aie.objectfifo.release @f{j}(Consume, {drop})"
                    );
                }
            }
            s += "          }\n";
            q += n * p;
        }
        if c.prm > 0 {
            let _ = writeln!(s, "          aie.objectfifo.release @p{j}(Consume, 1)");
        }
        s += "        }\n        scf.yield\n      }\n      aie.end\n    } ";
        s += &core_attrs(&[("stack_size", STACK)]);
        s += "\n";
        s
    }
}

impl Plan {
    /// One line per stage: steps, blocks, and the largest use of core memory.
    pub fn describe(&self) -> String {
        let mut s = String::new();
        for (i, g) in self.stages.iter().enumerate() {
            let v: Vec<String> = g
                .cores
                .iter()
                .map(|c| {
                    format!(
                        "{}:{:?} {}→{} {}x{}",
                        c.step, c.kind, c.ib, c.ob, c.ho, c.wo
                    )
                })
                .collect();
            let _ = writeln!(s, "{i:2} nb {} depth {} | {}", g.nb, g.depth, v.join(" | "));
        }
        s
    }

    /// The tensors left in DDR by a dispatch: index, (buffer, reader of that buffer → CHW). For checks.
    #[allow(clippy::type_complexity)]
    pub fn tensors(&self, shapes: &[Shape]) -> Vec<(usize, usize, Box<dyn Fn(&[i8]) -> Vec<i8>>)> {
        let mut v: Vec<(usize, usize, Box<dyn Fn(&[i8]) -> Vec<i8>>)> = Vec::new();
        for s in &self.stages {
            let (l, (c, h, w)) = (self.locs[&s.dst], shapes[s.dst]);
            let read = move |b: &[i8]| {
                let n = c * wp(w);
                let rows: Vec<i8> = (0..h)
                    .flat_map(|r| b[l.off + r * l.stride..][..n].to_vec())
                    .collect();
                from_layout(&rows, (c, h, w))
            };
            v.push((s.dst, l.buf, Box::new(read)));
        }
        v
    }

    /// The network on `cols` inputs at once, one per column (up to 8). Input, output and scratch buffers are `cols` times
    /// [`Plan::sizes`], one after the other; the parameters are there once.
    pub fn wide(mut self, cols: usize) -> Plan {
        assert!((1..=8).contains(&cols));
        self.cols = cols;
        self
    }

    /// Bytes of the four buffers for all columns.
    pub fn totals(&self) -> [usize; 4] {
        total(&self.sizes, self.cols)
    }

    pub fn stages(&self) -> usize {
        self.stages.len()
    }

    /// The kernels, each once.
    pub fn objects(&self, more: &[String]) -> Vec<Object> {
        let mut m = BTreeMap::new();
        for c in self.stages.iter().flat_map(|s| &s.cores) {
            let (sym, src, defs) = c.kernel();
            m.insert(sym, (src, defs));
        }
        m.into_iter()
            .map(|(sym, (src, defs))| Object {
                src: src.into(),
                obj: format!("{sym}.o"),
                defs: defs.into_iter().chain(more.iter().cloned()).collect(),
            })
            .collect()
    }

    /// The design, entry `main:run(input, params, output, scratch)`, of the stages in `part`.
    pub fn mlir(&self, part: std::ops::Range<usize>) -> String {
        self.mlir_cut(part, &[])
    }

    /// The same with a new entry (`main:run1`, …) from every stage in `cuts` on.
    fn mlir_cut(&self, part: std::ops::Range<usize>, cuts: &[usize]) -> String {
        let types = self.totals().map(|n| memref(n, "i8"));
        let mut chain = Chain::new();
        for i in part {
            if cuts.contains(&i) {
                chain.cut();
            }
            let name = format!("g{i}");
            let dev = self.stages[i].device(&name, &self.locs, &self.sizes, self.cols);
            chain.stage(&name, "run", &dev, &ARGS, &types);
        }
        let params: Vec<(&str, String)> = ARGS.iter().copied().zip(types).collect();
        chain.module("main", &target(self.cols), &params)
    }

    /// Build (with `tc`) or find the design in the cache: the path of its ELF.
    pub fn build(
        &self,
        part: std::ops::Range<usize>,
        defs: &[String],
        root: &Path,
        tc: Option<&Toolchain>,
    ) -> Result<PathBuf, String> {
        self.build_text(&self.mlir(part), defs, root, tc)
    }

    /// The whole network as `cuts.len() + 1` dispatches (`main:run`, `main:run1`, …, [`crate::mlir::sequence`]), a new
    /// one from every stage in `cuts` on: other users of the NPU get their turn in between.
    pub fn build_cut(
        &self,
        cuts: &[usize],
        root: &Path,
        tc: Option<&Toolchain>,
    ) -> Result<PathBuf, String> {
        self.build_text(&self.mlir_cut(0..self.stages(), cuts), &[], root, tc)
    }

    fn build_text(
        &self,
        mlir: &str,
        defs: &[String],
        root: &Path,
        tc: Option<&Toolchain>,
    ) -> Result<PathBuf, String> {
        super::chain::cached_build_with(
            mlir,
            &self.objects(defs),
            match self.swish {
                false => CNN_KERNEL_SOURCES,
                true => CNN_SWISH_KERNEL_SOURCES,
            },
            FLAGS,
            root,
            tc,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv_of(k: usize, stride: usize, ci: usize, co: usize, depthwise: bool) -> Conv {
        let n = if depthwise {
            co * k * k
        } else {
            co * ci * k * k
        };
        Conv {
            k,
            stride,
            pad: [k / 2; 4],
            depthwise,
            w: (0..n).map(|i| (i * 37 % 255) as u8 as i8).collect(),
            b: (0..co as i32).map(|i| i * 100 - 300).collect(),
            m: vec![90; co],
            pre: 6,
            shift: 10,
            relu: true,
        }
    }

    /// Down and up again, the end joined with an early tensor (not with the input: the planner has no place for that).
    fn net() -> (Vec<Shape>, Vec<Step>) {
        let step = |op, inputs: &[usize]| Step {
            op,
            inputs: inputs.to_vec(),
        };
        let shapes = vec![
            (16, 16, 24),
            (32, 16, 24),
            (32, 8, 12),
            (16, 8, 12),
            (16, 16, 24),
            (16, 16, 24),
        ];
        let steps = vec![
            step(Op::Conv(conv_of(1, 1, 16, 32, false)), &[0]),
            step(Op::Conv(conv_of(3, 2, 32, 32, true)), &[1]),
            step(Op::Conv(conv_of(1, 1, 32, 16, false)), &[2]),
            step(Op::Up2, &[3]),
            step(Op::Conv(conv_of(1, 1, 48, 16, false)), &[4, 1]),
        ];
        (shapes, steps)
    }

    #[test]
    fn layout_round_trips() {
        let s = (24, 5, 7);
        let x: Vec<i8> = (0..24 * 35).map(|i| (i * 31 % 251) as u8 as i8).collect();
        let mut l = vec![0; 24 * 5 * wp(7)];
        to_layout(&x, s, &mut l);
        assert_eq!(from_layout(&l, s), x);
    }

    #[test]
    fn plans_every_step_once_in_few_stages() {
        let (shapes, steps) = net();
        let one = plan(&shapes, &steps, 1).unwrap();
        let four = plan(&shapes, &steps, 4).unwrap();
        assert_eq!(one.stages(), steps.len());
        assert!(four.stages() < steps.len(), "{}", four.describe());
        // The network's input and output have their own buffers.
        assert!(four.sizes[IN] >= 16 * 16 * 24 && four.sizes[OUT] >= 16 * 16 * 24);
        assert!(four.params.len() <= four.sizes[PRM]);
        assert!(four.mlir(0..four.stages()).contains("aie.device"));
    }

    #[test]
    fn refuses_channels_that_are_no_blocks() {
        let (mut shapes, steps) = net();
        shapes[3].0 = 12;
        assert!(plan(&shapes, &steps, 4).is_err());
    }

    #[test]
    fn reference_runs_the_whole_net() {
        let (shapes, steps) = net();
        let t = forward(&shapes, &steps, vec![5; 16 * 16 * 24]);
        for (t, (c, h, w)) in t.iter().zip(&shapes) {
            assert_eq!(t.len(), c * h * w);
        }
        // ReLU: never negative after a convolution.
        assert!(t[5].iter().all(|v| *v >= 0));
    }
}
