//! DPDFNet2 (48 kHz HR, Ceva, Apache-2.0) written out layer by layer in plain Rust f32, from the weights of the released
//! streaming ONNX graph. This is the structured form the NPU port follows (one function per stage, activations kept
//! position-major `[w][c]`), checked against the bench's `onnx_run` (the graph run node by node) and ONNX Runtime.
//!
//! One call = one 10 ms hop: spectrum in (481 complex bins, unscaled rfft of a Vorbis-windowed 960 frame), enhanced
//! spectrum out (4 hops later, as the graph does it).
use super::simd::{axpy, matvec};
use crate::onnx::{Graph, Result, bf16_round};
use std::borrow::Cow;

pub const NB: usize = 481;
pub const C: usize = 64;
pub const NDF: usize = 96;
pub const W_ERB: usize = 40;
pub const W_DF: usize = 48;
const H: usize = 256;

/// When set, every matmul/conv activation operand is rounded to bf16 (weights are rounded separately, by the
/// caller's choice of graph): emulates bf16 × bf16 → f32-accumulate MACs on the NPU.
pub static BF16_ACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// When set, the dual-path RNN's residual stream and its inter-frame GRU state are stored as bf16.
pub static BF16_STORE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[inline]
fn qs(x: f32) -> f32 {
    if BF16_STORE.load(std::sync::atomic::Ordering::Relaxed) {
        bf16_round(x)
    } else {
        x
    }
}
/// `x` with [`q`] applied (borrowed when activations are not rounded).
fn qv(x: &[f32]) -> Cow<'_, [f32]> {
    if BF16_ACT.load(std::sync::atomic::Ordering::Relaxed) {
        Cow::Owned(x.iter().map(|v| bf16_round(*v)).collect())
    } else {
        Cow::Borrowed(x)
    }
}
/// Debug switches read once (`G14D_DEBUG_ENC` / `_RNN` / `_DEC`: also run the CPU stage next to a hook and print
/// the gap).
fn debug(which: usize) -> bool {
    static F: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    F.get_or_init(|| {
        ["G14D_DEBUG_ENC", "G14D_DEBUG_RNN", "G14D_DEBUG_DEC"]
            .map(|k| std::env::var_os(k).is_some())
    })[which]
}

fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// PyTorch GRUCell (gate rows r, z, n), `h` updated in place.
pub struct GruCell {
    pub wi: Vec<f32>, // [3h][in]
    pub wh: Vec<f32>, // [3h][h]
    pub bi: Vec<f32>,
    pub bh: Vec<f32>,
    pub n_in: usize,
    pub h: usize,
}
impl GruCell {
    fn load(g: &Graph, base: &str) -> Result<GruCell> {
        let gi = g.param(&format!("{base}/grucell/Gemm"), 1)?;
        let gh = g.param(&format!("{base}/grucell/Gemm_1"), 1)?;
        Ok(GruCell {
            wi: gi.f().to_vec(),
            wh: gh.f().to_vec(),
            bi: g.param(&format!("{base}/grucell/Gemm"), 2)?.f().to_vec(),
            bh: g.param(&format!("{base}/grucell/Gemm_1"), 2)?.f().to_vec(),
            n_in: *gi.dims().get(1).ok_or("GRU weights: rank")?,
            h: *gh.dims().get(1).ok_or("GRU weights: rank")?,
        })
    }
    pub fn step(&self, x: &[f32], h: &mut [f32]) {
        let n = self.h;
        let (mut gi, mut gh) = ([0f32; 3 * H], [0f32; 3 * H]);
        let (gi, gh) = (&mut gi[..3 * n], &mut gh[..3 * n]);
        gi.copy_from_slice(&self.bi);
        matvec(&self.wi, &qv(x), gi);
        gh.copy_from_slice(&self.bh);
        matvec(&self.wh, &qv(h), gh);
        for j in 0..n {
            let r = sig(gi[j] + gh[j]);
            let z = sig(gi[n + j] + gh[n + j]);
            let nn = (gi[2 * n + j] + r * gh[2 * n + j]).tanh();
            h[j] = (h[j] - nn) * z + nn;
        }
    }
}

/// ONNX bidirectional GRU (gate rows z, r, h; linear_before_reset), hidden 64, over a sequence of positions.
pub struct BiGru {
    pub w: Vec<f32>, // [2][192][64]
    pub r: Vec<f32>, // [2][192][64]
    pub b: Vec<f32>, // [2][384]
}
impl BiGru {
    /// x: [seq][64] → y: [seq][128] (forward h | backward h).
    pub fn run(&self, x: &[f32], seq: usize, y: &mut [f32]) {
        let hs = C;
        let x = qv(&x[..seq * C]);
        let (mut gx, mut gh) = ([0f32; 3 * C], [0f32; 3 * C]);
        for dir in 0..2 {
            let (w, r, b) = (
                &self.w[dir * 3 * hs * C..(dir + 1) * 3 * hs * C],
                &self.r[dir * 3 * hs * hs..(dir + 1) * 3 * hs * hs],
                &self.b[dir * 6 * hs..],
            );
            let mut h = [0.0f32; C];
            for step in 0..seq {
                let t = if dir == 0 { step } else { seq - 1 - step };
                gx.copy_from_slice(&b[..3 * hs]);
                matvec(w, &x[t * C..(t + 1) * C], &mut gx);
                gh.copy_from_slice(&b[3 * hs..6 * hs]);
                matvec(r, &qv(&h), &mut gh);
                for j in 0..hs {
                    let z = sig(gx[j] + gh[j]);
                    let rr = sig(gx[hs + j] + gh[hs + j]);
                    let n = (gx[2 * hs + j] + rr * gh[2 * hs + j]).tanh();
                    h[j] = (1.0 - z) * n + z * h[j];
                }
                y[t * 128 + dir * 64..t * 128 + dir * 64 + 64].copy_from_slice(&h);
            }
        }
    }
}

fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len() as f32;
    let m = x.iter().sum::<f32>() / n;
    let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / n;
    let s = 1.0 / (v + 1e-5).sqrt();
    for (i, a) in x.iter_mut().enumerate() {
        *a = (*a - m) * s * w[i] + b[i];
    }
}

/// One dual-path RNN block on `[w][64]`: intra BiGRU over positions + fc + LN + residual, then a per-position GRU cell
/// across frames (state `h`, `[w][64]`) + fc + LN + residual.
pub struct Dprnn {
    pub intra: BiGru,
    pub fc_intra_w: Vec<f32>, // [128][64] (in × out)
    pub fc_intra_b: Vec<f32>,
    pub ln_intra: (Vec<f32>, Vec<f32>),
    pub inter: GruCell,
    pub fc_inter_w: Vec<f32>, // [64][64] (out × in)
    pub fc_inter_b: Vec<f32>,
    pub ln_inter: (Vec<f32>, Vec<f32>),
}
impl Dprnn {
    fn load(g: &Graph, base: &str) -> Result<Dprnn> {
        let p = |n: &str, i: usize| -> Result<Vec<f32>> {
            Ok(g.param(&format!("{base}/{n}"), i)?.f().to_vec())
        };
        Ok(Dprnn {
            intra: BiGru {
                w: p("intra_gru/GRU", 1)?,
                r: p("intra_gru/GRU", 2)?,
                b: p("intra_gru/GRU", 3)?,
            },
            fc_intra_w: p("fc_intra/MatMul", 1)?,
            fc_intra_b: p("fc_intra/Add", 0)?,
            ln_intra: (
                p("ln_intra/LayerNormalization", 1)?,
                p("ln_intra/LayerNormalization", 2)?,
            ),
            inter: GruCell::load(g, &format!("{base}/inter_gru"))?,
            fc_inter_w: p("fc_inter/Gemm", 1)?,
            fc_inter_b: p("fc_inter/Gemm", 2)?,
            ln_inter: (
                p("ln_inter/LayerNormalization", 1)?,
                p("ln_inter/LayerNormalization", 2)?,
            ),
        })
    }
    /// `y`: scratch of at least `w` × 128.
    pub fn run(&self, x: &mut [f32], w: usize, h: &mut [f32], y: &mut [f32]) {
        let y = &mut y[..w * 128];
        self.intra.run(x, w, y);
        let y = qv(y);
        for p in 0..w {
            let mut o = [0f32; C];
            o.copy_from_slice(&self.fc_intra_b);
            for i in 0..128 {
                axpy(
                    &mut o,
                    y[p * 128 + i],
                    &self.fc_intra_w[i * 64..(i + 1) * 64],
                );
            }
            layer_norm(&mut o, &self.ln_intra.0, &self.ln_intra.1);
            for j in 0..64 {
                x[p * 64 + j] = qs(x[p * 64 + j] + o[j]);
            }
        }
        for p in 0..w {
            let hp = &mut h[p * 64..(p + 1) * 64];
            self.inter.step(&x[p * 64..(p + 1) * 64], hp);
            hp.iter_mut().for_each(|v| *v = qs(*v));
            let mut o = [0f32; C];
            o.copy_from_slice(&self.fc_inter_b);
            matvec(&self.fc_inter_w, &qv(hp), &mut o);
            layer_norm(&mut o, &self.ln_inter.0, &self.ln_inter.1);
            for j in 0..64 {
                x[p * 64 + j] = qs(x[p * 64 + j] + o[j]);
            }
        }
    }
}

/// Depthwise 1×3 (pad 1, stride s, no bias) then pointwise 64×64 + bias, ReLU. `[w][64]` → `[w/s][64]`.
pub struct DwPw {
    pub dw: Vec<f32>, // [64][3]
    pub pw: Vec<f32>, // [64 out][64 in]
    pub b: Vec<f32>,
    pub s: usize,
}
impl DwPw {
    fn load(g: &Graph, base: &str, a: &str, b: &str, s: usize) -> Result<DwPw> {
        Ok(DwPw {
            dw: g.param(&format!("{base}.{a}/Conv"), 1)?.f().to_vec(),
            pw: g.param(&format!("{base}.{b}/Conv"), 1)?.f().to_vec(),
            b: g.param(&format!("{base}.{b}/Conv"), 2)?.f().to_vec(),
            s,
        })
    }
    /// `[w][64]` → `y[..wo * 64]` (returns wo); `d`: scratch of at least wo × 64.
    pub fn run(&self, x: &[f32], w: usize, d: &mut [f32], y: &mut [f32]) -> usize {
        let wo = (w + 2 - 3) / self.s + 1;
        let x = qv(&x[..w * 64]);
        let d = &mut d[..wo * 64];
        for o in 0..wo {
            for c in 0..64 {
                let mut a = 0.0;
                for k in 0..3 {
                    let i = (o * self.s + k) as isize - 1;
                    if i >= 0 && (i as usize) < w {
                        a += self.dw[c * 3 + k] * x[i as usize * 64 + c];
                    }
                }
                d[o * 64 + c] = a;
            }
        }
        pointwise(d, wo, &self.pw, &self.b, 64, y);
        wo
    }
}

/// `x` is `[w][ci]` (`ci` = len / w) → `y[..w * n]`, + bias, ReLU.
fn pointwise(x: &[f32], w: usize, pw: &[f32], b: &[f32], n: usize, y: &mut [f32]) {
    let ci = x.len() / w;
    let x = qv(x);
    for p in 0..w {
        let yp = &mut y[p * n..(p + 1) * n];
        yp.copy_from_slice(&b[..n]);
        matvec(&pw[..n * ci], &x[p * ci..(p + 1) * ci], yp);
        yp.iter_mut().for_each(|v| *v = v.max(0.0));
    }
}

/// Grouped linear (`[G][in][out]` weights), + bias, optional ReLU.
pub struct Grouped {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub g: usize,
    pub gi: usize,
    pub go: usize,
}
impl Grouped {
    fn load(gr: &Graph, base: &str) -> Result<Grouped> {
        let w = gr.param(&format!("{base}/MatMul"), 1)?;
        let d = w.dims();
        if d.len() != 3 || w.f().len() != d[0] * d[1] * d[2] {
            return Err(format!("{base}: grouped weights {d:?}"));
        }
        Ok(Grouped {
            w: w.f().to_vec(),
            b: gr.param(&format!("{base}/Add"), 1)?.f().to_vec(),
            g: d[0],
            gi: d[1],
            go: d[2],
        })
    }
    /// `y`: `g` × `go` values.
    pub fn run(&self, x: &[f32], relu: bool, y: &mut [f32]) {
        y.copy_from_slice(&self.b);
        let x = qv(x);
        for g in 0..self.g {
            for i in 0..self.gi {
                let wr = &self.w[(g * self.gi + i) * self.go..(g * self.gi + i + 1) * self.go];
                axpy(
                    &mut y[g * self.go..(g + 1) * self.go],
                    x[g * self.gi + i],
                    wr,
                );
            }
        }
        if relu {
            y.iter_mut().for_each(|v| *v = v.max(0.0));
        }
    }
}

/// Decoder up-stage: k depthwise 1×3 convs (pad 1, no bias) interleaved to w·k positions, pointwise + bias, ReLU.
pub struct Up {
    pub dws: Vec<Vec<f32>>,
    pub pw: Vec<f32>,
    pub b: Vec<f32>,
}
impl Up {
    fn load(g: &Graph, base: &str, k: usize) -> Result<Up> {
        let last = base.rsplit('/').next().unwrap_or(base);
        Ok(Up {
            dws: (0..k)
                .map(|j| {
                    Ok(g.param(&format!("{base}/{last}.0/convs.{j}/Conv"), 1)?
                        .f()
                        .to_vec())
                })
                .collect::<Result<_>>()?,
            pw: g.param(&format!("{base}/{last}.1/Conv"), 1)?.f().to_vec(),
            b: g.param(&format!("{base}/{last}.1/Conv"), 2)?.f().to_vec(),
        })
    }
    /// `[w][64]` → `y[..w·k × 64]`; `u`: scratch of at least w·k × 64.
    pub fn run(&self, x: &[f32], w: usize, u: &mut [f32], y: &mut [f32]) {
        let k = self.dws.len();
        let x = qv(&x[..w * 64]);
        let u = &mut u[..w * k * 64];
        for (j, dw) in self.dws.iter().enumerate() {
            for p in 0..w {
                for c in 0..64 {
                    let mut a = 0.0;
                    for t in 0..3 {
                        let i = (p + t) as isize - 1;
                        if i >= 0 && (i as usize) < w {
                            a += dw[c * 3 + t] * x[i as usize * 64 + c];
                        }
                    }
                    u[(p * k + j) * 64 + c] = a;
                }
            }
        }
        pointwise(u, w * k, &self.pw, &self.b, 64, y);
    }
}

/// Skip path: per-channel scale + bias (depthwise 1×1), ReLU, added to `y`.
pub struct Skip {
    pub s: Vec<f32>,
    pub b: Vec<f32>,
}
impl Skip {
    fn load(g: &Graph, base: &str) -> Result<Skip> {
        Ok(Skip {
            s: g.param(&format!("{base}/Conv"), 1)?.f().to_vec(),
            b: g.param(&format!("{base}/Conv"), 2)?.f().to_vec(),
        })
    }
    pub fn add(&self, e: &[f32], y: &mut [f32]) {
        for (i, v) in y.iter_mut().enumerate() {
            let c = i % 64;
            *v += (self.s[c] * e[i] + self.b[c]).max(0.0);
        }
    }
}

/// Replaces [`Model::mid_cpu`] (the NPU stage).
pub trait Mid {
    fn run(&mut self, xe: &[f32], xd: &[f32]) -> (Vec<f32>, Vec<f32>);
}
/// Replaces both dual-path RNN blocks of one path (in place on `[w][64]`).
pub trait Rnn {
    fn run(&mut self, x: &mut [f32]);
}
/// Replaces the encoders: `erb_buf` (3 frames × NB), `df_buf` (3 frames × re|im × NDF) → ([e0 [480][64], e1 [160][64],
/// e2 [80][64], e3 [40][64]], c0 [96][64], xd [48][64]).
pub trait Enc {
    fn run(&mut self, erb_buf: &[f32], df_buf: &[f32]) -> ([Vec<f32>; 4], Vec<f32>, Vec<f32>);
}
/// Replaces the ERB decoder and convp: (d [40][64], [e0, e1, e2, e3], c0 history [5][96][64]) → (mask [NB], qp [96][10]).
pub trait Dec {
    fn run(&mut self, d: &[f32], e: &[Vec<f32>; 4], c0_hist: &[f32]) -> (Vec<f32>, Vec<f32>);
}
/// Both dual-path RNN paths at once (in place).
pub trait Rnns {
    fn run(&mut self, xe: &mut [f32], xd: &mut [f32]);
}
/// The embedding + decoder heads, the ERB decoder and convp at once: (xe, xd, [e0..e3], c0 history) → (coefs [960],
/// mask [NB], qp [96][10]).
pub trait MidDec {
    fn run(
        &mut self,
        xe: &[f32],
        xd: &[f32],
        e: &[Vec<f32>; 4],
        c0_hist: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>);
}
/// Replaces the whole network: the features of the last three frames (as [`Enc`]) → the DF coefficients before convp
/// [96][10], the mask [NB] and convp's output [96][10].
pub trait Whole {
    fn run(
        &mut self,
        erb_buf: &[f32],
        df_buf: &[f32],
        coefs: &mut [f32],
        mask: &mut [f32],
        qp: &mut [f32],
    );
}

/// Stages run elsewhere (the NPU) instead of on the CPU.
#[derive(Default)]
pub struct Hooks<'a> {
    /// Everything; the others are then not called.
    pub whole: Option<&'a mut dyn Whole>,
    pub enc: Option<&'a mut dyn Enc>,
    pub dec: Option<&'a mut dyn Dec>,
    pub rnns: Option<&'a mut dyn Rnns>,
    pub mid_dec: Option<&'a mut dyn MidDec>,
    pub mid: Option<&'a mut dyn Mid>,
    pub erb_rnn: Option<&'a mut dyn Rnn>,
    pub df_rnn: Option<&'a mut dyn Rnn>,
}

pub struct Model {
    wnorm: f32,
    pub erb_conv0: (Vec<f32>, Vec<f32>), // [64][1][3][3], bias
    pub erb_conv: [DwPw; 3],
    pub dprnn_erb: [Dprnn; 2],
    pub df_conv0: (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), // re [32][1][3][3], im [32][1][3][3], pw [64][64], pw bias
    pub df_conv1: DwPw,
    pub dprnn_df: [Dprnn; 2],
    pub df_fc_emb: Grouped,
    pub erb_fc_emb: Grouped,
    pub emb_in: Grouped,
    pub emb_gru: GruCell,
    pub emb_out: Grouped,
    pub ed_in: Grouped,
    pub ed_gru: [GruCell; 2],
    pub ed_out: Grouped,
    pub ed_fc: Grouped,
    pub skips: [Skip; 4],          // conv3p, conv2p, conv1p, conv0p
    pub ups: [Up; 3],              // convt3 (k2), convt2 (k2), convt1 (k3)
    pub out_conv: (Vec<f32>, f32), // [64][3] ([1][64][1][3]), bias
    pub dd_in: Grouped,
    pub dd_gru: [GruCell; 2],
    pub dd_skip: Grouped,
    pub dd_out: Grouped,
    pub convp: (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), // convs.0 [5][32][5][1], convs.1, pw [10][10], pw bias
}

/// Everything that persists between hops.
#[derive(Clone)]
pub struct State {
    erb_norm: Vec<f32>,
    spec_norm: Vec<f32>,
    erb_buf: Vec<f32>,   // [3][481], oldest first
    df_buf: Vec<f32>,    // [3][2][96]
    h_erb: Vec<f32>,     // [2][40][64]
    h_df: Vec<f32>,      // [2][48][64]
    h_emb: Vec<f32>,     // [256]
    h_ed: Vec<f32>,      // [2][256]
    h_dd: Vec<f32>,      // [2][256]
    convp_buf: Vec<f32>, // [5][96][64], oldest first
    mask_spec: Vec<f32>, // [3][481][2]
    coefs_buf: Vec<f32>, // [3][96][5][2]
    df_spec: Vec<f32>,   // [5][481][2]
    sc: Scratch,
}

/// Per-hop working buffers, sized once in [`Model::state`], so a hop on the CPU does not allocate.
#[derive(Clone)]
struct Scratch {
    s: Vec<f32>,      // [481][2] scaled spectrum
    e: [Vec<f32>; 4], // e0 [480][64], e1 [160][64], e2 [80][64], e3 [40][64]
    c0: Vec<f32>,     // [96][64]
    xe: Vec<f32>,     // [40][64]
    xd: Vec<f32>,     // [48][64]
    y: Vec<f32>,      // [48][128] intra BiGRU output
    a: Vec<f32>,      // [480][64] general (dw output, decoder ping-pong)
    b: Vec<f32>,      // [480][64]
    t: Vec<f32>,      // [480][64]
    mid: MidScratch,
    mask: Vec<f32>,   // [481]
    qp: Vec<f32>,     // [96][10]
    masked: Vec<f32>, // [481][2]
}

/// Buffers of the embedding GRU and the decoder heads.
#[derive(Clone)]
pub struct MidScratch {
    cat: Vec<f32>,
    x: Vec<f32>,
    emb: Vec<f32>,
    eo: Vec<f32>,
    skip: Vec<f32>,
    /// ERB decoder input [40][64].
    pub d: Vec<f32>,
    /// DF coefficients before the temporal conv [96][10].
    pub coefs: Vec<f32>,
}

impl Model {
    pub fn load(g: &Graph) -> Result<Model> {
        let f = |n: &str, i: usize| -> Result<Vec<f32>> { Ok(g.param(n, i)?.f().to_vec()) };
        let m = Model {
            wnorm: *g
                .initializer("wnorm")
                .and_then(|v| v.f().first())
                .ok_or("no wnorm")?,
            erb_conv0: (
                f("enc/erb_conv0/erb_conv0.1/Conv", 1)?,
                f("enc/erb_conv0/erb_conv0.1/Conv", 2)?,
            ),
            erb_conv: [
                DwPw::load(g, "enc/erb_conv1/erb_conv1", "0", "1", 3)?,
                DwPw::load(g, "enc/erb_conv2/erb_conv2", "0", "1", 2)?,
                DwPw::load(g, "enc/erb_conv3/erb_conv3", "0", "1", 2)?,
            ],
            dprnn_erb: [
                Dprnn::load(g, "enc/dprnn_erb/blocks.0")?,
                Dprnn::load(g, "enc/dprnn_erb/blocks.1")?,
            ],
            df_conv0: (
                f("enc/df_conv0/df_conv0.1/convs.0/Conv", 1)?,
                f("enc/df_conv0/df_conv0.1/convs.1/Conv", 1)?,
                f("enc/df_conv0/df_conv0.2/Conv", 1)?,
                f("enc/df_conv0/df_conv0.2/Conv", 2)?,
            ),
            df_conv1: DwPw::load(g, "enc/df_conv1/df_conv1", "0", "1", 2)?,
            dprnn_df: [
                Dprnn::load(g, "enc/dprnn_df/blocks.0")?,
                Dprnn::load(g, "enc/dprnn_df/blocks.1")?,
            ],
            df_fc_emb: Grouped::load(g, "enc/df_fc_emb/df_fc_emb.0")?,
            erb_fc_emb: Grouped::load(g, "enc/erb_fc_emb/erb_fc_emb.0")?,
            emb_in: Grouped::load(g, "enc/emb_gru/linear_in/linear_in.0")?,
            emb_gru: GruCell::load(g, "enc/emb_gru/gru.0")?,
            emb_out: Grouped::load(g, "enc/emb_gru/linear_out/linear_out.0")?,
            ed_in: Grouped::load(g, "erb_dec/emb_gru/linear_in/linear_in.0")?,
            ed_gru: [
                GruCell::load(g, "erb_dec/emb_gru/gru.0")?,
                GruCell::load(g, "erb_dec/emb_gru/gru.1")?,
            ],
            ed_out: Grouped::load(g, "erb_dec/emb_gru/linear_out/linear_out.0")?,
            ed_fc: Grouped::load(g, "erb_dec/erb_fc_emb/erb_fc_emb.0")?,
            skips: [
                Skip::load(g, "erb_dec/conv3p/conv3p.0")?,
                Skip::load(g, "erb_dec/conv2p/conv2p.0")?,
                Skip::load(g, "erb_dec/conv1p/conv1p.0")?,
                Skip::load(g, "erb_dec/conv0p/conv0p.0")?,
            ],
            ups: [
                Up::load(g, "erb_dec/convt3", 2)?,
                Up::load(g, "erb_dec/convt2", 2)?,
                Up::load(g, "erb_dec/convt1", 3)?,
            ],
            out_conv: (
                f("erb_dec/conv0_out/conv0_out.0/Conv", 1)?,
                *f("erb_dec/conv0_out/conv0_out.0/Conv", 2)?
                    .first()
                    .ok_or("conv0_out bias")?,
            ),
            dd_in: Grouped::load(g, "df_dec/df_gru/linear_in/linear_in.0")?,
            dd_gru: [
                GruCell::load(g, "df_dec/df_gru/gru.0")?,
                GruCell::load(g, "df_dec/df_gru/gru.1")?,
            ],
            dd_skip: Grouped::load(g, "df_dec/df_skip")?,
            dd_out: Grouped::load(g, "df_dec/df_out/df_out.0")?,
            convp: (
                f("df_dec/df_convp/df_convp.1/convs.0/Conv", 1)?,
                f("df_dec/df_convp/df_convp.1/convs.1/Conv", 1)?,
                f("df_dec/df_convp/df_convp.2/Conv", 1)?,
                f("df_dec/df_convp/df_convp.2/Conv", 2)?,
            ),
        };
        m.check()?;
        Ok(m)
    }

    /// Every weight has the size the compute code indexes with, so a model that loads never panics later.
    fn check(&self) -> Result<()> {
        let want = |what: &str, v: &[f32], n: usize| {
            if v.len() == n {
                Ok(())
            } else {
                Err(format!("DPDFNet: {what} has {} values, want {n}", v.len()))
            }
        };
        let gru = |what: &str, g: &GruCell, n_in: usize, h: usize| -> Result<()> {
            if (g.n_in, g.h) != (n_in, h) {
                return Err(format!(
                    "DPDFNet: {what} is {}x{}, want {n_in}x{h}",
                    g.n_in, g.h
                ));
            }
            want(what, &g.wi, 3 * h * n_in)?;
            want(what, &g.wh, 3 * h * h)?;
            want(what, &g.bi, 3 * h)?;
            want(what, &g.bh, 3 * h)
        };
        let grouped = |what: &str, g: &Grouped, n_in: usize, n_out: usize| -> Result<()> {
            if g.g * g.gi != n_in || g.g * g.go != n_out {
                return Err(format!(
                    "DPDFNet: {what} maps {}x{} -> {}x{}",
                    g.g, g.gi, g.g, g.go
                ));
            }
            want(what, &g.b, n_out)
        };
        let dwpw = |what: &str, l: &DwPw| -> Result<()> {
            want(what, &l.dw, C * 3)?;
            want(what, &l.pw, C * C)?;
            want(what, &l.b, C)
        };
        want("erb_conv0", &self.erb_conv0.0, C * 9)?;
        want("erb_conv0 bias", &self.erb_conv0.1, C)?;
        for l in self.erb_conv.iter().chain([&self.df_conv1]) {
            dwpw("encoder conv", l)?;
        }
        for b in self.dprnn_erb.iter().chain(&self.dprnn_df) {
            want("intra GRU W", &b.intra.w, 2 * 3 * C * C)?;
            want("intra GRU R", &b.intra.r, 2 * 3 * C * C)?;
            want("intra GRU B", &b.intra.b, 2 * 6 * C)?;
            want("fc_intra", &b.fc_intra_w, 2 * C * C)?;
            want("fc_intra bias", &b.fc_intra_b, C)?;
            gru("inter GRU", &b.inter, C, C)?;
            want("fc_inter", &b.fc_inter_w, C * C)?;
            want("fc_inter bias", &b.fc_inter_b, C)?;
            for v in [&b.ln_intra.0, &b.ln_intra.1, &b.ln_inter.0, &b.ln_inter.1] {
                want("layer norm", v, C)?;
            }
        }
        want("df_conv0 re", &self.df_conv0.0, 32 * 9)?;
        want("df_conv0 im", &self.df_conv0.1, 32 * 9)?;
        want("df_conv0 pw", &self.df_conv0.2, C * C)?;
        want("df_conv0 bias", &self.df_conv0.3, C)?;
        grouped(
            "erb_fc_emb",
            &self.erb_fc_emb,
            W_ERB * C,
            self.erb_fc_emb.g * self.erb_fc_emb.go,
        )?;
        grouped(
            "df_fc_emb",
            &self.df_fc_emb,
            W_DF * C,
            self.df_fc_emb.g * self.df_fc_emb.go,
        )?;
        let cat = self.erb_fc_emb.g * self.erb_fc_emb.go + self.df_fc_emb.g * self.df_fc_emb.go;
        grouped("emb_in", &self.emb_in, cat, H)?;
        gru("emb GRU", &self.emb_gru, H, H)?;
        let emb = self.emb_out.g * self.emb_out.go;
        grouped("emb_out", &self.emb_out, H, emb)?;
        grouped("ed_in", &self.ed_in, emb, H)?;
        for g in self.ed_gru.iter().chain(&self.dd_gru) {
            gru("decoder GRU", g, H, H)?;
        }
        grouped("ed_out", &self.ed_out, H, self.ed_out.g * self.ed_out.go)?;
        grouped(
            "ed_fc",
            &self.ed_fc,
            self.ed_out.g * self.ed_out.go,
            W_ERB * C,
        )?;
        grouped("dd_in", &self.dd_in, emb, H)?;
        grouped("dd_skip", &self.dd_skip, emb, H)?;
        grouped("dd_out", &self.dd_out, H, NDF * 10)?;
        for k in &self.skips {
            want("skip", &k.s, C)?;
            want("skip bias", &k.b, C)?;
        }
        for (u, k) in self.ups.iter().zip([2, 2, 3]) {
            if u.dws.len() != k {
                return Err("DPDFNet: decoder up-stage phases".into());
            }
            for d in &u.dws {
                want("up dw", d, C * 3)?;
            }
            want("up pw", &u.pw, C * C)?;
            want("up bias", &u.b, C)?;
        }
        want("out_conv", &self.out_conv.0, C * 3)?;
        want("convp 0", &self.convp.0, 5 * 32 * 5)?;
        want("convp 1", &self.convp.1, 5 * 32 * 5)?;
        want("convp pw", &self.convp.2, 100)?;
        want("convp bias", &self.convp.3, 10)
    }

    /// The initial state; `erb_init` / `spec_init` are the ONNX metadata's norm initialisations.
    pub fn state(&self, erb_init: &[f32], spec_init: &[f32]) -> State {
        State {
            erb_norm: erb_init.to_vec(),
            spec_norm: spec_init.to_vec(),
            erb_buf: vec![0.0; 3 * NB],
            df_buf: vec![0.0; 3 * 2 * NDF],
            h_erb: vec![0.0; 2 * W_ERB * C],
            h_df: vec![0.0; 2 * W_DF * C],
            h_emb: vec![0.0; H],
            h_ed: vec![0.0; 2 * H],
            h_dd: vec![0.0; 2 * H],
            convp_buf: vec![0.0; 5 * NDF * C],
            mask_spec: vec![0.0; 3 * NB * 2],
            coefs_buf: vec![0.0; 3 * NDF * 10],
            df_spec: vec![0.0; 5 * NB * 2],
            sc: Scratch {
                s: vec![0.0; 2 * NB],
                e: [
                    vec![0.0; 480 * C],
                    vec![0.0; 160 * C],
                    vec![0.0; 80 * C],
                    vec![0.0; 40 * C],
                ],
                c0: vec![0.0; NDF * C],
                xe: vec![0.0; W_ERB * C],
                xd: vec![0.0; W_DF * C],
                y: vec![0.0; W_DF * 2 * C],
                a: vec![0.0; 480 * C],
                b: vec![0.0; 480 * C],
                t: vec![0.0; 480 * C],
                mid: self.mid_scratch(),
                mask: vec![0.0; NB],
                qp: vec![0.0; NDF * 10],
                masked: vec![0.0; 2 * NB],
            },
        }
    }

    pub fn mid_scratch(&self) -> MidScratch {
        let n = |g: &Grouped| g.g * g.go;
        MidScratch {
            cat: vec![0.0; n(&self.erb_fc_emb) + n(&self.df_fc_emb)],
            x: vec![0.0; H],
            emb: vec![0.0; n(&self.emb_out)],
            eo: vec![0.0; n(&self.ed_out)],
            skip: vec![0.0; H],
            d: vec![0.0; W_ERB * C],
            coefs: vec![0.0; NDF * 10],
        }
    }

    /// One hop. `spec`: [481][2] unscaled; returns the enhanced spectrum [481][2] (unscaled).
    pub fn hop(&self, st: &mut State, spec: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; 2 * NB];
        self.hop_mid(st, spec, Hooks::default(), &mut out);
        out
    }

    /// Embedding GRU and the two decoder heads on the CPU: fills `m.d` ([40][64], erb decoder input after erb_fc_emb)
    /// and `m.coefs` (the df coefficients before the temporal conv, [96][10], after tanh).
    pub fn mid_cpu(
        &self,
        h_emb: &mut [f32],
        h_ed: &mut [f32],
        h_dd: &mut [f32],
        m: &mut MidScratch,
        xe: &[f32],
        xd: &[f32],
    ) {
        let a = self.erb_fc_emb.g * self.erb_fc_emb.go;
        let (ca, cb) = m.cat.split_at_mut(a);
        self.erb_fc_emb.run(xe, true, ca);
        self.df_fc_emb.run(xd, true, cb);
        self.emb_in.run(&m.cat, true, &mut m.x);
        self.emb_gru.step(&m.x, h_emb);
        self.emb_out.run(h_emb, true, &mut m.emb);
        self.ed_in.run(&m.emb, true, &mut m.x);
        for (l, cell) in self.ed_gru.iter().enumerate() {
            let h = &mut h_ed[l * H..(l + 1) * H];
            cell.step(&m.x, h);
            m.x.copy_from_slice(h);
        }
        self.ed_out.run(&m.x, true, &mut m.eo);
        self.ed_fc.run(&m.eo, true, &mut m.d);
        self.dd_in.run(&m.emb, true, &mut m.x);
        for (l, cell) in self.dd_gru.iter().enumerate() {
            let h = &mut h_dd[l * H..(l + 1) * H];
            cell.step(&m.x, h);
            m.x.copy_from_slice(h);
        }
        self.dd_skip.run(&m.emb, false, &mut m.skip);
        for (a, b) in m.x.iter_mut().zip(&m.skip) {
            *a += b;
        }
        self.dd_out.run(&m.x, false, &mut m.coefs);
        m.coefs.iter_mut().for_each(|v| *v = v.tanh());
    }

    /// ERB encoder: `erb_buf` (3 × NB) → e0..e3; `t`: scratch of [160][64].
    pub fn erb_enc_cpu(&self, erb_buf: &[f32], e: &mut [Vec<f32>; 4], t: &mut [f32]) {
        let (w0, b0) = &self.erb_conv0;
        let buf = qv(erb_buf);
        let e0 = &mut e[0];
        for p in 0..480 {
            for c in 0..C {
                let mut a = b0[c];
                for t in 0..3 {
                    for k in 0..3 {
                        let i = (p + k) as isize - 1;
                        if i >= 0 && i < 480 {
                            a += w0[(c * 3 + t) * 3 + k] * buf[t * NB + i as usize];
                        }
                    }
                }
                e0[p * C + c] = a.max(0.0);
            }
        }
        for (l, w) in [480, 160, 80].into_iter().enumerate() {
            let (lo, hi) = e.split_at_mut(l + 1);
            self.erb_conv[l].run(&lo[l], w, t, &mut hi[0]);
        }
    }

    /// DF encoder: `df_buf` (3 × re|im × NDF) → c0 [96][64], xd [48][64]; `t`: scratch of [96][64].
    pub fn df_enc_cpu(&self, df_buf: &[f32], c0: &mut [f32], xd: &mut [f32], t: &mut [f32]) {
        let (wr, wi, pw, pb) = &self.df_conv0;
        let buf = qv(df_buf);
        let raw = &mut t[..NDF * C];
        for p in 0..NDF {
            for c in 0..32 {
                for (half, w) in [(0usize, wr), (1, wi)] {
                    let mut a = 0.0;
                    for t in 0..3 {
                        for k in 0..3 {
                            let i = (p + k) as isize - 1;
                            if i >= 0 && (i as usize) < NDF {
                                a +=
                                    w[(c * 3 + t) * 3 + k] * buf[(t * 2 + half) * NDF + i as usize];
                            }
                        }
                    }
                    raw[p * C + half * 32 + c] = a;
                }
            }
        }
        pointwise(raw, NDF, pw, pb, C, c0);
        self.df_conv1.run(c0, NDF, t, xd);
    }

    /// ERB decoder: d [40][64] from the embedding head and the skips → mask [NB]. `a`, `b`, `t`: scratch of [480][64].
    pub fn dec_cpu(
        &self,
        d: &[f32],
        e: &[Vec<f32>; 4],
        a: &mut [f32],
        b: &mut [f32],
        t: &mut [f32],
        mask: &mut [f32],
    ) {
        a[..40 * C].copy_from_slice(&d[..40 * C]);
        self.skips[0].add(&e[3], &mut a[..40 * C]);
        self.ups[0].run(a, 40, t, b);
        self.skips[1].add(&e[2], &mut b[..80 * C]);
        self.ups[1].run(b, 80, t, a);
        self.skips[2].add(&e[1], &mut a[..160 * C]);
        self.ups[2].run(a, 160, t, b);
        self.skips[3].add(&e[0], &mut b[..480 * C]);
        let d = qv(&b[..480 * C]);
        for p in 0..480 {
            let mut a = self.out_conv.1;
            for c in 0..C {
                for k in 0..3 {
                    let i = (p + k) as isize - 1;
                    if (0..480).contains(&i) {
                        a += self.out_conv.0[c * 3 + k] * d[i as usize * C + c];
                    }
                }
            }
            mask[p] = sig(a);
        }
        mask[480] = mask[478];
    }

    /// DF path's convp over the last 5 frames of c0 ([5][96][64], oldest first) → qp [96][10]; `t`: scratch of [96][10].
    pub fn convp_cpu(&self, buf: &[f32], t: &mut [f32], qp: &mut [f32]) {
        let (k0, k1, pw, pb) = &self.convp;
        let buf = qv(buf);
        let raw = &mut t[..NDF * 10];
        for f in 0..NDF {
            for (half, k) in [(0usize, k0), (1, k1)] {
                for o in 0..5 {
                    let mut a = 0.0;
                    for ci in 0..32 {
                        for t in 0..5 {
                            a += k[(o * 32 + ci) * 5 + t] * buf[(t * NDF + f) * C + half * 32 + ci];
                        }
                    }
                    raw[f * 10 + half * 5 + o] = a;
                }
            }
        }
        pointwise(raw, NDF, pw, pb, 10, qp);
    }

    /// One hop with some stages run elsewhere (`hooks`); `out`: the enhanced spectrum [481][2] (unscaled). With no
    /// hooks (the CPU path) nothing is allocated.
    pub fn hop_mid(&self, st: &mut State, spec: &[f32], hooks: Hooks, out: &mut [f32]) {
        let sc = &mut st.sc;
        // ---- features (host) ----
        for (a, b) in sc.s.iter_mut().zip(spec) {
            *a = b * self.wnorm;
        }
        let s = &sc.s;
        let mut erb = [0f32; NB];
        for k in 0..NB {
            let m = (s[2 * k] * s[2 * k] + s[2 * k + 1] * s[2 * k + 1]).sqrt();
            let db = (m + 1e-10).ln() / std::f32::consts::LN_10 * 10.0;
            st.erb_norm[k] = st.erb_norm[k] * 0.98 + db * 0.02;
            erb[k] = (db - st.erb_norm[k]) / 40.0;
        }
        let mut dfin = [0f32; 2 * NDF]; // [re 96 | im 96]
        for k in 0..NDF {
            let m = (s[2 * k] * s[2 * k] + s[2 * k + 1] * s[2 * k + 1]).sqrt();
            st.spec_norm[k] = st.spec_norm[k] * 0.98 + m * 0.02;
            let d = (st.spec_norm[k] + 1e-12).sqrt();
            dfin[k] = s[2 * k] / d;
            dfin[NDF + k] = s[2 * k + 1] / d;
        }
        st.erb_buf.copy_within(NB.., 0);
        st.erb_buf[2 * NB..].copy_from_slice(&erb);
        st.df_buf.copy_within(2 * NDF.., 0);
        st.df_buf[4 * NDF..].copy_from_slice(&dfin);

        if let Some(w) = hooks.whole {
            w.run(
                &st.erb_buf,
                &st.df_buf,
                &mut sc.mid.coefs,
                &mut sc.mask,
                &mut sc.qp,
            );
        } else {
            self.network(st, hooks);
        }
        let sc = &mut st.sc;
        let coefs = &mut sc.mid.coefs;
        for (a, b) in coefs.iter_mut().zip(&sc.qp) {
            *a += b;
        }

        // ---- mask and deep filter (host) ----
        st.mask_spec.copy_within(2 * NB.., 0);
        st.mask_spec[4 * NB..].copy_from_slice(&sc.s);
        for i in 0..2 * NB {
            sc.masked[i] = st.mask_spec[i] * sc.mask[i / 2];
        }
        st.coefs_buf.copy_within(NDF * 10.., 0);
        st.coefs_buf[2 * NDF * 10..].copy_from_slice(coefs);
        st.df_spec.copy_within(2 * NB.., 0);
        st.df_spec[8 * NB..].copy_from_slice(&sc.masked);
        let out = &mut out[..2 * NB];
        out.copy_from_slice(&st.df_spec[4 * NB..6 * NB]); // middle frame
        for f in 0..NDF {
            let (mut re, mut im) = (0.0, 0.0);
            for t in 0..5 {
                let (sr, si) = (
                    st.df_spec[(t * NB + f) * 2],
                    st.df_spec[(t * NB + f) * 2 + 1],
                );
                let (cr, ci) = (
                    st.coefs_buf[f * 10 + t * 2],
                    st.coefs_buf[f * 10 + t * 2 + 1],
                );
                re += sr * cr - si * ci;
                im += sr * ci + si * cr;
            }
            out[2 * f] = re;
            out[2 * f + 1] = im;
        }
        out.iter_mut().for_each(|v| *v /= self.wnorm);
    }

    /// The network, from the features to the coefficients, the mask and convp's output, stage by stage.
    fn network(&self, st: &mut State, hooks: Hooks) {
        let sc = &mut st.sc;
        // ---- encoders ----
        match hooks.enc {
            Some(e) => {
                let r = e.run(&st.erb_buf, &st.df_buf);
                // G14D_DEBUG_ENC: also run the CPU encoders and print the gap per output
                if debug(0) {
                    let mut c = self.state(&st.erb_norm, &st.spec_norm).sc;
                    self.erb_enc_cpu(&st.erb_buf, &mut c.e, &mut c.t);
                    self.df_enc_cpu(&st.df_buf, &mut c.c0, &mut c.xd, &mut c.t);
                    let gaps: Vec<String> =
                        r.0.iter()
                            .chain([&r.1, &r.2])
                            .zip(c.e.iter().chain([&c.c0, &c.xd]))
                            .map(|(n, c)| {
                                let e = n
                                    .iter()
                                    .zip(c)
                                    .map(|(a, b)| (a - b).abs())
                                    .fold(0f32, f32::max);
                                let m = c.iter().fold(0f32, |m, v| m.max(v.abs()));
                                format!("{e:.2e}/{m:.2}")
                            })
                            .collect();
                    eprintln!(
                        "enc: max |npu - cpu| / max |cpu| (e0 e1 e2 e3 c0 xd): {}",
                        gaps.join(" ")
                    );
                }
                for (a, b) in sc.e.iter_mut().zip(&r.0) {
                    a.copy_from_slice(b);
                }
                sc.c0.copy_from_slice(&r.1);
                sc.xd.copy_from_slice(&r.2);
            }
            None => {
                self.df_enc_cpu(&st.df_buf, &mut sc.c0, &mut sc.xd, &mut sc.t);
                self.erb_enc_cpu(&st.erb_buf, &mut sc.e, &mut sc.t);
            }
        }
        sc.xe.copy_from_slice(&sc.e[3]);
        if let Some(r) = hooks.rnns {
            r.run(&mut sc.xe, &mut sc.xd);
        } else {
            match hooks.erb_rnn {
                Some(r) => {
                    let x0 = if debug(1) { Some(sc.xe.clone()) } else { None };
                    r.run(&mut sc.xe);
                    // G14D_DEBUG_RNN: also run the CPU blocks (on their own state) and print the gap per hop
                    if let Some(mut xc) = x0 {
                        for (b, blk) in self.dprnn_erb.iter().enumerate() {
                            blk.run(
                                &mut xc,
                                W_ERB,
                                &mut st.h_erb[b * W_ERB * C..(b + 1) * W_ERB * C],
                                &mut sc.y,
                            );
                        }
                        let e = xc
                            .iter()
                            .zip(&sc.xe)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max);
                        let m = xc.iter().fold(0f32, |m, v| m.max(v.abs()));
                        eprintln!(
                            "erb rnn: max |npu - cpu| {e:.3e} (max |cpu| {m:.3}); cpu[0..4] {:?} npu[0..4] {:?}",
                            &xc[..4],
                            &sc.xe[..4]
                        );
                    }
                }
                None => {
                    for (b, blk) in self.dprnn_erb.iter().enumerate() {
                        blk.run(
                            &mut sc.xe,
                            W_ERB,
                            &mut st.h_erb[b * W_ERB * C..(b + 1) * W_ERB * C],
                            &mut sc.y,
                        );
                    }
                }
            }

            match hooks.df_rnn {
                Some(r) => r.run(&mut sc.xd),
                None => {
                    for (b, blk) in self.dprnn_df.iter().enumerate() {
                        blk.run(
                            &mut sc.xd,
                            W_DF,
                            &mut st.h_df[b * W_DF * C..(b + 1) * W_DF * C],
                            &mut sc.y,
                        );
                    }
                }
            }
        }

        st.convp_buf.copy_within(NDF * C.., 0);
        st.convp_buf[4 * NDF * C..].copy_from_slice(&sc.c0);
        if let Some(md) = hooks.mid_dec {
            let (coefs, mask, qp) = md.run(&sc.xe, &sc.xd, &sc.e, &st.convp_buf);
            sc.mid.coefs.copy_from_slice(&coefs);
            sc.mask.copy_from_slice(&mask);
            sc.qp.copy_from_slice(&qp);
        } else {
            // ---- embedding + decoder heads (on the NPU when `mid` is given) ----
            match hooks.mid {
                Some(m) => {
                    let (d, coefs) = m.run(&sc.xe, &sc.xd);
                    sc.mid.d.copy_from_slice(&d);
                    sc.mid.coefs.copy_from_slice(&coefs);
                }
                None => self.mid_cpu(
                    &mut st.h_emb,
                    &mut st.h_ed,
                    &mut st.h_dd,
                    &mut sc.mid,
                    &sc.xe,
                    &sc.xd,
                ),
            }
            match hooks.dec {
                Some(dec) => {
                    let r = dec.run(&sc.mid.d, &sc.e, &st.convp_buf);
                    if debug(2) {
                        self.dec_cpu(
                            &sc.mid.d,
                            &sc.e,
                            &mut sc.a,
                            &mut sc.b,
                            &mut sc.t,
                            &mut sc.mask,
                        );
                        self.convp_cpu(&st.convp_buf, &mut sc.t, &mut sc.qp);
                        let gap = |a: &[f32], b: &[f32]| {
                            a.iter()
                                .zip(b)
                                .map(|(x, y)| (x - y).abs())
                                .fold(0f32, f32::max)
                        };
                        eprintln!(
                            "dec: max |npu - cpu| mask {:.2e}, convp {:.2e} (max {:.2})",
                            gap(&r.0, &sc.mask),
                            gap(&r.1, &sc.qp),
                            sc.qp.iter().fold(0f32, |m, v| m.max(v.abs()))
                        );
                    }
                    sc.mask.copy_from_slice(&r.0);
                    sc.qp.copy_from_slice(&r.1);
                }
                None => {
                    self.dec_cpu(
                        &sc.mid.d,
                        &sc.e,
                        &mut sc.a,
                        &mut sc.b,
                        &mut sc.t,
                        &mut sc.mask,
                    );
                    self.convp_cpu(&st.convp_buf, &mut sc.t, &mut sc.qp);
                }
            }
        }
    }
}
