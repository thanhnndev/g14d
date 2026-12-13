//! DPDFNet2 (48 kHz HR, Ceva, Apache-2.0) written out layer by layer in plain Rust f32, from the weights of the released
//! streaming ONNX graph. This is the structured form the NPU port follows (one function per stage, activations kept
//! position-major `[w][c]`), checked against `onnx_run` (the graph run node by node).
//!
//! One call = one 10 ms hop: spectrum in (481 complex bins, unscaled rfft of a Vorbis-windowed 960 frame), enhanced
//! spectrum out (4 hops later, as the graph does it).
use crate::onnx_run::Graph;

pub const NB: usize = 481;
const C: usize = 64;
const NDF: usize = 96;
const W_ERB: usize = 40;
const W_DF: usize = 48;
const H: usize = 256;

/// When set, every matmul/conv activation operand is rounded to bf16 (weights are rounded separately, by the
/// caller's choice of graph): emulates bf16 × bf16 → f32-accumulate MACs on the NPU.
pub static BF16_ACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// When set, the dual-path RNN's residual stream and its inter-frame GRU state are stored as bf16.
pub static BF16_STORE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[inline]
fn qs(x: f32) -> f32 {
    if BF16_STORE.load(std::sync::atomic::Ordering::Relaxed) { crate::onnx_run::bf16_round(x) } else { x }
}
#[inline]
fn q(x: f32) -> f32 {
    if BF16_ACT.load(std::sync::atomic::Ordering::Relaxed) { crate::onnx_run::bf16_round(x) } else { x }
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
    fn load(g: &Graph, base: &str) -> GruCell {
        let gi = g.param(&format!("{base}/grucell/Gemm"), 1);
        let gh = g.param(&format!("{base}/grucell/Gemm_1"), 1);
        GruCell {
            wi: gi.f().to_vec(),
            wh: gh.f().to_vec(),
            bi: g.param(&format!("{base}/grucell/Gemm"), 2).f().to_vec(),
            bh: g.param(&format!("{base}/grucell/Gemm_1"), 2).f().to_vec(),
            n_in: gi.dims()[1],
            h: gh.dims()[1],
        }
    }
    pub fn step(&self, x: &[f32], h: &mut [f32]) {
        let (n, k) = (self.h, self.n_in);
        let mv = |m: &[f32], row: usize, v: &[f32], len: usize| -> f32 { m[row * len..(row + 1) * len].iter().zip(v).map(|(a, b)| a * q(*b)).sum() };
        let mut out = vec![0.0; n];
        for j in 0..n {
            let r = sig(mv(&self.wi, j, x, k) + self.bi[j] + mv(&self.wh, j, h, n) + self.bh[j]);
            let z = sig(mv(&self.wi, n + j, x, k) + self.bi[n + j] + mv(&self.wh, n + j, h, n) + self.bh[n + j]);
            let nn = (mv(&self.wi, 2 * n + j, x, k) + self.bi[2 * n + j] + r * (mv(&self.wh, 2 * n + j, h, n) + self.bh[2 * n + j])).tanh();
            out[j] = (h[j] - nn) * z + nn;
        }
        h.copy_from_slice(&out);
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
        for dir in 0..2 {
            let (w, r, b) = (&self.w[dir * 3 * hs * C..], &self.r[dir * 3 * hs * hs..], &self.b[dir * 6 * hs..]);
            let mut h = vec![0.0f32; hs];
            let mut hn = vec![0.0f32; hs];
            for step in 0..seq {
                let t = if dir == 0 { step } else { seq - 1 - step };
                let xt = &x[t * C..(t + 1) * C];
                let mv = |m: &[f32], row: usize, v: &[f32]| -> f32 { m[row * 64..(row + 1) * 64].iter().zip(v).map(|(a, b)| a * q(*b)).sum() };
                for j in 0..hs {
                    let z = sig(mv(w, j, xt) + b[j] + mv(r, j, &h) + b[3 * hs + j]);
                    let rr = sig(mv(w, hs + j, xt) + b[hs + j] + mv(r, hs + j, &h) + b[4 * hs + j]);
                    let n = (mv(w, 2 * hs + j, xt) + b[2 * hs + j] + rr * (mv(r, 2 * hs + j, &h) + b[5 * hs + j])).tanh();
                    hn[j] = (1.0 - z) * n + z * h[j];
                }
                h.copy_from_slice(&hn);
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
    fn load(g: &Graph, base: &str) -> Dprnn {
        let p = |n: &str, i: usize| g.param(&format!("{base}/{n}"), i).f().to_vec();
        Dprnn {
            intra: BiGru { w: p("intra_gru/GRU", 1), r: p("intra_gru/GRU", 2), b: p("intra_gru/GRU", 3) },
            fc_intra_w: p("fc_intra/MatMul", 1),
            fc_intra_b: p("fc_intra/Add", 0),
            ln_intra: (p("ln_intra/LayerNormalization", 1), p("ln_intra/LayerNormalization", 2)),
            inter: GruCell::load(g, &format!("{base}/inter_gru")),
            fc_inter_w: p("fc_inter/Gemm", 1),
            fc_inter_b: p("fc_inter/Gemm", 2),
            ln_inter: (p("ln_inter/LayerNormalization", 1), p("ln_inter/LayerNormalization", 2)),
        }
    }
    pub fn run(&self, x: &mut [f32], w: usize, h: &mut [f32]) {
        let mut y = vec![0.0; w * 128];
        self.intra.run(x, w, &mut y);
        for p in 0..w {
            let mut o: Vec<f32> = self.fc_intra_b.clone();
            for i in 0..128 {
                let a = q(y[p * 128 + i]);
                for (j, oj) in o.iter_mut().enumerate() {
                    *oj += a * self.fc_intra_w[i * 64 + j];
                }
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
            let mut o: Vec<f32> = (0..64).map(|j| self.fc_inter_b[j] + (0..64).map(|i| self.fc_inter_w[j * 64 + i] * q(hp[i])).sum::<f32>()).collect();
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
    fn load(g: &Graph, base: &str, a: &str, b: &str, s: usize) -> DwPw {
        DwPw {
            dw: g.param(&format!("{base}.{a}/Conv"), 1).f().to_vec(),
            pw: g.param(&format!("{base}.{b}/Conv"), 1).f().to_vec(),
            b: g.param(&format!("{base}.{b}/Conv"), 2).f().to_vec(),
            s,
        }
    }
    pub fn run(&self, x: &[f32], w: usize) -> Vec<f32> {
        let wo = (w + 2 - 3) / self.s + 1;
        let mut d = vec![0.0; wo * 64];
        for o in 0..wo {
            for c in 0..64 {
                let mut a = 0.0;
                for k in 0..3 {
                    let i = (o * self.s + k) as isize - 1;
                    if i >= 0 && (i as usize) < w {
                        a += self.dw[c * 3 + k] * q(x[i as usize * 64 + c]);
                    }
                }
                d[o * 64 + c] = a;
            }
        }
        pointwise(&d, wo, &self.pw, &self.b, 64)
    }
}

fn pointwise(x: &[f32], w: usize, pw: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    let ci = x.len() / w;
    let mut y = vec![0.0; w * n];
    for p in 0..w {
        for co in 0..n {
            let mut a = b[co];
            for i in 0..ci {
                a += pw[co * ci + i] * q(x[p * ci + i]);
            }
            y[p * n + co] = a.max(0.0);
        }
    }
    y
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
    fn load(gr: &Graph, base: &str) -> Grouped {
        let w = gr.param(&format!("{base}/MatMul"), 1);
        let d = w.dims();
        Grouped { w: w.f().to_vec(), b: gr.param(&format!("{base}/Add"), 1).f().to_vec(), g: d[0], gi: d[1], go: d[2] }
    }
    pub fn run(&self, x: &[f32], relu: bool) -> Vec<f32> {
        let mut y = self.b.clone();
        for g in 0..self.g {
            for i in 0..self.gi {
                let a = q(x[g * self.gi + i]);
                let wr = &self.w[(g * self.gi + i) * self.go..(g * self.gi + i + 1) * self.go];
                for o in 0..self.go {
                    y[g * self.go + o] += a * wr[o];
                }
            }
        }
        if relu {
            y.iter_mut().for_each(|v| *v = v.max(0.0));
        }
        y
    }
}

/// Decoder up-stage: k depthwise 1×3 convs (pad 1, no bias) interleaved to w·k positions, pointwise + bias, ReLU.
pub struct Up {
    pub dws: Vec<Vec<f32>>,
    pub pw: Vec<f32>,
    pub b: Vec<f32>,
}
impl Up {
    fn load(g: &Graph, base: &str, k: usize) -> Up {
        Up {
            dws: (0..k).map(|j| g.param(&format!("{base}/{base_s}.0/convs.{j}/Conv", base_s = base.rsplit('/').next().unwrap()), 1).f().to_vec()).collect(),
            pw: g.param(&format!("{base}/{}.1/Conv", base.rsplit('/').next().unwrap()), 1).f().to_vec(),
            b: g.param(&format!("{base}/{}.1/Conv", base.rsplit('/').next().unwrap()), 2).f().to_vec(),
        }
    }
    pub fn run(&self, x: &[f32], w: usize) -> Vec<f32> {
        let k = self.dws.len();
        let mut u = vec![0.0; w * k * 64];
        for (j, dw) in self.dws.iter().enumerate() {
            for p in 0..w {
                for c in 0..64 {
                    let mut a = 0.0;
                    for t in 0..3 {
                        let i = (p + t) as isize - 1;
                        if i >= 0 && (i as usize) < w {
                            a += dw[c * 3 + t] * q(x[i as usize * 64 + c]);
                        }
                    }
                    u[(p * k + j) * 64 + c] = a;
                }
            }
        }
        pointwise(&u, w * k, &self.pw, &self.b, 64)
    }
}

/// Skip path: per-channel scale + bias (depthwise 1×1), ReLU, added to `y`.
pub struct Skip {
    pub s: Vec<f32>,
    pub b: Vec<f32>,
}
impl Skip {
    fn load(g: &Graph, base: &str) -> Skip {
        Skip { s: g.param(&format!("{base}/Conv"), 1).f().to_vec(), b: g.param(&format!("{base}/Conv"), 2).f().to_vec() }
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
    fn run(&mut self, xe: &[f32], xd: &[f32], e: &[Vec<f32>; 4], c0_hist: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>);
}
/// Stages run elsewhere (the NPU) instead of on the CPU.
#[derive(Default)]
pub struct Hooks<'a> {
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
    pub skips: [Skip; 4], // conv3p, conv2p, conv1p, conv0p
    pub ups: [Up; 3],     // convt3 (k2), convt2 (k2), convt1 (k3)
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
    erb_buf: Vec<f32>,  // [3][481], oldest first
    df_buf: Vec<f32>,   // [3][2][96]
    h_erb: Vec<f32>,    // [2][40][64]
    h_df: Vec<f32>,     // [2][48][64]
    h_emb: Vec<f32>,    // [256]
    h_ed: Vec<f32>,     // [2][256]
    h_dd: Vec<f32>,     // [2][256]
    convp_buf: Vec<f32>, // [5][96][64], oldest first
    mask_spec: Vec<f32>, // [3][481][2]
    coefs_buf: Vec<f32>, // [3][96][5][2]
    df_spec: Vec<f32>,   // [5][481][2]
}

impl Model {
    pub fn load(g: &Graph) -> Model {
        let f = |n: &str, i: usize| g.param(n, i).f().to_vec();
        Model {
            wnorm: g.initializer("wnorm").unwrap().f()[0],
            erb_conv0: (f("enc/erb_conv0/erb_conv0.1/Conv", 1), f("enc/erb_conv0/erb_conv0.1/Conv", 2)),
            erb_conv: [
                DwPw::load(g, "enc/erb_conv1/erb_conv1", "0", "1", 3),
                DwPw::load(g, "enc/erb_conv2/erb_conv2", "0", "1", 2),
                DwPw::load(g, "enc/erb_conv3/erb_conv3", "0", "1", 2),
            ],
            dprnn_erb: [Dprnn::load(g, "enc/dprnn_erb/blocks.0"), Dprnn::load(g, "enc/dprnn_erb/blocks.1")],
            df_conv0: (
                f("enc/df_conv0/df_conv0.1/convs.0/Conv", 1),
                f("enc/df_conv0/df_conv0.1/convs.1/Conv", 1),
                f("enc/df_conv0/df_conv0.2/Conv", 1),
                f("enc/df_conv0/df_conv0.2/Conv", 2),
            ),
            df_conv1: DwPw::load(g, "enc/df_conv1/df_conv1", "0", "1", 2),
            dprnn_df: [Dprnn::load(g, "enc/dprnn_df/blocks.0"), Dprnn::load(g, "enc/dprnn_df/blocks.1")],
            df_fc_emb: Grouped::load(g, "enc/df_fc_emb/df_fc_emb.0"),
            erb_fc_emb: Grouped::load(g, "enc/erb_fc_emb/erb_fc_emb.0"),
            emb_in: Grouped::load(g, "enc/emb_gru/linear_in/linear_in.0"),
            emb_gru: GruCell::load(g, "enc/emb_gru/gru.0"),
            emb_out: Grouped::load(g, "enc/emb_gru/linear_out/linear_out.0"),
            ed_in: Grouped::load(g, "erb_dec/emb_gru/linear_in/linear_in.0"),
            ed_gru: [GruCell::load(g, "erb_dec/emb_gru/gru.0"), GruCell::load(g, "erb_dec/emb_gru/gru.1")],
            ed_out: Grouped::load(g, "erb_dec/emb_gru/linear_out/linear_out.0"),
            ed_fc: Grouped::load(g, "erb_dec/erb_fc_emb/erb_fc_emb.0"),
            skips: [
                Skip::load(g, "erb_dec/conv3p/conv3p.0"),
                Skip::load(g, "erb_dec/conv2p/conv2p.0"),
                Skip::load(g, "erb_dec/conv1p/conv1p.0"),
                Skip::load(g, "erb_dec/conv0p/conv0p.0"),
            ],
            ups: [Up::load(g, "erb_dec/convt3", 2), Up::load(g, "erb_dec/convt2", 2), Up::load(g, "erb_dec/convt1", 3)],
            out_conv: (f("erb_dec/conv0_out/conv0_out.0/Conv", 1), f("erb_dec/conv0_out/conv0_out.0/Conv", 2)[0]),
            dd_in: Grouped::load(g, "df_dec/df_gru/linear_in/linear_in.0"),
            dd_gru: [GruCell::load(g, "df_dec/df_gru/gru.0"), GruCell::load(g, "df_dec/df_gru/gru.1")],
            dd_skip: Grouped::load(g, "df_dec/df_skip"),
            dd_out: Grouped::load(g, "df_dec/df_out/df_out.0"),
            convp: (
                f("df_dec/df_convp/df_convp.1/convs.0/Conv", 1),
                f("df_dec/df_convp/df_convp.1/convs.1/Conv", 1),
                f("df_dec/df_convp/df_convp.2/Conv", 1),
                f("df_dec/df_convp/df_convp.2/Conv", 2),
            ),
        }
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
        }
    }

    /// One hop. `spec`: [481][2] unscaled; returns the enhanced spectrum [481][2] (unscaled).
    pub fn hop(&self, st: &mut State, spec: &[f32]) -> Vec<f32> {
        self.hop_mid(st, spec, Hooks::default())
    }

    /// Embedding GRU and the two decoder heads on the CPU: returns d ([40][64], erb decoder input after erb_fc_emb)
    /// and the df coefficients before the temporal conv ([96][10], after tanh).
    pub fn mid_cpu(&self, st: &mut State, xe: &[f32], xd: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut cat = self.erb_fc_emb.run(xe, true);
        cat.extend(self.df_fc_emb.run(xd, true));
        let x = self.emb_in.run(&cat, true);
        self.emb_gru.step(&x, &mut st.h_emb);
        let emb = self.emb_out.run(&st.h_emb, true);
        let mut x = self.ed_in.run(&emb, true);
        for (l, cell) in self.ed_gru.iter().enumerate() {
            let h = &mut st.h_ed[l * H..(l + 1) * H];
            cell.step(&x, h);
            x = h.to_vec();
        }
        let x = self.ed_out.run(&x, true);
        let d = self.ed_fc.run(&x, true);
        let mut x = self.dd_in.run(&emb, true);
        for (l, cell) in self.dd_gru.iter().enumerate() {
            let h = &mut st.h_dd[l * H..(l + 1) * H];
            cell.step(&x, h);
            x = h.to_vec();
        }
        let skip = self.dd_skip.run(&emb, false);
        for (a, b) in x.iter_mut().zip(&skip) {
            *a += b;
        }
        let coefs = self.dd_out.run(&x, false).iter().map(|v| v.tanh()).collect();
        (d, coefs)
    }

    pub fn erb_enc_cpu(&self, st: &State) -> [Vec<f32>; 4] {
        let (w0, b0) = &self.erb_conv0;
        let mut e0 = vec![0.0; 480 * C];
        for p in 0..480 {
            for c in 0..C {
                let mut a = b0[c];
                for t in 0..3 {
                    for k in 0..3 {
                        let i = (p + k) as isize - 1;
                        if i >= 0 && i < 480 {
                            a += w0[(c * 3 + t) * 3 + k] * q(st.erb_buf[t * NB + i as usize]);
                        }
                    }
                }
                e0[p * C + c] = a.max(0.0);
            }
        }
        let e1 = self.erb_conv[0].run(&e0, 480);
        let e2 = self.erb_conv[1].run(&e1, 160);
        let e3 = self.erb_conv[2].run(&e2, 80);
        [e0, e1, e2, e3]
    }

    pub fn df_enc_cpu(&self, st: &State) -> (Vec<f32>, Vec<f32>) {
        let (wr, wi, pw, pb) = &self.df_conv0;
        let mut c0 = vec![0.0; NDF * C];
        for p in 0..NDF {
            for c in 0..32 {
                for (half, w) in [(0usize, wr), (1, wi)] {
                    let mut a = 0.0;
                    for t in 0..3 {
                        for k in 0..3 {
                            let i = (p + k) as isize - 1;
                            if i >= 0 && (i as usize) < NDF {
                                a += w[(c * 3 + t) * 3 + k] * q(st.df_buf[(t * 2 + half) * NDF + i as usize]);
                            }
                        }
                    }
                    c0[p * C + half * 32 + c] = a;
                }
            }
        }
        let c0 = pointwise(&c0, NDF, pw, pb, C);
        let xd = self.df_conv1.run(&c0, NDF);
        (c0, xd)
    }

    /// ERB decoder: d [40][64] from the embedding head and the skips → mask [NB].
    pub fn dec_cpu(&self, mut d: Vec<f32>, e: &[Vec<f32>; 4]) -> Vec<f32> {
        self.skips[0].add(&e[3], &mut d);
        let mut d = self.ups[0].run(&d, 40);
        self.skips[1].add(&e[2], &mut d);
        let mut d = self.ups[1].run(&d, 80);
        self.skips[2].add(&e[1], &mut d);
        let mut d = self.ups[2].run(&d, 160);
        self.skips[3].add(&e[0], &mut d);
        let mut mask = vec![0f32; NB];
        for p in 0..480 {
            let mut a = self.out_conv.1;
            for c in 0..C {
                for k in 0..3 {
                    let i = (p + k) as isize - 1;
                    if (0..480).contains(&i) {
                        a += self.out_conv.0[c * 3 + k] * q(d[i as usize * C + c]);
                    }
                }
            }
            mask[p] = sig(a);
        }
        mask[480] = mask[478];
        mask
    }

    /// DF path's convp over the last 5 frames of c0 ([5][96][64], oldest first) → [96][10].
    pub fn convp_cpu(&self, buf: &[f32]) -> Vec<f32> {
        let (k0, k1, pw, pb) = &self.convp;
        let mut qp = vec![0.0; NDF * 10];
        for f in 0..NDF {
            for (half, k) in [(0usize, k0), (1, k1)] {
                for o in 0..5 {
                    let mut a = 0.0;
                    for ci in 0..32 {
                        for t in 0..5 {
                            a += k[(o * 32 + ci) * 5 + t] * q(buf[(t * NDF + f) * C + half * 32 + ci]);
                        }
                    }
                    qp[f * 10 + half * 5 + o] = a;
                }
            }
        }
        pointwise(&qp, NDF, pw, pb, 10)
    }

    pub fn hop_mid(&self, st: &mut State, spec: &[f32], hooks: Hooks) -> Vec<f32> {
        // ---- features (host) ----
        let s: Vec<f32> = spec.iter().map(|v| v * self.wnorm).collect();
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

        // ---- erb encoder ----
        let ([e0, e1, e2, e3], c0, xd_enc) = match hooks.enc {
            Some(e) => {
                let r = e.run(&st.erb_buf, &st.df_buf);
                // G14D_DEBUG_ENC: also run the CPU encoders and print the gap per output
                if std::env::var_os("G14D_DEBUG_ENC").is_some() {
                    let c = self.erb_enc_cpu(st);
                    let (c0, xd) = self.df_enc_cpu(st);
                    let gaps: Vec<String> = r
                        .0
                        .iter()
                        .chain([&r.1, &r.2])
                        .zip(c.iter().chain([&c0, &xd]))
                        .map(|(n, c)| {
                            let e = n.iter().zip(c).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                            let m = c.iter().fold(0f32, |m, v| m.max(v.abs()));
                            format!("{e:.2e}/{m:.2}")
                        })
                        .collect();
                    eprintln!("enc: max |npu - cpu| / max |cpu| (e0 e1 e2 e3 c0 xd): {}", gaps.join(" "));
                }
                r
            }
            None => {
                let (c0, xd) = self.df_enc_cpu(st);
                (self.erb_enc_cpu(st), c0, xd)
            }
        };
        let mut xe = e3.clone();
        let mut xd = xd_enc;
        if let Some(r) = hooks.rnns {
            r.run(&mut xe, &mut xd);
        } else {
            match hooks.erb_rnn {
                Some(r) => {
                    let x0 = xe.clone();
                    r.run(&mut xe);
                    // G14D_DEBUG_RNN: also run the CPU blocks (on their own state) and print the gap per hop
                    if std::env::var_os("G14D_DEBUG_RNN").is_some() {
                        let mut xc = x0;
                        for (b, blk) in self.dprnn_erb.iter().enumerate() {
                            blk.run(&mut xc, W_ERB, &mut st.h_erb[b * W_ERB * C..(b + 1) * W_ERB * C]);
                        }
                        let e = xc.iter().zip(&xe).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        let m = xc.iter().fold(0f32, |m, v| m.max(v.abs()));
                        eprintln!("erb rnn: max |npu - cpu| {e:.3e} (max |cpu| {m:.3}); cpu[0..4] {:?} npu[0..4] {:?}", &xc[..4], &xe[..4]);
                    }
                }
                None => {
                    for (b, blk) in self.dprnn_erb.iter().enumerate() {
                        blk.run(&mut xe, W_ERB, &mut st.h_erb[b * W_ERB * C..(b + 1) * W_ERB * C]);
                    }
                }
            }

            match hooks.df_rnn {
                Some(r) => r.run(&mut xd),
                None => {
                    for (b, blk) in self.dprnn_df.iter().enumerate() {
                        blk.run(&mut xd, W_DF, &mut st.h_df[b * W_DF * C..(b + 1) * W_DF * C]);
                    }
                }
            }
        }

        st.convp_buf.copy_within(NDF * C.., 0);
        st.convp_buf[4 * NDF * C..].copy_from_slice(&c0);
        let e = [e0, e1, e2, e3];
        let (mut coefs, mask, qp) = if let Some(md) = hooks.mid_dec {
            md.run(&xe, &xd, &e, &st.convp_buf)
        } else {
            // ---- embedding + decoder heads (on the NPU when `mid` is given) ----
            let (d, coefs) = match hooks.mid {
                Some(m) => m.run(&xe, &xd),
                None => self.mid_cpu(st, &xe, &xd),
            };
            let (mask, qp) = match hooks.dec {
                Some(dec) => {
                    let r = dec.run(&d, &e, &st.convp_buf);
                    if std::env::var_os("G14D_DEBUG_DEC").is_some() {
                        let (cm, cq) = (self.dec_cpu(d.clone(), &e), self.convp_cpu(&st.convp_buf));
                        let gap = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                        eprintln!("dec: max |npu - cpu| mask {:.2e}, convp {:.2e} (max {:.2})", gap(&r.0, &cm), gap(&r.1, &cq), cq.iter().fold(0f32, |m, v| m.max(v.abs())));
                    }
                    r
                }
                None => (self.dec_cpu(d, &e), self.convp_cpu(&st.convp_buf)),
            };
                (coefs, mask, qp)
        };
        for (a, b) in coefs.iter_mut().zip(&qp) {
            *a += b;
        }

        // ---- mask and deep filter (host) ----
        st.mask_spec.copy_within(2 * NB.., 0);
        st.mask_spec[4 * NB..].copy_from_slice(&s);
        let masked: Vec<f32> = (0..2 * NB).map(|i| st.mask_spec[i] * mask[i / 2]).collect();
        st.coefs_buf.copy_within(NDF * 10.., 0);
        st.coefs_buf[2 * NDF * 10..].copy_from_slice(&coefs);
        st.df_spec.copy_within(2 * NB.., 0);
        st.df_spec[8 * NB..].copy_from_slice(&masked);
        let mut out = st.df_spec[4 * NB..6 * NB].to_vec(); // middle frame
        for f in 0..NDF {
            let (mut re, mut im) = (0.0, 0.0);
            for t in 0..5 {
                let (sr, si) = (st.df_spec[(t * NB + f) * 2], st.df_spec[(t * NB + f) * 2 + 1]);
                let (cr, ci) = (st.coefs_buf[f * 10 + t * 2], st.coefs_buf[f * 10 + t * 2 + 1]);
                re += sr * cr - si * ci;
                im += sr * ci + si * cr;
            }
            out[2 * f] = re;
            out[2 * f + 1] = im;
        }
        out.iter_mut().for_each(|v| *v /= self.wnorm);
        out
    }
}
