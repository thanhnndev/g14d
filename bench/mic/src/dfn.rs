//! 48 kHz full-band ONNX denoisers from the DeepFilterNet family, native rate, 10 ms hop (no resampling):
//! - DPDFNet (Ceva, Apache-2.0, `ceva-ip/DPDFNet`, 2026): streaming ONNX, spectrum in → enhanced spectrum out,
//!   one flat state vector. STFT as in its `onnx_model/infer_dpdfnet_onnx.py`: window 960 (Vorbis), hop 480,
//!   unscaled rfft, OLA with the same window (Vorbis at 50 % overlap sums w² to 1).
use crate::metrics::fft;
use crate::onnx::session;
use g14d_denoise::Denoiser;
use ort::{inputs, session::Session, value::Tensor};
use std::f64::consts::PI;

pub const N: usize = 960;
pub const HOP: usize = 480;
pub const NB: usize = N / 2 + 1;

/// DFT of any length n via Bluestein (chirp-z) on a power-of-two FFT. Allocation-free after `new`.
pub struct Dft {
    n: usize,
    m: usize,
    wr: Vec<f64>, // chirp e^{-iπ k²/n}
    wi: Vec<f64>,
    br: Vec<f64>, // FFT of the conjugate chirp, length m
    bi: Vec<f64>,
    ar: Vec<f64>,
    ai: Vec<f64>,
}

impl Dft {
    pub fn new(n: usize) -> Dft {
        let m = (2 * n - 1).next_power_of_two();
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        for k in 0..n {
            let a = PI * ((k * k) % (2 * n)) as f64 / n as f64;
            wr[k] = a.cos();
            wi[k] = -a.sin();
        }
        let (mut br, mut bi) = (vec![0.0; m], vec![0.0; m]);
        for k in 0..n {
            br[k] = wr[k];
            bi[k] = -wi[k];
            if k > 0 {
                br[m - k] = wr[k];
                bi[m - k] = -wi[k];
            }
        }
        fft(&mut br, &mut bi);
        Dft { n, m, wr, wi, br, bi, ar: vec![0.0; m], ai: vec![0.0; m] }
    }

    /// In-place complex forward DFT of (re, im), each of length n.
    pub fn forward(&mut self, re: &mut [f64], im: &mut [f64]) {
        let (n, m) = (self.n, self.m);
        self.ar.fill(0.0);
        self.ai.fill(0.0);
        for k in 0..n {
            self.ar[k] = re[k] * self.wr[k] - im[k] * self.wi[k];
            self.ai[k] = re[k] * self.wi[k] + im[k] * self.wr[k];
        }
        fft(&mut self.ar, &mut self.ai);
        for k in 0..m {
            let (a, b) = (self.ar[k], self.ai[k]);
            // multiply, then conjugate so the next forward FFT acts as an inverse
            self.ar[k] = a * self.br[k] - b * self.bi[k];
            self.ai[k] = -(a * self.bi[k] + b * self.br[k]);
        }
        fft(&mut self.ar, &mut self.ai);
        for k in 0..n {
            let (a, b) = (self.ar[k] / m as f64, -self.ai[k] / m as f64);
            re[k] = a * self.wr[k] - b * self.wi[k];
            im[k] = a * self.wi[k] + b * self.wr[k];
        }
    }
}

/// Real STFT frame helpers for length N with the Bluestein DFT.
pub struct Stft {
    dft: Dft,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Stft {
    pub fn new() -> Stft {
        Stft { dft: Dft::new(N), re: vec![0.0; N], im: vec![0.0; N] }
    }
    /// x (len N) → bins 0..=N/2 interleaved (re, im) into `out` (len 2·NB), unscaled.
    pub fn rfft(&mut self, x: &[f32], out: &mut [f32]) {
        for (r, v) in self.re.iter_mut().zip(x) {
            *r = *v as f64;
        }
        self.im.fill(0.0);
        self.dft.forward(&mut self.re, &mut self.im);
        for k in 0..NB {
            out[2 * k] = self.re[k] as f32;
            out[2 * k + 1] = self.im[k] as f32;
        }
    }
    /// Interleaved bins (len 2·NB) → real frame (len N), 1/N scaling (numpy convention).
    pub fn irfft(&mut self, spec: &[f32], out: &mut [f32]) {
        for k in 0..NB {
            self.re[k] = spec[2 * k] as f64;
            self.im[k] = -(spec[2 * k + 1] as f64); // conj for the inverse-by-forward trick
        }
        self.im[0] = 0.0;
        self.im[N / 2] = 0.0;
        for k in 1..N / 2 {
            self.re[N - k] = self.re[k];
            self.im[N - k] = -self.im[k];
        }
        self.dft.forward(&mut self.re, &mut self.im);
        for (o, r) in out.iter_mut().zip(&self.re) {
            *o = (*r / N as f64) as f32;
        }
    }
}

pub fn vorbis(n: usize) -> Vec<f32> {
    let h = n as f64 / 2.0;
    (0..n)
        .map(|i| {
            let s = (0.5 * PI * (i as f64 + 0.5) / h).sin();
            (0.5 * PI * s * s).sin() as f32
        })
        .collect()
}

/// Who runs the DPDFNet graph: ONNX Runtime, or the plain-Rust interpreter (`onnx_run`, the NPU port's reference).
pub enum Backend {
    Ort(Session),
    Rs(crate::onnx_run::Graph),
    /// The layer-by-layer Rust model (`dpdf.rs`), the NPU port's structure.
    St(Box<crate::dpdf::Model>, Box<crate::dpdf::State>, Box<crate::dpdf::State>, Option<Box<NpuParts>>),
}

pub struct Dpdfnet {
    s: Backend,
    init: Vec<f32>,
    state: Vec<f32>,
    win: Vec<f32>,
    stft: Stft,
    buf: Vec<f32>,
    ola: Vec<f32>,
    frame: Vec<f32>,
    spec: Vec<f32>,
}

/// The parts of DPDFNet2 that run on the NPU.
pub struct NpuParts {
    pub mid: Option<crate::dpdf_npu::NpuMid>,
    pub erb: Option<crate::dpdf_npu::NpuRnn>,
    pub df: Option<crate::dpdf_npu::NpuRnn>,
    pub enc: Option<crate::dpdf_npu::NpuEnc>,
    pub dec: Option<crate::dpdf_npu::NpuDec>,
}

impl Dpdfnet {
    pub fn new(model: &str) -> Dpdfnet {
        Self::with(model, false)
    }
    /// `rs`: run the graph with the plain-Rust interpreter instead of ONNX Runtime.
    pub fn structured(model: &str, bf16: bool) -> Dpdfnet {
        let mut d = Self::with(model, true);
        if let Backend::Rs(g) = &d.s {
            let m = crate::dpdf::Model::load(&if bf16 { g.weights_bf16() } else { g.clone() });
            let st = m.state(&d.init[..481], &d.init[481..577]);
            d.s = Backend::St(Box::new(m), Box::new(st.clone()), Box::new(st), None);
        }
        d
    }
    /// The structured model (bf16) with its embedding GRU and decoder heads on the NPU (`dpdf_npu`).
    pub fn npu(model: &str, rnn: bool) -> Dpdfnet {
        crate::dpdf::BF16_ACT.store(true, std::sync::atomic::Ordering::Relaxed);
        crate::dpdf::BF16_STORE.store(rnn, std::sync::atomic::Ordering::Relaxed);
        let mut d = Self::structured(model, true);
        if let Backend::St(m, _, _, parts) = &mut d.s {
            let t = std::env::temp_dir();
            // G14D_NPU_ONLY=erb: only the erb RNN design (debugging context switches)
            let only_erb = std::env::var("G14D_NPU_ONLY").is_ok_and(|v| v == "erb");
            let mid = (!only_erb).then(|| crate::dpdf_npu::NpuMid::open(m, &t.join("g14d-dpdf-mid")).expect("NPU DPDFNet2 stage"));
            let (erb, df) = if only_erb {
                (Some(crate::dpdf_npu::NpuRnn::open(&m.dprnn_erb, 40, &t.join("g14d-dpdf-rnn-erb")).expect("NPU erb RNN")), None)
            } else if rnn {
                (
                    Some(crate::dpdf_npu::NpuRnn::open(&m.dprnn_erb, 40, &t.join("g14d-dpdf-rnn-erb")).expect("NPU erb RNN")),
                    Some(crate::dpdf_npu::NpuRnn::open(&m.dprnn_df, 48, &t.join("g14d-dpdf-rnn-df")).expect("NPU df RNN")),
                )
            } else {
                (None, None)
            };
            let enc = rnn.then(|| crate::dpdf_npu::NpuEnc::open(m, &t.join("g14d-dpdf-enc")).expect("NPU encoders"));
            let dec = rnn.then(|| crate::dpdf_npu::NpuDec::open(m, &t.join("g14d-dpdf-dec")).expect("NPU decoder"));
            *parts = Some(Box::new(NpuParts { mid, erb, df, enc, dec }));
        }
        d
    }
    pub fn with(model: &str, rs: bool) -> Dpdfnet {
        let s = session(model);
        let md = s.metadata().unwrap();
        let get = |k: &str| md.custom(k).unwrap().unwrap_or_else(|| panic!("{model}: no metadata {k}"));
        let num = |k: &str| get(k).parse::<usize>().unwrap();
        let floats = |k: &str| -> Vec<f32> { get(k).split(',').map(|v| v.trim().parse().unwrap()).collect() };
        let (size, ne, ns) = (num("state_size"), num("erb_norm_state_size"), num("spec_norm_state_size"));
        let mut init = vec![0.0; size];
        init[..ne].copy_from_slice(&floats("erb_norm_init")[..ne]);
        init[ne..ne + ns].copy_from_slice(&floats("spec_norm_init")[..ns]);
        drop(md);
        let s = if rs {
            let b = std::fs::read(crate::onnx::models_dir().join(model)).unwrap();
            Backend::Rs(crate::onnx_run::Graph::load(&b))
        } else {
            Backend::Ort(s)
        };
        Dpdfnet {
            s,
            state: init.clone(),
            init,
            win: vorbis(N),
            stft: Stft::new(),
            buf: vec![0.0; N],
            ola: vec![0.0; N],
            frame: vec![0.0; N],
            spec: vec![0.0; 2 * NB],
        }
    }
}

impl Dpdfnet {
    /// Graph inputs for one frame of silence with the initial state (for profiling the graph).
    pub fn initial_feeds(&self) -> Vec<(String, crate::onnx_run::V)> {
        use crate::onnx_run::V;
        vec![("spec".into(), V::F(vec![1, 1, NB, 2], vec![0.0; 2 * NB])), ("state_in".into(), V::F(vec![self.init.len()], self.init.clone()))]
    }
}

impl Denoiser for Dpdfnet {
    fn sample_rate(&self) -> u32 {
        48_000
    }
    fn frame_len(&self) -> usize {
        HOP
    }
    fn latency_samples(&self) -> usize {
        LAT_DPDFNET
    }
    fn process(&mut self, input: &[f32], out: &mut [f32]) {
        self.buf.copy_within(HOP.., 0);
        self.buf[HOP..].copy_from_slice(input);
        for i in 0..N {
            self.frame[i] = self.buf[i] * self.win[i];
        }
        self.stft.rfft(&self.frame, &mut self.spec);
        match &mut self.s {
            Backend::Ort(s) => {
                let ins = inputs![
                    Tensor::from_array((vec![1i64, 1, NB as i64, 2], self.spec.clone())).unwrap(),
                    Tensor::from_array((vec![self.state.len() as i64], self.state.clone())).unwrap()
                ]
                .unwrap();
                let o = s.run(ins).unwrap();
                self.spec.copy_from_slice(o[0].try_extract_raw_tensor::<f32>().unwrap().1);
                self.state.copy_from_slice(o[1].try_extract_raw_tensor::<f32>().unwrap().1);
            }
            Backend::Rs(g) => {
                use crate::onnx_run::V;
                let o = g.run(&[
                    ("spec", V::F(vec![1, 1, NB, 2], self.spec.clone())),
                    ("state_in", V::F(vec![self.state.len()], self.state.clone())),
                ]);
                self.spec.copy_from_slice(o["spec_e"].f());
                self.state.copy_from_slice(o["state_out"].f());
            }
            Backend::St(m, st, _, parts) => {
                let hooks = match parts.as_deref_mut() {
                    Some(p) => crate::dpdf::Hooks {
                        mid: p.mid.as_mut().map(|m| m as &mut dyn crate::dpdf::Mid),
                        erb_rnn: p.erb.as_mut().map(|r| r as &mut dyn crate::dpdf::Rnn),
                        df_rnn: p.df.as_mut().map(|r| r as &mut dyn crate::dpdf::Rnn),
                        enc: p.enc.as_mut().map(|r| r as &mut dyn crate::dpdf::Enc),
                        dec: p.dec.as_mut().map(|r| r as &mut dyn crate::dpdf::Dec),
                    },
                    None => crate::dpdf::Hooks::default(),
                };
                let o = m.hop_mid(st, &self.spec, hooks);
                self.spec.copy_from_slice(&o);
            }
        }
        self.stft.irfft(&self.spec, &mut self.frame);
        for i in 0..N {
            self.ola[i] += self.frame[i] * self.win[i];
        }
        out.copy_from_slice(&self.ola[..HOP]);
        self.ola.copy_within(HOP.., 0);
        self.ola[HOP..].fill(0.0);
    }
    fn reset(&mut self) {
        if let Backend::St(_, st, init, parts) = &mut self.s {
            **st = (**init).clone();
            if let Some(p) = parts {
                p.mid.iter_mut().for_each(|m| m.reset());
                p.erb.iter_mut().chain(p.df.iter_mut()).for_each(|r| r.reset());
            }
        }
        self.state.copy_from_slice(&self.init);
        self.buf.fill(0.0);
        self.ola.fill(0.0);
    }
}

/// Measured with `g14d-bench-mic latency`: 2400 samples = 50 ms (one hop of OLA + the model's 4-hop output delay).
pub const LAT_DPDFNET: usize = 2400;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dft_roundtrip() {
        let mut s = Stft::new();
        let x: Vec<f32> = (0..N).map(|i| ((i * 37 % 101) as f32 / 50.0 - 1.0)).collect();
        let mut sp = vec![0.0; 2 * NB];
        s.rfft(&x, &mut sp);
        // DC bin = sum
        let sum: f32 = x.iter().sum();
        assert!((sp[0] - sum).abs() < 1e-3);
        // bin 3 against a direct DFT
        let (mut r, mut im) = (0f64, 0f64);
        for (n, v) in x.iter().enumerate() {
            let a = -2.0 * PI * 3.0 * n as f64 / N as f64;
            r += *v as f64 * a.cos();
            im += *v as f64 * a.sin();
        }
        assert!((sp[6] as f64 - r).abs() < 1e-3 && (sp[7] as f64 - im).abs() < 1e-3);
        let mut y = vec![0.0; N];
        s.irfft(&sp, &mut y);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-4);
        }
    }
}

// ---- DeepFilterNet features (libDF `lib.rs`): shared by OpenNC (streaming graph) and DFN3 (sequence graphs) ----

/// ERB band widths for 48 kHz / 960 / 32 bands / min 2 bins (libDF `erb_fb`; as in OpenNC's `stream_meta.json`).
pub const ERB_W: [usize; 32] = [
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28, 31, 37, 42, 50, 56, 67,
];
/// libDF `calc_norm_alpha(48000, 480, tau 1)`.
pub const ALPHA: f32 = 0.99;

/// Analysis (window, rfft, libDF scaling 1/N), feature normalisation states.
pub struct DfFeat {
    win: Vec<f32>,
    stft: Stft,
    buf: Vec<f32>,
    frame: Vec<f32>,
    erb_state: Vec<f32>,
    unit_state: Vec<f32>,
    nb_df: usize,
}

impl DfFeat {
    pub fn new(nb_df: usize, unit_init: Option<Vec<f32>>) -> DfFeat {
        let lin = |a: f32, b: f32, n: usize| -> Vec<f32> { (0..n).map(|i| a + (b - a) * i as f32 / (n - 1) as f32).collect() };
        DfFeat {
            win: vorbis(N),
            stft: Stft::new(),
            buf: vec![0.0; N],
            frame: vec![0.0; N],
            erb_state: lin(-60.0, -90.0, 32),
            unit_state: unit_init.unwrap_or_else(|| lin(0.001, 0.0001, nb_df)),
            nb_df,
        }
    }
    /// One hop in → spectrum `x` (2·NB interleaved, libDF scale), `erb` (32), `spec` (2·nb_df, re block then im block).
    pub fn push(&mut self, input: &[f32], x: &mut [f32], erb: &mut [f32], spec: &mut [f32]) {
        self.buf.copy_within(HOP.., 0);
        self.buf[HOP..].copy_from_slice(input);
        for i in 0..N {
            self.frame[i] = self.buf[i] * self.win[i];
        }
        self.stft.rfft(&self.frame, x);
        for v in x.iter_mut() {
            *v /= N as f32;
        }
        let mut k = 0;
        for (b, &w) in ERB_W.iter().enumerate() {
            let mut e = 0.0;
            for _ in 0..w {
                e += x[2 * k] * x[2 * k] + x[2 * k + 1] * x[2 * k + 1];
                k += 1;
            }
            let e = 10.0 * (e / w as f32 + 1e-10).log10();
            self.erb_state[b] = e * (1.0 - ALPHA) + self.erb_state[b] * ALPHA;
            erb[b] = (e - self.erb_state[b]) / 40.0;
        }
        let nd = self.nb_df;
        for f in 0..nd {
            let (re, im) = (x[2 * f], x[2 * f + 1]);
            self.unit_state[f] = re.hypot(im) * (1.0 - ALPHA) + self.unit_state[f] * ALPHA;
            let s = self.unit_state[f].sqrt();
            spec[f] = re / s;
            spec[nd + f] = im / s;
        }
    }
}

/// Synthesis: libDF spectrum (scale 1/N) → irfft·N · window, overlap-add; one hop out.
pub struct DfSynth {
    win: Vec<f32>,
    stft: Stft,
    frame: Vec<f32>,
    ola: Vec<f32>,
    tmp: Vec<f32>,
}
impl DfSynth {
    pub fn new() -> DfSynth {
        DfSynth { win: vorbis(N), stft: Stft::new(), frame: vec![0.0; N], ola: vec![0.0; N], tmp: vec![0.0; 2 * NB] }
    }
    pub fn pop(&mut self, y: &[f32], out: &mut [f32]) {
        for (t, v) in self.tmp.iter_mut().zip(y) {
            *t = v * N as f32;
        }
        self.stft.irfft(&self.tmp, &mut self.frame);
        for i in 0..N {
            self.ola[i] += self.frame[i] * self.win[i];
        }
        out.copy_from_slice(&self.ola[..HOP]);
        self.ola.copy_within(HOP.., 0);
        self.ola[HOP..].fill(0.0);
    }
}

fn cmul(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// OpenNC v1 (`MAkcanca/OpenNC`, Apache-2.0, 2026): DFN3-family, trained from scratch, per-frame ONNX graph with
/// explicit state, no lookahead. Host side as its `inference/engine.py` (gains on the whole spectrum, deep filter of
/// order 5 over the masked history of the lowest 160 bins), without its output silence gate.
pub struct OpenNc {
    s: Session,
    feat: DfFeat,
    syn: DfSynth,
    st: Vec<Vec<f32>>,
    hist: Vec<f32>, // [5][160][2], oldest first
    x: Vec<f32>,
    erb: Vec<f32>,
    spec: Vec<f32>,
    unit_init: Vec<f32>,
}

const ONC_DF: usize = 160;
const ONC_ST: [&[i64]; 6] = [&[1, 1, 2, 32], &[1, 2, 2, 160], &[1, 64, 4, 160], &[1, 1, 512], &[2, 1, 512], &[2, 1, 512]];

fn read_npy_f32(path: &std::path::Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    assert!(std::str::from_utf8(&b[10..10 + hl]).unwrap().contains("'<f4'"));
    b[10 + hl..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

impl OpenNc {
    pub fn new() -> OpenNc {
        let dir = crate::onnx::models_dir().join("opennc");
        let unit_init = read_npy_f32(&dir.join("unit_norm_init160.npy"));
        let w = read_npy_f32(&dir.join("window960.npy"));
        let v = vorbis(N);
        assert!(w.iter().zip(&v).all(|(a, b)| (a - b).abs() < 1e-5), "OpenNC window is not Vorbis");
        OpenNc {
            s: session("opennc/dfn_stream.onnx"),
            feat: DfFeat::new(ONC_DF, Some(unit_init.clone())),
            syn: DfSynth::new(),
            st: ONC_ST.iter().map(|d| vec![0.0; d.iter().product::<i64>() as usize]).collect(),
            hist: vec![0.0; 5 * ONC_DF * 2],
            x: vec![0.0; 2 * NB],
            erb: vec![0.0; 32],
            spec: vec![0.0; 2 * ONC_DF],
            unit_init,
        }
    }
}

impl Denoiser for OpenNc {
    fn sample_rate(&self) -> u32 {
        48_000
    }
    fn frame_len(&self) -> usize {
        HOP
    }
    fn latency_samples(&self) -> usize {
        480 // measured by `g14d-bench-mic latency`: one hop of overlap-add
    }
    fn process(&mut self, input: &[f32], out: &mut [f32]) {
        self.feat.push(input, &mut self.x, &mut self.erb, &mut self.spec);
        let t = |d: &[i64], v: &[f32]| Tensor::from_array((d.to_vec(), v.to_vec())).unwrap();
        let ins = inputs![
            t(&[1, 1, 1, 32], &self.erb),
            t(&[1, 2, 1, ONC_DF as i64], &self.spec),
            t(ONC_ST[0], &self.st[0]),
            t(ONC_ST[1], &self.st[1]),
            t(ONC_ST[2], &self.st[2]),
            t(ONC_ST[3], &self.st[3]),
            t(ONC_ST[4], &self.st[4]),
            t(ONC_ST[5], &self.st[5])
        ]
        .unwrap();
        let o = self.s.run(ins).unwrap();
        let gain = o[0].try_extract_raw_tensor::<f32>().unwrap().1;
        let coefs = o[1].try_extract_raw_tensor::<f32>().unwrap().1; // [5][160][2], tap 0 = oldest
        for f in 0..NB {
            self.x[2 * f] *= gain[f];
            self.x[2 * f + 1] *= gain[f];
        }
        self.hist.copy_within(ONC_DF * 2.., 0);
        self.hist[4 * ONC_DF * 2..].copy_from_slice(&self.x[..ONC_DF * 2]);
        for f in 0..ONC_DF {
            let mut acc = (0.0, 0.0);
            for i in 0..5 {
                let j = (i * ONC_DF + f) * 2;
                let p = cmul((coefs[j], coefs[j + 1]), (self.hist[j], self.hist[j + 1]));
                acc = (acc.0 + p.0, acc.1 + p.1);
            }
            self.x[2 * f] = acc.0;
            self.x[2 * f + 1] = acc.1;
        }
        for k in 0..6 {
            self.st[k].copy_from_slice(o[3 + k].try_extract_raw_tensor::<f32>().unwrap().1);
        }
        drop(o);
        self.syn.pop(&self.x, out);
    }
    fn reset(&mut self) {
        self.feat = DfFeat::new(ONC_DF, Some(self.unit_init.clone()));
        self.syn = DfSynth::new();
        for s in &mut self.st {
            s.fill(0.0);
        }
        self.hist.fill(0.0);
    }
}

/// DeepFilterNet3 (Rikorose/DeepFilterNet, MIT/Apache-2.0, 2023), released ONNX (`DeepFilterNet3_onnx.tar.gz`: enc,
/// erb_dec, df_dec over a whole sequence). Those graphs are not per-frame, so this runs a whole file at once, as the
/// reference `df.enhance` does: features shifted by `conv_lookahead` 2, ERB gains on the noisy spectrum, deep filter
/// (order 5, `df_lookahead` 2) on the lowest 96 noisy bins. Output aligned to the input. The streaming version of the
/// same graphs (libDF `tract`) has 2 hops of lookahead, i.e. 30 ms latency at 10 ms hop + one hop of OLA = 40 ms total.
pub fn dfn3_offline(x: &[f32]) -> Vec<f32> {
    const NDF: usize = 96;
    const LA: usize = 2;
    let enc = session("dfn3/tmp/export/enc.onnx");
    let erb_dec = session("dfn3/tmp/export/erb_dec.onnx");
    let df_dec = session("dfn3/tmp/export/df_dec.onnx");
    let t = x.len().div_ceil(HOP) + 1; // frames; one extra so the last hop is completed by OLA
    let mut feat = DfFeat::new(NDF, None);
    let mut xs = vec![0.0f32; t * 2 * NB];
    let mut erb = vec![0.0f32; t * 32];
    let mut spec = vec![0.0f32; 2 * t * NDF]; // [2][T][96]
    let (mut e1, mut s1) = (vec![0.0; 32], vec![0.0; 2 * NDF]);
    let mut inb = vec![0.0; HOP];
    for i in 0..t {
        inb.fill(0.0);
        let a = (i * HOP).min(x.len());
        let b = ((i + 1) * HOP).min(x.len());
        inb[..b - a].copy_from_slice(&x[a..b]);
        feat.push(&inb, &mut xs[i * 2 * NB..(i + 1) * 2 * NB], &mut e1, &mut s1);
        // conv_lookahead: the model sees frame i at time i - LA
        if i >= LA {
            let j = i - LA;
            erb[j * 32..(j + 1) * 32].copy_from_slice(&e1);
            spec[j * NDF..(j + 1) * NDF].copy_from_slice(&s1[..NDF]);
            spec[(t + j) * NDF..(t + j + 1) * NDF].copy_from_slice(&s1[NDF..]);
        }
    }
    let tt = t as i64;
    let ten = |d: Vec<i64>, v: Vec<f32>| Tensor::from_array((d, v)).unwrap();
    let eo = enc
        .run(inputs!["feat_erb" => ten(vec![1, 1, tt, 32], erb), "feat_spec" => ten(vec![1, 2, tt, NDF as i64], spec)].unwrap())
        .unwrap();
    let get = |k: &str| {
        let (sh, d) = eo[k].try_extract_raw_tensor::<f32>().unwrap();
        ten(sh.to_vec(), d.to_vec())
    };
    let m = erb_dec
        .run(inputs!["emb" => get("emb"), "e3" => get("e3"), "e2" => get("e2"), "e1" => get("e1"), "e0" => get("e0")].unwrap())
        .unwrap();
    let m = m["m"].try_extract_raw_tensor::<f32>().unwrap().1.to_vec(); // [T][32]
    let c = df_dec.run(inputs!["emb" => get("emb"), "c0" => get("c0")].unwrap()).unwrap();
    let c = c["coefs"].try_extract_raw_tensor::<f32>().unwrap().1.to_vec(); // [T][96][5][2]
    drop(eo);
    let mut syn = DfSynth::new();
    let mut y = vec![0.0f32; 2 * NB];
    let mut out = vec![0.0f32; t * HOP];
    for i in 0..t {
        let xi = &xs[i * 2 * NB..(i + 1) * 2 * NB];
        let mut k = 0;
        for (bnd, &w) in ERB_W.iter().enumerate() {
            let g = m[i * 32 + bnd];
            for _ in 0..w {
                y[2 * k] = xi[2 * k] * g;
                y[2 * k + 1] = xi[2 * k + 1] * g;
                k += 1;
            }
        }
        for f in 0..NDF {
            let mut acc = (0.0, 0.0);
            for o in 0..5 {
                let fr = i as isize - LA as isize + o as isize;
                if fr < 0 || fr >= t as isize {
                    continue;
                }
                let xf = &xs[fr as usize * 2 * NB..];
                let ci = ((i * NDF + f) * 5 + o) * 2;
                let p = cmul((c[ci], c[ci + 1]), (xf[2 * f], xf[2 * f + 1]));
                acc = (acc.0 + p.0, acc.1 + p.1);
            }
            y[2 * f] = acc.0;
            y[2 * f + 1] = acc.1;
        }
        syn.pop(&y, &mut out[i * HOP..(i + 1) * HOP]);
    }
    out[HOP..HOP + x.len()].to_vec()
}

/// `dfn3` as a `Denoiser` name: only for whole-file runs (`engines::run_named`); `process` is never called.
pub struct Dfn3Offline;
impl Denoiser for Dfn3Offline {
    fn sample_rate(&self) -> u32 {
        48_000
    }
    fn frame_len(&self) -> usize {
        HOP
    }
    fn latency_samples(&self) -> usize {
        0 // output aligned by `dfn3_offline`; a streaming build would add 40 ms
    }
    fn process(&mut self, _: &[f32], _: &mut [f32]) {
        panic!("dfn3 runs whole files only (engines::run_named)");
    }
    fn reset(&mut self) {}
}
