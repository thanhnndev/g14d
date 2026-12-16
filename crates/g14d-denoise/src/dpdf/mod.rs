//! DPDFNet2 (Ceva, Apache-2.0): 48 kHz full-band, 10 ms hop, 50 ms latency. The model is read from the released
//! streaming ONNX file and run layer by layer in plain Rust ([`model`]); with the `npu` feature the whole network
//! runs on the XDNA2 NPU instead ([`npu`], one dispatch per hop) and only the features and the deep filter stay
//! on the CPU.
//!
//! [`Dpdfnet`] is not real-time safe (it allocates, and an NPU hop waits for the device): run it on a worker thread,
//! as [`crate::rt::Threaded`] does.
pub mod model;
#[cfg(feature = "npu")]
pub mod npu;
pub mod simd;
pub mod stft;

use crate::onnx::{Graph, Result};
use model::{Model, State};
use std::path::Path;
use stft::{HOP, N, NB, Stft, vorbis};

/// Algorithmic latency in samples at 48 kHz: one hop of overlap-add + the model's 4-hop output delay (measured with
/// `g14d-bench-mic latency`).
pub const LATENCY: usize = 2400;
pub const RATE: u32 = 48_000;
pub use stft::HOP as FRAME;

/// Extra stderr output from the NPU path (arenas, dispatch statistics): `G14D_NPU_VERBOSE`.
pub fn verbose() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("G14D_NPU_VERBOSE").is_some())
}

/// Where built NPU designs are kept, and the toolchain to build a missing one with (`None` at run time: only
/// designs built at install time are used).
#[cfg(feature = "npu")]
pub struct Builds<'a> {
    pub cache: &'a Path,
    pub tc: Option<&'a g14d_npu::toolchain::Toolchain>,
}

/// Cap each design at the columns it needs (default on; `G14D_NPU_NO_COLUMN_CAP` turns it off, for comparison).
#[cfg(feature = "npu")]
pub static COLUMN_CAP: std::sync::LazyLock<std::sync::atomic::AtomicBool> =
    std::sync::LazyLock::new(|| {
        std::sync::atomic::AtomicBool::new(std::env::var_os("G14D_NPU_NO_COLUMN_CAP").is_none())
    });

#[cfg(feature = "npu")]
impl Builds<'_> {
    /// Build (or find) `d`, packed into the fewest columns that hold its cores ([`COLUMN_CAP`]), so the rest of the
    /// array stays free for face unlock.
    pub fn get(
        &self,
        d: &g14d_npu::ops::worker::Design,
    ) -> std::result::Result<g14d_npu::ops::worker::Built, String> {
        let mut d = d.clone();
        if COLUMN_CAP.load(std::sync::atomic::Ordering::Relaxed) {
            d.cap_columns(d.min_columns())?;
        }
        d.cached_build(self.cache, self.tc)
    }
}

/// The network as three NPU designs, each with its own context and dispatch, and the host in between: how it ran
/// before [`npu::NpuHop`]. Kept as the reference for it ([`Dpdfnet::open_npu_parts`]).
#[cfg(feature = "npu")]
pub struct NpuParts {
    pub enc: npu::NpuEnc,
    pub rnns: npu::NpuRnns,
    pub mid_dec: npu::NpuMidDec,
}

#[cfg(feature = "npu")]
impl NpuParts {
    pub fn open(m: &Model, b: &Builds) -> Result<NpuParts> {
        Ok(NpuParts {
            enc: npu::NpuEnc::open(m, b)?,
            rnns: npu::NpuRnns::open(m, b)?,
            mid_dec: npu::NpuMidDec::open(m, b)?,
        })
    }
    fn fail(&self) -> Option<&str> {
        self.enc
            .fail
            .as_deref()
            .or(self.rnns.fail.as_deref())
            .or(self.mid_dec.fail.as_deref())
    }
    fn reset(&mut self) {
        self.rnns.reset();
        self.mid_dec.reset();
    }
}

/// The norm-state initialisation the released model carries in its metadata: (ERB [481], spectrum [96]).
pub fn norm_init(g: &Graph) -> Result<(Vec<f32>, Vec<f32>)> {
    let floats = |k: &str| -> Result<Vec<f32>> {
        g.metadata(k)
            .ok_or_else(|| format!("DPDFNet: no metadata {k}"))?
            .split(',')
            .map(|v| v.trim().parse::<f32>().map_err(|e| format!("{k}: {e}")))
            .collect()
    };
    let (e, s) = (floats("erb_norm_init")?, floats("spec_norm_init")?);
    if e.len() < NB || s.len() < model::NDF {
        return Err("DPDFNet: norm init too short".into());
    }
    Ok((e[..NB].to_vec(), s[..model::NDF].to_vec()))
}

pub struct Dpdfnet {
    model: Box<Model>,
    st: Box<State>,
    init: Box<State>,
    win: Vec<f32>,
    stft: Stft,
    buf: Vec<f32>,
    ola: Vec<f32>,
    frame: Vec<f32>,
    spec: Vec<f32>,
    /// The enhanced spectrum of the hop.
    enh: Vec<f32>,
    #[cfg(feature = "npu")]
    npu: Option<Box<npu::NpuHop>>,
    #[cfg(feature = "npu")]
    parts: Option<Box<NpuParts>>,
}

impl Dpdfnet {
    /// Load the released streaming ONNX file (`dpdfnet2_48khz_hr.onnx`).
    pub fn load(path: &Path) -> Result<Dpdfnet> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_onnx(&b)
    }

    pub fn from_onnx(bytes: &[u8]) -> Result<Dpdfnet> {
        Self::from_graph(&Graph::load(bytes)?)
    }

    /// From an already parsed graph (the bench passes one with bf16-rounded weights).
    pub fn from_graph(g: &Graph) -> Result<Dpdfnet> {
        let model = Model::load(g)?;
        let (e, s) = norm_init(g)?;
        let init = model.state(&e, &s);
        Ok(Dpdfnet {
            model: Box::new(model),
            st: Box::new(init.clone()),
            init: Box::new(init),
            win: vorbis(N),
            stft: Stft::new(),
            buf: vec![0.0; N],
            ola: vec![0.0; N],
            frame: vec![0.0; N],
            spec: vec![0.0; 2 * NB],
            enh: vec![0.0; 2 * NB],
            #[cfg(feature = "npu")]
            npu: None,
            #[cfg(feature = "npu")]
            parts: None,
        })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Run on the NPU from the next hop on (state starts over).
    #[cfg(feature = "npu")]
    pub fn open_npu(&mut self, b: &Builds) -> Result<()> {
        match npu::NpuHop::open(&self.model, b) {
            Ok(p) => self.npu = Some(Box::new(p)),
            // after an update the designs of the version before may still be all there is
            Err(e) => {
                self.open_npu_parts(b).map_err(|_| e.clone())?;
                eprintln!("g14d-denoise: {e}; using the older, slower ones: run g14d-mic-setup");
            }
        }
        self.reset();
        Ok(())
    }

    /// [`Self::open_npu`] with the three designs of [`NpuParts`]: the same output, slower.
    #[cfg(feature = "npu")]
    pub fn open_npu_parts(&mut self, b: &Builds) -> Result<()> {
        let p = NpuParts::open(&self.model, b)?;
        self.parts = Some(Box::new(p));
        self.reset();
        Ok(())
    }

    /// Back to the CPU (state starts over).
    pub fn close_npu(&mut self) {
        #[cfg(feature = "npu")]
        {
            self.npu = None;
            self.parts = None;
        }
        self.reset();
    }

    pub fn on_npu(&self) -> bool {
        #[cfg(feature = "npu")]
        {
            self.npu.is_some() || self.parts.is_some()
        }
        #[cfg(not(feature = "npu"))]
        {
            false
        }
    }

    /// One hop: `input` and `out` are [`HOP`] samples. An error means the NPU failed this hop (the output is then
    /// not usable); call [`Self::close_npu`] to go on on the CPU.
    pub fn hop(&mut self, input: &[f32], out: &mut [f32]) -> Result<()> {
        self.buf.copy_within(HOP.., 0);
        self.buf[HOP..].copy_from_slice(&input[..HOP]);
        for i in 0..N {
            self.frame[i] = self.buf[i] * self.win[i];
        }
        self.stft.rfft(&self.frame, &mut self.spec);
        #[cfg(feature = "npu")]
        let hooks = match (self.npu.as_deref_mut(), self.parts.as_deref_mut()) {
            (Some(w), _) => model::Hooks {
                whole: Some(w),
                ..Default::default()
            },
            (_, Some(p)) => model::Hooks {
                enc: Some(&mut p.enc),
                rnns: Some(&mut p.rnns),
                mid_dec: Some(&mut p.mid_dec),
                ..Default::default()
            },
            _ => model::Hooks::default(),
        };
        #[cfg(not(feature = "npu"))]
        let hooks = model::Hooks::default();
        self.model
            .hop_mid(&mut self.st, &self.spec, hooks, &mut self.enh);
        #[cfg(feature = "npu")]
        if let Some(e) = (self.npu.as_deref().and_then(|p| p.fail.as_deref()))
            .or(self.parts.as_deref().and_then(|p| p.fail()))
        {
            return Err(e.to_string());
        }
        self.spec.copy_from_slice(&self.enh);
        self.stft.irfft(&self.spec, &mut self.frame);
        for i in 0..N {
            self.ola[i] += self.frame[i] * self.win[i];
        }
        out[..HOP].copy_from_slice(&self.ola[..HOP]);
        self.ola.copy_within(HOP.., 0);
        self.ola[HOP..].fill(0.0);
        Ok(())
    }

    pub fn reset(&mut self) {
        *self.st = (*self.init).clone();
        #[cfg(feature = "npu")]
        {
            if let Some(p) = self.npu.as_deref_mut() {
                p.reset();
            }
            if let Some(p) = self.parts.as_deref_mut() {
                p.reset();
            }
        }
        self.buf.fill(0.0);
        self.ola.fill(0.0);
    }
}
