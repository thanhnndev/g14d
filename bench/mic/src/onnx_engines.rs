//! 16 kHz ONNX denoisers (GTCRN, DTLN) wrapped as 48 kHz / 480-sample `Denoiser`s:
//! 48k→16k FIR, a FIFO to the model's hop, the model, a FIFO back, 16k→48k FIR.
//! ONNX Runtime allocates its input/output tensors on every run, so `process` is not
//! allocation-free here; the cost numbers include that. A shipping backend would bind buffers.
use crate::dsp::{Down3, Up3, gcd, irfft, rfft};
use crate::onnx::session;
use g14d_denoise::Denoiser;
use ort::{inputs, session::Session, value::Tensor};
use std::collections::VecDeque;

/// One model hop at 16 kHz: `hop()` samples in, `hop()` samples out.
pub trait Hop16: Send {
    fn hop(&self) -> usize;
    /// Model's own algorithmic latency in 16 kHz samples (window/OLA), for `latency_samples`.
    fn latency16(&self) -> usize;
    fn run(&mut self, inp: &[f32], out: &mut [f32]);
    fn reset(&mut self);
}

pub struct Wrap16<M: Hop16> {
    m: M,
    down: Down3,
    up: Up3,
    s16: [f32; 160],
    o16: [f32; 160],
    fin: Vec<f32>,
    hop_out: Vec<f32>,
    fout: VecDeque<f32>,
    prefill: usize,
}

impl<M: Hop16> Wrap16<M> {
    pub fn new(m: M) -> Self {
        let h = m.hop();
        let prefill = if h.is_multiple_of(160) {
            0
        } else {
            h - gcd(h, 160)
        };
        let mut w = Wrap16 {
            m,
            down: Down3::new(),
            up: Up3::new(),
            s16: [0.0; 160],
            o16: [0.0; 160],
            fin: Vec::with_capacity(h + 160),
            hop_out: vec![0.0; h],
            fout: VecDeque::with_capacity(prefill + 2 * h + 160),
            prefill,
        };
        w.fout.extend(std::iter::repeat_n(0.0, prefill));
        w
    }
}

impl<M: Hop16> Denoiser for Wrap16<M> {
    fn sample_rate(&self) -> u32 {
        48_000
    }
    fn frame_len(&self) -> usize {
        480
    }
    fn latency_samples(&self) -> usize {
        // two FIR stages + FIFO pre-fill + model, in 48 kHz samples
        2 * (crate::dsp::TAPS - 1) / 2 + 3 * (self.prefill + self.m.latency16())
    }
    fn process(&mut self, input: &[f32], out: &mut [f32]) {
        self.down.process(input, &mut self.s16);
        self.fin.extend_from_slice(&self.s16);
        let h = self.m.hop();
        let mut used = 0;
        while self.fin.len() - used >= h {
            self.m.run(&self.fin[used..used + h], &mut self.hop_out);
            self.fout.extend(self.hop_out.iter().copied());
            used += h;
        }
        self.fin.drain(..used);
        for o in self.o16.iter_mut() {
            *o = self.fout.pop_front().unwrap_or(0.0);
        }
        self.up.process(&self.o16, out);
    }
    fn reset(&mut self) {
        self.m.reset();
        self.down.reset();
        self.up.reset();
        self.fin.clear();
        self.fout.clear();
        self.fout.extend(std::iter::repeat_n(0.0, self.prefill));
    }
}

fn run_err(e: ort::Error) -> ! {
    panic!("onnx run: {e}")
}

/// GTCRN streaming model (Xiaobin-Rong/gtcrn `stream/`): STFT 512, hop 256, sqrt-Hann window,
/// one complex frame per call, three caches carried between calls.
pub struct Gtcrn {
    s: Session,
    win: Vec<f32>,
    buf: Vec<f32>,
    ola: Vec<f32>,
    re: Vec<f64>,
    im: Vec<f64>,
    mix: Vec<f32>,
    frame: Vec<f32>,
    conv: Vec<f32>,
    tra: Vec<f32>,
    inter: Vec<f32>,
}

impl Gtcrn {
    pub fn new(model: &str) -> Self {
        let win = (0..512)
            .map(|n| {
                (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / 512.0).cos()).sqrt() as f32
            })
            .collect();
        Gtcrn {
            s: session(model),
            win,
            buf: vec![0.0; 512],
            ola: vec![0.0; 512],
            re: vec![0.0; 512],
            im: vec![0.0; 512],
            mix: vec![0.0; 257 * 2],
            frame: vec![0.0; 512],
            conv: vec![0.0; 2 * 16 * 16 * 33],
            tra: vec![0.0; 2 * 3 * 16],
            inter: vec![0.0; 2 * 33 * 16],
        }
    }
}

impl Hop16 for Gtcrn {
    fn hop(&self) -> usize {
        256
    }
    fn latency16(&self) -> usize {
        256 // OLA: the hop emitted is completed by the frame that ends 256 samples later
    }
    fn run(&mut self, inp: &[f32], out: &mut [f32]) {
        self.buf.copy_within(256.., 0);
        self.buf[256..].copy_from_slice(inp);
        for i in 0..512 {
            self.frame[i] = self.buf[i] * self.win[i];
        }
        rfft(&self.frame, &mut self.re, &mut self.im);
        for f in 0..257 {
            self.mix[2 * f] = self.re[f] as f32;
            self.mix[2 * f + 1] = self.im[f] as f32;
        }
        let t = |shape: Vec<i64>, d: &[f32]| Tensor::from_array((shape, d.to_vec())).unwrap();
        let ins = inputs![
            t(vec![1, 257, 1, 2], &self.mix),
            t(vec![2, 1, 16, 16, 33], &self.conv),
            t(vec![2, 3, 1, 1, 16], &self.tra),
            t(vec![2, 1, 33, 16], &self.inter)
        ]
        .unwrap();
        let o = self.s.run(ins).unwrap_or_else(|e| run_err(e));
        let enh = o[0].try_extract_raw_tensor::<f32>().unwrap().1;
        for f in 0..257 {
            self.re[f] = enh[2 * f] as f64;
            self.im[f] = enh[2 * f + 1] as f64;
        }
        self.conv
            .copy_from_slice(o[1].try_extract_raw_tensor::<f32>().unwrap().1);
        self.tra
            .copy_from_slice(o[2].try_extract_raw_tensor::<f32>().unwrap().1);
        self.inter
            .copy_from_slice(o[3].try_extract_raw_tensor::<f32>().unwrap().1);
        drop(o);
        irfft(&mut self.re, &mut self.im, &mut self.frame);
        for i in 0..512 {
            self.ola[i] += self.frame[i] * self.win[i];
        }
        out.copy_from_slice(&self.ola[..256]);
        self.ola.copy_within(256.., 0);
        self.ola[256..].fill(0.0);
    }
    fn reset(&mut self) {
        for v in [
            &mut self.buf,
            &mut self.ola,
            &mut self.conv,
            &mut self.tra,
            &mut self.inter,
        ] {
            v.fill(0.0);
        }
    }
}

/// DTLN (breizhn/DTLN `real_time_processing_onnx.py`): block 512, shift 128, two stages, no window.
pub struct Dtln {
    s1: Session,
    s2: Session,
    buf: Vec<f32>,
    obuf: Vec<f32>,
    re: Vec<f64>,
    im: Vec<f64>,
    mag: Vec<f32>,
    block: Vec<f32>,
    st1: Vec<f32>,
    st2: Vec<f32>,
}

impl Dtln {
    pub fn new() -> Self {
        Dtln {
            s1: session("dtln/model_1.onnx"),
            s2: session("dtln/model_2.onnx"),
            buf: vec![0.0; 512],
            obuf: vec![0.0; 512],
            re: vec![0.0; 512],
            im: vec![0.0; 512],
            mag: vec![0.0; 257],
            block: vec![0.0; 512],
            st1: vec![0.0; 2 * 128 * 2],
            st2: vec![0.0; 2 * 128 * 2],
        }
    }
}

impl Hop16 for Dtln {
    fn hop(&self) -> usize {
        128
    }
    fn latency16(&self) -> usize {
        384 // emitted block is the oldest 128 of a 512-sample buffer
    }
    fn run(&mut self, inp: &[f32], out: &mut [f32]) {
        self.buf.copy_within(128.., 0);
        self.buf[384..].copy_from_slice(inp);
        rfft(&self.buf, &mut self.re, &mut self.im);
        for f in 0..257 {
            self.mag[f] = self.re[f].hypot(self.im[f]) as f32;
        }
        let t = |shape: Vec<i64>, d: &[f32]| Tensor::from_array((shape, d.to_vec())).unwrap();
        {
            let o = self
                .s1
                .run(
                    inputs![
                        t(vec![1, 1, 257], &self.mag),
                        t(vec![1, 2, 128, 2], &self.st1)
                    ]
                    .unwrap(),
                )
                .unwrap_or_else(|e| run_err(e));
            let mask = o[0].try_extract_raw_tensor::<f32>().unwrap().1;
            for f in 0..257 {
                // mag * mask * e^{iφ} == (re, im) * mask
                self.re[f] *= mask[f] as f64;
                self.im[f] *= mask[f] as f64;
            }
            self.st1
                .copy_from_slice(o[1].try_extract_raw_tensor::<f32>().unwrap().1);
        }
        irfft(&mut self.re, &mut self.im, &mut self.block);
        let o = self
            .s2
            .run(
                inputs![
                    t(vec![1, 1, 512], &self.block),
                    t(vec![1, 2, 128, 2], &self.st2)
                ]
                .unwrap(),
            )
            .unwrap_or_else(|e| run_err(e));
        let ob = o[0].try_extract_raw_tensor::<f32>().unwrap().1;
        self.obuf.copy_within(128.., 0);
        self.obuf[384..].fill(0.0);
        for (a, b) in self.obuf.iter_mut().zip(ob) {
            *a += b;
        }
        self.st2
            .copy_from_slice(o[1].try_extract_raw_tensor::<f32>().unwrap().1);
        out.copy_from_slice(&self.obuf[..128]);
    }
    fn reset(&mut self) {
        for v in [&mut self.buf, &mut self.obuf, &mut self.st1, &mut self.st2] {
            v.fill(0.0);
        }
    }
}

/// DTLN in plain Rust f32 from the ONNX weights (no ONNX Runtime): the reference the NPU build is checked against.
pub struct DtlnRs(crate::dtln::Cpu);
impl DtlnRs {
    pub fn new() -> Self {
        DtlnRs(crate::dtln::Cpu::new(
            crate::dtln::Weights::load(&crate::onnx::models_dir().join("dtln")).unwrap(),
        ))
    }
}
impl Hop16 for DtlnRs {
    fn hop(&self) -> usize {
        128
    }
    fn latency16(&self) -> usize {
        384
    }
    fn run(&mut self, inp: &[f32], out: &mut [f32]) {
        self.0.hop(inp, out)
    }
    fn reset(&mut self) {
        self.0.reset()
    }
}

/// The whole DTLN hop on the XDNA2 NPU, one dispatch per hop (bench/npu `build-dtln` makes the xclbin).
pub struct DtlnNpu(crate::dtln::Npu);
// XRT handles are used from one thread at a time; the engine only moves between threads, never shares.
unsafe impl Send for DtlnNpu {}
impl DtlnNpu {
    pub fn new() -> Self {
        let d = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../npu/data/dtln"));
        DtlnNpu(
            crate::dtln::Npu::open(&d)
                .unwrap_or_else(|e| panic!("dtln-npu: {e} (run bench/npu build-dtln)")),
        )
    }
}
impl Hop16 for DtlnNpu {
    fn hop(&self) -> usize {
        128
    }
    fn latency16(&self) -> usize {
        384
    }
    fn run(&mut self, inp: &[f32], out: &mut [f32]) {
        self.0
            .hop(inp, out)
            .unwrap_or_else(|e| panic!("dtln-npu: {e}"))
    }
    fn reset(&mut self) {
        self.0.reset()
    }
}
