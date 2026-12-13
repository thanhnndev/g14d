//! Engines under test, each behind `g14d_denoise::Denoiser`. Mono, 48 kHz, 10 ms frames.
use crate::onnx_engines::{Dtln, DtlnNpu, DtlnRs, Gtcrn, Wrap16};
use g14d_denoise::Denoiser;
use std::ffi::c_void;

pub const RATE: u32 = 48_000;
pub const FRAME: usize = 480;

#[repr(C)]
struct DenoiseState {
    _p: [u8; 0],
}
#[repr(C)]
struct G14Apm {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn rnnoise_get_frame_size() -> i32;
    fn rnnoise_create(model: *mut c_void) -> *mut DenoiseState;
    fn rnnoise_init(st: *mut DenoiseState, model: *mut c_void) -> i32;
    fn rnnoise_destroy(st: *mut DenoiseState);
    fn rnnoise_process_frame(st: *mut DenoiseState, out: *mut f32, inp: *const f32) -> f32;
    fn g14_apm_new(level: i32, hpf: i32) -> *mut G14Apm;
    fn g14_apm_process(h: *mut G14Apm, inp: *const f32, out: *mut f32) -> i32;
    fn g14_apm_free(h: *mut G14Apm);
}

/// Identity, to check the harness itself (latency must measure 0).
pub struct Passthrough;
impl Denoiser for Passthrough {
    fn sample_rate(&self) -> u32 {
        RATE
    }
    fn frame_len(&self) -> usize {
        FRAME
    }
    fn latency_samples(&self) -> usize {
        0
    }
    fn process(&mut self, input: &[f32], out: &mut [f32]) {
        out.copy_from_slice(input);
    }
    fn reset(&mut self) {}
}

/// Xiph RNNoise via the system `librnnoise` (Arch `rnnoise` 0.2, built-in model).
/// RNNoise works on int16-scaled floats; the scaling buffers are preallocated.
pub struct Rnnoise {
    st: *mut DenoiseState,
    buf_in: [f32; FRAME],
    buf_out: [f32; FRAME],
}
// The state is owned exclusively by this struct.
unsafe impl Send for Rnnoise {}
impl Rnnoise {
    pub fn new() -> Self {
        assert_eq!(unsafe { rnnoise_get_frame_size() } as usize, FRAME);
        let st = unsafe { rnnoise_create(std::ptr::null_mut()) };
        assert!(!st.is_null());
        Rnnoise {
            st,
            buf_in: [0.0; FRAME],
            buf_out: [0.0; FRAME],
        }
    }
}
impl Drop for Rnnoise {
    fn drop(&mut self) {
        unsafe { rnnoise_destroy(self.st) }
    }
}
impl Denoiser for Rnnoise {
    fn sample_rate(&self) -> u32 {
        RATE
    }
    fn frame_len(&self) -> usize {
        FRAME
    }
    fn latency_samples(&self) -> usize {
        960 // measured 959 samples (≈20 ms) by `g14d-bench-mic latency`, not the 480 one might assume
    }
    fn process(&mut self, input: &[f32], out: &mut [f32]) {
        for (b, x) in self.buf_in.iter_mut().zip(input) {
            *b = x * 32768.0;
        }
        unsafe { rnnoise_process_frame(self.st, self.buf_out.as_mut_ptr(), self.buf_in.as_ptr()) };
        for (o, b) in out.iter_mut().zip(&self.buf_out) {
            *o = b * (1.0 / 32768.0);
        }
    }
    fn reset(&mut self) {
        unsafe { rnnoise_init(self.st, std::ptr::null_mut()) };
    }
}

/// WebRTC AudioProcessing noise suppression via the system `webrtc-audio-processing-1` 1.3
/// (the same library PipeWire's `module-echo-cancel` loads). NS only: no AEC/AGC/HPF here.
pub struct WebrtcNs {
    h: *mut G14Apm,
    level: i32,
}
unsafe impl Send for WebrtcNs {}
impl WebrtcNs {
    pub fn new(level: i32) -> Self {
        let h = unsafe { g14_apm_new(level, 0) };
        assert!(!h.is_null());
        WebrtcNs { h, level }
    }
}
impl Drop for WebrtcNs {
    fn drop(&mut self) {
        unsafe { g14_apm_free(self.h) }
    }
}
impl Denoiser for WebrtcNs {
    fn sample_rate(&self) -> u32 {
        RATE
    }
    fn frame_len(&self) -> usize {
        FRAME
    }
    fn latency_samples(&self) -> usize {
        335 // measured by `g14d-bench-mic latency` (≈7 ms, all four levels)
    }
    fn process(&mut self, input: &[f32], out: &mut [f32]) {
        let rc = unsafe { g14_apm_process(self.h, input.as_ptr(), out.as_mut_ptr()) };
        debug_assert_eq!(rc, 0);
    }
    fn reset(&mut self) {
        unsafe { g14_apm_free(self.h) };
        self.h = unsafe { g14_apm_new(self.level, 0) };
    }
}

pub const NAMES: &[&str] = &[
    "passthrough",
    "rnnoise",
    "webrtc-ns-low",
    "webrtc-ns-moderate",
    "webrtc-ns-high",
    "webrtc-ns-veryhigh",
    "gtcrn",
    "gtcrn-simple",
    "dtln",
    "dtln-rs",
    "dtln-npu",
    "dpdfnet2",
    "dpdfnet8",
    "dpdfnet2-rs",
    "dpdfnet2-st",
    "dpdfnet2-bf16w",
    "dpdfnet2-bf16",
    "dpdfnet2-bf16s",
    "dpdfnet2-npu",
    "dpdfnet2-npu-mid",
    "opennc",
    "dfn3",
];

pub fn make(name: &str) -> Option<Box<dyn Denoiser>> {
    Some(match name {
        "passthrough" => Box::new(Passthrough),
        "rnnoise" => Box::new(Rnnoise::new()),
        "webrtc-ns-low" => Box::new(WebrtcNs::new(0)),
        "webrtc-ns-moderate" => Box::new(WebrtcNs::new(1)),
        "webrtc-ns-high" => Box::new(WebrtcNs::new(2)),
        "webrtc-ns-veryhigh" => Box::new(WebrtcNs::new(3)),
        "gtcrn" => Box::new(Wrap16::new(Gtcrn::new("gtcrn/gtcrn.onnx"))),
        "gtcrn-simple" => Box::new(Wrap16::new(Gtcrn::new("gtcrn/gtcrn_simple.onnx"))),
        "dtln" => Box::new(Wrap16::new(Dtln::new())),
        "dtln-rs" => Box::new(Wrap16::new(DtlnRs::new())),
        "dtln-npu" => Box::new(Wrap16::new(DtlnNpu::new())),
        "dpdfnet2" => Box::new(crate::dfn::Dpdfnet::new("dpdfnet/dpdfnet2_48khz_hr.onnx")),
        "dpdfnet8" => Box::new(crate::dfn::Dpdfnet::new("dpdfnet/dpdfnet8_48khz_hr.onnx")),
        "dpdfnet2-rs" => Box::new(crate::dfn::Dpdfnet::with("dpdfnet/dpdfnet2_48khz_hr.onnx", true)),
        "dpdfnet2-st" => Box::new(crate::dfn::Dpdfnet::structured("dpdfnet/dpdfnet2_48khz_hr.onnx", false)),
        "dpdfnet2-npu" => Box::new(crate::dfn::Dpdfnet::npu("dpdfnet/dpdfnet2_48khz_hr.onnx", true)),
        "dpdfnet2-npu-mid" => Box::new(crate::dfn::Dpdfnet::npu("dpdfnet/dpdfnet2_48khz_hr.onnx", false)),
        "dpdfnet2-bf16s" => {
            crate::dpdf::BF16_STORE.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::dpdf::BF16_ACT.store(true, std::sync::atomic::Ordering::Relaxed);
            Box::new(crate::dfn::Dpdfnet::structured("dpdfnet/dpdfnet2_48khz_hr.onnx", true))
        }
        "dpdfnet2-bf16" => {
            crate::dpdf::BF16_ACT.store(true, std::sync::atomic::Ordering::Relaxed);
            Box::new(crate::dfn::Dpdfnet::structured("dpdfnet/dpdfnet2_48khz_hr.onnx", true))
        }
        "dpdfnet2-bf16w" => Box::new(crate::dfn::Dpdfnet::structured("dpdfnet/dpdfnet2_48khz_hr.onnx", true)),
        "opennc" => Box::new(crate::dfn::OpenNc::new()),
        "dfn3" => Box::new(crate::dfn::Dfn3Offline),
        _ => return None,
    })
}

/// Run a whole buffer through an engine (zero-padded to a frame multiple), same length out.
/// `run_all`, except for engines that only run on whole files (`dfn3`).
pub fn run_named(name: &str, e: &mut dyn Denoiser, x: &[f32]) -> Vec<f32> {
    if name == "dfn3" { crate::dfn::dfn3_offline(x) } else { run_all(e, x) }
}

pub fn run_all(e: &mut dyn Denoiser, x: &[f32]) -> Vec<f32> {
    let f = e.frame_len();
    let mut out = vec![0.0; x.len().div_ceil(f) * f];
    let mut inb = vec![0.0; f];
    for (i, o) in out.chunks_mut(f).enumerate() {
        let s = &x[i * f..x.len().min((i + 1) * f)];
        inb[..s.len()].copy_from_slice(s);
        inb[s.len()..].fill(0.0);
        e.process(&inb, o);
    }
    out.truncate(x.len());
    out
}
