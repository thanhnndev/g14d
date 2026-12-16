//! Microphone noise-suppression backends. The engine was chosen from the benchmark in `bench/mic`: DPDFNet2, on the
//! XDNA2 NPU (feature `npu`) with the same model on the CPU as the fallback.

// Numeric code: index loops mirror the model's layout; fixed chunk sizes are the point.
#![allow(
    clippy::needless_range_loop,
    clippy::manual_range_contains,
    clippy::chunks_exact_to_as_chunks,
    clippy::type_complexity
)]

pub mod dpdf;
pub mod onnx;
pub mod rt;
mod sched;

/// The native NPU build tools (mlir-aie `aiecc` + Peano), for building designs at install time.
#[cfg(feature = "npu")]
pub use g14d_npu::toolchain::Toolchain as NpuToolchain;

/// A streaming denoiser. `process` is called from a real-time thread and must
/// never block or allocate.
pub trait Denoiser: Send {
    /// Sample rate the backend runs at.
    fn sample_rate(&self) -> u32;
    /// Samples per processing frame.
    fn frame_len(&self) -> usize;
    /// Algorithmic latency in samples.
    fn latency_samples(&self) -> usize;
    /// Denoise one frame of `frame_len()` samples into `out`.
    fn process(&mut self, input: &[f32], out: &mut [f32]);
    /// Clear internal state (e.g. after a device change).
    fn reset(&mut self);
}
