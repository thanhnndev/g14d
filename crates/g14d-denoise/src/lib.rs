//! Microphone noise-suppression backends. The engine is chosen from the
//! benchmark in `bench/mic`, not up front. NPU (XDNA2) is evaluated first.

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
