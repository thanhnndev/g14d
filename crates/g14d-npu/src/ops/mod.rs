//! Shared NPU op library (`g14d_npu::ops`): reusable kernels (in `kernels/`), each with a Rust CPU reference that
//! models what the kernel computes, plus the Rust side that places ops on cores and emits the MLIR through
//! [`crate::mlir`]. Mic (DPDFNet2, bf16) and face (int8 convs) both build on it. Interface: see
//! `docs/npu-architecture.md` and the review notes; this module grows op by op, each tested on the NPU.
pub mod conv;
pub mod dprnn;
pub mod gru;
pub mod gru_seq;
pub mod linear;
pub mod worker;

use std::path::PathBuf;

/// Directory of the kernel sources.
pub fn kernel_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels")
}

/// f32 → bf16 bits, round to nearest even (what the core's f32 → bf16 conversion does).
pub fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
/// bf16 bits → f32.
pub fn from_bf16(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
/// Round an f32 to the nearest bf16 value.
pub fn round_bf16(x: f32) -> f32 {
    from_bf16(bf16(x))
}

/// Deterministic test data (xorshift), uniform in [-a, a).
pub struct Rng(pub u64);
impl Rng {
    pub fn next_f32(&mut self, a: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }
    pub fn vec(&mut self, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(a)).collect()
    }
}
