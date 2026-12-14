//! The shared XDNA2 NPU layer of g14d. Mic denoise (Phase 1) and face unlock (Phase 7) both build on this crate;
//! neither carries its own XRT host or toolchain code. See `docs/npu-architecture.md`.
//!
//! - [`host`] (feature `xdna` or `xrt`): open a design, allocate buffers, dispatch. `xdna` talks to the amdxdna
//!   driver directly (crate `g14d-xdna`, no libxrt); [`xrt`] (feature `xrt`) is the C++ shim kept as fallback.
//! - [`mlir`]: helpers to emit mlir-aie MLIR text from Rust (no IRON / Python).
//! - [`toolchain`]: find and drive the native build tools (Peano `clang++` for kernels, `aiecc` for designs).
//!
//! Model-specific code (layer plans, weight layouts, quantisation, reference implementations) stays in the
//! consumer crates (`g14d-face`, the mic engine); kernels used by more than one model live in `kernels/` here.

#[cfg(any(feature = "xdna", feature = "xrt"))]
pub mod host;
pub mod mlir;
pub mod ops;
pub mod toolchain;
#[cfg(feature = "xrt")]
pub mod xrt;
