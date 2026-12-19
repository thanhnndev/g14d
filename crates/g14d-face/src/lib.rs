//! Face unlock pieces (Phase 7 research): ONNX weight loading, an fp32 reference of SFace, and the int8
//! power-of-two quantisation that the NPU (mlir-aie kernels) computes, bit for bit.

pub mod camera;
pub mod keyring;
pub mod liveness;
pub mod lockwatch;
pub mod npu;
pub mod npu_flow;
pub mod onnx;
pub mod png;
pub mod quant;
pub mod qyunet;
pub mod runtime;
pub mod service;
pub mod sface;
pub mod store;
pub mod yunet;
