# conv1x1: 1×1 int8 conv, 32×32, 64→64 channels, one AIE2P core

`aie.mlir` is the MLIR that mlir-aie 1.5.0's IRON emitted for `programming_examples/ml/conv2d/conv2d.py` (defaults,
`-d npu2`), Apache-2.0 WITH LLVM-exception like its source. Brought over from the face research branch
(`bench/npu-xrt/designs/conv1x1/`). It is kept as text so the build needs no Python:

- kernel `aie_kernels/conv/conv2dk1_i8.cc` (from the toolchain's `mlir_aie/include`) compiled by Peano `clang++`
  as symbol `ba46dc7c_conv2dk1_i8`,
- design compiled by the native `aiecc` → `final.xclbin` + `insts.bin`,
- host: `g14d_npu::xrt::Design::xclbin_insts`.

Run: `cargo run --release -p g14d-npu --features xrt --example npu-dispatch -- conv1x1`.
