# conv1x1: 1×1 int8 conv, 32×32, 64→64 channels, one AIE2P core

`aie.mlir` is the MLIR that mlir-aie 1.5.0's IRON emitted for `programming_examples/ml/conv2d/conv2d.py`
(defaults, `-d npu2`), Apache-2.0 WITH LLVM-exception like its source. It is kept so the build below needs no Python:

- kernel: `aie_kernels/conv/conv2dk1_i8.cc` compiled by Peano `clang++` (symbol `ba46dc7c_conv2dk1_i8`),
- design: `aiecc` (native C++ binary) → `final.xclbin` + `insts.bin`,
- host: Rust (`../../conv1x1.rs`) through the C++ XRT shim (`../../aiert.cpp`).

Build: `../../build-design.sh conv1x1` with `MLIR_AIE` and `PEANO` pointing at the installed `mlir_aie` and
`llvm-aie` trees (the wheels' `site-packages/mlir_aie` and `site-packages/llvm-aie`).
