#!/bin/sh
# Rust -> C++ shim -> XRT -> NPU tests. No crates; needs xrt (headers + libxrt_coreutil), g++, rustc.
#   nop dispatch:  LD_LIBRARY_PATH=out out/npu_nop <validate.xclbin> <nop.elf> DPU 10000
#     (validate.xclbin / nop.elf come from AMD's xrt_smi_strx.a, see docs/baseline.md#npu; not in the repo)
#   conv1x1:       ./build-design.sh conv1x1 && LD_LIBRARY_PATH=out out/conv1x1 out/designs/conv1x1/final.xclbin out/designs/conv1x1/insts.bin 1000
#   SFace:         cargo build --release -p g14d-face
#                  target/release/face-npu-design <sface.onnx> <ir-frames.raw> <dir>   (test vectors hold face data:
#                  keep <dir> private, delete it after)
#                  MLIR_AIE=... PEANO=... ./build-sface.sh <dir> && LD_LIBRARY_PATH=out out/sface_npu <dir> 300
set -e
cd "$(dirname "$0")"
mkdir -p out
g++ -std=c++17 -O2 -fPIC -shared shim.cpp -o out/libnpushim.so -lxrt_coreutil
rustc -O --edition 2021 main.rs -L out -o out/npu_nop
g++ -std=c++17 -O2 -fPIC -shared aiert.cpp -o out/libaiert.so -lxrt_coreutil
rustc -O --edition 2021 conv1x1.rs -L out -o out/conv1x1
rustc -O --edition 2024 sface_npu.rs -L out -o out/sface_npu
