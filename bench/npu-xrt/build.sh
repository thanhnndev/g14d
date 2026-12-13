#!/bin/sh
# Rust -> C++ shim -> XRT -> NPU dispatch test. No crates; needs xrt (headers + libxrt_coreutil), g++, rustc.
# Run: ./build.sh && LD_LIBRARY_PATH=out out/npu_nop <validate.xclbin> <nop.elf> DPU 10000
# validate.xclbin and nop.elf come from AMD's xrt_smi_strx.a (see docs/baseline.md#npu); they are not in the repo.
set -e
cd "$(dirname "$0")"
mkdir -p out
g++ -std=c++17 -O2 -fPIC -shared shim.cpp -o out/libnpushim.so -lxrt_coreutil
rustc -O --edition 2021 main.rs -L out -o out/npu_nop
