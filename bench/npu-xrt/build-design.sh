#!/bin/sh
# Build an mlir-aie design without Python: Peano clang++ for the core kernel, aiecc for xclbin + insts.
# Needs MLIR_AIE (…/site-packages/mlir_aie) and PEANO (…/site-packages/llvm-aie), and xclbinutil (Arch xrt) on PATH.
# Output: out/designs/<design>/final.xclbin, out/designs/<design>/insts.bin
set -e
cd "$(dirname "$0")"
d="$1"; [ -n "$d" ] || { echo "usage: $0 <design>"; exit 2; }
: "${MLIR_AIE:?set MLIR_AIE}"; : "${PEANO:?set PEANO}"
o="out/designs/$d"; mkdir -p "$o"; cp "designs/$d/aie.mlir" "$o/"
case "$d" in
  conv1x1)
    "$PEANO/bin/clang++" "$MLIR_AIE/include/aie_kernels/conv/conv2dk1_i8.cc" -c -o "$o/conv2dk1_i8_ba46dc7c.o" \
      -I"$MLIR_AIE/include" -I"$MLIR_AIE/aie_runtime_lib/AIE2P" -std=c++20 -O2 -DNDEBUG \
      -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body -Wno-deprecated-declarations \
      -D__AIE_API_AIE_ADF_HPP__ --target=aie2p-none-unknown-elf -ffunction-sections -fdata-sections -fstack-size-section \
      -DINT8_ACT -DCONV2DK1_I8_SYMBOL=ba46dc7c_conv2dk1_i8 \
      -DCONV_INPUT_WIDTH=32 -DCONV_INPUT_CHANNELS=64 -DCONV_OUTPUT_CHANNELS=64 ;;
  *) echo "unknown design $d"; exit 2 ;;
esac
cd "$o" && "$MLIR_AIE/bin/aiecc" --peano="$PEANO" --xclbin-name=final.xclbin --npu-insts-name=insts.bin \
  --xclbin-kernel-name=MLIR_AIE --get-xclbin --get-npu-insts aie.mlir > aiecc.log 2>&1
echo "built $o/final.xclbin $o/insts.bin"
