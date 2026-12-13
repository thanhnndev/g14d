#!/bin/sh
# Build the SFace NPU design that `face-npu-design` wrote into <dir>: compile each layer's kernel with Peano clang++
# and the whole module with the native aiecc into one full ELF (<dir>/sface.elf). No Python is involved.
# Needs MLIR_AIE (mlir_aie package dir) and PEANO (llvm-aie package dir).
set -eu
D=$(cd "$1" && pwd)
K=$(cd "$(dirname "$0")/kernels" && pwd)
: "${MLIR_AIE:?set MLIR_AIE}" "${PEANO:?set PEANO}"
FLAGS="-I$MLIR_AIE/include -I$MLIR_AIE/aie_runtime_lib/AIE2P -std=c++20 -O2 -DNDEBUG -Wno-parentheses -Wno-attributes
 -Wno-macro-redefined -Wno-empty-body -Wno-deprecated-declarations -D__AIE_API_AIE_ADF_HPP__
 --target=aie2p-none-unknown-elf -ffunction-sections -fdata-sections -fstack-size-section"
cd "$D"
while read -r sym src defs; do
  "$PEANO/bin/clang++" $FLAGS $defs -c "$K/$src" -o "$sym.o" &
done < kernels.txt
wait
"$MLIR_AIE/bin/aiecc" --peano="$PEANO" --get-full-elf --full-elf-name=sface.elf ${AIECC_FLAGS:-} design.mlir
ls -l sface.elf
