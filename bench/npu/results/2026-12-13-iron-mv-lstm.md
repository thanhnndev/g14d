# Raw output: IRON-compiled kernels run from Rust (2026-12-13)

Compiler: mlir-aie 1.5.0 (`mlir_aie-1.5.0-cp314`) + Peano `llvm-aie 22.0.0.2026120415+f09f544d`, user-local venv,
target `npu2` (Strix). Designs: IRON `matrix_vector` example (int16, 288×288) and `bench/npu/iron/lstm_gates.py`
(bf16 GEMV 512×448 = DTLN `model_1` first LSTM's [W_ih | W_hh | bias]). See [docs/npu-rust.md](../../../docs/npu-rust.md).

```
kernel 7.3.8-1-cachyos; profile performance; AC 1; NPU  Power Mode : default 
```

## `mv 1000` and `mv 1000 8000`

open (xclbin + hw context + instructions): 58.9 ms
output == CPU A·b (exact, int32): 1000 of 1000 runs

| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |
|---|---|---|---|---|---|---|---|
| mv 288×288 back-to-back | 1000 | 84.2 | 104.9 | 131.1 | 166.4 | 436.6 | 105.0 |

| mv 288×288 every 8 ms | 1000 | 92.9 | 163.2 | 519.1 | 653.5 | 884.0 | 177.3 |

## `lstm_gates.py check` (pyxrt, one call, random z)

```
max |npu - f32 ref| 0.6971; max |npu - bf16-input ref| 0.8108; ref range [-120.94, 297.30]
```

## `lstm 1000` and `lstm 1000 8000`

1000 LSTM steps (DTLN model_1 layer 1, 257->128), NPU bf16 gates vs CPU f32: h max |err| 0.0240, mean |err| 0.00067, max |h| 1.000

| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |
|---|---|---|---|---|---|---|---|
| NPU exec (start+wait), back-to-back | 1000 | 101.3 | 133.2 | 176.0 | 544.2 | 754.0 | 135.2 |
| NPU whole step (bf16 pack, sync, exec, sync, cell update), back-to-back | 1000 | 106.1 | 138.4 | 182.1 | 550.0 | 761.5 | 140.7 |
| CPU f32 reference step (naive Rust mat-vec) | 1000 | 298.6 | 300.2 | 338.5 | 350.1 | 374.6 | 304.0 |

| NPU exec (start+wait), every 8 ms | 1000 | 108.9 | 170.0 | 436.0 | 745.0 | 846.2 | 182.1 |
| NPU whole step (bf16 pack, sync, exec, sync, cell update), every 8 ms | 1000 | 114.6 | 178.4 | 441.4 | 752.0 | 855.9 | 191.0 |
| CPU f32 reference step (naive Rust mat-vec) | 1000 | 299.2 | 303.1 | 344.7 | 421.3 | 1108.4 | 306.2 |
