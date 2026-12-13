# DTLN on the NPU with round-to-nearest-even bf16 conversion (2026-12-13)

Change: `aie/dtln.cc` sets `aie::set_rounding(conv_even)` on entry to `dtln_begin`, `dtln_chunk` and `dtln_end`.
The library rule for every bf16 kernel (`kernels/ops_common.h`, `rnd()`) now holds for DTLN too.

| Measure | Before (default rounding) | After (`conv_even`) |
|---|---|---|
| `g14d-bench-npu dtln` (1000 hops, 8 s): NPU vs Rust f32 reference | 43.1 dB, max \|diff\| 0.0035 | **50.6 dB**, max \|diff\| 0.00092 |
| Same, per second (dB) | 47 45 46 45 46 46 44 37 | 50 51 51 51 51 51 51 49 |
| CPU emulation of the kernel's bf16 (weights + layer inputs), the ceiling | 50 51 51 51 51 51 51 49 | (unchanged) |
| `g14d-bench-mic dtln-cmp` (20 s voiced + pink 5 dB): NPU vs ONNX Runtime | 48.4 dB (earlier run) | **53.0 dB** |
| DNSMOS SIG / BAK / OVRL / P.808, NPU = ORT | 2.87 / 3.54 / 2.42 / 2.58 | 2.86 / 3.55 / 2.42 / 2.58 |
| Dispatch p50 (back to back) | 0.99 ms | unchanged |

The gap closes. The NPU now matches the bf16 emulation exactly per second, and the drift at the end of the run
(37 dB) is gone. What is left is bf16 itself (weights and layer inputs), not the rounding.
