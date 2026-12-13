# Rust on the NPU: what runs today and the route to a denoiser

Status 2026-12-13. **The whole DTLN denoiser runs on the XDNA2 NPU, one dispatch per 8 ms hop, built and run from
Rust with no Python anywhere.**

- `g14d-bench-npu build-dtln` (Rust) reads the two ONNX files, packs the weights, compiles our AIE kernel
  ([bench/npu/aie/dtln.cc](../bench/npu/aie/dtln.cc)) with Peano `clang++` and our hand-written AIE MLIR
  ([bench/npu/aie/dtln.mlir](../bench/npu/aie/dtln.mlir)) with `aiecc`, both native binaries. It builds in ~7 s, and the
  build was checked with `env -i PATH=/usr/bin:/bin` (no Python on PATH).
- At run time: Rust → the shared `g14d-npu` crate (one XRT shim for mic and face, [npu-architecture.md](npu-architecture.md)) → the NPU. Per hop the CPU does the 512-point FFT, the overlap-add and a 7 KB in /
  6 KB out copy. The NPU does both stages: 4 LSTMs, the mask, the inverse DFT (folded into conv1), the layer norm, and the
  dense and conv layers.
- **Output vs ONNX Runtime's DTLN: 53.0 dB SNR (48.4 before `conv_even` rounding), DNSMOS identical** (SIG/BAK/OVRL 2.87/3.54/2.42 vs 2.86/3.55/2.42).
  Latency is the same, 32 ms end to end at 48 kHz.
- **CPU, paced like a live stream (48 kHz frames every 10 ms, whole process): 1.2–1.9 % of one core, vs 6.5–7.1 %
  for DTLN on ONNX Runtime**, measured the same way. The NPU engine alone (without resampling) uses 0.77 %.
- NPU time per hop: p50 ~690 µs, p99 1.0–1.7 ms, max 2–3.7 ms (one core, weights streamed from DDR every hop).
- Not done yet: battery power (needs a run on battery), a multi-core layout with resident weights, and running one hop
  behind on a worker with a CPU fallback.

Raw numbers: [2026-12-13-dtln-whole-on-npu.md](../bench/npu/results/2026-12-13-dtln-whole-on-npu.md) (whole DTLN),
[2026-12-13-rust-xrt-dispatch.md](../bench/npu/results/2026-12-13-rust-xrt-dispatch.md) (dispatch),
[2026-12-13-iron-mv-lstm.md](../bench/npu/results/2026-12-13-iron-mv-lstm.md) (first IRON steps, superseded).

## Architecture

```
build time (Rust: g14d-bench-npu build-dtln)          runtime (Rust)
ONNX ──Rust reader──► packed bf16 weights ─────┐
aie/dtln.cc ──Peano clang++──► dtln.o ──┐      ├──► XRT C++ API ◄── C ABI shim ◄── Rust
aie/dtln.mlir ─────────────────────────aiecc──► xclbin + insts.bin   (Arch `xrt` 2.25, in-tree amdxdna)
```

- No ONNX Runtime, no Python and no Vitis AI EP, at run time or at build time. The NPU program is a file pair, loaded like any asset.
- Since 2026-12-13 the XRT host and the toolchain driver live in `crates/g14d-npu` (shared with face unlock):
  `g14d_npu::xrt::Design::xclbin_insts` + `add_buffer` + `dispatch(to_mask, from_mask, timeout)` run the DTLN design,
  and `g14d_npu::toolchain::Toolchain` (`compile_kernel`, `build_xclbin`) builds it. This branch's own shim
  (`bench/npu/shim`, `src/xrt.rs`) and its `nop` / `nop-paced` / `sanity` commands were removed in the port. The same
  measurements are in `g14d-npu`'s `npu-dispatch` example. Port check: DTLN output, accuracy and timing are unchanged
  (instruction size passed in bytes, as g14d-npu does).

## Measured (Rust, 2026-12-13, Performance profile, AC, NPU power mode `default`)

| Run | p50 | p99 | max | Note |
|---|---|---|---|---|
| Open device + xclbin + hw context + ELF + kernel | — | — | 48–173 ms | once, at start-up |
| No-op dispatch, back to back (10 000) | 58–67 µs | 95–121 µs | 190–304 µs | matches `xrt-smi validate`'s ~52 µs average |
| No-op dispatch, **one every 8 ms** (2 000) | 172–249 µs | 392–789 µs | 1.0–6.2 ms | NPU idles between calls, as in an audio node |
| No-op dispatch, **one every 16 ms** (2 000) | 200–211 µs | 574–685 µs | 4.1–9.9 ms | same |
| Control: fixed CPU work in the same paced loop | 40–57 µs | 56–78 µs | ≤ 251 µs | the host is not what slows down |
| AMD sanity network (53.6 MB weights) | 15.3–16.3 ms | 16.2–18.2 ms | 18.5 ms | output bit-exact 100/100 |

NPU power, firmware estimate from `xrt-smi examine -r platform` (no root needed): 0.000–0.002 W idle, 1.1–2.2 W while
the sanity network runs back to back. RAPL package energy needs root, so whole-system energy has to be measured on
battery (`/sys/class/power_supply/BAT1`), which is still to do.

### What this means for a denoiser

- **Paced dispatch is the real case, and its tail is long.** When the NPU sits idle for 8–16 ms between calls, a call that
  does nothing costs ~0.2 ms typically, ~0.4–0.8 ms at p99, and up to ~10 ms worst case (seen once in 2 000 at 16 ms).
  An NPU denoiser therefore cannot sit synchronously in the PipeWire callback. It has to run on a worker one hop behind
  (+1 hop of latency), with a deadline and a CPU fallback for the late hop, as ROADMAP 1d already says.
- The NPU power mode was `default` for all of this. `xrt-smi configure --pmode performance` (or `turbo`) may cut the
  idle-wake tail; it needs root, so it is the user's step, then re-run `g14d-npu`'s `npu-dispatch` example.
- Compute is not the problem. DTLN is ~1 M parameters, about 1 M multiply-accumulates per 8 ms hop; the NPU does
  ~28–31 INT8 TOPS here. The cost is the dispatch, not the maths. The only reason to use the NPU is CPU time and
  power: the CPU versions cost 1.7 % (DTLN) to 2.5 % (GTCRN) of one core ([mic-benchmark.md](mic-benchmark.md)).
  The NPU has to beat that on battery power to be worth it, and that is the number to measure next.

## Whole DTLN on the NPU (2026-12-13)

Design, one AIE core (`aie/dtln.cc`, ~300 lines of AIE API C++):

- The network is 8 mat-vec layers: LSTM1 (257→128), LSTM2, dense+sigmoid → mask, conv1 (256×512, with the inverse real
  DFT folded in: its input is [mask·Re X | mask·Im X]), LSTM3 (layer-norm γ/β folded in), LSTM4, dense+sigmoid, conv2
  (512×256). Biases are a column against a constant 1. The builder lays out each layer's matrix to match where the kernel
  puts the vector: 1 169 408 bf16 weights (2.3 MB), streamed in 2048-element chunks, 571 per hop.
- The core keeps a cursor (layer, row, column) across chunk calls, accumulates each row in a 64-lane fp32 accumulator,
  and runs a layer's post step (LSTM cell, sigmoid mask, layer norm) when the layer's last row is done. The 8 state
  vectors (h, c × 4) travel in and out with each call, so reset is host-side and the core holds nothing between hops.
- Precision, measured against an f32 Rust reference (which itself matches ONNX Runtime at 124 dB):
  - bf16 weights and bf16 layer inputs alone: 45–50 dB (CPU emulation of the kernel, `dtln::Emu`).
  - The first NPU build reached only 14 dB over 16 s and drifted. The cause was the bf16-output `aie::tanh`/sigmoid: a
    forget gate off by ~1e-3 near 1 changes the LSTM's memory. In AIE2P, `aie::mul` on float vectors also rounds
    through bf16. Fixed with an exact f32 multiply (each operand split into 3 bf16 terms, 6 products) and Eigen's
    rational tanh (the one TensorFlow uses) with a Newton-refined reciprocal: 36–48 dB, no drift.
- Program memory (16 KB) and data memory (64 KB) were both tight: `noinline` activations, `data_size` 13 KB,
  `stack_size` 8 KB.

| Measure (Performance profile, AC, NPU pmode default) | DTLN on NPU | DTLN on ONNX Runtime (CPU) |
|---|---|---|
| Output vs ORT DTLN, 20 s voiced + pink 5 dB | 53.0 dB SNR (48.4 before `conv_even`, [results](../bench/npu/results/2026-12-13-dtln-conv-even.md)) | — |
| DNSMOS SIG / BAK / OVRL / P.808 (same input) | 2.87 / 3.54 / 2.42 / 2.58 | 2.86 / 3.55 / 2.42 / 2.58 |
| Latency, 48 kHz in → out | 32.0 ms | 32.0 ms |
| CPU, whole process, live-paced 10 ms frames (incl. 48↔16 kHz resampling) | **1.2–1.9 %** of one core | 6.5–7.1 % |
| `process()` call per 10 ms frame, p50 / p99 / max | 0.83 / 2.1 / 3.1 ms | 0.69 / 1.4 / 1.9 ms |
| NPU dispatch per 8 ms hop, p50 / p99 / max | ~0.69 / 1.0–1.7 / 2–3.7 ms | — |
| NPU power estimate (`xrt-smi`), while running | 0.41–0.49 W | — |

- The paced CPU numbers are higher than the back-to-back numbers in [mic-benchmark.md](mic-benchmark.md) (DTLN 1.7 %)
  because a mostly idle CPU runs at a low clock. The paced numbers are the ones that apply to a live node.
- XRT's `run.wait()` blocks rather than spins: the NPU engine's whole hop costs ~61 µs of CPU. (A first measurement
  through `/proc/thread-self/schedstat` said otherwise. That counter lags for a running thread, so the bench uses
  `clock_gettime(CLOCK_*_CPUTIME_ID)`.)
- The `process()` call is synchronous here, so its 0.8–3 ms sits in the audio thread. The real node runs the NPU one hop
  behind on a worker (ROADMAP 1d).

## First IRON steps, run from Rust (2026-12-13, superseded)

Built with IRON's Python front end, before the Rust-only build above replaced it (the script was removed).

| Run | p50 | p99 | max | Correctness |
|---|---|---|---|---|
| IRON `matrix_vector` int16 288×288, back to back | 105 µs | 154 µs | 373 µs | 1000/1000 exact vs CPU |
| same, one every 8 ms | 157 µs | 505 µs | 3.9 ms | same |
| DTLN LSTM-1 gates, bf16 512×448, NPU exec, back to back | 132–133 µs | 169–176 µs | 0.75–1.1 ms | h within 0.024 of f32 over 1000 steps |
| DTLN LSTM-1 **whole step** (bf16 pack, sync, exec, sync back, cell update on CPU), one every 8 ms | 178–190 µs | 441–713 µs | 0.86–5.0 ms | same |
| CPU f32 step, naive Rust mat-vec (not vectorized; reference only) | 300 µs | 322–345 µs | ≤ 1.1 ms | — |

- The CPU row is a correctness reference, not a fair speed baseline: ONNX Runtime runs the **whole** DTLN (both stages,
  4 LSTMs) in 168 µs mean on one core ([mic-benchmark.md](mic-benchmark.md)). The NPU will not win on time. The question
  is CPU % and battery power, with the NPU's dispatch tail handled by running one hop behind.
- The design is one core, one GEMV, weights streamed from DDR every call (458 KB). The NPU's own compute is a small part
  of the ~130 µs: a no-op costs ~60 µs, the GEMV adds ~70 µs on one of the 32 cores.
- Accuracy: bf16 gates make the hidden state differ by ≤ 0.024 from f32, with no growth over 1000 steps. Whether that
  is audible is for the full model to show (DNSMOS + listening on its output vs the CPU model).

## Compile route for our model

| Route | What it produces | Fits this machine? | Downloads |
|---|---|---|---|
| **A. mlir-aie / IRON + Peano** (Xilinx, Apache-2.0 WITH LLVM-exception) — **in use** | xclbin + `insts.bin`, run by the Rust shim's IRON path | Yes: upstream has a guide for a non-Ubuntu distro with the in-tree `amdxdna` driver and **Peano only, no Vitis** (`docs/buildHostLinNonUbuntu.md`); there is a `cp314` wheel, and `pyxrt` for Python 3.14 is already installed by Arch `xrt` | `mlir_aie-1.5.0-cp314-cp314-manylinux_2_35_x86_64.whl` 266 MB (release v1.5.0, 2026-12-08) + `llvm_aie` (Peano) nightly wheel ~138 MB, pinned by `utils/peano-requirements.txt` + Python requirements (numpy etc., exact size shown by `uv` before install), all in a user-local `uv` venv |
| B. Ryzen AI SDK (Vitis AI EP) | compiles ONNX on first load into a cache | Poor: Ubuntu 24.04, Python 3.12, XRT 2.26; needs a container ([npu-onnx.md](npu-onnx.md)). GRU is not in AMD's operator table; LSTM BF16 only | `ryzen_ai-1.9.0.tgz` (several GB, AMD login), `ubuntu:24.04` image |

Route A is installed (2026-12-13, with the user's yes): the wheels
`mlir_aie-1.5.0-cp314` (266 MB) and `llvm-aie 22.0.0.2026120415+f09f544d` (148 MB, mlir-aie's pin). **Only their native
parts are used:** `mlir_aie/bin/aiecc`, `mlir_aie/include` (AIE API headers) and `llvm-aie/bin/clang++`. The build
finds them through `g14d_npu::toolchain` (`$G14D_NPU_TOOLCHAIN`, default `~/.local/share/g14d/npu/mlir-aie-venv`, shared
with face). IRON's Python front end is not used. The first copy, `~/.local/share/g14d/iron` (IRON venv + example
sources, ~1.5 GB), is no longer used by anything; deleting it is the user's call. Nothing is installed system-wide.

Route A means writing the model as AIE kernels by hand: there is no automatic ONNX import. That is what
`aie/dtln.cc` + `aie/dtln.mlir` + `src/dtln.rs` (weight packing) are. Plan:

1. ☑ Compile → Rust-runtime loop (IRON `matrix_vector`, then a DTLN LSTM step).
2. ☑ The whole DTLN in one xclbin, one dispatch per hop, built and run from Rust without Python. Output equal to the
   CPU model (48 dB, same DNSMOS), CPU 1.2–1.9 % vs 6.5–7.1 % of a core.
3. ☐ Battery power: whole-system discharge rate on battery with `dtln-npu` vs `dtln` vs `rnnoise` live-paced.
4. ☐ Faster NPU side: weights resident in memory tiles, rows spread over several cores (the hop is ~0.7 ms on one core).
5. ☐ The g14d node: NPU one hop behind on a worker, deadline, CPU fallback (`dtln-rs`, or RNNoise).
6. ☐ `xrt-smi configure --pmode performance` (root, the user's step) and re-measure the paced tail.

## Reproduce

Dispatch latency and AMD's sanity net: `crates/g14d-npu` example `npu-dispatch` (see its docs).

Whole DTLN (needs `bench/mic/fetch-models.sh` for the ONNX files and the shared toolchain of `g14d-npu`):

```sh
cd bench/npu && cargo build --release --offline
target/release/g14d-bench-npu build-dtln        # -> data/dtln/{dtln.xclbin,dtln_insts.bin,dtln_w.bf16}
target/release/g14d-bench-npu dtln 2000         # NPU vs Rust f32 reference + bf16 emulation, per second
target/release/g14d-bench-npu dtln-pace 1250    # NPU engine alone, one hop every 8 ms, process CPU
cd ../mic && cargo build --release --offline
ORT_DYLIB_PATH=/path/to/libonnxruntime.so ./target/release/g14d-bench-mic dtln-cmp
ORT_DYLIB_PATH=/path/to/libonnxruntime.so ./target/release/g14d-bench-mic pace --engines dtln,dtln-npu
```

Needs `ulimit -l` unlimited (the `realtime` group, see [baseline.md](baseline.md#npu)). The artifacts are AMD's and are not
committed (`bench/**/data/` is git-ignored).
