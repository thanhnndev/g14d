# Rust on the NPU: what runs today and the route to a denoiser

Status 2026-12-13. **Rust drives the XDNA2 NPU on this machine, including kernels we compile ourselves.**

- With AMD's prebuilt artifacts (no download): a no-op dispatch and a real 53.6 MB network (AMD's Strix "sanity" net)
  run from Rust; the network's output matches AMD's reference bit-exact in 100 of 100 runs.
- With our own builds (mlir-aie / IRON + Peano, downloaded with the user's yes): IRON's `matrix_vector` runs from Rust,
  exact against the CPU in 1000/1000 runs; and **one step of DTLN's first LSTM** (gate mat-vec 512×448 in bf16 on the NPU,
  real weights from `model_1.onnx`, cell update on the CPU) runs from Rust for 1000 consecutive steps, staying within
  0.024 of an all-f32 CPU reference (mean error 0.00067, |h| ≤ 1) with no drift.
- Not yet: the whole DTLN on the NPU in one dispatch, and power on battery. Next steps are at the end.

Raw numbers: [2026-12-13-rust-xrt-dispatch.md](../bench/npu/results/2026-12-13-rust-xrt-dispatch.md),
[2026-12-13-iron-mv-lstm.md](../bench/npu/results/2026-12-13-iron-mv-lstm.md).

## Architecture

```
offline (build time)                         runtime (g14d, Rust)
model ──compiler──► xclbin + control code ──► XRT C++ API ◄── 150-line C ABI shim ◄── Rust
                    (ELF or insts.bin)        libxrt_coreutil (Arch `xrt` 2.25)
                                              + rebuilt xrt-plugin-amdxdna → in-tree amdxdna
```

- No ONNX Runtime, no Python and no Vitis AI EP at run time. The NPU program is a file pair, loaded like any asset.
- `bench/npu/shim/xrt_shim.cpp` wraps the public XRT API in the same order as XRT's own recipe runner
  (`core/common/runner/runner.cpp`): `xrt::device` → `register_xclbin` → `xrt::hw_context` → `xrt::elf` → `xrt::module`
  → `xrt::ext::kernel("DPU")` → `xrt::run` with `xrt::ext::bo` arguments, opcode 3 in arg 0.
- The IRON / mlir-aie flow (xclbin + `MLIR_AIE` kernel + instruction buffer in arg 1, its length in words in arg 2,
  buffers bound to the kernel's `group_id`s) is in the shim too (`Npu::open_xclbin`, `bo_group`, `Iron` in `main.rs`),
  and it is tested by the `mv` and `lstm` runs below.
- A Rust crate for XRT does not exist in the cargo cache; the shim is small enough that none is needed.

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
  idle-wake tail; it needs root, so it is the user's step, then re-run `nop-paced`.
- Compute is not the problem. DTLN is ~1 M parameters, about 1 M multiply-accumulates per 8 ms hop; the NPU does
  ~28–31 INT8 TOPS here. The cost is the dispatch, not the maths. The only reason to use the NPU is CPU time and
  power: the CPU versions cost 1.7 % (DTLN) to 2.5 % (GTCRN) of one core ([mic-benchmark.md](mic-benchmark.md)).
  The NPU has to beat that on battery power to be worth it, and that is the number to measure next.

## Own kernels compiled with IRON, run from Rust (2026-12-13)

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

Route A is installed (2026-12-13, with the user's yes) in a user-local venv, `~/.local/share/g14d/iron/venv`:
`mlir_aie-1.5.0-cp314` (266 MB), `llvm-aie 22.0.0.2026120415+f09f544d` (148 MB, the pin in mlir-aie's
`utils/peano-requirements.txt`), `numpy` 2.5.5, `ml_dtypes`, `cloudpickle`; `--system-site-packages` picks up Arch's
`pyxrt`. Example sources: sparse clone of `Xilinx/mlir-aie` tag `v1.5.0` in `~/.local/share/g14d/iron/src`. Nothing
installed system-wide. IRON ships ready kernels for `mv` (int16 and bf16), `sigmoid`, `tanh`, `mul`, `add`, `layer_norm`,
`axpy`, which covers DTLN.

Route A means writing the model as AIE kernels by hand: no automatic ONNX import. DTLN is the right first target because
every op in it is simple (LSTM = matrix-vector + sigmoid/tanh, 1×1 Conv1d = matrix-vector, a layer norm). Plan:

1. ☑ IRON `matrix_vector` for `npu2`, run from Rust: the compile → Rust-runtime loop works.
2. ◐ One DTLN LSTM step: gate mat-vec on the NPU ☑; the sigmoid/tanh/cell update on the NPU too, so the state stays
   there ☐.
3. ☐ The whole DTLN (two stages, 4 LSTMs, FFT/iFFT staying on the CPU) in one xclbin: one dispatch per 8 ms hop, weights
   resident in memory tiles instead of streamed, spread over several cores. Then the real comparison with the CPU
   version: output quality (DNSMOS vs the CPU model), latency p50/p99/max, CPU %, battery power draw.
4. ☐ `xrt-smi configure --pmode performance` (root, the user's step) and re-measure the paced tail.

## Reproduce

```sh
mkdir -p bench/npu/data/strx && cd bench/npu/data/strx && ar x ~/.local/share/xrt/2.25.0/amdxdna/bins/xrt_smi_strx.a
cd bench/npu && cargo build --release --offline
target/release/g14d-bench-npu nop 10000
target/release/g14d-bench-npu nop-paced 2000 8000
target/release/g14d-bench-npu sanity 100
```

IRON builds (needs the venv above and `bench/mic/fetch-models.sh` for DTLN):

```sh
source ~/.local/share/g14d/iron/venv/bin/activate
cd bench/npu/iron
python ~/.local/share/g14d/iron/src/programming_examples/basic/matrix_multiplication/matrix_vector/matrix_vector.py \
  --dev npu2 --xclbin-path ../data/iron/mv_288.xclbin --insts-path ../data/iron/mv_288_insts.bin
python lstm_gates.py export ../../mic/data/models/dtln/model_1.onnx ../data/iron
python lstm_gates.py compile ../data/iron
python lstm_gates.py check ../data/iron
cd .. && target/release/g14d-bench-npu mv 1000 && target/release/g14d-bench-npu lstm 1000 8000
```

Needs `ulimit -l` unlimited (the `realtime` group, see [baseline.md](baseline.md#npu)). The artifacts are AMD's and are not
committed (`bench/**/data/` is git-ignored).
