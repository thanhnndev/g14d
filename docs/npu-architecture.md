# NPU architecture (shared by mic and face)

Decided 2026-12-13 at the user's request: mic noise suppression (Phase 1) and face unlock (Phase 7) use **one** NPU
stack. Before this, the two research branches had grown separate XRT hosts (`bench/npu/shim/xrt_shim.cpp` on the mic
branch, `bench/npu-xrt/aiert.cpp` on the face branch), separate design toolchains (IRON Python vs Rust-emitted MLIR),
and two identical 1.5 GB toolchain installs. This note is the contract both follow.

## Rules

1. **Native, Rust, no Python.** Designs are MLIR text emitted from Rust, kernels are C++ compiled by Peano `clang++`,
   designs are compiled by the native `aiecc`. No IRON Python, no Ryzen AI SDK, no containers
   (the user's rules: Rust only, native only).
2. **One host.** Every NPU dispatch in g14d goes through `g14d_npu::xrt`. No crate or bench carries its own XRT shim.
3. **One toolchain location.** `$G14D_NPU_TOOLCHAIN`, else `~/.local/share/g14d/npu/mlir-aie-venv` (mlir-aie 1.5.0,
   llvm-aie 22). Build-time only, never shipped. Found and driven by `g14d_npu::toolchain`.
4. **Generic in `g14d-npu`, model-specific in the consumer.** Layer plans, weight layouts, quantisation and the CPU
   reference of a model stay in its crate (`g14d-face`, the mic engine). A kernel or MLIR helper used by both moves
   into `g14d-npu`.
5. **NPU is the target, CPU is the baseline and the fallback.** Every NPU path keeps a bit-exact (int8) or
   bounded-error (bf16) Rust reference, used both to test and to fall back.

## Layers

| Layer | Where | What |
|---|---|---|
| XRT shim | `crates/g14d-npu/shim/xrt_shim.cpp` | the only C++ in g14d: C ABI over the XRT C++ API (XRT has no C API for hw_context / elf / ext::kernel) |
| Host | `g14d_npu::xrt` (feature `xrt`) | `Npu`, `Bo`, `Run`, and `Design`, which knows the three packagings: xclbin + insts (mlir-aie), full ELF (mlir-aie, many stages in one dispatch), xclbin + control ELF (XRT recipe, AMD's validate) |
| MLIR emit | `g14d_npu::mlir` | shim BD helpers (`contiguous`, `bd`), `Chain` (one `aie.device` per stage + an entry sequence → one full ELF, one dispatch) |
| Toolchain | `g14d_npu::toolchain` | `Toolchain::discover`, `compile_kernel`, `build_xclbin`, `build_full_elf` |
| Kernels | `crates/g14d-npu/kernels/` | shared AIE2P kernels (to fill: int8 pointwise / depthwise conv from face, bf16 GEMV + sigmoid / tanh from mic) |
| Consumers | `g14d-face` (SFace, YuNet), mic engine (DTLN) | model plan → MLIR via `mlir`, build via `toolchain`, run via `xrt::Design` |
| Runtime worker | to add to `g14d-npu` | one thread owns a `Design`; requests with a deadline; on miss or error the caller uses the CPU reference (mic runs one hop late; face falls back to CPU) |

Lessons from the research branches are built into the host so no consumer can forget them: every buffer is zeroed
and synced to the device at allocation (dirty host cache lines otherwise overwrite NPU output on the first run), runs
and buffers drop before the device, and a `Run` is set up once and reused per dispatch. The instruction-stream size
is passed in bytes, as mlir-aie 1.5.0's own runtime does; the face branch saw words run only a quarter of the stream,
while for conv1x1 bytes and words were both bit-exact here (2026-12-13), so the failure depends on the design.

## Things both sides learned (keep them)

- **CPU cost:** XRT `run.wait()` blocks, it does not spin (mic: ~61 µs of CPU per hop in total). Measure CPU time with
  `clock_gettime(CLOCK_THREAD_CPUTIME_ID / CLOCK_PROCESS_CPUTIME_ID)`, not `/proc/thread-self/schedstat` (lags for a
  running thread; gave a false 6.7 %).
- **AIE2P precision:** `aie::mul` on float vectors rounds through bf16, and `aie::tanh` returns bf16 (identity for
  |x| ≤ 0.5). The mic LSTM needed an exact f32 multiply (3×bf16 split, 6 MACs) and a rational tanh with a Newton
  reciprocal. Int8 conv kernels round half-up (`(sum + 2^(s-1)) >> s`), checked bit-exact.
- **bf16 rounding (mic, 2026-12-13):** the core's default f32→bf16 conversion is not round-to-nearest-even. Every bf16
  kernel sets `aie::set_rounding(aie::rounding_mode::conv_even)`: the streamed GRU cell went from 5e-3 to 3.6e-7 error
  vs its reference with it. `dtln.cc` predates this and does not set it (a likely part of its 48 dB gap). Int8 kernels
  are checked bit-exact against a half-up reference, so their rounding is pinned by test.
- **aiecc flags for chained designs (face, 2026-12-13):** `--expand-load-pdis --reconfig-teardown` kept SFace bit-exact
  and cut it from 6.96 to 4.67 ms; `ops::build` uses them by default (`Toolchain::build_full_elf_with`).
- **Core memory:** large cores need `stack_size` / data size attributes or aiecc refuses them (`mlir::core_attrs`).
- **Mic result (mic branch, 2026-12-13):** whole DTLN in one dispatch per hop, built from Rust with Peano + aiecc, output
  equal to ONNX Runtime within 48.4 dB SNR, same DNSMOS; live-paced CPU 1.2–1.9 % vs 6.5–7.1 % for ONNX Runtime on CPU.

## Verified on this machine (2026-12-13)

`cargo run --release -p g14d-npu --features xrt --example npu-dispatch -- …`, default power mode, XRT 2.25 + rebuilt
plugin:

| Path | Test | Result |
|---|---|---|
| xclbin + control ELF | AMD `nop.elf` back to back, 10 000 runs | p50 56.1 µs, p99 80.8 µs, p99.9 149 µs, max 547 µs; open 50 ms |
| xclbin + control ELF | `nop.elf` once per 8 ms (audio hop), 2000 runs | p50 119 µs, p99 540 µs, p99.9 915 µs, max 1.26 ms |
| xclbin + insts | int8 1×1 conv 32×32 64→64 (face's design), built by `toolchain` in 4.8 s, 3 × 1000 runs | **bit-exact** (65 536 values, every run; kernel rounds half-up); p50 103–105 µs, p99 135–167 µs (input in + output back synced each run) |
| full ELF | — | not exercised by this crate yet; the face branch's 27-layer SFace uses it and moves onto `Design::full_elf` when it rebases |

The paced numbers (NPU idle between hops) are about twice the back-to-back ones: the device clocks down between
dispatches. `sudo xrt-smi configure --pmode performance` may remove that; untested (needs sudo, the user's call).

## Open questions (shared)

- **Two processes, one NPU.** Face runs in a root system service, mic in the user's daemon; both hold a hardware
  context at the same time. Strix has 8 columns; each design must declare how many it uses (SFace stages are
  `npu2_1col`). Measure: both contexts open, mic latency while a face unlock runs.
- Keep weights resident on the NPU (memtiles / core memory) instead of re-reading them from DDR every dispatch; matters
  for DTLN (per 8 ms hop), less for face (once per unlock).
- Power: NPU estimated power from `xrt-smi examine -r platform` per workload, on battery.

## Migration (who does what)

- **Shared op library `g14d_npu::ops`** (decided by the user 2026-12-13, "Thư viện op dùng chung", when mic moved to
  DPDFNet2): reusable NPU ops (bf16 matmul / matvec, GRU cell + BiGRU, depthwise / pointwise conv, LayerNorm, exact
  sigmoid / tanh) plus the Rust layer that places ops on cores and emits the MLIR, instead of hand-porting each model.
  Built by the mic session on its branch as **new files only** under `crates/g14d-npu/src/ops/` and
  `crates/g14d-npu/kernels/`; the existing `xrt` / `mlir` / `toolchain` API is not changed from there. The op and
  placement interface must not be bf16-only: face's int8 conv generator (`g14d-face`) folds into it later, so the
  face session reviews the interface before it settles. Changes to the rest of the crate still go through the
  coordinating session.
- **Two execution modes inside `ops`, one stack** (decided 2026-12-13): `ops::worker` (mic) keeps tensors in a core
  arena and streams weights per dispatch: right for small streaming state (DPDFNet2). Large activations (SFace up to
  112×112×64 int8 ≈ 800 KB) cannot live on a core, so the face session adds `ops::chain`: tensors in DDR, one device per
  layer chained with `mlir::Chain`, row tiles streamed past core-resident weights. It is named by execution mode, not
  dtype: int8 ops live there first, a large bf16 op may use it later. Shared by both modes, not copied: the host
  (`xrt::Design`), the toolchain, `mlir` helpers, `kernels/`, the cache-key scheme (FNV-1a over MLIR + kernel sources)
  and cache root (`$XDG_DATA_HOME/g14d/npu/designs`, built by the feature's `*-setup` binary at install time, load-only at
  run time), and a CPU reference per op used as the runtime fallback. Chained builds use
  `--expand-load-pdis --reconfig-teardown`. Each dispatch stays short (≤ 3 ms target) because the mic interleaves
  ~6.1 ms of NPU per 10 ms hop during calls. Folding `chain` into `worker` as a tiled-DDR mode is possible later, with
  both sessions reviewing; not now.
- Coordinating session (`claude/npu-bringup-de23f3`): owns `crates/g14d-npu` (this crate, the shim, `mlir`,
  `toolchain`, the future worker). Changes to it go through that branch, or are proposed to it, so the two consumers
  never edit it at the same time.
- Face branch: delete `bench/npu-xrt/{shim.cpp,aiert.cpp}` and the raw `extern "C"` hosts; `g14d-face` depends on
  `g14d-npu` (feature `xrt`) and uses `Design::full_elf`, `mlir::{contiguous, bd, Chain}`, `Toolchain`; move
  `pw.cc` / `dw.cc` to `crates/g14d-npu/kernels/`.
- Mic branch: delete `bench/npu/shim/xrt_shim.cpp` and `bench/npu/src/xrt.rs`; port `bench/npu/iron/lstm_gates.py`
  to Rust MLIR emission on `g14d_npu::mlir`; move the bf16 GEMV / activation kernels to `crates/g14d-npu/kernels/`;
  build with `Toolchain`, no IRON.
- Toolchain duplicate: `~/.local/share/g14d/iron` (1.5 GB, same mlir-aie 1.5.0 + llvm-aie as the shared location) is
  no longer needed once the mic port is done. Deleting it is the user's decision.
