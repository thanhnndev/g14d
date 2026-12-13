# ONNX on the NPU: what is missing and the plan

> **Superseded 2026-12-13.** The NPU now runs natively through mlir-aie (Peano + aiecc) and XRT from Rust, without the
> Ryzen AI SDK or a container. See [npu-architecture.md](npu-architecture.md). Kept for the record of what was checked.

Status 2026-12-12: the NPU runs AMD's own test kernels (`xrt-smi validate` passes). ONNX is **blocked on downloads
the user has not approved yet** (Ryzen AI SDK, newer `ort`; no container: native only, decided 2026-12-13).

## What works

- Kernel: in-tree `amdxdna` 0.10.0, `/dev/accel/accel0`, firmware `amdnpu/17f0_10/npu_7.sbin` (reported as 1.1.2.64).
- Userspace: repo `xrt 1:2.25.0-2.1` + local rebuild `xrt-plugin-amdxdna 1:2.25.0-100`.
- `xrt-smi examine` sees `NPU Strix`, `aie2p`, `6x8`. See [baseline.md](baseline.md#npu).

## What is missing for "ONNX model on the NPU from Rust"

| Piece | On this machine | Where it comes from |
|---|---|---|
| `ort` crate (Rust binding) | `ort-2.0.0-rc.9` / `ort-sys-2.0.0-rc.9` already in `~/.cargo/registry/cache` (from another project) | crates.io. rc.9 predates the multi-version API; a newer rc may be needed for the `vitis` EP feature with `load-dynamic` |
| `libonnxruntime.so` **with the Vitis AI EP** | none. Arch `extra/onnxruntime-{cpu,cuda,rocm}` 1.29 have no Vitis AI EP; `/opt/microsoft/msedge/libonnxruntime.so` is Edge's private copy | Only AMD's Ryzen AI SDK. Its install puts the runtime in `${RYZEN_AI_INSTALLATION_PATH}/onnxruntime/lib/` |
| NPU compiler / runtime behind the EP | none | Same SDK |
| XRT matching the SDK | XRT **2.25** (repo) | Ryzen AI 1.9 is built against XRT **2.26.89** (`RAI_1.9_Linux_NPU_XRT.zip`: `xrt_202620.2.26.89_24.04-amd64-{base,base-dev,npu}.deb` + `xrt_plugin.2.26.260102.59.release_24.04-amd64-amdxdna.deb`) |
| Python | 3.14 | The SDK installer and quicktest want Python **3.12** |
| A trivial model | none | Can be generated locally (identity / 1-conv ONNX), but the SDK flow quantizes/compiles CNNs; an INT8 or BF16 1-conv model is the smallest meaningful test |

Source for the SDK facts: AMD Ryzen AI 1.9.0 Linux installation page
(<https://ryzenai.docs.amd.com/en/latest/linux.html>): Ubuntu 24.04 only, kernel ≥ 6.10, Python 3.12, NPU-only flow on
Linux (CNN INT8/BF16, BERT-class BF16, LLMs). The page does not state sizes or whether login is needed; in previous
releases the installer download sat behind an AMD account and a licence click-through, which the user has to do.

Main risk of the native route: the SDK's EP is built against XRT 2.26 and Ubuntu's Boost 1.74
(`libboost-filesystem1.74.0`), while Arch has XRT 2.25 and Boost 1.92. That is exactly the "Arch packaging can't do it"
case the ROADMAP's distrobox fallback is meant to separate out.

## Plan (each step needs a yes before anything is fetched)

1. ☑ **`xrt-smi validate` archive** — done 2026-12-12 (`Xilinx/VTD` `a51edafd80`, 64 MB). All tests pass; warm no-op
   round trip ~52 µs average, INT8 GEMM ~28–31 TOPS. See [baseline.md](baseline.md#npu). This shows the NPU executes
   work on Arch's XRT 2.25 + the rebuilt plugin, so a failure later in the SDK route is a library problem, not the NPU.
2. **Ryzen AI SDK 1.9.0** (`ryzen_ai-1.9.0.tgz`, from the AMD Ryzen AI Software installer page; user downloads it
   because of the account/licence step). Size not published; earlier releases were several GB. Unpack under a scratch
   path, do not run its installer on the host: first list the shared libraries and their `NEEDED` entries to see whether
   the EP can load against Arch's XRT 2.25 / Boost 1.92.
3. ~~Container fallback~~ — **dropped 2026-12-13 by the user: native only, no container** (see
   [face-unlock.md](face-unlock.md#how-a-rust-program-can-run-a-cnn-on-the-xdna2-npu-survey-2026-12-13): if the SDK
   does not load on Arch, the open mlir-aie / IRON route is used instead). Original idea, kept for the record: **Ubuntu 24.04 container** (`docker.io/ubuntu:24.04`,
   ~30 MB compressed; Docker is already installed and the user is in the `docker` group; distrobox is not installed)
   with `/dev/accel/accel0` passed through, AMD's XRT 2.26 debs from `RAI_1.9_Linux_NPU_XRT.zip` (userspace only — the
   kernel driver stays the host's in-tree `amdxdna`), and the SDK. Run AMD's `quicktest.py` first (expected output
   contains `Actually running on NPU 1` and `Test Finished`), then the Rust test.
4. **Rust test** (`bench/npu-dispatch` or similar, not in the shipping crates): `ort` with `load-dynamic` + `vitis`,
   `ORT_DYLIB_PATH` pointing at the SDK's `libonnxruntime.so`. Two models: empty (identity on a 1×256 f32) and tiny
   (1-conv INT8). 10 000 runs after warm-up, report p50/p99/max dispatch latency, plus the EP's report of how many ops
   ran on the NPU vs CPU. `ort` crate version to be confirmed against the SDK's ONNX Runtime version before fetching.

## Questions for the user

- Will you download `ryzen_ai-1.9.0.tgz` (and `RAI_1.9_Linux_NPU_XRT.zip`) from AMD's site, and where should they go?
- OK to fetch a newer `ort` / `ort-sys` from crates.io if rc.9 lacks what is needed?
