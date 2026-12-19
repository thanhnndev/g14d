# Face unlock with the IR camera (Phase 7 research)

Status 2026-12-12: research only, no code; benchmark models downloaded (section 5). Hardware checked on the machine; models, Howdy and prior
art from their published docs and source (links below). **No model is chosen yet**: the shortlist in section 3 has to
be benchmarked on this camera first (false accept / false reject, latency p50/p99), and that needs the downloads in
section 5.

Decided with the user (see [ROADMAP Phase 7](../ROADMAP.md)): face only, everywhere (greeter, lock screen, sudo,
polkit); one user, one enrolled face; the password stays only as the emergency fallback. Face unlock is a convenience,
not a stronger factor than the password: Howdy's README says the same of itself ("in no way as secure as a password"),
and an IR photo has fooled Windows Hello when its enhanced anti-spoofing was off
([Tom's Hardware](https://www.tomshardware.com/news/windows-hello-face-authentication-spoofed,36164.html),
[CyberArk](https://www.cyberark.com/resources/threat-research/bypassing-windows-hello-without-masks-or-plastic-surgery)).

## 1. Hardware findings (7a)

Full numbers in [baseline.md → Cameras](baseline.md#cameras). Short version:

- IR camera `/dev/video2`: `GREY` 640×400, **15 fps fixed**, no exposure / gain / emitter control exposed to V4L2.
- **The emitter works out of the box.** Plain streaming gives alternating frames: lit (mean grey ~73 once settled)
  and dark (mean 0.0, max ≤ 4 indoors). This is the Windows Hello "alternating illuminated / non-illuminated frames"
  mode ([Microsoft bring-up guide](https://learn.microsoft.com/en-us/windows-hardware/drivers/stream/windows-hello-camera-driver-bring-up-guide):
  15 fps lit + 15 fps ambient, or background-subtracted). `linux-enable-ir-emitter` is not needed; it exists for
  cameras whose emitter is off by default and brute-forces extension-unit controls until the image gets brighter
  ([EmixamPP/linux-enable-ir-emitter](https://github.com/EmixamPP/linux-enable-ir-emitter)). Nothing is written to any
  extension unit by g14d.
- The IR function carries the Microsoft camera extension unit (MSXU, GUID `{0F3F95DC-2632-4C4E-92C9-A04782F43BC8}`)
  with selector 6 = face authentication and selector 9 = metadata
  ([UVC 1.5 extensions](https://learn.microsoft.com/en-us/windows-hardware/drivers/stream/uvc-extensions-1-5)).
  Read-only GET_CUR of selector 6 returns `01 03 01 …`; read as `bNumEntries = 1`, streaming interface `3` (the IR
  streaming interface), flags `0x01` = D0 "general purpose". That reading is ours (Microsoft publishes the layout only
  as an image): the camera alternates frames even in that mode. No per-frame illumination flag arrives on
  `/dev/video3`, so lit vs dark is decided by brightness.
- Auto exposure settles in ~0.8 s (6 lit frames); earlier lit frames are usable but darker. Open → first 2 frames:
  ~260 ms warm, 365 ms cold. Effective **7.5 lit frames/s**.
- Open, need the user at the machine: does the webcam LED light for the IR stream; sunlight / full dark / glasses.

Consequences for the design:

1. Every recognition frame comes with a matching dark frame 67 ms later. `lit − dark` removes sunlight and is a cheap
   first liveness cue (a phone or monitor shows nothing under 850/940 nm; a printed photo reflects the emitter but
   flat). It is **not** a proven anti-spoof: the Rust project visage reports that its passive liveness check let a
   photo on a phone through ([sovren-software/visage](https://github.com/sovren-software/visage)). Spoof tests are
   part of the benchmark.
2. Latency floor before any model: ~0.26 s to the first frames, ~0.13 s between lit frames.
3. 640×400 single-channel: detectors / embedders trained on RGB take the grey plane replicated into 3 channels.

## 2. Models

None of the models below lists IR / NIR images in its training data. Same-camera enrol-and-verify (IR vs IR) is easier
than the published NIR-vs-visible benchmarks, and RGB-trained networks do transfer to NIR reasonably
([Lezama et al. 2016](https://arxiv.org/abs/1611.06638v1); LightCNN ~96.8 % rank-1 on CASIA NIR-VIS 2.0 with no NIR
adaptation, [LAMP-HQ paper](https://arxiv.org/pdf/1912.07809)), but thresholds must be measured on this camera, not
taken from papers. Howdy itself runs an RGB-trained dlib model on IR frames; users report having to loosen the
threshold ([howdy#608](https://github.com/boltgolt/howdy/issues/608)).

"NC" = weights for non-commercial research only. g14d is MIT and public: g14d must not ship NC weights, and should
not make them the default download either. Sizes are the published file sizes (Hugging Face API, 2026-12-12) where
known.

### Detection

| Model | Code licence | Weights licence | ONNX | Size / params | Accuracy (WIDER FACE easy/med/hard) | CPU latency (published) | Landmarks | Notes |
|---|---|---|---|---|---|---|---|---|
| **YuNet** (OpenCV Zoo) | BSD-3 ([train repo](https://github.com/ShiqiYu/libfacedetection.train)) | **MIT** ([zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), LICENSE file) | official: `face_detection_yunet_2026may.onnx` (dynamic H×W, 229 738 B), `_2023mar.onnx` (fixed, 232 589 B), `_2023mar_int8.onnx` (100 416 B) | 75 856 params | 0.884 / 0.866 / 0.750 (zoo table) | ~1.6 ms at 320×320 on i7-12700K ([paper](https://link.springer.com/10.1007/s11633-023-1423-y)) | 5 points | official INT8 loses ~nothing; plain CNN, NPU-friendly |
| SCRFD 500M / 2.5G / 10G (InsightFace) | MIT | **NC** ([README](https://github.com/deepinsight/insightface/blob/master/README.md)) | via `scrfd2onnx.py` or inside the `buffalo_*` packs | 0.57 / 0.67 / 3.86 M params | 90.6/88.1/68.5 … 95.2/93.9/83.1 | 3.6–4.9 ms at VGA (hardware not stated) ([scrfd](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)) | 5 (KPS) | best accuracy, NC |
| RetinaFace mnet0.25 ([biubug6](https://github.com/biubug6/Pytorch_Retinaface)) | MIT | not stated | `.pth` + export script | — | hard 0.74–0.81 | not stated | 5 | weights licence unclear |
| Ultra-Light 1MB ([Linzaer](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB)) | MIT | not stated | export scripts | ~1 MB | 0.855/0.822/0.579 (640) | RPi4 INT8 9.5 ms | **none** | needs a separate aligner |
| BlazeFace short ([MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector)) | Apache-2.0 | Apache-2.0 | **tflite only** (229.7 KB) | — | not given | 2.9 ms Pixel 6 | 6 | 128×128 selfie range; needs tflite→ONNX |
| dlib HOG / mmod (Howdy) | BSL-1.0 | CC0 ([dlib-models](https://github.com/davisking/dlib-models)) | **no** (dlib `.dat`) | — | — | mmod is "meant for a GPU" (Howdy config) | via shape predictor | not usable from `ort` |

### Embedding (recognition)

| Model | Code licence | Weights licence | ONNX | Size | Accuracy | Notes |
|---|---|---|---|---|---|---|
| **SFace** (OpenCV Zoo; the zoo says MobileFaceNet, the file is a MobileNetV1-style net, see "What the two models are made of") | Apache-2.0 | **Apache-2.0** ([zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), LICENSE file) | official: `face_recognition_sface_2021dec.onnx` (38 696 353 B), `_int8.onnx` (9 896 933 B) | 112×112 in, 128-d out | 0.9940 fp32 / 0.9932 INT8 (zoo) | the only clearly permissive embedder with official ONNX + INT8 |
| ArcFace w600k_mbf (`buffalo_s`) | MIT | **NC** | in pack (159 MB pack, ~13 MB model) ([model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo)) | MobileFaceNet | LFW 99.70, IJB-C 95.02 | NC |
| ArcFace w600k_r50 (`buffalo_l`) | MIT | **NC**; since 2025-11 needs separate licensing per README | pack 326 MB | IResNet-50 | LFW 99.83, IJB-C 97.25 | NC, strongest |
| EdgeFace ([IDIAP](https://github.com/otroshi/edgeface)) | BSD-3 | **NC** (CC BY-NC-SA per [HF card](https://huggingface.co/Idiap/EdgeFace-XXS)) | `.pt` only | 1.2–18 M params | LFW 99.57–99.83 | NC |
| AdaFace ([mk-minchul](https://github.com/mk-minchul/AdaFace)) | MIT | **NC** | `.ckpt` only | R18–R100 | IJB-C 96.98 (R50) | NC |
| MobileFaceNet ([foamliu](https://github.com/foamliu/MobileFaceNet)), GhostFaceNets ([HamadYA](https://github.com/HamadYA/GhostFaceNets)) | Apache-2.0 / MIT | not stated; trained on MS1M / InsightFace data (NC) | no / Keras | ~4 MB | LFW 99.48 / 99.73 | provenance unclear |
| FaceNet VGGFace2 ([timesler](https://github.com/timesler/facenet-pytorch)) | MIT | not stated (VGGFace2 terms) | `.pt` (107 MB) | 512-d | LFW 99.65 | unclear |
| dlib ResNet v1 (Howdy) | BSL-1.0 | CC0 | **no** | 150×150 in, 128-d | LFW 99.38 | Howdy's model; would need porting |

Alignment: YuNet / SCRFD-KPS / RetinaFace output the 5 landmarks needed for a similarity transform to 112×112, so no
separate landmark model (dlib's 5-point predictor is CC0 but dlib-only).

### Liveness / anti-spoofing

| Option | Licence | IR? | Notes |
|---|---|---|---|
| lit − dark frame difference + reflectance statistics (own code) | ours | yes, native | screens are dark in NIR (Microsoft: photos/LCDs "don't show up in IR"); a print reflects. Must be measured with a real print and phone |
| multi-frame cues (small head motion, blink, eye glints of the emitter) | ours | yes | costs frames → latency |
| Silent-Face-Anti-Spoofing / MiniFASNet ([minivision](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)) | Apache-2.0 (weights licence not separately stated) | **no**, RGB 80×80 | ~0.4 M params; RGB-trained, unlikely to transfer to IR |
| CDCN ([ZitongYu](https://github.com/ZitongYu/CDCN)) | research only | no | NC |
| CASIA-SURF (RGB/depth/IR dataset) | signed agreement | yes | for training our own; out of scope now |

Built 2026-12-15, not yet a gate: `src/liveness.rs` computes, per lit/dark pair and face box, the lit − dark
difference, contrast, the band around the face, texture (gradient), nose / cheek brightness (3D falloff of the
emitter), the corneal glint of the emitter, and saturation. Cost on the CPU: **0.16 ms per pair** (release, 200×240
box; about 2.5 ms over a 2.5 s attempt at 7.5 pairs/s). `examples/face-liveness` logs them per attempt (genuine and
attacks) so the pass criterion can be set from numbers; the measurement with the user is still to do (≥ 30 genuine
attempts in light, dark, with glasses; phone, screen and printed photo).

### Expected CPU latency on this machine

Not measured yet. Published numbers (YuNet ~1.6 ms at 320×320 on a desktop i7; SFace is 574 MMAC) suggest detection + embedding of one frame well under 20 ms on the Ryzen AI 9 HX 370, i.e. small next to the
133 ms between lit frames. visage (SCRFD + ArcFace) reports a **median verify time of 2 273 ms** end to end, which says
the budget is dominated by camera start, exposure settling and how many frames are required, not by the models. To be
measured (section 3).

### NPU (target)

Decided with the user 2026-12-13: **face unlock has to run on the NPU.** CPU is the first benchmark baseline and the
fallback when the NPU stack is missing or broken, not the end state. ONNX on the NPU is still blocked on the Ryzen AI
SDK ([npu-onnx.md](npu-onnx.md)), so the work is split so that nothing has to be redone when it unblocks:

- **Models.** Both shortlisted models are small plain CNNs (conv / BN / PReLU / pooling), the class the Vitis AI EP
  compiles for XDNA2 (INT8 or BF16 CNNs). Use **static input shapes** for the NPU: one fixed size per model (YuNet at a
  320-wide downscale, SFace at 112×112, batch 1). The design fixes the shape, so YuNet `2026may` (dynamic H×W in the
  ONNX) works as well as `2023mar`; they have the same 53 conv weights, bit for bit (checked 2026-12-13).
- **Quantisation.** The zoo's `_int8` files are ONNX Runtime dynamic/static-quantised for CPU; whether the Vitis AI EP
  accepts them as-is or needs its own QDQ quantisation (AMD Quark, calibrated on IR frames from this camera) is to be
  checked with the SDK. Calibration frames are taken at runtime and never stored in the repo.
- **Runtime.** `ort` with `load-dynamic`: the service loads Arch's `libonnxruntime.so` (CPU EP) today and the Ryzen
  AI `libonnxruntime.so` with the Vitis AI EP later, chosen at start-up; on any EP error it falls back to CPU and says
  so in the log. The compiled NPU model is cached under `/var/lib/g14d/face/` (root) so the compile cost is paid once.
- **Service.** The root service needs `/dev/accel/accel0` and a memlock limit ≥ 64 MB (`xrt-smi` needed that,
  [baseline](baseline.md#npu)): `LimitMEMLOCK=infinity` in the unit, `DeviceAllow=/dev/accel/accel0 rw` and
  `/dev/video2` if the unit is sandboxed.
- **Measure.** Per model: share of ops placed on the NPU vs CPU fallback (EP report), per-frame latency p50/p99 CPU vs
  NPU, first-inference (cold) cost after the service starts, and accuracy drift INT8-NPU vs fp32-CPU (distance between
  embeddings of the same frames). The XRT dispatch floor is ~50 µs warm, ~4× slower cold
  ([baseline](baseline.md#npu)); for a socket-activated service the cold path is the one that matters.

#### Measured: Rust reaches the NPU on this machine (2026-12-13)

`bench/npu-xrt/` (since replaced by the shared [`crates/g14d-npu`](../crates/g14d-npu/), see [npu-architecture.md](npu-architecture.md)) was a Rust binary (no crates) that calls a ~40-line C++ shim over `extern "C"`;
the shim uses Arch's XRT 2.25 C++ API (`xrt::hw_context`, `xrt::module(xrt::elf)`, `xrt::ext::kernel`,
`xrt::ext::bo`) to load AMD's `validate.xclbin` + `nop.elf` (from `xrt_smi_strx.a`, see [baseline](baseline.md#npu))
and dispatch the no-op kernel. Normal user, power mode default, 10 000 runs after 3 warm-up runs, 4 runs of the test:

| Measure | Result |
|---|---|
| device open + register xclbin + hw context + kernel | 180 ms first time, then 57–64 ms |
| first 3 dispatches | 412–528 µs, then 111–222 µs |
| dispatch round trip p50 | 69.9–73.8 µs |
| p99 | 136–182 µs |
| min / max | 60 µs / 556–897 µs |

So the plumbing (Rust → XRT → amdxdna → NPU) works on Arch without the Ryzen AI SDK (this nop test proves dispatch only; the conv layer below proves real compute). The XRT C API only covers the
old xclbin/PL kernels (no `hw_context`), so a C++ shim (or the `cxx` crate) is required either way. For face unlock
the ~60 ms context setup must happen once per service start, not per frame; per frame the dispatch floor is ~70 µs.

#### Measured: an int8 conv layer from Rust, built without Python (2026-12-13)

mlir-aie 1.5.0 (`mlir_aie` cp314 wheel, 279 MB) and Peano (`llvm-aie` nightly `2026120415`, 155 MB) are installed in a
build-only venv at `~/.local/share/g14d/npu/mlir-aie-venv` (outside the repo). Their tools are native binaries:
`aiecc` (C++) compiles the design MLIR, Peano `clang++` compiles the core kernels. Python (IRON) is only one way to
*write* the MLIR; it is not needed to build or run.

[`crates/g14d-npu/examples/designs/conv1x1`](../crates/g14d-npu/examples/designs/conv1x1/): mlir-aie's `ml/conv2d` design (1×1 conv, int8,
32×32, 64→64, one core, kernel `conv2dk1_i8`), built by the former `bench/npu-xrt/build-design.sh` (now `g14d_npu::toolchain`) with
Python blocked (fake `python3` on `PATH` logs any call: none), run from Rust
(then a Rust host over a C++ XRT shim; now `g14d_npu::xrt`) on Arch XRT 2.25:

| Measure (3 runs × 1000) | Result |
|---|---|
| correctness vs Rust reference | **bit-exact** (65 536 outputs; rounding is half-up, `(sum + 2^(s−1)) >> s`, saturate) |
| open + register xclbin + context + kernel + buffers | 155 ms first, then 58–59 ms |
| first run | 430–480 µs |
| per run incl. input sync to device and output sync back, p50 | 82–85 µs |
| p99 | 109–126 µs |
| throughput at p50 | ~50 GMAC/s on **one** of 32 cores |

Two host details that cost a debugging round and matter for g14d's own host code:

- mlir-aie 1.5.0 passes the **instruction stream size in bytes** as kernel argument 2 (its own runtime,
  `aie/utils/hostruntime/xrtruntime/hostruntime.py`); the older `test.cpp` passes the word count, which here runs a
  quarter of the stream.
- Every buffer must be synced to the device once after allocation: zeroing an output buffer on the host and not
  syncing it let dirty cache lines overwrite what the NPU wrote, so the first run returned garbage.

For scale: SFace's 13 pointwise layers are 540 MMAC; at this single-core rate that is ~11 ms, and a design spread over
more cores/columns should go well below that. This is an extrapolation, not a measurement.

#### Measured: SFace int8 on the NPU, whole network, from Rust (2026-12-13)

All 27 conv layers of SFace run on the NPU in **one dispatch**, and the NPU's output equals the Rust integer
reference **bit for bit** on 8 IR test frames. The final Gemm (50176→128) runs on the CPU. Nothing in the build or
the runtime uses Python.

| Piece | Where |
|---|---|
| ONNX reader (no deps), BN folding, fp32 reference, int8 quantiser + exact integer simulation, MLIR generator | `crates/g14d-face` (`onnx.rs`, `sface.rs`, `quant.rs`, `npu.rs`) |
| AIE2P kernels: pointwise and depthwise 3×3 (s1/s2), both with per-channel requant + PReLU | `crates/g14d-npu/kernels/{pw_i8_prelu,dw3x3_i8_prelu}.cc` |
| Build: Peano `clang++` per layer kernel, native `aiecc --get-full-elf` (`g14d_npu::toolchain`) | `face-npu-design` (`npu::build`) |
| Host: full ELF → `g14d_npu::xrt::Design::full_elf(elf, "main:run")`, 5 buffers | `face-npu-run` (feature `xrt`) |

**Quantisation** (our own, in Rust; calibrated on 60 lit IR frames, tested on 60 others, crude centre crops):
- int8 activations with one scale per tensor (clip the top 1e-4 of calibration values).
- int8 weights with one scale per output channel.
- int32 bias.
- Per channel, an int16 multiplier for the positive side and one for the negative side, with the PReLU slope folded
  in.
- One rounding shift per layer: `y = sat8((acc·m + 2^(S−1)) >> S)` with `m = acc ≥ 0 ? mp : mn`.

Layer 0 (3×3, one grey input channel; the 3 RGB input channels are folded into one, which is exact for a grey
camera) runs as a pointwise conv over a 16-channel im2col of the input. The host builds that im2col.

| Scheme (cosine of the 128-d embedding vs fp32, 60 test frames) | min | median |
|---|---|---|
| power-of-two scales, per-tensor weights | 0.911 | 0.949 |
| power-of-two scales, per-channel weights, clip 1e-4 | 0.970 | 0.991 |
| float scales via int16 multiplier, per-tensor weights, clip 1e-4 | 0.966 | 0.975 |
| **float scales via int16 multiplier, per-channel weights, clip 1e-4 (used)** | **0.993** | **0.996** |

For scale, the fp32 model itself gives cosine 0.84–0.95 between different frames of the same person, and about 0.00
against a noise image. The int8 error is therefore well below the variation between frames. This says nothing yet
about false accepts or false rejects: that needs several people and aligned crops (YuNet landmarks).

**Mapping.**
- One `aie.device(npu2_1col)` per layer: one compute core, shim DMA straight to and from the core.
- Activation layout in DDR is `[H][C/8][W8][8]`, with W padded up to a multiple of 8.
- pw layers stream weights in output-channel blocks that fit 52 KiB of core memory, and re-stream the input once per
  block. dw layers use a 3-row object FIFO window and channel blocks.
- An entry sequence chains the 27 devices with `aiex.configure @lN { aiex.run @sN(...) }`. The whole network is one
  full ELF of 343 KB, built in about 20 s.
- The MLIR (1800 lines) is generated by Rust from the quantised model.

**Results:**

| Measured | Result |
|---|---|
| NPU output vs Rust int8 reference | equal on all 8 test frames (50 176 values each, padding columns excluded) |
| Open ELF + context + buffers | 58–63 ms once per process (194 ms first after boot) |
| One frame: input sync + dispatch of 27 layers + output sync | **p50 7.3 ms, p99 7.8–8.3 ms** (3 × 300 runs); through the shared `g14d-npu` host: p50 7.0 ms, p99 7.2–8.5 ms, still bit-exact |
| CPU tail: dequantise + Gemm 50176→128 fp32, 1 thread | p50 1.2 ms (a naive `sum()` loop took 9.6 ms) |

Per-layer timing (each layer built alone; times include ~70–140 µs of dispatch, configuration and DMA):

| Layer | Shape | First kernels | Tuned kernels |
|---|---|---|---|
| L1 dw | 32 ch @112² | 1370 µs | 400 µs |
| L2 pw | 32→64 @112² | 843 µs | 394 µs |
| L6 pw | 128→128 @56² | ~720 µs | 329 µs |
| L14 pw | 512→512 @14² | — | 248 µs (≈290 GMAC/s on one core) |
| L26 pw | 1024→1024 @7² | — | 324 µs |

Two kernel lessons from reading Peano's assembly:
- In pw, an accumulator array indexed in loops was kept in memory (load, one `vmac`, store: 22 bundles per MAC).
  Fully unrolling the tile loops keeps it in registers: about 6 bundles per 4 MACs.
- In dw, a scalar copy into a zero-padded row was the bottleneck. Aligned 4-pixel loads with `shuffle_up_fill` /
  `shuffle_down_fill` for the left and right neighbours fixed it, with zero weights for a missing (padding) row.
- A kernel that returns immediately (`-DKERNEL_NOP`) showed data movement is not the limit: dw 32 ch @112² takes
  141 µs with no compute.

**Still open:**
- Every layer uses 1 of the 32 cores. Splitting each layer over the 8 columns (rows for H ≥ 56, channels otherwise)
  is the next lever.
- The Gemm on the NPU (or as int8 on the CPU).
- ~~YuNet.~~ Done, next section.
- Accuracy as FAR/FRR, which needs more than one person.

#### Measured: YuNet int8 on the NPU, and the whole pipeline on the NPU (2026-12-13)

YuNet `2023mar` is now a Rust graph:
- `yunet.rs` holds the fp32 reference, OpenCV's decode, NMS and the 5-point similarity alignment to SFace's 112×112.
- `qyunet.rs` holds the NPU form and the int8 integer reference.
- The NPU form is a rewrite that is exact in fp32 (0 of 60 frames differ from the ONNX graph):
  - The 12 heads become 3: per level, one pw 64→16 (cls, obj, bbox×4, kps×10) and one dw 3×3 over 16 channels.
  - Each `Resize`+`Add` becomes one `UpAdd` op.
- On the NPU it is 41 layers in one dispatch, with two new AIE2P kernels:
  - `maxpool2_i8.cc`: `aie::max` + `filter_even/odd`.
  - `upadd_i8.cc`: `interleave_zip` for the 2× repeat, one int16 multiplier per input, rounding shift.
- Tensors live at offsets in one scratch buffer, so the FPN can reuse P3/P4. All face designs now share the buffer
  set `(in, params, out, scratch)`.

**Input size.** On 120 lit IR frames with the whole face in view, YuNet fp32 found the face on 110 at 320×224
(input ÷ 2, 55 MMAC) and 107 at 640×416 (205 MMAC); the misses were strong head tilts. 320×224 is the operating
point.

**Quantisation.**
- Activations are int8 with one scale per tensor. The head tensors get one scale per channel, and per-channel input
  scales are folded into the next conv's weights.
- Input is `g − 128`, and padding is −128 (real 0, as OpenCV pads).
- Measured on 60 test frames (`face-yunet-quant`) against fp32:

| Clip fraction | Same face | Box IoU min / median | Landmark error median / p90 / max | SFace cosine of the two crops, min / median |
|---|---|---|---|---|
| 1e-6 | 50/50 | 0.913 / 0.980 | 1.12 / 4.17 / 6.84 px | 0.867 / 0.991 |
| **1e-4 (chosen)** | 50/50 (+1 extra) | 0.925 / 0.978 | 1.51 / 2.29 / 6.03 px | 0.863 / 0.986 |
| 1e-3 | 50/50 | 0.853 / 0.928 | 3.40 / 5.82 / 8.75 px | 0.854 / 0.971 |

Landmark errors are in 640×400 frame pixels.

**YuNet on the NPU:**
- Bit-exact against the integer reference on 8/8 test frames, all 23 520 real output values.
- Time per frame (input sync, dispatch, output sync): p50 5.8 ms, p99 6.2–6.7 ms over 3 × 300 runs.
- The CPU fp32 reference takes 20.9 ms p50 with all threads.
- Opening the design takes 22 ms.

**Whole pipeline, `face-npu-pipeline`.** IR frame → YuNet NPU → decode + align (CPU) → SFace NPU (calibrated on
YuNet-aligned crops, also bit-exact) → Gemm (CPU), compared with the same pipeline in fp32 on the CPU over 60 test
frames:

| | p50 | p99 |
|---|---|---|
| YuNet, NPU | 5.96 ms | 7.20 ms |
| Decode + align, CPU | 0.71 ms | 0.98 ms |
| SFace, NPU | 7.22 ms | 8.31 ms |
| Gemm, CPU | 1.54 ms | 3.56 ms |
| **Whole frame** | **16.4 ms** | **19.0 ms** |

- Detection: the face was found on the same 50 frames, 0 missed, 1 extra (score near the 0.6 cut).
- Embedding cosine, NPU pipeline vs fp32 pipeline: median 0.981, min 0.862 (one frame where the int8 landmarks moved
  6 px).
- For scale, the fp32 cosine between two frames of the same person spans 0.16–0.99 over 110 aligned crops (median
  0.82; strong tilts are the low end). The best match of a random-noise image is 0.32. So the int8/NPU loss is
  small next to pose.
- At 7.5 lit frames/s, a frame takes 16 ms against a 133 ms frame interval.
- Both designs stay open in one process: two hardware contexts, 161 ms to open together.

**Still open:**
- ~~The ~100–150 µs fixed cost per layer stage dominates YuNet's small layers.~~ Solved for YuNet; see the next
  section.
- The SFace threshold, and FAR/FRR with several people.

#### Measured: where the per-layer cost goes, and YuNet as one dataflow design (2026-12-13)

**What costs what.** Kernels compiled with `-DKERNEL_NOP` time data movement and orchestration alone. Times are p50
of 300 runs, including input and output sync.

| Design | Time | What it shows |
|---|---|---|
| 8 YuNet layers, one 8-column device, no reconfiguration | 217 µs | about 20 µs per layer of DMA + sync |
| Same 8 layers, one 1-column device per layer | 1007 µs | about 110 µs per `aiex.configure` (LOAD_PDI) of a 1-column device |
| 9 layers on 8 columns (two devices) | 833 µs | switching between 8-column devices costs about 600 µs |
| All 41 YuNet layers, layer per stage, no compute | 4.9 ms | reconfiguration is most of the 5.8 ms |

So the fixed cost is the reconfiguration between devices, not the layers. Grouping layers into multi-column devices
(`npu::mlir_grouped`, one layer per column, sequenced by the runtime sequence) helps only part way:

| YuNet layers per device | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| p50 | 5.7–6.4 ms | 5.3 ms | 4.56 ms | 4.48 ms |

The best fix is what mlir-aie's own MobileNet / YOLO26n examples do: one device for the whole network,
`programming_examples/ml/mobilenet` and `ml/yolo26n` upstream.
- Layers become workers on separate cores.
- Rows stream core to core through ObjectFifos.
- Weights are baked into core memory.
- Skips are held in memtiles.

**YuNet as one dataflow design (`npu_flow.rs`).**
- The 41 layers are grouped into 17 workers. Each worker is an optional input stage (rows, 2×2 max-pool or FPN
  up-add), then pw convs, then a dw 3×3, all on one core.
- Inside a core, the pw output feeds the dw through a same-tile ObjectFifo of depth 4: a 3-row window plus one row
  being written.
- The FPN skips P3 and P4 wait in memtile FIFOs (link). Depths of 24 and 12 rows work; 16 and 8 deadlock (the
  pipeline lag is ~20 rows of 28 for P3).
- The design is wrapped as one configured stage: a main device with cores of its own is not loaded by the full-ELF
  flow, and it hung until wrapped.
- Same kernels and parameter blobs as before.

| YuNet on the NPU | p50 | p99 |
|---|---|---|
| Layer per stage (before) | 5.8 ms | 6.2–6.7 ms |
| **One dataflow device, 17 cores, `npu2` or `npu2_5col`** | **0.59 ms** | **0.64 ms** |
| Same, first worker split in two (18 cores) | 0.53–0.60 ms | 0.65–0.85 ms |
| Same, no compute (`KERNEL_NOP`) | 0.11 ms | 0.14 ms |

- Bit-exact on 8/8 frames.
- `npu2_5col` is as fast as 8 columns and leaves 3 columns free for the mic denoiser.
- What remains is compute on the 160×112 workers. Splitting their rows over two cores is the next lever there.

**SFace** is the other way round: compute-bound, so grouping barely helps.

| SFace layers per device | 1 | 4 | 8 |
|---|---|---|---|
| p50 | 6.96 ms | 6.29 ms | 6.76 ms |

A dataflow design does not fit as is, because its pw weights (up to 1024×1024 int8) exceed core memory. Its lever is
splitting each layer over several cores or columns, with weights streamed through memtiles.

#### Measured: what a stage switch costs, and the aiecc flags that remove most of it (2026-12-13)

**Identical stages are about free.** The same 1-column device can be configured 8 or 16 times in a row, or run 8 or
16 times inside one configure. Either way, each extra run of a YuNet layer (no compute) costs about 25 µs, which is
its DMA. A switch to a *different* device costs about 85 µs more, although its PDI is only about 2 KB. So the cost is
the firmware's PDI load and reset, not the size of the configuration. (An `expand_mode` attribute on
`aiex.configure` is ignored: the ELFs are identical.)

**aiecc can lower the switches itself.** All bit-exact; p50 of 300 runs, input and output sync included:

| aiecc flags | 8 YuNet layers, no compute | 8 YuNet layers | SFace, 27 layers |
|---|---|---|---|
| (none) | 927 µs | 1457 µs | 6.96 ms |
| `--expand-load-pdis` | 503 µs | 1016 µs | |
| `--load-pdi-to-ctrl-pkt` | 292 µs | 792 µs | 4.68 ms |
| `--expand-load-pdis --reconfig-teardown` | 273 µs | 791 µs | **4.67 ms** (p99 4.92) |

- SFace with no compute and these flags: 2.07 ms, down from 4.1 ms. About 2.6 ms of SFace is now compute on one
  core per layer; the rest is mostly DMA.
- The next lever is splitting each layer over several columns (`npu::mlir_split`, rows split, params broadcast).
  25 of 27 layers are bit-exact over 4 columns. Two stride-1 dw layers with several channel blocks (L9, L13) hang
  with the real kernel and not with `KERNEL_NOP`; still open.
- YuNet `2026may` was checked on the NPU dataflow design as well: bit-exact, 0.59 ms (it has the same weights).

**SFace in short dispatches, to share the NPU with the mic (2026-12-13).** The mic denoiser uses ~6.1 ms of NPU in
every 10 ms hop during a call, and hardware contexts take turns per dispatch, so one 4.7 ms SFace dispatch can make a
mic hop late. SFace now runs as three layer ranges (`runtime::SFACE_PARTS`), each its own design and hardware
context, chained through host memory (the output buffer of one copied into the input of the next). Measured with
`examples/sface-parts-check` against a whole-network build from the same frames and calibration, 3 × 300 runs:

| Design | dispatch p50 | p99 |
|---|---|---|
| layers 0–26 in one dispatch | 4.69–4.78 ms | 4.84–5.47 ms |
| layers 0–3 | 1.20–1.23 ms | 1.27–1.54 ms |
| layers 4–13 | 1.90–1.93 ms | 1.96–2.52 ms |
| layers 14–26 | 1.94–1.96 ms | 2.05–2.31 ms |
| one frame, 3 dispatches + 2 copies | 5.07–5.15 ms | 5.26–5.89 ms |

Bit-exact on every test image. The split costs ~0.4 ms per frame; no dispatch is longer than ~2 ms. Other cuts
measured: 0–7 / 8–13 / 14–19 / 20–26 = 2.0–2.9, 1.0, 0.9, 1.0 ms; 0–13 / 14–26 = 3.0, 1.9 ms. Not measured yet:
the mic's late-hop count while a face attempt runs during a call.

**Chain mode in the shared library (2026-12-13, agreed with the coordinating session).** `g14d_npu::ops::chain` is
the execution mode of the face networks: tensors in DDR, one device per layer chained in one full ELF, row tiles past
core-resident weights (the core-resident `ops::worker` mode cannot hold 112×112×64 activations). It holds:
- the integer references of the four int8 ops (pointwise + PReLU, depthwise 3×3 + PReLU stride 1/2, 2×2 max-pool,
  up-add), which `quant` and `qyunet` now call;
- the kernel sources, embedded: builds write them out instead of reading the source tree (the packaged
  `g14d-face-setup` used to depend on the checkout it was built from);
- `RECONFIG_FLAGS` (`--expand-load-pdis --reconfig-teardown`) and `cached_build`, through `g14d_npu::ops::cache`:
  the same FNV-1a key as `worker::Design::build_key` and the same root as the mic (`$G14D_NPU_CACHE`, else
  `$XDG_DATA_HOME/g14d/npu/designs`). Setup builds there and copies each `design.elf` into the face artifact
  directory; the service only loads. A rebuild of an unchanged design: 20 s first, 1 s from the cache, same ELF.

Rechecked on the NPU after the move (synthetic and IR test vectors): SFace whole 4.71–4.79 ms, the three parts
1.2–1.3 / 1.9–2.0 / 1.9–2.0 ms p50 (p99 up to 2.9–3.9 ms in one noisy run), YuNet dataflow 0.59–0.69 ms: all
bit-exact. The bf16 kernel list and its build keys are unchanged (`ops-check gru/lin/chain/gbatch` as before).

**CPU fallback stays fp32.** The int8 references were timed as a fallback (`examples/cpu-int8-vs-f32`, 10 runs):
YuNet 17.1 ms vs 12.9 ms fp32, SFace 110.7 ms vs 79.8 ms fp32. They are slower, less accurate, and need the per-user
calibration that only exists after an NPU setup, while the fallback is for machines where the NPU stack is missing.
They stay the bit-exact references for the NPU.

#### How a Rust program can run a CNN on the XDNA2 NPU (survey 2026-12-13)

| Path | Strix on Linux | Licence | From Rust | CNN end to end? | Verdict |
|---|---|---|---|---|---|
| **ONNX Runtime + Vitis AI EP** (Ryzen AI SDK 1.9) | yes (Linux support starts at Strix; "CNN models in INT8", BF16) ([Linux page](https://ryzenai.docs.amd.com/en/latest/linux.html)) | EP/compiler are AMD binaries | `ort` feature `vitis` + `load-dynamic` (`ep::Vitis`, since rc.6; the cached rc.9 has it) | yes, compiled at first session creation; cache via `cache_dir`/`cache_key`, EP-context ONNX dump avoids recompiling ([model run](https://ryzenai.docs.amd.com/en/latest/modelrun.html)) | **main path**; Ubuntu 24.04 + XRT 2.26 + Boost 1.74 + Python 3.12 only |
| **mlir-aie / IRON + Peano** ([Xilinx/mlir-aie](https://github.com/Xilinx/mlir-aie), v1.5.0) | yes (AIE2P) | Apache-2.0 + LLVM exception | XRT C++ shim — **the path measured above** | hand-written per network; full MobileNet V3 int8 and YOLO26n examples run entirely on the NPU | **open fallback**: weeks of porting SFace/YuNet layer by layer, but no AMD binaries |
| IREE + iree-amd-aie ([nod-ai](https://github.com/nod-ai/iree-amd-aie)) | `npu4` target exists | Apache-2.0 | IREE C runtime (`eerie` crate, experimental) | **no**: conv with padding / max-pool fail or crash ([#1421](https://github.com/nod-ai/iree-amd-aie/issues/1421), 2026-12-07) | not usable yet |
| hrx-rs / ROCm HRX ([hrx-rs](https://github.com/zacharydenton/hrx-rs)) | Strix Halo NPU stated, Strix Point not | MIT / Apache | native crate | its SCRFD/ArcFace demos run on the **GPU** | watch |
| burn / candle / tract | no NPU backend | — | — | — | no |
| FastFlowLM / Lemonade | XDNA2 Linux | NPU kernels closed | — | LLM / VLM / audio only | no |

Known problems on the main path:

- XRT: the SDK expects AMD's XRT 2.26.89 under `/opt/xilinx/xrt`; with a distro XRT in `/usr/lib` the Vitis AI stack
  failed with "unsupported data type 1" ([amd/LIRA#12](https://github.com/amd/LIRA/issues/12)). Arch has 2.25 in `/usr`.
- Compiled caches are tied to the EP and driver versions: every XRT / SDK upgrade means recompiling (a fresh YOLOv8
  compile took ~29 min; cached session + first run 409–666 ms) ([RyzenAI-SW#369](https://github.com/amd/RyzenAI-SW/issues/369)).
- Same issue: the EP **silently returns wrong values for many multi-output graphs** (still open). SFace has one output;
  YuNet has several heads, so its NPU output must be checked against CPU, or export one fused output and run the heads
  on the CPU.
- No published Linux latency for a small CNN on the Strix NPU anywhere; we have to measure it.

Decided with the user 2026-12-13: **native on the host only, no container at runtime** (a container adds a second XRT
userspace and image, the opposite of using the machine fully).

#### What the two models are made of (parsed from the downloaded ONNX files, `tools/onnx-layers.py`)

| | SFace (`face_recognition_sface_2021dec.onnx`) | YuNet (`face_detection_yunet_2023mar.onnx`) |
|---|---|---|
| Real architecture | **MobileNetV1-style**, not a MobileFaceNet (no inverted residuals, no GDC): conv3x3 3→32 @112², then 13 × (depthwise 3×3 + pointwise 1×1), 32→64→128→128→256→256→512 (6× at 14²)→1024 @7² | stem conv3x3 s2 3→16, pw/dw pairs 16→32→64 with 4 × MaxPool 2×2 s2, FPN top-down (2 × Resize nearest ×2 + Add), 3 heads (stride 8/16/32) × {cls, obj, bbox, kps} |
| Ops | Conv 27, BatchNormalization 29 (**not folded**), PRelu 27, Sub/Mul (input norm), Dropout, Flatten, **Gemm 50176→128** | Conv 53 (BN already folded), Relu 15, MaxPool 4, Resize 2, Add 2, Sigmoid 6, Reshape/Transpose 12 |
| Size | 9.67 M params (38.7 MB fp32): **6.42 M of them are the final Gemm** | 53 k params |
| Compute | 574 MMAC: pointwise 1×1 = 540 (94 %), depthwise 17, stem 11, Gemm 6.4 | 344 MMAC at 640×640, ≈ **215 MMAC at 640×400**: pointwise 69 %, depthwise 18 %, stem 13 % |
| Outputs | 1 (`fc1`, 128-d) | **12** (cls/obj/bbox/kps × 3 strides) |
| Input | 3×112×112 (we feed the grey IR plane ×3; the first conv can be folded to 1 input channel offline) | 3×H×W, same trick |
| Zoo INT8 files | QOperator format (`QLinearConv`, `QLinearMatMul`, `QLinearAdd`), `onnx.quantize 0.1.0` | QOperator (`QLinearConv`, `QLinearSigmoid`, …) |

PReLU slopes in SFace (27 layers, per channel): typical median 0.0–0.5, **many negative** (e.g. 580 of 1024 channels in
the last layer, 320 of 512 in layer 22) and a few **> 1** in the first layers. So PReLU **cannot be replaced by ReLU**
without retraining; it has to be computed per channel.

Compute is not the problem on either path: ~0.8 GMAC per attempt (YuNet + SFace) against the measured ~28 TOPS INT8
GEMM peak ([baseline](baseline.md#npu)). The work is in data movement (activations up to 64×112×112 in SFace and
16×320×200 in YuNet against 64 KB per core / 512 KB per memtile) and in getting every layer type onto the array.

#### Path A — mlir-aie / IRON + Peano, layer by layer

Kernels in [Xilinx/mlir-aie](https://github.com/Xilinx/mlir-aie) `aie_kernels/` (main, Dec 2026; most build for AIE2 and
AIE2P), all int8/uint8 with `[C/8][W][8]` layout, one row per call, requantised by a right shift (power-of-two scales):

| Layer | Existing kernel | Gap |
|---|---|---|
| conv 3×3 s1 / s2 (stems) | `conv/conv2dk3.cc` (bias build `CONV_BIAS`, `CONV_STRIDE`), `bn_conv2dk3` | — |
| depthwise 3×3 s1 | `conv/bn_conv2dk3_dw.cc` (AIE2P fast paths, bias variant) | — |
| depthwise 3×3 s2 | same file, **no bias variant for s2** | add bias to the s2 path (needed to fold SFace's BN) |
| pointwise 1×1 | `conv/conv2dk1_i8.cc` (i32 bias + 256-entry LUT), `bn_conv2dk1_relu.cc` | — |
| BatchNormalization | none (MobileNet example has no BN) | fold offline into conv weights + i32 bias (standard) |
| PReLU per channel | **none**: `activation/leaky_relu.cc` is bf16, one slope; the conv LUT is one table per kernel | new epilogue: per-channel slope applied in the requant step of the pw/dw kernels |
| ReLU | fused via u8 saturation | — |
| MaxPool 2×2 s2 | **none** (only 5×5 s1 for YOLO SPPF) | small new kernel |
| Resize nearest ×2 | `ml/yolo26n/kernels/yolo_rows.cc` (width only) | repeat rows in the FIFO pattern |
| Add | `eltwise/add.cc` (`ADD_INT8`, power-of-two scales) | — |
| Sigmoid | int8 via conv `CONV_TABLE` LUT (YOLO does SiLU this way) | — |
| Gemm 50176→128 | `linalg/mm.cc`, MobileNet FC `bn_fc_relu_ui16_ic_chunk` (K chunked, weights streamed via memtile); no int8 GEMV | 6.4 MB int8 weights > 4 MB of memtiles → stream from DDR every frame, **or run the Gemm on the CPU** (6.4 MMAC; ~1 ms is an estimate, to measure) |
| Reshape / Transpose (YuNet heads) | host side | do in Rust after the NPU |

How the examples get there: MobileNet V3 uses Brevitas with power-of-two scales and random weights (bit-exact test);
YOLO26n uses **AMD Quark XINT8** and runs 168 int8 ops on 32 tiles from one xclbin. Every network is hand-written
(MobileNet ≈ 20 Python files; `yolo26n_design.py` alone 105 KB); reusable pieces are `python/iron/kernels/conv.py`,
`python/iron/algorithms/conv_pipeline.py` and `aie.utils.ml.DataShaper`. [amd/IRON](https://github.com/amd/iron) is
bf16 transformer ops only (conv "in development"). No C++ host for any ML example, but
`programming_examples/basic/matrix_multiplication/test.cpp` is exactly the xclbin + instruction-stream pattern our
`g14d-npu` host already runs. No latency numbers for MobileNet / YOLO on Strix are published.

Runtime on the host: Arch XRT 2.25 + `xclbin` + instruction stream, **nothing else** (no ONNX Runtime, no Python).
Build time: `mlir_aie` wheel (cp311–cp314, 266 MB) + Peano wheel + Quark or Brevitas for quantisation, in a venv.

#### Path B — ONNX Runtime + Vitis AI EP (Ryzen AI SDK), layer by layer

[Ryzen AI operator table](https://ryzenai.docs.amd.com/en/latest/ops_support.html) (labelled 1.8.0) vs our layers:

| Layer | BF16 | A8W8 | XINT8 | Note |
|---|---|---|---|---|
| Conv / depthwise | Y (GroupConv listed for BF16) | Y | Y | depthwise in INT8 not stated separately |
| BatchNormalization, MaxPool, Add, Gemm, Reshape/Transpose/Flatten | Y | Y | Y | |
| Relu | – | Y | Y | |
| Resize | Y | Y | Y | |
| **Sigmoid** | Y | Y | **no** | YuNet → A8W8 or BF16, not XINT8 |
| **PRelu** | not in table | not in table | not in table | BF16 miscompiles slopes < 0 or > 1 ([RyzenAI-SW#390](https://github.com/amd/RyzenAI-SW/issues/390)) — exactly SFace's slopes; workaround `ReLU(x) − a·ReLU(−x)` |
| QLinearConv (zoo INT8 files) | – | Y | – | QOperator models mostly stay on CPU (28 % NPU in [#378](https://github.com/amd/RyzenAI-SW/issues/378)): **re-quantise fp32 → QDQ with Quark**, opset 11 → 17 |

Other findings:

- **12-output YuNet hits [#369](https://github.com/amd/RyzenAI-SW/issues/369)** (multi-output graphs silently wrong,
  open). Mitigation: one concatenated output, checked against CPU.
- Face models need face calibration data: a pre-quantised RetinaFace INT8 fell to AP 0.0 on the NPU; re-quantising with
  Quark on face images gave AP 0.86 and ~270 FPS at 100 % offload (Windows, HX 370)
  ([amd/retinaface](https://huggingface.co/amd/retinaface/discussions/13)). We have no IR face set: calibration would use
  IR frames of the user, kept outside the repo.
- Quark 0.13 needs Python 3.11–3.13 (not 3.14) and onnxruntime ≤ 1.28 ([PyPI](https://pypi.org/project/amd-quark/)): a
  build-time venv with uv-managed Python 3.12.
- Native on Arch is possible but heavy. A working CachyOS report (Ryzen AI 1.8,
  [craigchandler/ryzen-ai-arch](https://github.com/craigchandler/ryzen-ai-arch)) needed: a **self-built XRT 2.26 under
  `/opt/xilinx/xrt`** (the EP dlopens `/opt/xilinx/xrt/lib/libxrt_core.so.2` by absolute path; a mismatched XRT fails
  with undefined symbols, [#384](https://github.com/amd/RyzenAI-SW/issues/384)), Boost 1.74 (`libboost_filesystem.so.1.74.0`,
  [#180](https://github.com/amd/RyzenAI-SW/issues/180)), **libpython3.12 at runtime** (`libflexmlrt.so` links it),
  a bundled `libstdc++`, `patchelf --clear-execstack`; and reloading the compiled cache from a second process failed
  ("HW context creation unsuccessful"), so the session had to live in one long-running process.
- Compile at session creation: minutes (BF16 ResNet50 ~5 min; a CNN with PReLU 38 s → 1005 s, #390); caches invalid
  after any EP or driver update.

#### Comparison for g14d

| | A. mlir-aie | B. Vitis AI EP |
|---|---|---|
| Runtime footprint | XRT 2.25 already installed + our xclbins | second XRT 2.26 in `/opt`, Boost 1.74, libpython 3.12, ONNX Runtime + EP (~hundreds of MB), long-lived process |
| Fits socket-activated, nothing resident | yes (load xclbin ~60 ms per start, measured) | poorly (cache reload across processes broke on CachyOS) |
| Survives system updates | rebuild only if XRT ABI changes | recompile on every EP/driver update; XRT pinned to the SDK's |
| Model work | write: MaxPool 2×2, per-channel PReLU epilogue, dw-s2 bias, row repeat for upsample; fold BN; design the tile mapping for 2 nets | re-quantise with Quark (QDQ, opset 17), rewrite PReLU, single-output YuNet, verify vs CPU |
| Correctness risk | ours, testable bit-exact against a numpy/Rust reference | AMD's (#369, #390), silent |
| Effort | weeks | days, if the native install works |

**Recommendation: A (mlir-aie) is the target.** It is the only path whose runtime is just what is already on this
machine, fits the "nothing resident" design, and does not depend on AMD's Ubuntu-built binaries. B is useful only as a
quick reference for what NPU latency to expect, and that would cost installing a second XRT; not worth it.

Concrete next steps for A (downloads need a yes):

1. ☑ build-only venv with `mlir_aie` 1.5.0 (279 MB) + Peano (155 MB), 2026-12-13.
2. ☑ one int8 conv layer built without Python and run bit-exact from Rust on Arch XRT 2.25 (measured above).
3. ☑ SFace: BN folded, quantised by our own Rust code, per-channel requant + PReLU kernels, all 27 layers in one
   dispatch, MLIR generated from Rust, Gemm on the CPU. Bit-exact vs the Rust reference; 7.3 ms per frame on the NPU;
   cosine vs fp32 0.993–0.996 (measured above, 2026-12-13).
3b. Split each layer over the 8 columns; move the Gemm off the fp32 CPU path; then measure again.
4. YuNet next (MaxPool, upsample, 12 heads → one buffer), or keep YuNet on the CPU if SFace on the NPU already meets
   the latency target: measure before deciding.

### Howdy (design reference, not code)

From the source ([config.ini](https://raw.githubusercontent.com/boltgolt/howdy/master/howdy/src/config.ini),
[compare.py](https://raw.githubusercontent.com/boltgolt/howdy/master/howdy/src/compare.py),
[pam/main.cc](https://raw.githubusercontent.com/boltgolt/howdy/master/howdy/src/pam/main.cc), v3.0.2 / 2.6.1):

- dlib HOG detector (CNN optional), 5-point landmarks, dlib ResNet 128-d encoding; frames downscaled to 320 px high.
- Match if min Euclidean distance over enrolled encodings `< certainty / 10`; default `certainty = 3.5` → 0.35.
- Dark-frame skip: CLAHE + 8-bin histogram; skip frames whose darkest bin holds more than `dark_threshold` % (60).
  Loops until match or `timeout = 4` s. No liveness check beyond needing the emitter.
- Enrolment: first frame with exactly one face → append the encoding to a JSON file per user.
- PAM: spawns a **new Python process per attempt** (2.x via pam_python; 3.x C++ module with `posix_spawnp`), races
  the face check against a password prompt in a thread, returns `PAM_AUTHINFO_UNAVAIL` on SSH / lid closed / no
  model, `PAM_AUTH_ERR` on timeout or no match.

g14d differs on purpose: a long-lived (socket-activated) root service instead of a process per attempt; ONNX models
with permissive licences instead of dlib; liveness from lit/dark frame pairs; `PAM_AUTHINFO_UNAVAIL` rather than
`PAM_AUTH_ERR` when no face was seen, so faillock never counts camera trouble; a TPM-sealed keyring secret.

### Rust prior art

| Project | Licence | What | Takeaway |
|---|---|---|---|
| [visage](https://github.com/sovren-software/visage) | MIT | daemon over D-Bus + thin PAM cdylib; SCRFD + ArcFace via ONNX Runtime; own UVC XU emitter control; GREY/YUYV/Y16 | same architecture as planned here; uses NC InsightFace weights; median 2.27 s; its passive liveness let a phone photo through |
| [howrs](https://github.com/Eason0729/howrs) | Apache-2.0 | YuNet + SFace via ONNX Runtime, `pam_howrs.so`, threshold 0.6 | same permissive model pair as our shortlist; no IR handling, no liveness |
| [rustface](https://crates.io/crates/rustface) | BSD-2 | SeetaFace detector port | stale (2021), no landmarks for alignment |

Crates for the implementation (versions from crates.io, 2026-12-12; nothing fetched):

| Crate | Use | Version | Licence | Note |
|---|---|---|---|---|
| `ort` | ONNX Runtime | 2.0.0-rc.15 (rc.9 already in `~/.cargo`) | MIT OR Apache-2.0 | use `load-dynamic` against Arch `onnxruntime-cpu` 1.29 instead of the default `download-binaries` |
| `pam-bindings` | PAM module | 0.4.0 (2026-10) | MIT | maintained |
| `nonstick` | PAM module | 0.1.2 | MIT | alternative |
| `pamsm` | PAM module | 0.5.5 | **GPL-3.0** | avoid (MIT project) |
| `v4l` | V4L2 capture | 0.14.0 (2023) | MIT | unmaintained since 2023; capture is ~200 lines of ioctl if needed |

## 3. Shortlist for the benchmark

| Slot | First choice | Why | Compared against (benchmark only, not shipped) |
|---|---|---|---|
| Detector | YuNet `2026may` (the current zoo release; same weights as `2023mar`, which stays as a cross-check) | MIT, tiny, 5 landmarks, official INT8 | SCRFD-500M-KPS (NC) from `buffalo_s`, if the user agrees |
| Embedder | SFace fp32 + INT8 | Apache-2.0, official INT8, 574 MMAC, one output | ArcFace w600k_mbf (NC) from `buffalo_s`, if the user agrees |
| Liveness | lit − dark statistics (own) | native to this camera, no licence issue | — |

What the benchmark (`bench/face/`, Phase 7c) records, per model pair, fp32 vs INT8:

- False reject: ≥ 100 genuine attempts — room light, dark room, daylight by a window, glasses on/off, head ±15°.
- False accept: other people who agree to try (embeddings only, no images kept); spoofs: printed IR-lit photo of the user, photo on phone / laptop screen.
- Time from PAM call to result p50 / p99, split into service start, model load, camera start, per-frame compute.
- A distance threshold chosen from those numbers (Microsoft's target for Hello is FAR < 1/100 000 at TPR > 95 %,
  [Microsoft](https://learn.microsoft.com/en-us/windows-hardware/design/device-experiences/windows-hello-face-authentication);
  we cannot measure FAR that low with one user, which is one more reason the docs call this a convenience).

No face images go into the repo; enrolment keeps only embeddings, root-only.

## 4. Design (Phase 7b)

### Processes and trust

```
sudo / polkit-agent-helper / greetd / noctalia-pam-helper
  └─ pam_g14face.so  (Rust cdylib, tiny, no ML, no camera)
        │  connect /run/g14d-face/{root,user}.sock   (SO_PEERCRED checked by the service, see below)
        ▼
g14d-faced.service   (root, systemd system service, socket-activated)
  owns /dev/video2, the ONNX models (/usr/share/g14d/face/ or /var/lib/g14d/face/models, root 0644, sha256 pinned)
  enrolled templates  /var/lib/g14d/face/<uid>.tpl   (root 0600)
  sealed keyring pass /var/lib/g14d/face/<uid>.keyring.cred  (systemd-creds, host+tpm2)
```

- The PAM module runs inside whatever process calls PAM (setuid `sudo`, `polkit-agent-helper-1`, greetd as root,
  `noctalia-pam-helper`). It must not load ONNX Runtime, open the camera, or read anything a user can write. It sends
  one request `{service, user, uid, tty/rhost}` and waits for `{match | no_match | unavailable, authtok?}` with a hard
  timeout. Rust `cdylib` exporting `pam_sm_authenticate` / `pam_sm_setcred`; no panics across the FFI boundary
  (`catch_unwind` → `PAM_AUTHINFO_UNAVAIL`; built with the `pam` profile so panics unwind, see the protocol below).
- Who calls PAM on this machine (checked 2026-12-12): `sudo` is setuid root; greetd runs as root; polkit 128 runs
  `polkit-agent-helper-1` as a **socket-activated root service** (`polkit-agent-helper.socket`, active) with a strict
  sandbox (`PrivateDevices`, `ProtectSystem=strict`, `RestrictAddressFamilies=AF_UNIX`, `MemoryDenyWriteExecute`), which
  rules out opening the camera or loading models inside PAM anyway; **`noctalia-pam-helper` is not setuid and runs as
  the user** (`noctalia` process owner is the user), so its `pam_unix` uses `unix_chkpwd`. Two sockets therefore:
  - `/run/g14d-face/root.sock` (root 0600): may return the keyring secret, only for the greetd service.
  - `/run/g14d-face/user.sock` (0666): answers match / no match **only for the caller's own uid** (`SO_PEERCRED`),
    never returns a secret. Used by the lock screen. A user process gains nothing from it it does not already have.
  To verify: that the polkit helper's sandbox still lets it `connect()` to a socket under `/run` (read-only mount,
  but connect is not a write).
- The service is socket-activated and exits after idle, so nothing is resident and the camera is only open during an
  attempt (privacy, and no resident cost). Model load time then counts in the latency budget and must be
  measured; if it is too slow, keep the service alive for N minutes after the last request.
- Return codes: match → `PAM_SUCCESS`; no face / no match within the timeout → `PAM_AUTH_ERR` only if a face was seen
  and rejected, otherwise `PAM_AUTHINFO_UNAVAIL`; camera missing / busy / lid closed / SSH (`PAM_RHOST` set or
  `SSH_CONNECTION`) / service down → `PAM_AUTHINFO_UNAVAIL`. In every case the next line (password) still runs.
  Decision to verify: whether a rejected face should count toward `pam_faillock` at all (proposal: never; the face
  module sits before `pam_faillock preauth` in every stack, so it does not touch the tally).
- Timeout ~2.5 s from the PAM call (≈ 0.26 s camera start + ~17 lit frames at 7.5/s). A PAM_TEXT_INFO
  ("Looking for your face…") is sent first.

### Built and measured: g14d-faced end to end, as the user (2026-12-13)

What exists now:
- `g14d-face-setup`: 10 s capture, calibration and both NPU designs in 48 s.
- `g14d-faced`: D-Bus API and PAM sockets; `--user` runs it on the session bus without root.
- `pam_g14face.so`: on branch `claude/face-pam-b37732`, not merged yet.
- `packaging/face/`: systemd, D-Bus and polkit files, with root install steps in its README.
- The GUI: `G14D_FACE_BUS=session` points it at a `--user` instance.

Measured with `g14d-faced --user`, the user at the machine, indoors:

| Step | Result |
|---|---|
| NPU vs fp32 CPU, 70 frames (setup check) | face found on 70/70 by both; embedding cosine min 0.912, median 0.976; NPU p50 8.9 ms per frame |
| Load the NPU recognizer | 362 ms cold, 50–90 ms after |
| Enroll (10 frames) | about 1.5 s |
| `Test` over D-Bus | match, 0.86–0.90, 372–398 ms (982 ms cold) |
| PAM socket (`socat`) | MATCH, 0.76–0.87, 364–389 ms; another user, garbage and an unknown user refused |
| Real Linux-PAM → module → service (`pam_start_confdir`, `auth sufficient`) | PAM_SUCCESS, "Looking for your face…" shown, 347–701 ms; with PAM_RHOST the module is skipped |
| GUI Face unlock page | shows camera found, NPU, models installed, the enrolled face |

Installed as root (`sudo sh packaging/face/install.sh`, 2026-12-13):

| Step | Result |
|---|---|
| D-Bus activation, `Status` | 52 ms; camera, NPU, models found; sockets `root.sock` 0600 / `user.sock` 0666, root owned |
| Enroll in the GUI | polkit `enroll-self` asked for the password once; NPU load 317 ms; enrolled |
| PAM socket of the installed service | MATCH 3 of 3, 0.64–0.67, 362–736 ms |
| `sudo true` with `auth sufficient pam_g14face.so` in `/etc/pam.d/sudo` | no password asked; MATCH 0.76 in 508 ms (NPU load 136 ms) |

| `pkexec true` with the line in `/etc/pam.d/polkit-1` (copy of `/usr/lib/pam.d/polkit-1`) | no password asked; MATCH 0.84 in 387 ms. The socket-activated, sandboxed `polkit-agent-helper-1` reaches `root.sock` |
| noctalia 5.7 lock screen (`noctalia-pam-helper`, service `login`, as the user → `user.sock`) | the face matches (0.71 in 389 ms), but only **after** the password is submitted: noctalia starts PAM on submit, not when the lock shows, so the face adds nothing yet |

The `login` line goes below `pam_nologin` (above it, a face match would skip `/etc/nologin`).

noctalia starts verification at lock time only for fingerprints: it talks to fprintd
(`net.reactivated.Fprint`: `GetDefaultDevice`, `Claim`, `VerifyStart`, `VerifyStatus` `verify-match` /
`verify-no-match`). This machine has neither fprintd nor a fingerprint reader.

Ways to start the face at lock time on noctalia (checked 2026-12-13, noctalia 5.7, greeter 1.7.2):

| Way | What it needs | Verdict |
|---|---|---|
| **logind `Unlock`** | noctalia sets `LockedHint` on its logind session when it locks and unlocks on the session's `Unlock` signal (it ignores one not sent by logind). `g14d-faced` (root) watches `LockedHint`, runs the face while it is true, and on a match calls `org.freedesktop.login1.Session.Unlock` | **chosen**: hands-free, no change to noctalia, nothing faked; also covers resume from suspend |
| fake fprintd (`net.reactivated.Fprint`) | the service answers `VerifyStart` with `verify-match` | works but pretends to be a fingerprint reader to every app; the lock screen would talk about fingers |
| empty Enter | noctalia submits an empty password → PAM → `pam_g14face` | one key press; not tested whether noctalia submits an empty field |
| patch noctalia (MIT) to start PAM when it locks | an upstream change | right fix long term; out of our hands |
| another locker (hyprlock starts PAM at once) | swap the lock screen | loses the noctalia look |
| virtual keyboard presses Enter | `zwp_virtual_keyboard` into the lock surface | hack; a compositor may refuse input while locked |

Built and measured 2026-12-13 (`src/lockwatch.rs`, setting `lock_screen`, default on): noctalia locked at 16:03:58, a
key press at 16:04:01 started the face (NPU load 232 ms), match 0.74 in 643 ms, `Unlock`, and noctalia was open at
16:04:03, with no password typed. Resume from suspend (lid) is wired (`PrepareForSleep(false)`) but not tried yet.

Measured: the user's own process may call `Unlock` on their own session without polkit (logind lets a session's owner
lock and unlock it), and logind then emits the signal. So the logind path adds no new power: any process of the user can
already unlock noctalia this way. Only the root service will do it, and only after a live face match for the session's owner.

The greeter (`noctalia-greeter` on greetd, PAM service `greetd`) sends `create_session` and the password together on
Enter, so the same limit applies there. Its `auth.allow_empty_password` setting would let Enter on an empty field reach
the face. At login the face cannot unlock the GNOME keyring (it needs the password), which is stage 2 (TPM-sealed keyring
password); until then login keeps the password.

Resident cost of `g14d-faced` (measured 2026-12-13, NPU recognizer, `warm_minutes` 0):

| | RSS | heap (anonymous) |
|---|---|---|
| started, never used | 8 MB | 0.6 MB |
| after use, before the fix | 60 MB (114 MB seen in the installed service) | 49–52 MB |
| after use, `mallopt(M_MMAP_THRESHOLD, 256 KiB)` + `malloc_trim` | 11.8 MB, flat over 5 attempts | 1.0 MB |

Cause: glibc raises its mmap threshold after the first large free, so from the second load on the weights (fc 25 MB,
params) land in a heap arena that keeps 53 MB of pages with 111 KB in use. A fixed threshold keeps every large buffer
in its own mapping, returned on unload. Load time is unchanged (17–26 ms warm XRT, ~300 ms the first time after boot).

### Fallback: the password always runs, faillock never counts the face (2026-12-15)

What the module returns (protocol v1 → PAM), since 2026-12-15:

| Case | Service reply | PAM code | Time until the password prompt |
|---|---|---|---|
| Match | `MATCH` | `PAM_SUCCESS` | — |
| A face was seen, none matched | `NOMATCH` | `PAM_AUTHINFO_UNAVAIL` (was `PAM_AUTH_ERR`) | timeout (2.5 s) |
| No face seen, camera covered | `UNAVAIL no face seen` | `PAM_AUTHINFO_UNAVAIL` | timeout (2.5 s) |
| Camera busy | `UNAVAIL camera: Device or resource busy` | `PAM_AUTHINFO_UNAVAIL` | measured 6–196 ms |
| No IR camera (unplugged) | `UNAVAIL no IR camera` | `PAM_AUTHINFO_UNAVAIL` | at once (not tried on hardware) |
| Lid closed (new) | `UNAVAIL the lid is closed` | `PAM_AUTHINFO_UNAVAIL` | at once, camera not opened |
| Service stopped, socket gone | — (connect fails) | `PAM_AUTHINFO_UNAVAIL` | at once (tested with the fake service) |
| Service hangs | — | `PAM_AUTHINFO_UNAVAIL` | timeout + 500 ms = **3.0 s** at most (was 3.5 s) |
| SSH (`PAM_RHOST`, `SSH_CONNECTION`), `off` | — (never connects) | `PAM_AUTHINFO_UNAVAIL` | at once |

Never `PAM_AUTH_ERR`, so a face miss cannot fail a `required` line by mistake or read as a wrong password. On this
machine every face line is `sufficient` (sudo, polkit-1, login) or `[success=1 default=ignore]` (greetd), where a
failure code is ignored anyway; the change is a second guard.

**faillock.** `pam_faillock` sits inside `system-auth`, after the face line: `preauth`, then `pam_unix`
`[success=1 default=bad]`, then `authfail` only when `pam_unix` failed. A face result never reaches `authfail`, so it
can never add a record. Checked two ways:
- Test `faillock_never_counts_face` (`cargo test -p pam-g14face`, real Linux-PAM, this machine's stack with
  `pam_unix` replaced by `pam_permit` / `pam_deny`, faillock in a temp dir): `NOMATCH`, `UNAVAIL`, a closed socket and
  `MATCH` leave 0 records; `NOMATCH` + a wrong password leaves exactly 1 (the password's).
- `examples/pam-try` (same stack, the new module, the **installed** `g14d-faced`, 2026-12-15): match 0 records
  (366–632 ms, "Looking for your face…" at 58–331 ms); camera held by another process: `UNAVAIL` in 196 ms, then
  0 records with the right password, 1 with a wrong one.

Side effect to know: the face line is above `pam_faillock preauth`, so an account that faillock has locked after
wrong passwords is still opened by the face. That is a convenience choice (the face is a separate factor that
faillock does not rate-limit), written here so it is not a surprise.

**PAM text.** The service sends `INFO Looking for your face…` once the camera is open; the module passes it on as
`PAM_TEXT_INFO` unless `quiet` or `PAM_SILENT`. Where it shows (checked in the sources, `main` branches, 2026-12-15):

| Client | Shows `PAM_TEXT_INFO`? | Starts PAM |
|---|---|---|
| `sudo` in a terminal | yes, a line before the password prompt | at once |
| polkit agent | to check on the machine | at once |
| noctalia lock screen (`noctalia-pam-helper`) | **no**: its conversation drops `PAM_TEXT_INFO` and `PAM_ERROR_MSG` | on submit only; the face runs from `lockwatch` instead (logind `Unlock`), so no PAM text is involved |
| noctalia-greeter (greetd) | yes in its source: an `info` auth message goes to the status line under the password row, and is acked without using the armed password, which still answers the next secret prompt | on submit only (`create_session` on Enter); `[auth].allow_empty_password` in `/var/lib/noctalia-greeter/greeter.toml` lets an empty Enter start the face |

So `quiet` on the greetd line is probably not needed with noctalia-greeter. It stays until a password login at the
greeter has been tried without it, because if the greeter did eat the password with the info message, the password
login (the fallback) would break.

Still to test on the machine (needs the user): sudo and polkit with the camera covered, the lock screen and greetd
with the camera covered, `g14d-faced` stopped (`pkexec systemctl stop g14d-faced.service g14d-face-root.socket
g14d-face-user.socket`), and a password login at the greeter with the camera covered opening the keyring.

### Bright daylight (2026-12-19)

Reported by the user outdoors: every attempt ended in `no face seen` after ~2.6 s, with or without glasses.

**Cause.** `camera::pairs` called a frame lit when its mean grey was above 20. In sunlight dark frames (emitter off)
are 73–115 and lit ones 94–143, so every frame was "lit", no pair formed, and nothing was ever detected. A second bug
hid behind it: `Camera::next` returned the buffer's sequence number after `VIDIOC_QBUF`, which writes it back as 0.

**Fix.** `camera::Pairer`: two frames in a row (driver sequence one apart, so none dropped between them) form a pair
when the brighter mean is ≥ 4 grey levels and ≥ 8 % above the other; the brighter is lit. Unit tests cover indoors
(73 / 0), a dark room (12 / 0), sunlight, dropped frames, flat frames (camera covered) and the sequence wrap.

`examples/cam-check`, 2026-12-19 outdoors, user at the camera: before 57 frames, **0 pairs**; after 28 frames,
**14 pairs**.

**What comes next under the same light** (`examples/face-liveness --store`, as root against the installed templates,
which were enrolled indoors; attempts of 2.5 s; "match" = what the service would do: detection ≥ 0.8, face ≥ 80 px,
`lit_by_emitter`, cosine ≥ 0.50):

| Case | Frames with a face | Lit face box clipped (≥ 250) | Liveness cue (lit − dark over the face) | Match, lit frame only | Match, lit or dark frame |
|---|---|---|---|---|---|
| Glasses, 10 attempts | 115 (attempt 9: none) | 51 % | mean 91, min 22 (needs 12): all pass | 7 / 10 | 8 / 10 |
| No glasses, 6 + 6 attempts | 93 + 74 | 71–83 % | mean 99–105, min 63: all pass | 3 / 6 and 3 / 6 | 5 / 6 (second run) |

So in sunlight the lit face is overexposed: detection often scores under 0.8 (no glasses: 33 of 74 lit frames usable,
74 of 74 dark frames) and the cosine drops (no glasses p50 0.49). The dark frame is lit by the sun alone and well
exposed. **Change:** when the dark frame is bright (mean ≥ 40; indoors it is 0–10) the service also runs the
detector and SFace on the dark frame, and takes either match; the face box must still pass `lit_by_emitter` on the
same pair, so the liveness cue is unchanged. Extra cost: one NPU pass (~9 ms) per pair, only in sunlight and only
until a match.

Still low: no glasses in sunlight peaks at 0.45–0.64 against the indoor templates. Enrolling a look outdoors (one
face per look, 7c) is the likely fix; to try with the user.

**Liveness and sunlight.** The genuine liveness cue does not weaken: the emitter still adds 22–125 grey levels over
the face. Sunlight also lights a printed photo in both frames, but the cue is the *difference* the emitter makes, which
the sun does not supply; a photo still gets the emitter's light like a face does (the cue was weak against prints
before, and stays so). Screens show nothing in IR either way. No attack was measured outdoors (the user skipped the
phone step), so this is reasoning, not a number.

**Indoors with the new pairing** (café in the evening, room lights, glasses, 2026-12-19): `cam-check` 57 frames,
28 pairs; lit frames 25–38, dark 0.1. Note the lit mean is only 5–18 above the old fixed threshold (20): the old
pairing was close to failing here too. 10 attempts with glasses: **10 / 10 match** (best 0.70–0.77 per attempt,
165 of 169 frames ≥ 0.50), liveness cue mean 186, min 152; lit face box 29 % clipped. The dark frame is black, so
the sunlit dark-frame search never runs indoors (no added cost). Liveness features 46 µs per pair. Not measured
yet: no glasses indoors, a dark room, attacks (skipped; no place to turn the light off).

Next: install the package and retry sudo / greetd in sunlight and indoors.

### Not tested yet (keep this list current)

Everything above was run on this one machine by its one user. These cases have **not** been tried:

| Case | Why it matters | How to test |
|---|---|---|
| Password login at the greeter with the camera covered | must still open the keyring (the `keyring` line runs after the password) and leave no faillock entry | cover the camera, log in with the password, check `Locked` of `login`, `faillock --user $USER` |
| Wrong password at the greeter, then the right one | faillock counting with the substack | as above, one wrong try first |
| Lid closed → suspend → lid opened while locked | lock screen should scan on `PrepareForSleep(false)` | close the lid, open it, look; read `journalctl -u g14d-faced` |
| Another person's face (false accept) | the threshold 0.5 is not validated; the user's own scores span 0.50–0.94 | other people at the camera, or a public IR face set (needs a download, ask first) |
| Printed photo, photo on a phone screen | the only liveness check is lit-vs-dark IR difference; never tried against a spoof | hold each in front of the camera in `StartPreview`, record the hints and scores |
| Sunlight, dark room | match scores vary | `examples/face-score` in each condition; add a look if low (glasses on/off: done, next section) |
| g14d-faced stopped or crashed during a login | password path and keyring prompt (recovery key) | `systemctl stop g14d-faced` with the sockets stopped too, log in |
| TPM cleared / sealed file deleted | recovery key at the keyring prompt, then `restore` | only on purpose, with the recovery key at hand |
| `g14d-face-keyring restore` and the GUI keyring section | moves the keyring back to a password | run once on a test keyring or when stopping |
| A second user on the machine | `user.sock` uid checks, per-uid templates and keyring | create a test user |
| Uninstall (`install.sh uninstall`) | leaves no PAM line pointing to a missing module | after `restore`, with PAM lines removed |

### One face per look: glasses on and off (2026-12-14)

Cause (confirmed by the owner): the only face was enrolled with glasses and matched without them. Fix: each look is
its own face and matching already takes the best cosine over every embedding of every face (`store::best_match`), so
the change is in naming the look and asking for the missing one:

- Templates file v2 (`G14FTPL2`): one look byte per face (0 other, 1 glasses, 2 no glasses) after `created`. v1
  files still load; their look comes from the name (`Glasses` → glasses, `No glasses` / `Không kính` → no glasses,
  `Sunglasses` → other) and they are written as v2 on the next change. Tested on the installed v1 file.
- At most 5 faces per user (`store::MAX_MODELS`).
- D-Bus (old methods kept): `ListFaces() -> a(ssstu)`: id, name, look, created, samples;
  `StartEnrollLook(s name, s look) -> o`; `SetLook(s id, s look)`. `StartEnroll(name)` guesses the look from the name.
- CLI: `g14 face add-look glasses|no-glasses|other [name]`, `g14 face look <id> <look>`; `g14 face list` shows look
  and samples and suggests the missing glasses look.
- GUI: "Add a face" asks the look (with glasses, without glasses, other) and suggests the missing one; each face card
  shows its look and views; the Faces card says when only one glasses look is enrolled.

Measured on the installed service (NPU), IR camera `/dev/video2`. `examples/face-score` runs StartPreview for 6 s and
keeps every frame's best cosine over all faces (about 43 frames a run); 3 runs per case, plus 5 × `g14 face test`
(first frame over the threshold, so it reads lower than the best):

| Case | Faces | Runs p50 | Lowest frame | `g14 face test` | Winning face |
|---|---|---|---|---|---|
| With glasses | Glasses only | 0.795, 0.733, 0.685 | 0.517 | 0.64–0.84 | Glasses |
| Without glasses | Glasses only | 0.651, 0.614, 0.670 | 0.555 | 0.66–0.72 | Glasses |
| Without glasses | Glasses + No glasses | 0.919, 0.844, 0.865 | 0.774 | 0.81–0.87 | No glasses (105 of 105 hints) |
| With glasses | Glasses + No glasses | 0.700, 0.726, 0.729 | 0.539 | 0.68–0.75 | Glasses 88, No glasses 22 |
| Another person | Glasses + No glasses | 2 polkit attempts, 2.5 s each | — | best 0.372, 0.390 (no match) | — |

- Without glasses the median rose by about 0.2 and the lowest frame by 0.22. The no-glasses face was enrolled minutes
  before, in the same light, so this is the best case; re-measure in other light.
- With glasses nothing changed beyond run-to-run spread: the Glasses face is the same, and the new face only wins
  frames where it scores higher.
- False accepts: one other person, scored against both looks (the max over 20 embeddings, so the added look is
  included), reached 0.39, 0.11 below the threshold. Previews while that person sat were dropped: polkit needed the
  owner's face first, so those frames are the owner's. One person is not a rate; the threshold stays 0.50.
- Latency unchanged: 20 embeddings instead of 10 is 10 more 128-d dot products per frame (well under 1 µs);
  `g14 face test` took 295–378 ms, as before.

### Login keyring with face login: what changes, and how to get back (2026-12-13)

It is still the GNOME keyring. Your secrets stay in `~/.local/share/keyrings/`, apps still use
`org.freedesktop.secrets`, Seahorse still shows them. Only the password that opens the `login` keyring changes:

- Before: the `login` keyring opens with your login password, which `pam_gnome_keyring` gets from what you type.
- After `g14d-face-keyring setup`: it opens with a random 44-character password. g14d-faced keeps that password sealed
  with this machine's TPM (`/var/lib/g14d/face/<uid>.keyring.cred`, root 0600, `systemd-creds --with-key=tpm2`, no
  PCRs). At login, `pam_g14face.so keyring` in `/etc/pam.d/greetd` gets it from the service and hands it to
  `pam_gnome_keyring` in place of the typed password. So a face login and a password login both open the keyring, and
  a later change of the login password does not touch it.

Measured at boot 2026-12-13: g14d-faced up at 20:54:26 (6 s into boot); Enter on the empty password field at
20:54:34; NPU load 198 ms; `pam greetd` MATCH 0.67 in 652 ms; keyring secret given; the desktop started with the
`login` and `Default_keyring` collections unlocked. Enter is needed because noctalia-greeter starts PAM only on
submit (`allow_empty_password = true` lets the field stay empty); logind `Unlock` cannot help before a session exists.
Starting PAM when the greeter shows would need a change in noctalia-greeter (MIT, upstream).

**Recovery key.** `setup` prints the random password once, and `g14d-face-keyring recovery-key` shows it again
(polkit asks for your password or face each time). Keep it in a password manager or on paper, not only on this disk.

What can go wrong, and what to do:

| Situation | What you see | What to do |
|---|---|---|
| Face not recognised at login | password prompt | type your login password: the keyring still opens (the `keyring` line runs after the password too) |
| g14d-faced stopped or not installed at login | login works with the password; then a "login keyring" unlock prompt | type the recovery key; start the service again |
| TPM cleared / reset, motherboard swap, `/var/lib/g14d/face` deleted | keyring unlock prompt after every login | type the recovery key, then `g14d-face-keyring restore` (it takes the old password from the service; if the service cannot open it, change the keyring password in Seahorse from the recovery key to your login password) |
| You want to stop using it | | `g14d-face-keyring restore`: asks for a new keyring password (use your login password), changes the keyring to it and deletes the sealed copy. If the change fails, it prints the current password so nothing is lost |
| Uninstall | `install.sh uninstall` refuses | run `g14d-face-keyring restore` as that user first, then remove the `pam_g14face.so` lines, then uninstall |

Without the recovery key, a lost TPM seal means the `login` keyring cannot be opened again: that is the same as
forgetting a keyring password. Hence the key is shown at setup and is one command away afterwards. The settings window
will show the keyring state, the recovery key and "move back to a password" on the Face unlock page.

### PAM socket protocol (v1, 2026-12-13)

Between `pam_g14face.so` and `g14d-faced`. Plain text lines ending in `\n`, UTF-8, at most 512 bytes each. One
request per connection. Spaces inside a field are not allowed (PAM service and user names have none); a field the
module does not know is sent as `-`.

Request, from the module after `connect()`:

```
G14FACE1 AUTH <service> <user> <timeout_ms>
```

- `<timeout_ms>`: how long the module waits; the service stops looking at that time. Default 2500.
- The service takes the uid from `SO_PEERCRED`. On `user.sock` it answers only when the uid of `<user>` equals the
  peer uid; on `root.sock` the peer must be uid 0.

Replies, from the service, zero or more `INFO` lines, then exactly one final line, then it closes:

```
INFO <text to show>            → the module sends PAM_TEXT_INFO (best effort; it may ignore it)
MATCH <score> <model_id>       → PAM_SUCCESS
NOMATCH <score>                → a face was seen and rejected: PAM_AUTH_ERR
UNAVAIL <reason>               → no face, timeout, camera/NPU missing, not enrolled, refused: PAM_AUTHINFO_UNAVAIL
```

- `<text to show>` and `<reason>` are the rest of the line (may contain spaces).
- `SECRET <base64>` may follow `MATCH` (before the close) only on `root.sock` and only for the `greetd` service, when
  a sealed keyring password exists. The module then sets `PAM_AUTHTOK` and zeroes its copy. A missing or malformed
  `SECRET` (bad base64, empty, contains NUL) leaves the match standing, without an authtok; on any other socket or
  service the module does not read past `MATCH`.
- The module treats a closed socket, a malformed line (unknown keyword, `MATCH`/`NOMATCH` without a numeric score,
  not UTF-8, longer than 512 bytes, no final `\n`) or its own timeout (`<timeout_ms>` + 1000 ms) as
  `PAM_AUTHINFO_UNAVAIL`. It never panics across the FFI boundary. Control characters are stripped from `INFO` text,
  and no `INFO` is shown when PAM is called with `PAM_SILENT`. The request is written with `MSG_NOSIGNAL`, so a
  service that dies mid-request cannot SIGPIPE the host process (`sudo`, greetd).
- Which socket: `root.sock` when the module runs as euid 0, else `user.sock`. The directory is `/run/g14d-face`;
  with that default directory the module also checks with `SO_PEERCRED` that the listener is uid 0. The module
  argument `socket_dir=...` overrides the directory (the PAM file is root-owned, so this is trusted; the peer check is
  skipped). The env `G14FACE_SOCKET_DIR` overrides it **for tests only**: it is read with `secure_getenv` and only when
  the module does not run as euid 0 and the process is not setuid/setgid. Otherwise a user could run
  `G14FACE_SOCKET_DIR=/tmp/fake sudo …` and have a fake service answer `MATCH` to setuid `sudo` (a root escalation).
- Module arguments: `off`, `socket_dir=DIR`, `timeout_ms=N` (default 2500; clamped to 1–30000; an unparsable value
  keeps the default).
- Before connecting the module returns `PAM_AUTHINFO_UNAVAIL` at once when `PAM_RHOST` is set (remote login), when
  `SSH_CONNECTION` is set in the PAM environment or in the process environment (plain `getenv`: it can only refuse,
  so a user-set value is harmless), when `PAM_USER` is unset or not a valid field (no template to match, so the
  camera is not turned on for nothing; `-` is never sent as the user), or when the module argument `off` is present.
- Build and install: the module is the crate `crates/pam-g14face` (cdylib). `cargo build --profile pam -p
  pam-g14face` gives `target/pam/libpam_g14face.so`, installed as `/usr/lib/security/pam_g14face.so` (root 0755). Use
  the `pam` profile, not `release`: the workspace release profile has `panic = "abort"`, under which `catch_unwind`
  does nothing and a panic would abort `sudo` or greetd; `pam` inherits release with `panic = "unwind"`. Tests run
  real Linux-PAM (`pam_start_confdir`, Linux-PAM ≥ 1.4) against a fake service, as a normal user; the
  `SECRET` → `PAM_AUTHTOK` path needs euid 0 and is covered by unit tests only, so it must be tried on the machine.


### D-Bus API for the settings UI (planned, not implemented; names agreed 2026-12-13)

These names follow the user daemon (`dev.thanhnn.G14d`, `/dev/thanhnn/G14d`, `dev.thanhnn.G14d1`).
`g14d-faced` is D-Bus activated on the **system** bus:

| | Name |
|---|---|
| Bus name | `dev.thanhnn.G14d.Face` |
| Object | `/dev/thanhnn/G14d/Face`; enrollment jobs at `/dev/thanhnn/G14d/Face/Jobs/N` |
| Interface | `dev.thanhnn.G14d1.Face` |
| Polkit | `dev.thanhnn.g14d.face.enroll-self` (auth_self_keep: enroll, rename, remove, test the caller's own face), `dev.thanhnn.g14d.face.configure` (auth_admin_keep: global settings) |

Methods act on the caller's uid:
- `Status() -> a{sv}`: camera, npu, models_ok, enrolled_count, version.
- `ListModels() -> a(sst)`: id, name, created.
- `StartEnroll(s name) -> o job`.
- `CancelEnroll(o job)`.
- `RenameModel(s id, s name)`.
- `RemoveModel(s id)`.
- `Test(u timeout_ms) -> (b matched, d score, s model_id, u elapsed_ms)`.
- `GetSettings() -> a{sv}` and `SetSettings(a{sv})`: threshold, timeout_ms, warm_minutes.

Job signals:
- `Progress(u captured, u needed, s hint)`.
- `Frame(u width, u height, ay grey, (uuuu) face_box, d score)` (built 2026-12-13): the lit IR frame halved to
  320×200 GREY, the face box in that scale (all 0 when none), the match score (−1 when not computed). At most 8 a
  second; the camera gives about 7.5 lit frames a second, measured 5–6. Sent during `StartEnroll` and `StartPreview`,
  **unicast** to the connection that started the job, never broadcast (they are pictures of a face).
- `StartPreview(u timeout_ms) -> o` (built 2026-12-13): a job that streams `Frame` and `Progress(0, 0, hint)` (hints
  such as "Move closer", "Matches Glasses 0.81", "No match 0.42") without saving anything, until the timeout
  (1–60 s) or `CancelEnroll`; ends with `Done(b matched, s model_id, s error)`. polkit `enroll-self`, like `Test`.
  `examples/face-preview.rs` counts the frames (saves none).
- `Done(b ok, s model_id, s error)`.

Rules:
- The camera streams only during an enrollment job or an authentication attempt.
- Templates hold embeddings only, never images.
- PAM targets are read-only status, because the user installs the PAM lines.
- The GUI's view of this: shared note `face-ui.md` (GUI session notes).

### PAM stacks (the user installs these; g14d prints them and keeps the originals for uninstall)

`/etc/pam.d/greetd` — face must jump **over the password stack but not over `pam_gnome_keyring`**. With `include`,
Linux-PAM splices the included modules into the stack, so a `success=N` jump would have to count every module of
`system-local-login` → `system-login` → `system-auth` (fragile). With `substack` the whole included stack counts as
one module for jumps:

```
#%PAM-1.0
auth       required     pam_securetty.so
auth       requisite    pam_nologin.so
auth       [success=1 default=ignore]  pam_g14face.so
auth       substack     system-local-login
auth       optional     pam_gnome_keyring.so
account    include      system-local-login
session    include      system-local-login
session    optional     pam_gnome_keyring.so auto_start
```

On a match `pam_g14face` sets `PAM_AUTHTOK` to the unsealed keyring password and returns success; the substack
(faillock, `pam_unix`) is skipped, so the keyring password is never tried as the Unix password (which would count a
faillock failure); `pam_gnome_keyring` then reads `PAM_AUTHTOK` and unlocks the `login` keyring. On no match the
substack runs as today (password prompt). `pam_gnome_keyring` in auth never prompts; it only reads `PAM_AUTHTOK`,
unlocks the `login` keyring, or stashes the token for `open_session` if the daemon is not running yet
([gkr-pam-module.c](https://raw.githubusercontent.com/GNOME/gnome-keyring/main/pam/gkr-pam-module.c)). The closest
prior art is systemd's `pam_systemd_loadkey`, which puts a key into `PAM_AUTHTOK` before `pam_gnome_keyring` for
autologin ([man page](https://www.freedesktop.org/software/systemd/man/latest/pam_systemd_loadkey.html)).
Skipping the substack also skips its `pam_env` auth line; `session` still has `pam_env`. To test on the machine before relying on it.

`sudo`, polkit (`/usr/lib/pam.d/polkit-1` copied to `/etc/pam.d/polkit-1`), and the lock screen (`login` service, if
that is confirmed) need no keyring secret, so one line above the include is enough and **no authtok is set**:

```
auth       sufficient   pam_g14face.so
```

Note the `login` service is also the text-console login; face on a tty is acceptable on this machine but the user
should know it applies there too.

### Keyring: TPM-sealed random password

1. Once (enrol time, as root via g14d's printed commands): generate 32 random bytes, base64 →
   `systemd-creds encrypt --with-key=host+tpm2 --name=g14d-keyring-<uid> - /var/lib/g14d/face/<uid>.keyring.cred`.
   `host+tpm2` (the default when a TPM2 is present and `/var` is persistent,
   [CREDENTIALS.md](https://github.com/systemd/systemd/blob/main/docs/CREDENTIALS.md)) needs both the TPM chip and
   `/var/lib/systemd/credential.secret`: a copy of the disk alone cannot decrypt it. No PCR binding is useful here:
   Secure Boot is off, so PCR 7 reads the same for any boot medium, and a USB boot on this laptop can unseal it
   (stated in the docs, a user decision to change). `systemd-creds` binds no PCRs unless `--tpm2-pcrs=` is given
   ([man page](https://www.freedesktop.org/software/systemd/man/latest/systemd-creds.html)).
2. There is no `login` keyring today. `pam_gnome_keyring` creates the `login` keyring from `PAM_AUTHTOK` when it does
   not exist ([GNOME wiki](https://wiki.gnome.org/Projects/GnomeKeyring/Pam)), so the first face login should create it with the sealed value by itself; the items
   in `Default_keyring` are then moved over (or `login` made the default) once, in Seahorse. If that does not happen,
   the user sets the password once through the Secret Service prompt. To verify on the machine.
3. At a greeter match the service runs the equivalent of `systemd-creds decrypt` and passes the value to the PAM
   module over the root-only socket; the module sets `PAM_AUTHTOK` and zeroes its copy. Decrypting per request (not
   `LoadCredentialEncrypted=` at service start) keeps the plaintext out of memory between logins.
4. Password change: since the keyring password is no longer the login password, `pam_gnome_keyring` in
   `/etc/pam.d/passwd` would try to re-key the `login` keyring with the new login password and fail (old password ≠
   keyring password). Expected effect: keyring keeps the sealed password; to verify.

## 5. Downloads needed for the benchmark

| # | What | From | Size | Licence | Needed for |
|---|---|---|---|---|---|
| 1 | `face_detection_yunet_2026may.onnx` and `face_detection_yunet_2023mar_int8.onnx` | GitHub `opencv/opencv_zoo` `models/face_detection_yunet` (Git LFS; `2026may` is only there), `2023mar*` also on <https://huggingface.co/opencv/face_detection_yunet> | 229 738 B + 100 416 B | MIT | detector |
| 2 | `face_recognition_sface_2021dec.onnx` and `face_recognition_sface_2021dec_int8.onnx` | <https://huggingface.co/opencv/face_recognition_sface> or `opencv/opencv_zoo` `models/face_recognition_sface` | 38 696 353 B + 9 896 933 B | Apache-2.0 | embedder |
| 3 | Arch package `extra/onnxruntime-cpu` 1.29.0-4 (`libonnxruntime.so`) | Arch / CachyOS repos (`sudo pacman -S onnxruntime-cpu`, the user runs it) | 6.97 MiB download, 25.6 MiB installed | MIT | CPU inference via `ort` `load-dynamic` |
| 4 | Crates not already in `~/.cargo`: at least `ort`/`ort-sys` (rc.9 is cached; a newer rc only if rc.9 fails against ORT 1.29), `pam-bindings` 0.4.0, possibly `v4l` 0.14.0 | crates.io | small (exact list from `cargo fetch` once `Cargo.toml` exists; run offline first) | MIT / Apache-2.0 | prototype |
| 5 (optional) | InsightFace `buffalo_s.zip` (SCRFD-500M + ArcFace w600k_mbf) | <https://github.com/deepinsight/insightface/releases> (`model-zoo`) | ~159 MB | **NC, research only** | comparison only, kept outside the repo, never shipped |

sha256 (Git LFS object ids from Hugging Face / GitHub, 2026-12-12):

```
ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0  face_detection_yunet_2026may.onnx   (GitHub LFS pointer)
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  face_detection_yunet_2023mar.onnx
321aa5a6afabf7ecc46a3d06bfab2b579dc96eb5c3be7edd365fa04502ad9294  face_detection_yunet_2023mar_int8.onnx
0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  face_recognition_sface_2021dec.onnx
2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a  face_recognition_sface_2021dec_int8.onnx
```

Downloaded 2026-12-12 with the user's yes (items 1 and 2) to `~/.local/share/g14d/face/models/` (user-local, outside
the repo; `*.onnx` is git-ignored). All five files above, including the fp32 `2023mar` YuNet, match these sha256 values
and sizes. Item 3 (`onnxruntime-cpu`) is installed by the user with `sudo pacman`.

## 6. Open questions

- Does the webcam LED light while only the IR stream runs? (user looks while `v4l2-ctl -d /dev/video2 --stream-mmap --stream-count=150` runs, 10 s)
- ~~Does `noctalia-pam-helper` start the PAM conversation before a key is pressed?~~ No, on submit only, for both the
  lock screen and the greeter (sources read 2026-12-15, see "Fallback" in §4).
- Does polkit's sandboxed helper reach a socket under `/run`?
- Does the first face login really create the `login` keyring from `PAM_AUTHTOK`?
- With systemd 262, credentials are pinned to the TPM2 SRK and cannot be read by older systemd
  ([systemd-creds](https://www.freedesktop.org/software/systemd/man/latest/systemd-creds.html)): a downgrade would
  need the password fallback. Acceptable?
