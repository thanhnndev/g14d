# G14 Camera: camera effects on the NPU (Phase 8 research)

Status 2026-12-16: research and design, no code yet. A virtual camera, "G14 Camera", with background blur, automatic
framing and portrait light computed on the XDNA2 NPU. Windows Studio Effects is the comparison; its audio half is
already covered by "G14 Mic". Statements marked *measured* were run on this GA403WM; *source* means read in the
linked code or docs; *to check* is neither yet.

## 1. What Windows offers, and what to build

From Microsoft's [developer page](https://learn.microsoft.com/en-us/windows/ai/studio-effects/) and
[support page](https://support.microsoft.com/en-us/windows/ai/ai-features/windows-studio-effects):

| Effect | On this laptop under Windows | Needs | Feasible here | Order |
|---|---|---|---|---|
| Background blur, standard (Gaussian) | yes | person mask, blur, blend | yes: one small CNN on the NPU | **1** |
| Background blur, portrait (bokeh-like) | yes (40+ TOPS) | same mask, disc-shaped blur, better edges | yes, same mask; a disc blur costs more than a Gaussian one, so it may want the iGPU | **1b** |
| Automatic framing | yes | face box, smoothing, crop and scale | yes: YuNet already runs on our NPU in ~0.6 ms | **2** |
| Portrait light | no: listed as Snapdragon only | face box or mask, a soft light on the luma | a simple version (mask + face-centred light) needs no new model; true relighting needs a normal / depth model | **3** |
| Eye contact, standard | yes | eye landmarks, gaze redirection network | hard; no permissive, proven model found yet (not searched in depth) | last |
| Eye contact, teleprompter | no: Snapdragon only | same | no | not planned |
| Creative filters (illustrated, animated, watercolor) | no: Snapdragon only | style network on the full frame | heavy, little use | not planned |

The suggested order (blur, framing, light, eye contact last) holds. One correction: portrait light, teleprompter and
creative filters are not offered by Windows on this AMD laptop, so portrait light goes beyond parity.

## 2. Output: v4l2loopback or a PipeWire node

| App | V4L2 device | PipeWire `Video/Source` | Basis |
|---|---|---|---|
| Chrome 159, default flags | yes | **no** | *measured*: with a synthetic PipeWire `Video/Source` running, `enumerateDevices()` lists only the V4L2 webcam |
| Edge | expected yes | expected no (Chromium) | my test page returned nothing in Edge; to check |
| Chromium-based (Discord, Electron apps) | yes | off by default | `kWebRtcPipeWireCamera` is `FEATURE_DISABLED_BY_DEFAULT` in [capture_switches.cc](https://chromium.googlesource.com/chromium/src/+/HEAD/media/capture/capture_switches.cc) |
| Zoom desktop | yes | not found | user reports only, e.g. [Zoom community](https://community.zoom.com/meetings-2/ipu6-support-on-linux-15985); to check |
| Firefox | yes | depends on version and distribution (`media.webrtc.camera.allow-pipewire`) | sources disagree; not installed here |
| OBS | yes | yes, since 2024 | [GNOME blog](https://blogs.gnome.org/uraeus/2024/03/15/pipewire-camera-handling-is-now-happening/); not installed here |

**Choice: `v4l2loopback`**, because the browsers do not see a PipeWire node as shipped. WirePlumber already turns V4L2
cameras into PipeWire nodes (the webcam is one here, *measured*), so a loopback device may serve PipeWire apps too;
to check once the module is loaded.

| | v4l2loopback | PipeWire node |
|---|---|---|
| Root | load the module once per boot (persistent: two small files in `/etc`) | none |
| Knows when someone reads | yes, by event (below) | yes, stream state (idle node went to `suspended`, *measured*) |
| Format | one fixed size and pixel format at a time | negotiated |
| Survives kernel updates | ships with the CachyOS kernel (0.15.4, in-tree build) | always |

**Lazy camera with v4l2loopback** (*source*: [v0.15.4](https://github.com/umlaeute/v4l2loopback/blob/v0.15.4/v4l2loopback.c)):
- The writer opens the device, sets the format and calls `STREAMON` without queueing a frame. With `exclusive_caps=1`
  the device then announces itself as a capture device only, which is what Chromium expects.
- The writer subscribes to the private event `V4L2_EVENT_PRI_CLIENT_USAGE`. The driver queues it when a reader calls
  `STREAMON` (`count` 1) and `STREAMOFF` (`count` 0).
- The daemon sleeps in `poll(POLLPRI)`: no timer, no wakeup, no NPU context, real camera closed.

To check on the machine: that closing an app without `STREAMOFF` (a crash) also sends the event, that apps which only
probe the device do not start the camera, what a second simultaneous reader gets, and whether apps that use `read()`
instead of streaming are noticed. If an event can be missed, the fallback is a check of the reader count only while
the camera is on, so idle stays free of wakeups.

## 3. Person segmentation models

Sizes from the Hugging Face API, licences from the repositories (2026-12-16). Operators are from the published
architecture descriptions; they have to be confirmed from the files.

| Model | Licence | Input (H×W) | File | Published quality | Operators vs `g14d_npu::ops` |
|---|---|---|---|---|---|
| **Longpipe `small`** ([HF](https://huggingface.co/Longpipe/longpipe)) | MIT for code and weights; [training data listed](https://longpipe.dev/docs/licensing) (P3M-10k, AISegment, COCO, OpenImages, synthetic, consented webcam clips) | 224×384, base 112×192 | 3.61 MB | the author's chart puts every tier ahead of MediaPipe on P3M-10K | EfficientNet-Lite encoder + U-Net decoder: pw, dw 3×3 exist; likely new: dw 5×5, plain 3×3, add, concat, bilinear upsample |
| **MediaPipe Selfie, landscape** ([ONNX](https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape), [model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Selfie%20Segmentation.pdf)) | Apache-2.0 | 144×256 | 0.46 MB | IoU 95.99 % on its own set | MobileNetV3-like: likely new: hard-swish, squeeze-excite (global pool, sigmoid, multiply), bilinear upsample |
| MODNet ([ONNX](https://huggingface.co/Xenova/modnet), [repo](https://github.com/ZHKKKe/MODNet)) | Apache-2.0 | to check | 25.9 MB | matting, not only a mask | too large for a first NPU port; **independent quality reference** |
| PPHumanSeg ([OpenCV Zoo](https://huggingface.co/opencv/human_segmentation_pphumanseg)) | Apache-2.0 | 192×192 | 6.16 MB | mIoU 0.916; its int8 file drops to 0.364 | square input, weaker, quantises badly: no |
| PP-HumanSegV2-Lite ([PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.8/contrib/PP-HumanSeg)) | Apache-2.0 | 144×256 | 5.4 MB | mIoU 96.63 on its own set | Paddle format only: converting needs Paddle and Python: no |
| RobustVideoMatting ([repo](https://github.com/PeterL1n/RobustVideoMatting)) | **GPL-3.0** | any | — | recurrent, stable over time | licence does not fit an MIT project |

The quality figures come from different datasets and cannot be compared with each other.

**To benchmark: Longpipe `small` and MediaPipe landscape**, with MODNet as an independent reference. Expected winner
is Longpipe: finer mask (224×384 against 144×256), probably no squeeze-excite or hard-swish, which suits int8, and it
has a separate optical-flow head for temporal stability. That is a guess until section 5 is measured.

## 4. Frame budget at 30 fps (33.3 ms)

CPU figures *measured* on AC power, one thread, synthetic images (257 KB and 547 KB JPEG, 4:2:2 like the camera
probably sends), 60–200 runs, mean:

| Step | 720p | 1080p | Where |
|---|---|---|---|
| MJPG → planar YUV (libjpeg-turbo 3.2.1, installed) | 2.8 ms | 4.9 ms | CPU |
| Scale to the model input | not measured | not measured | CPU |
| Segmentation | target ≤ 5 ms in dispatches of ≤ 2 ms | same (input size is fixed) | NPU |
| Blur at quarter size, upsample mask, blend (prototype) | 3.0 ms | 5.6 ms | CPU |
| Write to the loopback device | not measured | not measured | CPU |
| **CPU sum of the measured steps** | **5.8 ms ≈ 17 % of one core** | **10.5 ms ≈ 31 % of one core** | |

- **NPU share.** In a call the mic uses ~6.1 ms of NPU per 10 ms hop ([npu-dpdfnet.md](npu-dpdfnet.md)), which leaves
  ~13 ms per video frame in total. Face recognition at 7.5 fps caused no late hops, but back-to-back NPU work starved
  the mic. So: at most one segmentation per frame, short dispatches, and the mask may skip frames. If the mic reports
  late hops, the camera drops to every second or third frame, then to the plain image.
- **Compositing on the CPU first.** It fits, and it starts nothing else. The Radeon iGPU (Vulkan through wgpu, as in
  the GUI) is the option for 1080p and the disc blur; it has to win on measured CPU % *and* power, since it adds a
  Vulkan device and frame copies. Never the NVIDIA GPU.
- **720p is the default**, 1080p an option.
- **Latency.** One frame is never held back for the next. Target: under 15 ms added between the camera's buffer and
  the loopback write.

## 5. Design

```
app ──STREAMON──▶ /dev/videoN "G14 Camera" (v4l2loopback) ──event──▶ g14d-camera (child of g14d)
/dev/video0 ─MJPG─▶ decode ─▶ scale ─▶ NPU worker ─▶ mask ─▶ smooth ─▶ blur + blend ─▶ loopback
                      └────────────── every frame, newest finished mask ──────────────┘
```

- **Crate `g14d-camera`**: V4L2 capture and loopback output (ioctl over `libc`, like `g14d-face/src/camera.rs`),
  decode, effects, the segmentation network (fp32 reference, int8 quantiser, NPU plan). It runs as a child process of
  the daemon, as the mic does, so its memory and any crash stay out of `g14d`.
- **NPU**: `ops::chain` style, int8, one full ELF per group of layers, closed after a few idle seconds. New kernels go
  into `g14d-npu/kernels` with a bit-exact Rust reference. The layer planner and the generic ONNX reader now live in
  `g14d-face`, which another session is editing; this needs the main chat's decision on what moves to a shared crate.
- **Never freeze**: the video thread does not wait for the NPU beyond its deadline. It uses the last mask; when that
  is too old, or the NPU is missing, it sends the plain image. With blur switched on, plain video reveals the room, so
  the fallback must be visible in the GUI and status, and a full-frame blur is offered as the private alternative.
- **Capture**: the camera's `exposure_dynamic_framerate` is on (*measured*), so it may drop below 30 fps in dim light.
  The output follows the camera's real rate.
- **Privacy**: the camera LED and stream follow the app. No frame is written to disk.

**Measurements for "done"**, per effect: fps, added latency p50/p99, CPU %, NPU time per frame, RSS active and idle,
idle wakeups, mask IoU and edge error against the fp32 model and MODNet, and G14 Mic late hops over 5 × 30 s with the
camera at 30 fps (pass: 0, as with face recognition).

## 6. Needs the user's yes

1. Downloads for the benchmark (section 3), kept outside the repository.
2. Loading `v4l2loopback` for this boot with `pkexec`; a persistent setup is a separate question, later.
3. Turning the RGB camera on for measurements; frames deleted afterwards.
