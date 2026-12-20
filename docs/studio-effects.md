# G14 Camera: camera effects on the NPU (Phase 8)

Status 2026-12-16: built. A virtual camera, "G14 Camera", with background blur, automatic framing and portrait light;
the person is found on the XDNA2 NPU. Results are in section 0; sections 1 to 5 are the research and design that led
there, corrected where the measurements said otherwise. Windows Studio Effects is the comparison; its audio half is
already covered by "G14 Mic". Statements marked *measured* were run on this GA403WM; *source* means read in the
linked code or docs; *to check* is neither yet.

## 0. Results

### Setup

1. Model: `matting_landscape.onnx` of [Longpipe](https://huggingface.co/Longpipe/longpipe) (MIT, 3.6 MB) in
   `~/.local/share/g14d/camera/models/longpipe/`.
2. Device: copy `packaging/camera/modules-load.conf` to `/etc/modules-load.d/g14d-camera.conf` and
   `packaging/camera/modprobe.conf` to `/etc/modprobe.d/g14d-camera.conf` (root), then `modprobe v4l2loopback`.
   The device is there after a reboot (checked 2026-12-16).
3. NPU design: `g14d-camera --setup` once (needs the aiecc + Peano toolchain, like `g14d-mic-setup`).

Then pick "G14 Camera" in the app. Effects: `g14 camera`, or the Camera tile in the settings window. Config file keys:
`camera.enabled`, `camera.size` (`1280x720` or `1920x1080`), `camera.program`.

### Measured (GA403WM, AC power, 720p out, recorded frames played at 30 fps unless noted)

| | CPU (of one core) | added latency p50 / p99 | NPU per frame p50 | RSS (anonymous) |
|---|---|---|---|---|
| Nobody reads: webcam closed | 0 % (0 context switches in 5 s) | — | context closed | 5.8 MB (0.2), 8.6 MB (1.7) after use |
| No effect | 11 % | 3.7 / 4.1 ms | — | 10 MB (4) |
| Blur | 27 % | 11.3 / 13.8 ms | 2.6 ms | 91 MB (17) |
| Blur, light | 31 % | 13.6 / 17.2 ms | 3.0 ms | 93 MB (18) |
| Blur, framing, light, 1080p in | 32 % | 13.6 / 15.5 ms | 3.0 ms | 113 MB (39) |
| Blur wanted, no NPU design: plain picture | 11 % | — | — | — |

With the real webcam, all three effects and the live view: 30 fps, 0 lost, 15–19 ms added (p50), 47–49 ms from the
exposure's time stamp to the output.

All rows with a reader ran at 30.0 fps with 0 lost frames. Added latency is from the camera buffer to the loopback
write. About 65 MB of the RSS is the open NPU context.

- **The mic comes first.** 5 × 30 s recording from G14 Mic with the camera at 30 fps: **0 late hops**. Opening the mic
  costs 2 late hops with the camera on and cost 3 without it, so that is not the camera's doing. One late hop showed
  up in an earlier series while a full release build ran on all cores.
- **A busy machine** (2026-12-16, another program on 20 of 24 threads, 1080p frames replayed, all effects). The NPU
  still took 3 ms; the CPU part waited for its turn. Normal priority: 16–21 fps, 52–62 ms added. Nice −10: 20–23 fps,
  43–53 ms. Realtime: 30 fps, 0 lost, 21–25 ms. So the two threads that make a frame are realtime (RR 5, below all
  audio) while the camera is on (`src/sched.rs`). This needs a realtime limit (`ulimit -r`); without one the camera
  works as before.
- **The first frame** (2026-12-16). v4l2loopback hands a new reader the newest frame it holds, which was the black one
  from the last time the camera went off, with that time's stamp. Programs that go by time stamps filled the gap with
  black (`ffmpeg -t 10` stopped after 1 s with one real picture). Now an inotify watch tells when the device is opened,
  and the black frame is written anew; still no wake-ups while idle.
- **Mask quality.** int8 on the NPU against fp32: IoU median 0.994, p10 0.987 (64 recorded frames). Against MODNet, an
  independent model: Longpipe 0.962, its base tier 0.946, MediaPipe landscape 0.541.
- **A steady mask** (`src/mask.rs`, 0.65 ms, checked with `examples/mask-check.rs`). Where the picture does not change,
  a new mask is followed slowly; where it does, at once. Parts that are small beside the person, joined to them by a
  thin bridge at most and not moving (a bag, a chair) are background. On 739 frames of a desk with a bag behind the
  person, against the plain per-pixel smoothing before it: flicker in still places 0.00112 → 0.00026, background shown
  sharp 1.48 → 0.73 %, edge error unchanged (0.101 → 0.103). Costs: after a fast turn the old outline can show for a
  few frames, and a hand held still that does not touch the body in the picture is blurred after some seconds.
- **The network.** 42 steps in 18 stages (`g14d_npu::ops::cnn`), one dispatch of 2.5 ms p50, 2.8 ms p99, bit-exact
  with the Rust reference on all 18 tensors it leaves in memory; 12,000 dispatches without a hang. The two outermost
  parts stay fp32 on the CPU, 0.95 ms together.
- **Blur** at 1/8 size. Only background pixels are mixed, so the person does not glow into it. Above 0 % a disc
  (lens-like) blur and an edge that follows the picture; 1.8 ms at 0 %, 3.8 ms above (720p). See "Blur at every
  strength" below.
- **Framing** reads the head from the person mask, so it needs no second network. Against YuNet on 112 recorded frames:
  found in all of them, centre off by 0.2 % of the face width (median), p5 −10 %, p95 +7 %. Cost 0.01 ms plus 1.3 ms
  to cut and scale. The webcam opens at 1080p so that there are pixels to cut from.
- **Framing keeps the head's share of the picture**: 38 % of the height, hair to chin, from near to far (zoom up to 2.5×,
  a head of 15 % of the webcam's picture). A head that is larger already is shown as wide as possible; zooming in to
  centre it stops at 58 %. The view moves like a camera operator: it ignores small sways, eases in and out (no jump in
  speed or acceleration), aims a little ahead of someone walking, and zooms slower than it pans. The head's size is
  averaged over 1.2 s, because a hand at the head makes it look larger for a moment; on the webcam that made the zoom
  wander between 1.0× and 1.3×. Simulated heads (`examples/framing-motion.rs`), first version → now: shifting seat:
  acceleration 5.0 → 1.4 picture widths/s²; sitting close and swaying: the view moves 86 → 13 % of the time.
  `view=` and `head=` in the status file show both.
- **Portrait light** lifts the face by 25 of 255 (median, strength 50 %) when its brightness is 84; background, black
  and white do not change. 0.4 ms.
- **Mirror** swaps left and right for the applications too (`g14 camera mirror on`); off by default.
- **Without the NPU** the plain picture is shown, or everything is blurred (`g14 camera private on`). The first frames,
  while the NPU opens (~0.2 s), are always blurred whole.
- **60 fps is not possible**: the webcam's descriptors end at 30 fps in every mode.

### Blur at every strength (2026-12-20)

The owner kept blur at 0 %: above about 50 % the picture "looked smeared". Measured on synthetic frames with
`examples/blur-quality.rs` (`cargo run --release -p g14d-camera --example blur-quality -- <dir> disc rough time`). A
drawn room (shelf, window, plant, string lights) and a drawn person with hair strands and no face; the exact alpha is
known. The frame has webcam noise (luma σ 2.5). The mask is what the network gives: the silhouette at 384×224, soft,
without strands; with `rough` it is softer and its outline is off by up to 1.5 mask px, wavy. No webcam frames were
used.

What "smeared" was, three causes:

1. **The kernel.** A Gaussian of σ 8–40 px only washes the room out. At 100 % the shelf and the window are coloured
   fog. A lens out of focus spreads each point into a disc: shapes stay and grow softer.
2. **The person's edge.** One mask pixel is 3.3 image pixels, and the mask is soft. Its ramp is a band where the person
   is mixed with the blurred room, and the stronger the blur, the more that band differs from the picture: cheeks and
   shoulders melt into the wall. Change of the person 2–12 px inside its edge (rough mask): 6.0 of 255 at 0 %, 8.3 at
   100 %.
3. **The steps.** Change of the room from one quarter to the next: 7.5, 5.1, 3.6, 2.9 of 255. Most of the blur came by
   25 %; above 50 % mainly the smear grew.

Not a cause: the 1/8 grid and its bilinear upsampling. Error against a full-size blur far from the person: 0.6–1.7 of
255, and no blocks are visible.

Now (`src/blur.rs`):

- **0 % is unchanged, bit for bit**: the same output hash as 0.3.0 on three test scenes, and a unit test holds it.
- **Above 0 %, a disc follows the same Gaussian.** The disc is up to 56 px in radius at 720p (it scales with the
  height), done as spans over running sums (2r + 2 reads per pixel). The overall spread is 8, 11.6, 15.9, 21.6 and
  29.1 px RMS at 0/25/50/75/100 %. The room changes by 4.5, 4.3, 4.3 and 4.4 of 255 per quarter: even steps.
- **The edge follows the picture**, fading in from 0 % to full at 50 %:
  - A fast guided filter, with the luma as guide (5×5 at the mask's size, ε 25), moves the mask's edge onto the
    picture's own edges.
  - It acts only within 2 mask px of the network's edge. Without that limit, the edge of a shelf 15 px away showed as a
    faint sharp line.
  - The ramp is then made 2.5 times steeper. 2 was softer by the numbers; 3 measured slightly better but gave a cut-out
    look.

| At 100 % | 0.3.0 | now |
|---|---|---|
| Shapes of the room kept (contrast at a ~65 px scale, of the input's) | 0.88 | 0.91 |
| Change of the person 2–12 px inside the edge, rough / network-like mask | 8.3 / 3.7 | 2.2 / 0.8 |
| Error within 12 px of the edge, head / shoulders (rough mask) | 10.1 / 6.6 | 8.5 / 3.7 |
| Sharp room left 2–24 px outside the person (rough mask) | 0.014 | 0.013 |
| Width of the shoulder's edge, 10–90 % (rough mask) | 2.6 px | 0.6 px |

Blur and blend alone, per frame (300 frames on a 5.1 GHz core, load 1–4). CPU is the share of one core at 30 fps:

| | 0.3.0 | now, 0 % | now, 25–100 % |
|---|---|---|---|
| 720p p50 / p99 | 1.8–2.0 / 2.0–2.8 ms | 1.8 / 2.0 ms | 3.7–3.8 / 4.1–4.4 ms |
| 720p CPU | 5.5–6.1 % | 5.6 % | 11.2–11.5 % |
| 1080p p50 / p99 | 3.7–4.2 / 4.6–6.3 ms | 3.7 / 4.0 ms | 6.4–6.7 / 6.8–7.5 ms |
| 1080p CPU | 11–13 % | 11 % | 19–20 % |

So the cost is about +2 ms at 720p and +3 ms at 1080p. A rerun under load 8–10 gave the same difference
(720p: 2.1–2.3 → 4.3–4.8 ms). The two new steps run on AVX2 when the CPU has it; the crate builds for plain x86-64.
On the NPU or the iGPU it would save at most these 2–3 ms and add a frame copy; not tried.

![Background blur at 0/25/50/75/100 %, 0.3.0 above, now below (synthetic room, rough mask)](images/camera-blur-strengths.jpg)

![The edge at 0/25/50/75/100 %: head and shoulder, 0.3.0 and now (rough mask)](images/camera-blur-edge.jpg)

Limits:

- Only synthetic frames and masks so far. The webcam, the real NPU mask and the mask's lag in motion
  (`src/mask.rs`) are not checked yet.
- Fine texture right at the person is helped least. With 2 px stripes next to the edge, sharp stripe left goes from
  122 to 90 (unit test).
- The faintest hair strands are lost to the steeper ramp; thicker ones are kept.
- The guided filter can move the edge by about 2 mask px (7 px). A larger error in the mask stays as it is.
- The end-to-end table above (27 % CPU, 11.3 ms) was measured with 0.3.0 at 50 %. With this change, add about 2 ms of
  CPU per frame above 0 %; not re-measured with the camera.

### Limits

- One application at a time can read the device; the second one gets "busy". The live view in the settings window
  does not count.
- No PipeWire node appeared for the loopback device, so apps that only use the PipeWire camera portal do not see it.
- Everyone in the picture counts as person; framing follows the highest head.
- `--reconfig-teardown` made the 18-stage design hang at random (parts of up to 12 stages did not). The cause is not
  known; the design is built without it.
- Measured with one person in one room.
- Not protected from a full CPU: with another program on ~19 cores (load 31) all three effects ran at 9.8 fps with 107 ms
  added, against 30 fps and 14.7 ms on the same recording before. The process has normal priority.
- At the edge of the webcam's picture a close, large head cannot be centred: there are no pixels beyond the edge.

## 1. What Windows offers, and what to build

From Microsoft's [developer page](https://learn.microsoft.com/en-us/windows/ai/studio-effects/) and
[support page](https://support.microsoft.com/en-us/windows/ai/ai-features/windows-studio-effects):

| Effect | On this laptop under Windows | Needs | Feasible here | Order |
|---|---|---|---|---|
| Background blur, standard (Gaussian) | yes | person mask, blur, blend | yes: one small CNN on the NPU | **1** |
| Background blur, portrait (bokeh-like) | yes (40+ TOPS) | same mask, disc-shaped blur, better edges | built (2026-12-20): disc blur and guided edge on the CPU, +2 ms at 720p, see section 0 | **1b** |
| Automatic framing | yes | face box, smoothing, crop and scale | yes: the head is read from the person mask (section 0); YuNet was the first idea | **2** |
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

### Small models up to December 2026, measured

Run on two recordings of this webcam (739 and 769 frames) at each model's own size; masks compared at 640×360. No model
has ground truth here: the reference is the per-pixel median of the models of the other families (Longpipe tiers, RVM,
PP-MattingV2, MODNet), every 8th frame. Numbers are desk recording / movement recording.

| Model | Licence | Size | Flicker ×1000 | Edge error | Background kept % | Person lost % | CPU, 4 threads |
|---|---|---|---|---|---|---|---|
| **Longpipe `small`, 224×384 (in use)** | MIT | 3.6 MB | 1.69 / 1.08 | 0.096 / 0.121 | 0.57 / 0.15 | 0.33 / 1.17 | 8 ms |
| Longpipe `medium`, 320×512 | MIT | 13 MB | 1.12 / 0.92 | 0.080 / 0.110 | 0.67 / 0.23 | 0.24 / 0.47 | 11 ms |
| [LiteMatte](https://github.com/discipulab/LiteMatte) (December 2026), 96×176, own smoothing | MIT | 3 MB | 0.90 / 5.18 | 0.212 / 0.152 | 0.04 / 1.80 | 3.14 / 0.75 | 20 ms (PyTorch) |
| [PP-MattingV2](https://github.com/yakhyo/ppmatting), 288×512 | Apache-2.0 | 36 MB | 1.36 / 2.67 | 0.108 / 0.087 | 0.79 / 0.30 | 0.87 / 0.65 | 36 ms |
| [RVM](https://github.com/PeterL1n/RobustVideoMatting) MobileNetV3, 288×512 | **GPL-3.0** | 15 MB | 0.53 / 0.80 | 0.094 / 0.079 | 0.01 / 0.02 | 2.03 / 0.20 | 51 ms |
| MODNet, 288×512 | Apache-2.0 | 26 MB | 1.32 / 2.11 | 0.105 / 0.104 | 0.03 / 0.06 | 4.00 / 3.68 | 64 ms |
| MediaPipe landscape, 144×256 | Apache-2.0 | 0.25 MB | 3.51 / 30.8 | 0.168 / 0.160 | 0.22 / 8.36 | 7.74 / 2.08 | 5 ms |

- Longpipe `small` stays. RVM is the steadiest, thanks to its memory between frames, but its licence does not fit an
  MIT project. LiteMatte is too coarse at the edge.
- `medium` is the one step up: with the same mask processing its edge error is 0.090 against 0.103, for 414 M instead
  of 226 M multiply-accumulates. That difference is hard to see in the cut-outs, and the NPU time it needs is shared
  with the mic, so it was not ported.
- Large 2026 video models (MatAnyone 2, VideoMaMa++, SAM2Matting) were not tried: built for offline quality on a GPU.
- A [November 2026 comparison for video calls](https://arxiv.org/abs/2611.14558) judges by eye only, without accuracy
  numbers; it also puts RVM and MODNet first for soft edges.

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
