# Baseline of the test machine

State of the GA403WM before g14d changes anything. Recorded 2026-12-12. Re-record after a kernel, firmware or PipeWire upgrade,
since every benchmark in `bench/` is only comparable against the baseline it was run on.

## System

| Item | Value |
|---|---|
| Kernel | `7.3.8-1-cachyos` (`linux-cachyos`, `linux-cachyos-nvidia-open`) |
| linux-firmware | `20261019` |
| Mesa | `26.3.2` |
| PipeWire / WirePlumber | `1.6.12` / `0.5.21` |
| alsa-ucm-conf | `1.2.16.1` |
| asusctl / asusd | `6.5.0`, D-Bus `xyz.ljones.Asusd` |
| Compositor / shell | Umbriel `1.0.0` / Noctalia `5.7.0` |

## Audio

ALSA cards: `0` NVIDIA HDMI, `1` AMD HDMI (ATI R6xx), **`2` Realtek ALC285** (laptop speakers, internal mic, headset jack).

- Codec: Realtek ALC285, subsystem `0x10431024`.
- Amps: Cirrus Logic CS35L56 on I²C (`CSC3556:00`, devices `cs35l56-hda.0`, `.1`, `.2`).
  - Firmware loaded from `linux-firmware`: `cirrus/cs35l56-b0-dsp1-misc-10431024-spkid1.wmfw` + per-amp `...-amp1.bin` /
    `...-amp2.bin`, **v3.11.16**. This is the same revision as the Windows driver backup (`CS35L56_Rev3.11.16.wmfw`), so the
    speaker protection/tuning inside the amps should match Windows.
  - Tuning IDs: PID `0x531116`, TID `0x3c0b08`; SID `0x281002` (amp 1), `0x281102` (amp 2).
- PipeWire nodes:
  - Sink `alsa_output.pci-0000_65_00.6.analog-stereo`, port `analog-output-speaker`, s32le 2 ch 48 kHz.
  - Source `alsa_input.pci-0000_65_00.6.analog-stereo`, port `analog-input-internal-mic`, s32le 2 ch 48 kHz.
- Mixer (card 2) at baseline:

| Control | Value |
|---|---|
| Master | 56 (64 %, −23.25 dB) |
| AMP1 Speaker / AMP2 Speaker | 400 (0.00 dB) |
| Capture | 63/63 (+30.00 dB) |
| Internal Mic Boost | 3/3 (+30.00 dB) |
| Mic Boost (jack) | 0 |

  Capture and Internal Mic Boost are both at maximum. The mic benchmark must record its gain settings, since clipping or a raised
  noise floor at this gain would bias every denoiser result.
- PipeWire clock: rate 48000 only, quantum **1024** (21.3 ms), min 32, max 2048. Default quantum alone adds about 21 ms per
  direction, so latency numbers in the mic benchmark are reported both at the default quantum and at a forced low quantum.

## NPU

| Item | Value |
|---|---|
| Device | AMD XDNA2 `1022:17f0` rev `10`, subsystem `1043:20cf`, PCI `0000:66:00.1` |
| Kernel driver | in-tree `amdxdna` (`amdxdna_accel_driver 0.10.0`), node `/dev/accel/accel0` (`root:render`, mode 0666) |
| Firmware | `amdnpu/17f0_10/npu_7.sbin` |
| Userspace (repo, broken) | `xrt` `2.25.0` + `xrt-plugin-amdxdna` `2.21.75` from the CachyOS repos (installed 2026-12-12). The plugin was built against an older XRT and fails to load (`undefined symbol xrt_core::elf_int::get_partition_size(xrt::elf const&)`; XRT 2.25 only exports `xrt::elf::get_partition_size()`), so `xrt-smi examine` reports 0 devices. Draft report: [packaging-report-xrt-plugin-amdxdna.md](packaging-report-xrt-plugin-amdxdna.md) |
| Userspace (working) | repo `xrt 1:2.25.0-2.1` + local rebuild `xrt-plugin-amdxdna 1:2.25.0-100` ([packaging/xrt-plugin-amdxdna](../packaging/xrt-plugin-amdxdna/PKGBUILD): `amd/xdna-driver` `c2cb4244ad`, XRT submodule at `3923b2b5`, userspace shim only) |
| Memlock | `xrt-smi` needs to lock 64 MB; the default limit (8 MB) made it fail with `mmap ... failed (err=-11)`. Fixed by membership of the `realtime` group: `ulimit -l` = `unlimited` after reboot |

### `xrt-smi examine` (2026-12-12, after reboot, `ulimit -l` unlimited)

```
XRT
  Version              : 2.25.0
  Branch               : makepkg
  Hash                 : 3923b2b5be55dfea72dee3c49d5cf13c02eda25a
  Hash Date            : Wed, 5 Aug 2026 15:12:41 -0700
  amdxdna Version      : 7.3.8-1-cachyos
  virtio-pci Version   : 7.3.8-1-cachyos
  NPU Firmware Version : 1.1.2.64

Device(s) Present
|BDF             |Name       |Architecture  |Topology  |
|----------------|-----------|--------------|----------|
|[0000:66:00.1]  |NPU Strix  |aie2p         |6x8       |
```

`xrt-smi examine -r platform`: `NPU Strix`, power mode `default`, 8 columns, estimated power 0.000 W, temperature N/A.

### `xrt-smi validate` (2026-12-12)

Needs a test archive that no package ships: `amdxdna/bins/xrt_smi_strx.a`. Taken from `github.com/Xilinx/VTD`, file
`archive/strx/xrt_smi_strx.a` at commit `a51edafd80` (2026-08-18, the closest after the XRT 2.25 build date 2026-08-05;
VTD has no 2.25 tag), 66 826 978 bytes, sha256 `1d3a9b2195619c40e5e9303d61a0c399385ba178cff29482d8d3aa861f4af35d`
(git blob matches that commit). Installed to `~/.local/share/xrt/2.25.0/amdxdna/bins/` (user-local, AMD binary, not in
the repo). Run as a normal user, so `Power Mode : default` (performance mode needs admin).

All tests `[PASSED]`. Results over repeated runs (each value is XRT's own average, not a distribution):

| Test | What it does | Result |
|---|---|---|
| `latency` | end-to-end round trip of a no-op kernel (`nop.elf`) | 81 µs on the first run; 11 more runs: 71, 95, 83, 87, 82, 66, 61, 51, 51, 53, 52 µs |
| `throughput` | no-op dispatch rate | 66 760 op/s first run; then 92 012, 93 453, 93 975 op/s |
| `gemm` | INT8 GEMM | 4.2 TOPS first (cold) run; then 31.2, 28.3, 28.1 TOPS |

Reading: the first runs after idle are slow (clocks ramp up in default power mode); warmed up, a dispatch round trip
through XRT is ~50–60 µs. That is the floor under any NPU denoiser on this stack: per 10 ms audio frame it costs
~0.5–1 % of the frame budget before the model itself runs. These are XRT averages; p50/p99 from our own code still need
to be measured (ROADMAP Phase 1a).

From Rust (2026-12-13, `bench/npu-xrt`, now [`crates/g14d-npu`](../crates/g14d-npu/): Rust → C++ shim → XRT 2.25 `xrt::ext::kernel`, same
`nop.elf`): context setup 57–64 ms (180 ms first), dispatch p50 70–74 µs, p99 136–182 µs over 10 000 runs, 4 runs.
Details in [face-unlock.md](face-unlock.md#measured-rust-reaches-the-npu-on-this-machine-2026-12-13).
An mlir-aie int8 1×1 conv (32×32, 64→64, one core), built with `aiecc` + Peano and no Python, runs bit-exact from Rust:
p50 82–85 µs per run including buffer syncs, ~50 GMAC/s on one core
([face-unlock.md](face-unlock.md#measured-an-int8-conv-layer-from-rust-built-without-python-2026-12-13)).
The whole SFace embedding network (27 int8 conv layers, one core per layer, one dispatch of a full ELF) runs in
p50 7.3 ms / p99 ~8 ms per frame, bit-exact vs the Rust reference
([face-unlock.md](face-unlock.md#measured-sface-int8-on-the-npu-whole-network-from-rust-2026-12-13)).

ONNX on the NPU: not run yet. Nothing on this machine provides the Vitis AI execution provider (Arch `onnxruntime-*`
1.29 packages have CPU/CUDA/ROCm only; no Ryzen AI files installed). See ROADMAP Phase 1a.

## Cameras

One USB module, `ASUS FHD webcam` `13d3:52ba` (IMC Networks, `bcdDevice 24.53`, serial `200901010001`) on
`usb-0000:65:00.4-1`, with two UVC functions. Checked 2026-12-12 as a normal user (`video` group) with `v4l2-ctl` and
`lsusb -v`; no extra tools installed.

| Node | What | Formats | Controls (V4L2) |
|---|---|---|---|
| `/dev/video0` (+ `/dev/video1` metadata) | RGB camera, UVC 1.10 | MJPG up to 1920×1080, YUYV | brightness, contrast, gain, gamma, white balance, `auto_exposure` (manual / aperture priority), `exposure_time_absolute` 50–10000, privacy (read-only) |
| `/dev/video2` (+ `/dev/video3` metadata) | **IR camera**, UVC **1.50** | `GREY` 640×400, **15 fps only** (one frame interval, 1/15 s) | only `region_of_interest_*` and `privacy` (read-only, 0). **No exposure, gain or emitter control** is exposed |

### IR emitter (Phase 7a)

**The emitter works with no extra setup: no UVC extension-unit write is needed** (nothing like
`linux-enable-ir-emitter`). Streaming `/dev/video2` with plain `v4l2-ctl --stream-mmap` gives frames that alternate
between lit and dark, the pattern Windows Hello cameras use (emitter on for one frame, off for the next):

| Frames (60 captured, 4 s) | Mean grey level | Max |
|---|---|---|
| Even frames (emitter on) | 37–54 for the first 4 lit frames, rising to 72–74 by the 6th lit frame (~0.8 s), then steady at ~73 | 188–228 |
| Odd frames (emitter off) | **0.0** (indoor, evening, room light only) | 1–4 |

So in a normal room the camera sees essentially no ambient IR, and everything in the lit frame comes from its own
emitter. The lit − dark difference is free: it is both ambient subtraction (for sunlight) and a first liveness signal.
Effective rate for recognition is therefore **7.5 lit frames/s** (one every ~133 ms).

Exposure: there is no exposure control on the IR function; the camera runs its own auto exposure, which needs
**~0.8 s (≈6 lit frames)** after stream start to settle. Earlier lit frames are darker but not black, so a recogniser can
start on frame 0 and keep going.

Start-up: `v4l2-ctl` open → 2 frames delivered: 365 ms cold, then 259–263 ms (4 runs). The open + first lit frame is
about a quarter of a second before any model runs.

UVC descriptors of the IR function (`lsusb -v -d 13d3:52ba`, interface 2):

| Unit | GUID | Controls (bmControls → selectors) | GET_CUR (read-only query via `UVCIOC_CTRL_QUERY`) |
|---|---|---|---|
| XU 11 | `{45b5da73-23c1-4a3d-a368-610f078c4397}` | none | — |
| XU 10 | `{1229a78c-47b4-4094-b0ce-db07386fb938}` (same GUID as the RGB function's XU 4, vendor) | selectors 10, 11 (8 bytes each) | sel 10: `000800bbbbbbbbbb`; sel 11: GET_CUR refused (EACCES) |
| XU 14 | `{0f3f95dc-2632-4c4e-92c9-a04782f43bc8}` = **Microsoft camera extension unit (MSXU)** | selectors 6, 9 | sel 6 (9 bytes): `010301000000000000` = default; sel 9 (4 bytes): `01000000` (default `00000000`) |

Nothing was written to any extension unit. `/dev/video3` carries only the standard 12-byte UVC payload headers
(no Microsoft per-frame metadata such as an illumination flag), so lit and dark frames have to be told apart by
brightness (or by frame parity after start).

Still to check (needs the user at the machine):

- whether the webcam LED lights while only the IR stream runs (privacy requirement: the user should know when
  the IR camera is on);
- behaviour in direct sunlight (dark frames will no longer be 0; the lit − dark difference should still hold), in
  full darkness, and with glasses (reflections of the emitter);
- the lit-frame image itself was not looked at (no face images are kept); a 4 s capture was analysed for brightness
  only and deleted.

## Display

| Item | Value |
|---|---|
| Panel | Samsung OLED `SDC419C`, 2880×1800 at 120 Hz, HDR capable |
| Factory ICCs | from the Windows backup, kept outside the repo: `GA403WM_1002_834C419C.icm` (AMD iGPU), `GA403WM_10DE_834C419C.icm` (NVIDIA), the `_CMDEF` variants, `ASUS_sRGB`, `ASUS_DCIP3`, `ASUS_DisplayP3`, `Asus_Monochrome` |
| Umbriel IPC | `umbriel msg subscribe windows,outputs` streams JSON events; runtime ICC/HDR switching not checked yet |

## ASUS (owned by asusctl)

Profile Performance on AC, Quiet on battery; charge limit 60 %; fan curves defined but disabled; GPU MUX mode 1; dGPU enabled;
`nv_tgp` 85 W; PPT PL1/PL2/PL3 80 W; panel overdrive on; keyboard backlight off; Slash LED disabled.
