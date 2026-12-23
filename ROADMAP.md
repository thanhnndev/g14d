# Roadmap

Every phase ends with a measurement or a check on the GA403WM itself. A choice is not "done" until its numbers are committed.

Legend: ☐ not started · ◐ in progress · ☑ done · ⚠ blocked

## Status at a glance

Last reviewed 2026-12-23.

| Area | Done | Next | Blocked on |
|---|---|---|---|
| Repo, baseline | Workspace, README (EN/VI), baseline of this machine, D-Bus name and config location, CI (fmt, clippy, tests without XRT); releases `v0.1.0` (2026-12-15) `v0.2.0` (2026-12-16, G14 Camera), `v0.2.1` (2026-12-16, mic and camera on a loaded machine), `v0.3.0` (2026-12-19, default devices, face unlock in sunlight, About) and `v0.4.0` (2026-12-23, lens-like blur, Click to Do button), made with `packaging/release/publish.sh` | Next release: Zoom, Discord and Meet checked by hand with the default devices | — |
| NPU bring-up | Shared crate `g14d-npu` (one XRT host, MLIR helpers, native aiecc + Peano toolchain, shared op library `g14d_npu::ops`); whole DTLN on the NPU in one dispatch ([Rust route](docs/npu-rust.md)); **whole DPDFNet2 on the NPU, one program and one dispatch per hop (5.0 ms), 52.4 dB vs ORT, quality = f32** ([DPDFNet2](docs/npu-dpdfnet.md)); real-time worker with deadline and CPU fallback (`g14d_denoise::rt`); designs built once at install (`g14d-mic-setup`); **mic and face share the NPU: 0 late mic hops of 15000 with face at camera pace, face 9.5 → ~14 ms per frame; no idle wakeups (49.9 → 0 /s); stale hops dropped after a stall (burst late hops 47 → 26 mean)** ([sharing](docs/npu-dpdfnet.md#mic-and-face-on-the-npu-at-the-same-time-2026-12-14)); **pure-Rust host `g14d-xdna` (amdxdna ioctls, no libxrt) used by mic and face, XRT only an optional fallback: all 11 designs bit-exact vs XRT (DPDFNet2 and full-ELF face / `ops::chain`), same p50, lower p99/max, up to ~25 % less CPU per dispatch, one device and heap per process; every design a full ELF, nothing of XRT needed to build or run; mic PipeWire process 8.4 MB at start, ~10 MB min after use (XRT: 36–48 MB); the idle mic worker drops the model and trims the heap (10.2–10.7 MB after every use); XRT removed from the owner's machine** ([direct](docs/npu-xdna-direct.md)) | Battery power (script ready: `bench/mic/power.sh`, needs a quiet machine on battery) | — |
| Mic | `Denoiser` trait; `bench/mic` harness; delay and CPU measured for RNNoise, WebRTC NS, GTCRN, DTLN, DPDFNet2 (CPU and NPU); DNSMOS scorer; VCTK-DEMAND café quick check ([plan](docs/mic-benchmark.md)); **"G14 Mic" source in the daemon: DPDFNet2 on the NPU, CPU fallback, D-Bus `Mic` API, installed and live for the owner (4–5.5 % CPU); on battery the real-time slack is one hop (no late hops, +10 ms delay); 0 late hops under CPU and memory load (memory load: 707 of 800 before), realtime worker, late hops at the last gain instead of a noise burst ([load](docs/npu-dpdfnet.md#keeping-up-under-load-one-program-realtime-worker-2026-12-16))** ([integration](docs/npu-dpdfnet.md#integration-g14-mic-2026-12-13)) | Rare late hops with memory load and the camera together; battery power (`bench/mic/power.sh`); quality by ear (Listen live) and on the owner's recordings | Model file location on install (not shipped) |
| Speakers | Measured model, fitted EQ + widener, LADSPA leveler/limiter, fixed graph with live preset switching, offline checks in PipeWire (`tools/verify`), volume after the chain, installed for the owner and running | Listening test on the real speakers (in progress; `tools/listen/sweep.py` for rattles), package | — |
| Display | Umbriel 1.0 runtime limits measured (ICC ~40 ms only with HDR off, HDR switch blanks ~1.2 s); daemon follows focus over Umbriel's IPC and switches back (also after a crash); Display tile and dialog; `g14 display` CLI | Compare each ICC with Windows by eye; tune the 1000 ms hold with the owner | ICC files are local only |
| Daemon / CLI / tray / GUI | `g14d` daemon with the speaker filter-chain and D-Bus API, running as a user service, `g14 speaker get` / `set`, `g14 setup`; one-command install (`install.sh`, release bundle, `g14d-git` PKGBUILD); iced GUI: one-screen dashboard with dialogs, ROG look, drawn with wgpu on the Radeon iGPU (~2 ms a frame); tray and Noctalia plugin | Tray on a desktop without Noctalia; Noctalia from `/usr/share` untested | — |
| Face login (IR) | Installed as the pacman package `g14d-face`: g14d-faced (root, NPU YuNet + SFace, CPU fallback), `pam_g14face.so`; sudo, polkit, lock screen (logind Unlock) and greetd login with the GNOME keyring sealed in the TPM all work for the owner ([face-unlock.md](docs/face-unlock.md)); GUI page and `g14 face` CLI; **one face per look (glasses / no glasses, 2026-12-14): without glasses p50 0.61–0.67 → 0.84–0.92 with a no-glasses look added, with glasses 0.69–0.80 → 0.70–0.73 (template unchanged); one other person 0.37 and 0.39 against both looks (threshold 0.50)**; package 0.0.1-4 without XRT | Face miss never `PAM_AUTH_ERR`, faillock checked (2026-12-15). Sunlight fixed in code (2026-12-19, not installed): lit/dark pairs by neighbour brightness (0 → 14 pairs in 28 frames outdoors), dark frame also searched when sunlit (match glasses 7 → 8 / 10, no glasses 3 → 5 / 6); indoors (café) 28 pairs in 57 frames, glasses 10 / 10. Still untested: covered camera / stopped service on each path, password at the greeter, lid resume, liveness measurement (spoofs), false accepts with more people | False-accept data: other faces or a dataset download (ask first) |
| Camera effects | **"G14 Camera": background blur, automatic framing, portrait light at 30 fps, person found on the NPU (2.6 ms a frame, int8 IoU 0.994 to fp32), 11–14 ms added, 27–32 % of one core, 0 % and no NPU context while nobody reads, 0 late mic hops in 5 × 30 s**; D-Bus `Camera`, `g14 camera`, GUI tile and page ([studio-effects.md](docs/studio-effects.md)) | Zoom and Discord by hand; apps that only use the PipeWire camera portal (G14 Camera has no WirePlumber node yet, [default devices](docs/default-devices.md)); power on battery; disc-shaped blur | — |
| Click to Do (sister app) | Its own Rust app and repository, [click-to-do-linux](https://github.com/thanhnndev/click-to-do-linux), `v1.0.0` (2026-12-23); its text detector uses `g14d-npu` / `g14d-xdna` from a pinned commit; button in Settings → General since g14d `v0.4.0` | pacman install, compositors other than Umbriel | — |

Installed for the owner with `./install.sh --build` (user level, `~/.local`): the `g14d` user service with "G14 Speakers"
as the default sink and "G14 Mic" as the default source, the GUI and the Noctalia plugin. Face unlock is installed
system-wide as the pacman package `g14d-face` (0.0.1-4, no XRT; `xrt` and `xrt-plugin-amdxdna` were removed on 2026-12-14). Speaker and mic measurements ran in an isolated PipeWire
filter-chain feeding a private null sink (the daemon on a private session bus).

## Phase 0 — Repository and baseline

- ☑ Cargo workspace (edition 2024; the only external crate is zbus, in `g14d` and `g14`), README in English and Vietnamese, roadmap, MIT licence.
- ☑ Record the baseline of this machine in `docs/baseline.md`: kernel, PipeWire/WirePlumber versions, ALSA controls of the
  ALC285 + CS35L56, the default mic and speaker nodes, NPU, display, asusctl state.
- ☑ D-Bus name `dev.thanhnn.G14d` (reverse DNS of the owner's domain thanhnn.dev), object `/dev/thanhnn/G14d`,
  interfaces `dev.thanhnn.G14d1` and `dev.thanhnn.G14d1.Speaker` (constants in `g14d_core::dbus`). Config
  `~/.config/g14d/config` and state `~/.local/state/g14d/state`, plain `key = value` (no TOML crate).
- ☑ CI: `.github/workflows/ci.yml` runs `cargo fmt --check`, `cargo clippy -D warnings` and `cargo test` on every push
  and PR. The NPU host needs no AMD XRT (`g14d-xdna`), so CI checks the default features (G14 Mic with the NPU on)
  plus face with `npu`; hardware tests stay `#[ignore]`, the optional `xrt` fallback is not built there. Releases:
  `packaging/release/publish.sh` tags `v<version>`, builds the bundle (no XRT needed) and uploads it with
  `gh release create`.

## Phase 1 — Microphone: benchmark first, NPU first

Goal: choose the noise-suppression engine from data, not opinion. Raw (unprocessed) mic is not a candidate.

**The NPU is the target** (corrected 2026-12-13; the earlier "NPU parked, CPU first" note was wrong). CPU runs are only the
comparison baseline and the fallback. The blocker is the NPU compile route (1a): Ryzen AI SDK (Vitis AI EP, ONNX) or
mlir-aie / IRON (hand-written kernels). Design, CPU baseline numbers and download questions:
[docs/mic-benchmark.md](docs/mic-benchmark.md).

### 1a. Bring up the NPU

- ☑ Install `xrt` and `xrt-plugin-amdxdna` (both in the CachyOS repos); confirm `xrt-smi examine` sees the Strix NPU.
  - ☑ Confirmed: `amdxdna` loaded, `/dev/accel/accel0` present, firmware `amdnpu/17f0_10` loaded.
  - ☑ The repo plugin (2.21.75) is ABI-incompatible with repo XRT (2.25): 0 devices found. Fixed by rebuilding the plugin
    from `amd/xdna-driver` matched to the exact XRT commit
    ([packaging/xrt-plugin-amdxdna](packaging/xrt-plugin-amdxdna/PKGBUILD), userspace only, in-tree `amdxdna` kept).
    Installed as `1:2.25.0-100`; the plugin now loads.
  - ☑ `xrt-smi` needs to lock 64 MB; memlock limit was 8 MB. Fixed by the `realtime` group (memlock unlimited, active
    after reboot). `xrt-smi examine` (2026-12-12): `NPU Strix`, `aie2p`, topology `6x8`, NPU firmware `1.1.2.64`,
    `amdxdna` in-tree; full output in [docs/baseline.md](docs/baseline.md#npu).
  - ☑ `xrt-smi validate` (archive `xrt_smi_strx.a` from `Xilinx/VTD` `a51edafd80`, user-local): gemm, latency,
    throughput all PASSED in default power mode. Warm: no-op round trip ~51–53 µs average (cold first run 81 µs),
    ~93 000 op/s, INT8 GEMM ~28–31 TOPS (cold 4.2). Details in [docs/baseline.md](docs/baseline.md#npu).
  - ◐ Report the plugin/XRT mismatch to Arch / CachyOS packaging: drafted in
    [docs/packaging-report-xrt-plugin-amdxdna.md](docs/packaging-report-xrt-plugin-amdxdna.md), not filed.
- ☑ Run code on the NPU from Rust. Route changed 2026-12-13: not ONNX through the Vitis AI EP (needs AMD's Ryzen AI SDK,
  Ubuntu 24.04 / Python 3.12 / XRT 2.26, i.e. a container: against the user's native-only and Rust-only rules) but
  **mlir-aie compiled natively** (Peano `clang++` + `aiecc`, no Python) and dispatched through XRT from Rust. Libraries:
  repo `xrt` 2.25 + rebuilt `xrt-plugin-amdxdna` (system); `mlir_aie` 1.5.0 + `llvm_aie` 22 wheels unpacked into
  `~/.local/share/g14d/npu/mlir-aie-venv` (build-time only, fetched with the user's approval). Shared crate
  `crates/g14d-npu`; contract in [docs/npu-architecture.md](docs/npu-architecture.md).
- ☑ Ubuntu container fallback: not needed (native route works).
- ☑ Dispatch latency from Rust (`g14d-npu` example `npu-dispatch`, default power mode): empty (AMD `nop.elf`) back to
  back p50 56 µs / p99 81 µs; once per 8 ms hop p50 119 µs / p99 540 µs (clocks drop between hops); tiny (int8 1×1
  conv 32×32 64→64) p50 103 µs / p99 135–167 µs, bit-exact. Paced tail is what an NPU denoiser must budget for.
- ☐ Shared runtime worker in `g14d-npu` (deadline + CPU fallback), and two processes holding NPU contexts at once
  (face root service + mic user daemon): measure.
- ☑ NPU without XRT: crate `g14d-xdna` talks to the in-kernel `amdxdna` driver with ioctls on `/dev/accel/accel0`
  (no libxrt, no C++, only `libc`; [design + numbers](docs/npu-xdna-direct.md)). Runs both packagings: xclbin +
  instruction stream (mic) and AIE2P full ELF with control-code patching (face, `ops::chain`); **bit-exact against
  XRT on all 11 installed designs**, same latency, same or less CPU, fewer threads. `g14d_npu::host` uses it
  (feature `xdna`; mic and face build with it), XRT kept as fallback (`xrt` / `npu-xrt`, `G14D_NPU_HOST=xrt`). The mic
  PipeWire process idles at 10 MB instead of 36–68 MB. Packaging, install and CI no longer need XRT (2026-12-14):
  the face package builds with `npu` and has no `xrt` dependency; `g14d-git` has neither `xrt` nor
  `xrt-plugin-amdxdna`. The mic's DPDFNet2 designs are full ELFs too (2026-12-14): `g14d-mic-setup` builds them
  without `xclbinutil` (checked with `AIE_XCLBINUTIL` pointing nowhere), bit-exact against the xclbin builds (3
  designs, 50 dispatches each), same latency; old xclbin caches still load until the next setup replaces them. No
  XRT dependency is left in any package. Left: drop the model and `malloc_trim` on the worker's idle release
  (`rt.rs`).
- ☐ `sudo xrt-smi configure --pmode performance` (user runs it): does it remove the paced-dispatch tail?
- ☑ Compile our own model and run it from Rust, no Python (Peano clang + aiecc native, Rust builder; 2026-12-13):
  whole DTLN in one dispatch per 8 ms hop, output vs ONNX Runtime 48.4 dB, DNSMOS identical, 32 ms latency,
  CPU 1.2–1.9 % vs 6.5–7.1 % of one core live-paced, NPU hop p50 ~0.69 ms ([docs/npu-rust.md](docs/npu-rust.md)).
  ☐ battery power, ☐ multi-core layout.

### 1b. Candidates

| Candidate | Runs on | Note | CPU bench |
|---|---|---|---|
| GTCRN | NPU, CPU | 48K params, ONNX, streaming variant, 16 kHz (needs resampling), MIT | ◐ measured: 32.0 ms delay, 2.5 % of a core |
| DeepFilterNet3 | NPU (if ops map), CPU | 48 kHz, Rust implementation, heavier, MIT/Apache-2.0 | ⚠ download (LADSPA 52.7 MB or ONNX 8 MB) |
| DTLN | NPU, CPU | LSTM, MIT; **runs whole on the NPU** (own kernel) | ◐ measured: 32.0 ms delay; CPU 1.7 % (ORT, back to back); live-paced ORT 6.5–7.1 % vs NPU 1.2–1.9 % |
| RNNoise | CPU | system `librnnoise` 0.2 (installed); `nnnoiseless` is the pure-Rust option | ◐ measured: 20.0 ms delay, 0.44 % of a core |
| WebRTC NS + AGC + AEC | CPU | built into PipeWire `module-echo-cancel`; the only one with echo cancellation | ◐ NS measured: 7.0 ms delay, 0.08 % of a core |

NPU variants are quantized (BF16 / INT8) and checked for ops silently falling back to CPU.

### 1c. Benchmark (`bench/mic`)

- ◐ Harness `bench/mic` (Rust, no network crates; engines implement `Denoiser`): `latency`, `noise`, `timing` (with a
  PipeWire-quantum adapter simulation), `eval`, `run`. Raw numbers in `bench/mic/results/`.
- ◐ Test set (designed; recording protocol in [docs/mic-benchmark.md](docs/mic-benchmark.md); no speech on the machine yet):
  - Synthetic: clean speech mixed digitally with noise (laptop fan at Performance profile, keyboard typing, café, HVAC)
    at several SNRs, so a clean reference exists.
  - Real: recordings from the internal mic in the same scenarios, plus speaking while the speakers play (echo).
  - Record the mixer gains used (Capture and Internal Mic Boost are both at +30 dB at baseline; check for clipping and
    noise floor first).
- ◐ Metrics:
  - Quality with reference: PESQ (☐, needs download), STOI (◐ implemented, cross-check vs pystoi pending), SI-SDR (☑).
  - Quality without reference: DNSMOS on the real recordings (◐ scorer ported, waits for recordings); blind ABX listening (☐).
  - Latency: algorithmic latency (☑ measured by cross-correlation) + measured end-to-end through PipeWire, at the default
    quantum (1024) and a low one (☐). Found: 480-sample engines need +448 samples (9.3 ms) of adapter delay at every
    power-of-two quantum; a quantum that is a multiple of 480 removes it (to confirm live).
  - Cost: CPU % of one core, p99 time per frame, missed deadlines (◐ offline: RNNoise, WebRTC, GTCRN, DTLN), battery power draw (☐).
- ☐ Publish `bench/mic/RESULTS.md` with the table and the decision.

### 1d. Integration

- ◐ `g14d_denoise::Denoiser` trait (real-time safe: no blocking, no allocation). Bench-only backends (RNNoise,
  WebRTC NS) live in `bench/mic`; nothing in the shipping crate until a choice has numbers.
- ☑ DPDFNet2 in `g14d_denoise::dpdf` (pure-Rust CPU path with AVX2, NPU path in 3 dispatches); `rt::Threaded` runs it
  on a worker: the audio thread only moves samples, a late hop passes the input through, an NPU error switches to the CPU.
- ☑ LADSPA plugin `g14d_denoise` (crate `g14d-mic`) and the daemon's "G14 Mic" filter-chain (passive capture, so the
  mic opens only while something records), `dev.thanhnn.G14d1.Mic` on the bus, GUI engine ids. Checked with
  `tools/verify/mic.sh` and `tools/verify/mic-daemon.sh` (private source, private bus).
- ◐ Installed for the owner and measured live (91 ms at quantum 1024, 4–5.5 % CPU on the NPU engine); battery power not
  measured yet.
- ☑ Default input: G14 Mic, set by the owner's choice (WirePlumber remembers it); internal mic level 35 %.
- ☑ Listen live: `Monitor` on the bus and the GUI's "Listen live" section (hear G14 Mic, compare cleaned / original).

## Phase 2 — Speakers: rebuild the measured response

Source data: `zephyrus-g14-linux-migration/dolby-capture/data2` (commit `a8a823f`). Priority presets: **Dynamic** (default)
and **Game + Performance**.

### Done

- ☑ `g14d-core::measured`: level gains at −60…−1 dBFS, attack/release, dialog and correlation values for the 18 phase-2
  states plus Voice.
- ☑ `g14d-core::preset`: presets Off, Dynamic, Game + Performance, Movie, Music, Voice → measured state → chain.
- ☑ `g14d-core::biquad`: RBJ coefficients and magnitude response (same family as PipeWire's `bq_*`).
- ☑ `tools/fit_eq.py` (standard-library Python) generates `g14d-core/src/fitted.rs` (then `cargo fmt`):
  - Intelligent EQ + dialog enhancer as one per-channel `bq_*` cascade (3–6 bands), fitted to the mono sweep
    (`ref_both`); fit error 0.25–0.4 dB RMS.
  - Virtualizer as a **mid/side widener** (side signal filtered by 3–6 `bq_*` bands, recombined with `mixer`), fitted to
    the side/mid ratio of the uncorrelated pink-noise run (side +10 dB below 800 Hz, −9 dB near 4 kHz, 0 dB above 6 kHz).
    Mono content passes untouched, which removed the old crossfeed/leveler double count; the leveler gains only lose
    the EQ's 1 kHz gain.
- ☑ `g14d-core::filter_chain`: renders `libpipewire-module-filter-chain` config (`g14 speaker render <preset>`);
  every preset passes PipeWire's own parser (`spa-json-dump`).
- ☑ `g14d-dsp` (LADSPA, plain Rust, labels `g14d_leveler` / `g14d_limiter`):
  - Leveler: stereo-linked 10 ms RMS detector, measured static curve, expander taper to 0 dB at −90 dBFS so silence is
    not lifted, attack/release smoothing in dB. Matches the measured curve within 0.5 dB on steady sines.
  - Limiter: 1.5 ms look-ahead (72 samples at 48 kHz), sliding minimum + moving average; full-scale noise held at the
    −0.3 dBFS ceiling. `Output level` control (0..1) ramped per sample over 10 ms, used to fade around preset switches.
- ☑ Offline verification in a real PipeWire filter-chain, rerun with `tools/verify/verify.sh` (isolated
  `pipewire -c filter-chain.conf`, private null sink removed afterwards, the recorder checked to be on its monitor, nothing
  to the speakers), tones at −20 dBFS against the Windows data:

  | Preset | Mono shape (RMS / max, dB) | Side − mid (RMS / max, dB) | Level steps −60…−1 dBFS at 1 kHz (RMS / max, dB) |
  |---|---|---|---|
  | Dynamic | 0.31 / 0.6 | 0.37 / 0.9 | 0.13 / 0.27 |
  | Game · Performance | 0.26 / 0.5 | 0.52 / 1.1 | 0.21 / 0.34 |
  | Game · Balanced | 0.91 / 1.4 | 0.44 / 0.9 | 0.25 / 0.39 |
  | Game · Detailed | 0.87 / 1.6 | 0.71 / 1.7 | 0.14 / 0.21 |
  | Game · Warm | 0.67 / 1.3 | 0.69 / 1.7 | 0.16 / 0.26 |
  | Game · IEQ off | 0.38 / 1.0 | 0.63 / 1.1 | 0.22 / 0.35 |
  | Movie · Balanced | 0.73 / 1.6 | 0.58 / 0.9 | 0.09 / 0.14 |
  | Movie · Detailed | 0.66 / 1.2 | 0.53 / 1.0 | 0.43 / 0.56 |
  | Movie · Warm | 0.43 / 0.8 | 0.59 / 1.2 | 0.33 / 0.51 |
  | Movie · IEQ off | 0.33 / 0.6 | 0.56 / 1.0 | 0.51 / 0.73 |
  | Music · Balanced | 0.58 / 0.9 | 0.02 (bypassed) | 0.07 / 0.14 |
  | Music · Detailed | 0.68 / 1.5 | 0.02 (bypassed) | 0.03 / 0.07 |
  | Music · Warm | 0.60 / 1.4 | 0.02 (bypassed) | 0.48 / 0.99 |
  | Music · IEQ off | 0.56 / 0.9 | 0.01 (bypassed) | 0.01 / 0.02 |
  | Voice | 0.46 / 0.9 | 0.05 (bypassed) | 0.30 / 0.51 |
  | Custom | 0.72 / 1.2 | 0.60 / 1.2 | **1.08 / 1.44** |
  | Custom · leveler off | 0.63 / 1.1 | 0.53 / 0.9 | 0.28 / 0.47 |
  | Custom · virtualizer off | 0.73 / 1.7 | 0.23 / 0.5 | **1.04 / 1.38** |
  | Custom · virtualizer and leveler off | 0.63 / 1.2 | 0.13 / 0.4 | 0.25 / 0.46 |

  All 19 within ±2 dB on shape and side − mid. Levels are within ±1 dB except Custom with the leveler on: from −12 dBFS
  up the Linux chain is 1.1–1.4 dB louder than Windows (−60: −1.1, −40: −0.4, −24: +0.8, −12: +1.3, −6: +1.1,
  −1: +1.4 dB). Listed under technical debt.

  Same numbers with the fixed graph (`bq_raw` slots) as with the earlier per-preset graph.

  Linear columns use flat leveler gains; side − mid is ~1.5 dB lower with the leveler on, because a pure side tone
  comes out of the widener 10 dB louder (the Windows run had mid and side present together).

### To do

- ☑ Check the kernel speaker fix (CS35L56 woofers on DAC1), read only on 7.3.8-1-cachyos: the bass speaker pin 0x17 is
  on DAC 0x02 only (in-driver connection), so the remap is active; `AMP1 Speaker` / `AMP2 Speaker` 400/448 = 0.00 dB,
  `Speaker` 0 dB, `Bass Speaker` on. Listened 2026-12-15 (owner's yes, G14 Speakers at
  30 %, 100 / 200 Hz at −6 dBFS, left and right alone): both woofers play. Details in [docs/speaker-linux-measurements.md](docs/speaker-linux-measurements.md).
- ◐ **Listen on the real speakers** (Dynamic and Game + Performance first) at safe volume: installed and running
  since 2026-12-12, owner listening. Checklist: A/B Off vs Dynamic (level-matched), bass at 30/50/70 %, 2–5 kHz
  harshness (`music`, `voice`), film dialogue vs explosions (pumping), quiet passages at 10–20 % (noise lifted by the
  leveler), clicks while switching, rattles with `python3 -I tools/listen/sweep.py` (90 s log sweep and 1/3-octave
  steps at −20 dBFS, written to `~/.local/share/g14d/listen/`, time→frequency table printed).
  Watch for limiter pumping, harshness from +24 dB leveler boost, and the amps' own protection kicking in.
- ☑ Measure the Linux speaker path with the same loopback method as on Windows (null-sink monitor = the APO's digital
  output) and replay the full Windows test program (`program2`) through it: `bench/speaker` (Rust port of
  `analyze2.py`, same `features.json` keys). Dynamic, Game · Performance, Game · Balanced, Music, Voice. Linux − Windows
  (RMS / max, dB) — full tables and the reading per feature in
  [docs/speaker-linux-measurements.md](docs/speaker-linux-measurements.md):

  | Feature | Dynamic | Game · Perf | Game · Bal | Music | Voice |
  |---|---|---|---|---|---|
  | EQ shape, sweep −20 dBFS | 0.36 / 1.1 | 1.86 / 4.6 | 1.78 / 5.1 | 0.66 / 1.7 | 0.76 / 1.8 |
  | Leveler, 1 kHz sweep −60…−1 dBFS | 0.40 / 0.9 | 1.33 / 3.6 | 1.03 / 2.7 | 0.15 / 0.3 | 0.44 / 0.8 |
  | Leveler on steady pink noise | 1.48 / 2.6 | 3.18 / 6.4 | 2.20 / 4.7 | 1.89 / 2.3 | 1.16 / 1.7 |
  | Pink-noise spectrum at −24 dBFS (adaptive EQ) | 2.66 / 3.9 | 2.44 / 6.1 | 2.47 / 4.1 | 2.49 / 4.3 | 1.49 / 1.9 |
  | Pink −40 dBFS RMS, steady gain W / L | +7.1 / +4.8 | +8.1 / +21.8 | +10.1 / +22.1 | +4.9 / +2.2 | +0.6 / +3.0 |
  | Dialog: speech − SSN at 4 kHz, W / L | +1.4 / −0.1 | −0.7 / −3.1 | −1.1 / −3.0 | +0.1 / −0.4 | +3.1 / −0.6 |
  | Virtualizer: side − mid, ρ = 0 | 0.55 / 1.1 | 0.61 / 1.4 | 0.58 / 1.3 | off | off |
  | Anti-phase input: level W / L | −0.3 / +9.1 | +2.7 / +10.1 | +5.8 / +10.8 | off | off |
  | Limiter: −1 dBFS at 1 kHz / 10 kHz | +0.1 / −3.8 | +0.2 / −1.1 | +0.8 / +1.4 | +0.1 / −3.7 | +0.0 / −7.1 |

  On the sine sweeps the chain is within target (Dynamic, Music, Voice). What a static chain does not reproduce:
  Windows' EQ adapts to the signal (Music: +8 to +9 dB at 63–125 Hz on pink noise, +3 to +4 on the sweep); its leveler
  gives broadband noise much less than its sine curve on Game (+8 / +10 instead of +22 at −40 dBFS RMS: on Linux quiet
  hiss is lifted ~12 dB more); the speech-aware dialog lift (up to 3.7 dB at 4 kHz on Voice) is missing; Windows folds
  anti-phase content to in-phase and keeps a hard-panned source in its speaker (Dynamic crosstalk −28 dB vs −4.4 dB on
  Linux); at loud levels Windows keeps the highs (up to 7 dB more at 10 kHz). Listen for these first.
- ☑ Close the biggest replay gaps (2026-12-15, offline replay with the shipping crates, identical to PipeWire; all 19
  presets in [docs/speaker-linux-measurements.md](docs/speaker-linux-measurements.md)):
  - Leveler: band-loudness detector (ten octave bands, weights and exponent per preset), slow / fast gain times,
    curve refitted to Windows' sweeps at six frequencies, steady noise, steps and speech (`g14d_core::leveler_fit`,
    `bench/speaker fitall`). The 10 kHz gap was the leveler's broadband loud-level gain, not the limiter.
  - Dialog: speech-gated 4 kHz shelf in the leveler plugin (syllable-onset rate in the voice band); on for Voice and
    Custom, 0 on sweeps, noise and tones. CPU while playing 1.5–1.6 % of a core at quantum 1024 (Off: 1.4), 2.4–2.6 % at 256 (Off: 1.5); idle 0.
  - Virtualizer steering (`g14d_steer`, after the widener): anti-phase input folded into phase at −4.3 dB as on
    Windows (ρ −1.00 → +0.98, level +3…+6 → −3…−4 dB re in-phase; W −3.5…−4.0), hard-panned sources kept in their
    speaker in Dynamic (crosstalk −4 dB → below −60 dB; W −7…−28), dry above 7 kHz on virtualizer presets (crosstalk
    at 10 kHz −27 → −41…−59 dB; W −57). Side − mid for uncorrelated noise 0.55–0.62 → 0.75–0.87 dB RMS. PipeWire matches the simulator
    (≤ 0.4 dB); about +0.2 % of one core at quantum 1024. `verify.sh --linear` now switches the fold off (its side
    tones are anti-phase): side − mid 0.42–0.67 dB RMS.
  - Cost: `verify.sh` level steps (steady 1 kHz sines against the Windows sine table) 0.13–0.25 → 1.40–2.90 dB RMS,
    since the curve now fits noise, sweeps and steps together.

  | Linux − Windows | Dynamic | Game · Perf | Game · Bal | Movie · Bal | Music | Voice | Custom |
  |---|---|---|---|---|---|---|---|
  | 1 kHz sweep −60…−1 dBFS, RMS | 0.40 → 0.98 | 1.33 → 1.56 | 1.03 → 1.94 | 1.21 → 1.76 | 0.15 → 1.28 | 0.44 → 0.76 | 2.30 → 1.97 |
  | Steady pink, 10 levels, RMS | 1.48 → 0.94 | 3.18 → 2.38 | 2.20 → 1.91 | 2.28 → 3.20 | 1.89 → 0.94 | 1.16 → 0.63 | 3.24 → 3.07 |
  | Level steps, RMS | 1.26 → 1.06 | 8.54 → 3.41 | 6.80 → 3.11 | 7.75 → 4.24 | 2.70 → 0.79 | 1.32 → 0.55 | 11.12 → 4.63 |
  | Pink −40 dBFS RMS, gain (W) | +4.8 → +6.0 (+7.1) | +21.8 → +14.6 (+8.1) | +22.1 → +16.3 (+10.1) | +24.0 → +19.4 (+11.0) | +2.2 → +4.2 (+4.9) | +3.0 → +1.0 (+0.6) | +25.2 → +16.7 (+7.8) |
  | Bed ducking (W) | −0.9 → −2.4 (−1.3) | −8.8 → −3.4 (−2.4) | −8.5 → −4.3 (−4.2) | −9.9 → −5.4 (−4.7) | +0.1 → −1.4 (−2.3) | −0.3 → +2.2 (+1.3) | −9.4 → −2.9 (−2.7) |
  | Speech − SSN at 4 kHz (W) | −0.1 → −0.3 (+1.4) | −1.8 → +1.2 (−0.7) | −1.1 → −0.2 (−1.1) | −1.4 → +0.7 (−0.8) | −0.1 → −0.4 (+0.1) | +0.1 → +4.3 (+3.1) | −1.9 → +2.8 (+2.5) |
  | 10 kHz at −1 dBFS | −3.8 → −0.9 | −1.1 → +0.0 | +1.4 → +2.2 | +1.3 → +1.4 | −3.7 → −0.2 | −7.0 → −0.2 | −0.0 → +0.2 |

  Still open: Game, Movie and Custom stay 3–4.6 dB RMS off on steps and Movie on steady noise (the low step plateau
  gets 6–9 dB more than Windows); Dynamic's dialog bump (1.3–1.7 dB at 2–4 kHz) needs a peaking lift, not the shelf;
  the 1 kHz sweep row of Music and Dynamic moved from 0.15–0.40 to about 1 dB RMS. Not yet heard on the speakers.
- ◐ Install path: the daemon loads the chain itself (no file in `~/.config/pipewire`), `LADSPA_PATH` from
  `speaker.ladspa_path`. User-level install done by hand for listening; a package (`/usr/bin`, `/usr/lib/ladspa`,
  `/usr/lib/systemd/user`) is still to do. Default sink set once with `pactl set-default-sink g14d.speaker.input`
  (WirePlumber remembers it; if g14d stops, WirePlumber falls back to the hardware sink).
- ☑ Volume after the chain, as on Windows (endpoint volume after the APO): the virtual sink's volume drives two gains
  after the limiter (`capture.volumes`), the stream's software volume stays at 1.0, and preset switches keep it.
  Checked with a −40 dBFS tone: 100 % → 50 % is −18.0 dB (cubic), Dynamic adds +4.5 dB at 50 % as measured on
  Windows. The hardware sink stays at 100 %. Whether Dolby's leveler on Windows saw the volume (volume-aware
  levelling) is not known; check by listening at low volume.
- ☑ One filter-chain config per preset in `presets/speaker/` (20 files, `tools/speaker-presets.sh`, `--check` compares
  with the current build; all pass `spa-json-dump`). The daemon does not read them.
- ☑ Preset switching on the running filter, no reload. The graph is the same for every preset (10 `bq_raw` EQ slots
  per channel, 6 on the widener's side signal, widener always present, unused slots identity; Off is a flat set of
  values). Click-free sequence (`g14 speaker switch <preset>`, what the daemon will send): set the limiter's
  `Output level` to 0 (the plugin ramps it per sample over 10 ms), wait 60 ms, apply all new values while muted, wait
  60 ms, ramp back to 1. Measured with `tools/verify/run.sh --switch` on a steady −40 dBFS tone:

  | Switch | One `Props` update (`--switch-hard`) | Fade sequence (`--switch`) |
  |---|---|---|
  | Off → Game + Performance | no click (largest step 1.0× the tone's own) | no click (1.0×) |
  | Game + Performance → Music | mild click (3.3×) | no click (1.0×) |
  | Gap | none | 115–155 ms of silence |

  Off passes the tone unchanged (−40 → −40 dBFS); after the switch the level settles where Windows measured it.
- ☑ Latency and CPU (`tools/verify/perf.sh`, isolated chain, 30 s pink noise; `clock.quantum` here is 1024): the chain
  adds **72 samples = 1.50 ms** at 256, 1024 and 2048 in all six presets measured (the limiter's look-ahead; no extra
  quantum). CPU of the filter-chain process 0.7–1.3 % of one core while playing, DSP 0.4–1.2 % of each cycle, RSS
  ~12 MB; **0 % idle** (PipeWire suspends it; the installed chain: 0 ticks in 10 s, 9.4 MB). At quantum 256 pw-top
  counted 1–8 xruns on the isolated chain in 4 of 6 runs, none at 1024 / 2048: check the installed chain at 256.

### Features measured on Windows but not offered yet

- ☑ Every measured state is a preset (20 with Off): Dynamic; Game with Performance mode, or with IEQ Detailed /
  Balanced / Warm / Off; Movie and Music with the four IEQ settings; Voice; Custom with the Surround virtualizer and
  Volume leveler toggles. `SpeakerPreset` exposes `profile()`, `ieq()` and `name()` so a UI can group them as Windows
  does. Earlier ids keep working (`movie` = Movie · Balanced). Fits: EQ 0.25–0.44 dB RMS, widener 0.26–0.44 dB RMS.
  Custom's EQ sliders (Custom 1–3) were not measured (low priority for the owner) and are not offered.
- ☐ Dialog enhancer as its own speech-aware stage. Today it is folded into the static EQ at the level it was measured
  (−20 dBFS sweep), so it is always on and does not react to speech.
- ☐ Signal-adaptive behaviour between 1 and 5 kHz: the hard-panned one-channel sweep disagrees with the mono sweep and
  the noise run by up to 20 dB (Dynamic), so Dolby steers or adapts there. Not modelled; would need a dynamic stage
  in `g14d-dsp`. Decide by listening first.
- ☐ Level-dependent EQ: the `lvl_*` sweeps hold a frequency response per input level. Not checked whether Intelligent
  EQ changes with level; only the 1 kHz gain is used.
- Headphones: out of scope until the speaker chain is done.

### Technical debt (speakers)

- The switch's 60 ms waits assume the largest quantum (2048). The daemon (`g14d`, now running them) can read the running quantum and wait
  "ramp + 2 blocks" instead, which would shorten the 115–155 ms gap at the default quantum.
- Runtime switching writes coefficients for 48 kHz (`g14 speaker controls` / `switch`); the daemon must use the graph's
  actual rate. The initial config carries coefficients for 44.1–192 kHz.
- The leveler sits after the EQ and widener, so its detector sees EQ'd and widened signal: wide or bass-heavy content
  is levelled slightly harder than the 1 kHz mono measurement. Decide by listening and the full-program replay whether
  to move the detector before the linear part (side-chain) or leave it.
- `fitted.rs` records the measurement commit (`fitted::SOURCE_COMMIT`) and `python3 -I tools/fit_eq.py --check`
  regenerates and compares it; nothing runs the check automatically yet (CI, Phase 0). The fit needs the sibling
  checkout of `zephyrus-g14-linux-migration`.
- The fitted curves are evaluated at 48 kHz (`preset::SAMPLE_RATE`). PipeWire builtins take Hz so the filters stay
  right at other rates, but the predicted curves and tests assume 48 kHz.
- `Target::ga403wm_speakers()` hard-codes the ALSA sink name; the daemon should find the speaker sink by its port
  (`analog-output-speaker`) instead.
- Custom with the Volume leveler on is 1.1–1.4 dB louder than Windows from −12 dBFS up (the only preset outside ±1 dB
  on levels). Likely the leveler's high-level gains for this state; check the measured 1 kHz gains against the fitted
  EQ at 1 kHz before changing the leveler.
- LADSPA unique IDs 7140601 / 7140602 are self-assigned, not registered.
- `MeasuredState::dialog_2k_db` and `rho_uncorrelated` are no longer used by the chain (kept as data).

## Phase 3 — Display: per-app colour profiles

Needs the factory ICC files from the Windows backup (`GA403WM_1002_834C419C*.icm`, `ASUS_DCIP3`, `ASUS_DisplayP3`,
`ASUS_sRGB`); they stay outside the repo (`~/.local/share/g14d/backup/`).

What Umbriel 1.0.0 can do at runtime on the OLED (`eDP-1`, Samsung ATNA40CU05-0), checked 2026-12-14 with commands
that only set runtime overrides, each undone with `config unset` (afterwards `umbriel color` matched the state before:
HDR on, no ICC):

| What | How | Measured |
|---|---|---|
| ICC per output | `umbriel config set output.eDP-1.color_profile '"<path>"'` (a TOML string: the quotes are needed) | ~40 ms, no blank |
| ICC actually used | only with HDR **off** and `sdr_gamut = "srgb"`; `umbriel color` then says `mapping staged: yes`. With HDR on the profile is read (its primaries show) and ignored | — |
| HDR on / off | `config set output.eDP-1.hdr '"on"'` / `'"off"'`: a modeset | 1.18–1.22 s, panel blank |
| HDR `auto` | from SDR it stays SDR until an HDR surface asks | 30 ms |
| Undo | `config unset <key>`: the config file value applies again; `config-get` says whether a value is an override | — |
| Focus | `subscribe` to `windows`: the whole window list (app id, output, `focused`, `content_type`) at once, then on every change | — |

- The IPC socket is `$UMBRIEL_SOCKET` (`/run/user/1000/umbriel-wayland-0.sock`): one JSON line per request,
  `{"cmd":"config-set","args":["output.eDP-1.hdr","\"off\""]}`, `{"cmd":"subscribe","events":["windows"]}`; replies
  `{"ok":…}` / `{"err":"…"}`. Read from what the `umbriel` CLI sends (a fake socket), not documented: it may change
  with Umbriel releases. g14d talks to it directly; a resident `umbriel subscribe` child would cost 18.5 MB RSS.
- The per-panel ICC (`GA403WM_1002_834C419C.icm`) loads but Umbriel reports `resolved edid` for it: it falls back to
  the EDID primaries (probably no tags it can use). sRGB, DCI-P3 and Display P3 resolve to their own primaries.
- Umbriel maps sRGB content to the primaries the ICC describes. That is not the same as Windows GameVisual, which
  switches the whole look; whether the result matches by eye is still to check on the panel.

- ☑ `g14d-core::display`: factory ICC list with ids, HDR modes, app-id rules where each part may stay as configured
  (case-insensitive, trailing `*` = prefix), rules as one state-file line, the overrides a profile needs and the
  `config-set`/`config-unset` calls between two states, window-list parsing and a focus tracker (a launcher, the
  lock screen or a notification taking focus does not flip the profile; closing the app does). `g14d-core::json`:
  a small JSON reader (no serde in the workspace). Unit-tested.
- ☑ Daemon (`crates/g14d/src/display.rs`): follows focus, applies after `display.hold_ms` (default 1000), switches
  back by unsetting, or by putting back an override that was there before g14d. Its own overrides are recorded in
  `$XDG_RUNTIME_DIR/g14d/display-overrides`, so after a crash the next start restores them; SIGTERM/SIGINT/SIGHUP
  restore before exit. Config keys `display.enabled`, `display.output` (`eDP-1`), `display.hold_ms`,
  `display.icc_dir` (default `~/.local/share/g14d/icc`, then `~/.local/share/g14d/backup/linux-migration-backup/icc`).
  D-Bus `dev.thanhnn.G14d1.Display`: `Rules`, `Enabled`, `IccProfiles()`, `FocusedApp`, `OpenApps`, `ActiveRule`,
  `Applied`, `Connected`, `LastError`, `Output`, `HoldMs`, `IccDir`.
  Checked against the running Umbriel on a private bus (ICC-only rule, so nothing blanked): Edge focused → applied
  after the 500 ms hold set for the test (80–172 ms for the calls), a 150 ms Alt-Tab changed nothing, focus back →
  restored, SIGTERM → restored, `kill -9` then a restart → restored from the record.
- ☑ GUI: the Display tile says what applies now; its dialog edits the rules (ICC and HDR per app id, picked from
  open apps or typed), the switch, and explains ICC-needs-HDR-off and the blank.
- ☐ Look at each ICC on the panel with HDR off (sRGB, DCI-P3, Display P3, Monochrome) and compare with Windows.
- ☐ Measure the hold time that stops quick Alt-Tab from blanking the screen with the owner (1000 ms is a guess;
  an HDR switch blanks for ~1.2 s, an ICC-only switch is not visible as a flash).
- ☑ Installed for the owner (rebuild + `systemctl --user restart g14d`, 2026-12-14): connected to Umbriel, no rules yet.
- ☑ CLI: `g14 display status | rules | rule <app> <icc> <hdr> | unrule <app> | icc | on | off` (`-` leaves a part as
  configured; a rule for an app already listed is changed in place). Checked against the daemon on a private bus.
- ☐ Maybe: use `content_type` (`video`, `game`) from the window list as a rule, for apps without a fixed app id.

## Phase 4 — Daemon, CLI, tray

- ◐ `g14` CLI (offline only): `g14 speaker list`, `render <preset>`, `controls <preset>` (one Props update),
  `switch <preset>` (click-free fade sequence), `measured <preset>` (Windows gains, used by `tools/verify`).
- ◐ `g14d` user daemon, speaker part done and checked with `tools/verify/daemon.sh` (private session bus, null sink):
  - runs the filter-chain as a child `pipewire -c filter-chain.conf` with a private config dir under
    `$XDG_RUNTIME_DIR/g14d`, `PR_SET_PDEATHSIG` so it never outlives the daemon, restarts it within 2 s if it stops,
    refuses to start a second copy of the same node;
  - `dev.thanhnn.G14d1.Speaker`: `ListPresets() → a(sss)`, `SetPreset(s)` (click-free fade, about 140 ms round trip
    measured), properties `Preset` (emits change), `Running`, `LastError`; unknown ids → `InvalidArgs`;
  - remembers the preset in the state file, starts with Dynamic when there is none;
  - config keys `speaker.enabled`, `speaker.sink`, `speaker.node_prefix`, `speaker.description`, `speaker.ladspa_path`;
  - `packaging/systemd/g14d.service` (`Type=dbus`), installed as a user unit on the owner's machine and running.
  - Display rules done (Phase 3). To do: mic backend selection; set the default sink from the daemon (today it is a one-off
    `pactl`); graph rate and quantum from PipeWire instead of 48 kHz / 60 ms waits;
    `SetPreset` blocks the bus thread for the ~120 ms of the fade.
- ◐ CLI against the daemon: `g14 speaker get`, `g14 speaker set <preset>`, `g14 display …`, `g14 defaults` done; `g14 mic status`
  to do.
- ◐ Tray `g14d-tray` built (enabled by `g14 setup` when Noctalia is missing); not checked on a desktop without Noctalia.
- ◐ Idle cost, measured over 60 s (release build, nothing playing, private bus): `g14d` 0 CPU ticks (< 0.02 %), RSS
  4.2 MB; its filter-chain child 0 ticks, RSS 10.2 MB. CPU while audio plays through the chain is still to measure
  (Phase 2).

### Install (end users)

- ☑ `install.sh`: user-level install into `~/.local` from a release bundle (downloads the latest
  `g14d-x86_64-linux.tar.gz`, checks its SHA-256), from an unpacked bundle, or from a checkout (`--build`); records
  the files it installs, removes ones an upgrade dropped, restarts running services, `--uninstall`.
  Tested in a sandbox home with stub `pactl`/`systemctl` (install, upgrade, tampered bundle refused, uninstall leaves
  no files) and for real on the owner's machine (replaced the hand install; volume and default sink unchanged).
- ☑ `g14 setup` / `g14 setup --undo`: model check (GA403WM, else speaker processing off unless `--force`), enable
  `g14d.service`, default sink at the current volume with the speakers at 100 %, previous default saved for undo;
  tray unit when Noctalia is not installed.
- ☑ `packaging/arch/PKGBUILD` (`g14d-git`): builds and passes its `check()` with `makepkg` (offline, local clone); not
  installed with pacman yet, not on the AUR.
- ☑ First tagged release `v0.1.0` (2026-12-15): version bumped, `packaging/release/publish.sh` on this machine (bundle, SHA-256, `install.sh` on the release page).
- ☑ Release `v0.2.0` (2026-12-16): adds G14 Camera (Phase 8). Its model, `v4l2loopback` and NPU design are a manual
  setup ([studio-effects.md](docs/studio-effects.md#setup)).
- ☑ Release `v0.2.1` (2026-12-16): mic and camera keep up on a loaded machine, no black first frames. `g14d-mic-setup`
  has to run again after the update.
- ☑ Release `v0.3.0` (2026-12-19): G14 Mic / G14 Camera as the default devices (Settings → General, `g14 defaults`),
  face unlock in sunlight (lit/dark pairs by neighbour brightness), a face miss never counts as a failed password,
  About with the author credit and Sponsors link (`g14 about`). Face users rebuild the package (`packaging/face`).
- ☑ Release `v0.4.0` (2026-12-23): lens-like background blur with cleaner edges; the Click to Do button in
  Settings → General. The app stays in its own repository. For it `g14d-npu` got HardSwish, nearest ×2, several
  columns, several entry points in one context and a context priority; the mic and camera results on the NPU stayed bit-identical.
- ☐ Check that Noctalia loads plugins from `/usr/share/noctalia/plugins` (the package's location; it reads
  `XDG_DATA_DIRS`, not tested).
- ☐ The bundle is built on CachyOS (glibc of this machine), so it runs only on current Arch-based systems (it no
  longer needs XRT). Fine for a G14-only app; say so on the release page.

## Phase 5 — GUI

The GUI is a settings window opened now and then; the daemon and the tray (StatusNotifierItem over D-Bus) need no GPU.
So the toolkit is judged on cost while open and on never waking the NVIDIA GPU, not on idle cost when closed.

Docs review (2026-12-12, docs and web only, nothing built). **Proposal: iced 0.14 on its tiny-skia software renderer;
runner-up Slint 1.17 on its software renderer.** To be confirmed by the benchmark below.

| | iced 0.14 | Slint 1.17 | GPUI Kit 0.13 (Zed's GPUI) |
|---|---|---|---|
| Renderer on Linux | wgpu or tiny-skia (software), `ICED_BACKEND` | Skia, FemtoVG (GL / wgpu), Skia-software, software; `SLINT_BACKEND` | wgpu (Vulkan) only, no documented software fallback |
| Wakes the NVIDIA GPU? | Not in software mode (inference, to measure); wgpu needs the workaround below | Same as iced | Always Vulkan: needs the workaround |
| Layer shell (quick panel) | `iced_layershell` (third-party, active) | third-party `layer-shika` only | in upstream GPUI; unverified in the kit's pinned GPUI |
| Idle | 0.14 redraws only when needed | redraws on property changes | redraws on request (inference); empty wgpu window reported ~100 MB |
| EQ curve, meters | `canvas` with `Cache` (cached curve, meter redrawn per frame) | `Path` element | best chart API (`Plot`, scales) |
| Licence for MIT g14d | MIT | Royalty-free 2.0 with an "About Slint" notice, or GPLv3 binaries | Apache-2.0 (unverified) |
| Maturity | pre-1.0, breaking release ~yearly; COSMIC desktop uses it | stable 1.x, ~quarterly; 1.17 adds `SystemTrayIcon` | fast-moving, pinned to GPUI |

Left out: Rune (still `0.0.0-dev` snapshots), libcosmic (COSMIC-bound, git-only), Dioxus native / Xilem / Freya
(alpha; Xilem needs GPU compute), egui (workable fallback, non-native look), relm4 / gtk4 (solid fallback with
`gtk4-layer-shell`, but C stack and GTK 4.16+ defaults to Vulkan).

Why software rendering: **NVIDIA's Vulkan driver wakes the dGPU when any Vulkan instance is created**, even if the app
then picks the iGPU; loader filters reportedly do not help, only keeping the NVIDIA ICD out of the list does
(`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json` or `VK_LOADER_DRIVERS_SELECT`). Sources: NVIDIA and
CachyOS forums, Arch wiki "Vulkan". A software renderer never loads GPU libraries; any GPU-rendered GUI must set that
variable before it starts. Risk of software rendering: a full 2880×1800 repaint at 60 fps may cost too much CPU if the
toolkit repaints more than the meter; the benchmark decides.

Possibly better for the quick panel: Noctalia is believed to be Quickshell (Qt/QML) based (unverified); a Noctalia
plugin talking to the g14d D-Bus API may beat any Rust layer-shell window.

Findings on this laptop:

- The Radeon iGPU (`0000:65:00.0`) is PCI class `0x0380` (display controller), not `0x0300` (VGA). Code that picks
  "the first VGA device" picks the NVIDIA GPU (`0000:64:00.0`).
- The NVIDIA GPU is runtime-active at idle: Umbriel and Stremio hold `/dev/nvidia*` open. So "does the GUI wake the
  dGPU" cannot be read from `runtime_status`; check instead that the GUI process never opens `/dev/nvidia*`.
  Why Umbriel keeps the dGPU awake is a battery question for the compositor, outside g14d (noted under Open questions).

- ☑ (superseded: iced chosen and built in the iced GUI branch, merged 2026-12-13; no Slint benchmark was run) Benchmark iced and Slint (GPUI Kit only if wanted) with the same small window: 6 presets, a 10-band EQ curve
  (~512 points, log axis) redrawn only when a slider moves, a 60 fps meter on fake data, a 20-row table, dark theme.
  iced in tiny-skia and wgpu (+ `VK_DRIVER_FILES`) mode, Slint in software and Skia/FemtoVG mode. Measure:
  - time to first frame; VmRSS after 5 s and VmHWM;
  - CPU idle with the window open (target < 0.5 %), CPU with the meter at 60 fps at 2880×1800 and at 150 % scale;
  - dGPU contact: `/proc/<pid>/fd` and `/proc/<pid>/maps` must show no `nvidia`; dGPU `runtime_status` (only
    meaningful once Umbriel stops holding it);
  - stripped release binary size, clean build time, one-line rebuild time; fractional scaling at 125 % and 150 %.
  Downloads needed (rough estimate, ask first): iced ~250–350 crates, ~150–250 MB sources, 1.5–3 GB `target/`;
  Slint similar (more if Skia fetches prebuilt binaries); GPUI Kit ~500–700 crates, ~400–600 MB, 4–8 GB `target/`.
- ◐ Settings window (`g14d-gui`, ROG look approved 2026-12-13): one screen, no side menu (layout A of
  `docs/mockups/dashboard-brainstorm.html`, chosen 2026-12-13). Live card (CPU temperature gauge from `k10temp`,
  package power from `amdgpu` PPT, three fans from the `asus` hwmon, read once a second while the window is open),
  mode card, sound, microphone and face unlock cards, battery / GPU / keyboard / display tiles. The pages
  (Performance with fan curves and power limits, GPU, Battery, Lighting, Audio, Microphone, Face unlock, Display,
  General) open as dialogs over the dimmed screen; Esc or a click outside closes them. Per-app display rules wait for
  Phase 3.
- ☑ Renderer, measured 2026-12-14 (`G14D_GUI_BENCH_HZ=15`, window 2840×1760, release build): tiny-skia repainted a
  dialog that scrolls in 13–65 ms a frame (face page; the camera check came out jerky), the dashboard in 0.5 ms, a
  see-through backdrop over the dashboard in about 44 ms. Now wgpu on the Radeon iGPU (`VK_DRIVER_FILES` limited to
  `radeon_icd.json`, `WGPU_BACKEND=vulkan`, set by the app): about 2 ms a frame everywhere, camera check 2.6 ms; no
  `nvidia` file descriptor or mapping in the process; 68 MB RSS (software: 59 MB); 0.5 % CPU with the window open and
  idle. tiny-skia stays as the fallback. Dialogs draw on a solid backdrop, not over the dashboard.
- ◐ Quick panel: Noctalia plugin `thanhnn/g14d` and an Umbriel popover (`g14d-shell`); the tray (`g14d-tray`) for
  desktops without Noctalia.

## Phase 6 — Gaps in asusctl (only if confirmed)

- ☐ Check the Slash / lightbar on GA403WM: does `asusctl slash` actually drive it?
- ☐ List anything else asusctl cannot do on this model. Prefer upstream patches to asusctl over code in g14d.

## Phase 7 — Face login with the IR camera (research first)

Goal: use the GA403WM's IR camera for a Howdy-style face unlock, written from scratch in Rust (Howdy itself is Python +
dlib; its design is the reference, not its code). It has to work natively with this machine's login path: greetd +
noctalia-greeter, the Noctalia lock screen under Umbriel, `sudo`, polkit prompts, and the GNOME keyring. Password
always remains the fallback. Face unlock is a convenience, not a stronger factor; that is said plainly in the UI and docs.

What this machine has (checked 2026-12-12, read-only):

| Piece | Found |
|---|---|
| IR camera | `ASUS FHD webcam: ASUS IR camera`, USB `13d3:52ba` (IMC Networks), `/dev/video2`, `GREY` 640×400 only (RGB camera is `/dev/video0`, MJPG up to 1920×1080) |
| Greeter | `greetd 0.10.3` running `/usr/bin/noctalia-greeter-session` as user `greeter` (`noctalia-greeter 1.7.2`) |
| greetd PAM | `/etc/pam.d/greetd`: `system-local-login` + `pam_gnome_keyring.so` (auth optional, session `auto_start`) |
| Lock screen | `noctalia 5.7.0` ships `/usr/lib/noctalia/noctalia-pam-helper`; its strings suggest it uses the `login` PAM service (to verify) |
| sudo PAM | `/etc/pam.d/sudo` → `system-auth` (`pam_faillock` + `pam_unix`) |
| Keyring | `gnome-keyring 51.1`. The only keyring is `Default_keyring` (encrypted, created 2026-12-12 after login); there is **no `login` keyring**, and `pam_gnome_keyring` only auto-unlocks the one named `login`, so today it is probably not unlocked at login even with a password (to verify). `/etc/pam.d/passwd` has `pam_gnome_keyring`, so `passwd` keeps a `login` keyring in sync |

### 7a. Hardware

- ☑ Does the IR emitter light up when `/dev/video2` streams, or does it need a UVC extension-unit control to switch it on
  (what `linux-enable-ir-emitter` does)? **It works out of the box** (2026-12-12): plain streaming gives alternating
  lit (mean grey ~73) / dark (mean 0) frames, Windows Hello style; no XU write needed. See
  [baseline.md → Cameras](docs/baseline.md#cameras) and [docs/face-unlock.md](docs/face-unlock.md).
- ◐ Record frame rate, exposure behaviour, and how the camera reacts to sunlight / darkness / glasses in
  `docs/baseline.md`. Sunlight measured 2026-12-19: dark frames 73–115, lit 94–143, lit face 51–83 % clipped ([face-unlock.md](docs/face-unlock.md#bright-daylight-2026-12-19)). Done: 15 fps fixed (7.5 lit/s), no exposure control, auto exposure settles in ~0.8 s, open → first
  frames ~260 ms. Glasses measured 2026-12-14 (one face per look, 7c). Still to do with the user: sunlight, full dark.
- ◐ Privacy: the camera must never stream outside an auth attempt or enrollment (design: socket-activated service that
  opens the camera per attempt only); check whether the webcam LED lights for the IR stream (needs the user to look).

### 7b. Design (write it down before code)

- ◐ Where the check runs (written up in [docs/face-unlock.md](docs/face-unlock.md#4-design-phase-7b); found that
  `noctalia-pam-helper` runs as the user and polkit's helper is a sandboxed root service, so two sockets). The PAM module is loaded into `sudo`, greetd, polkit and the lock helper, so it must be tiny
  and must not trust anything the user can write. Plan: a `pam_g14face.so` (Rust `cdylib`, `pam_sm_authenticate`) that
  asks a **root-owned system service** over a root-only socket; the service owns `/dev/video2`, the models and the
  enrolled templates (`/var/lib/g14d/face/`, root 0600). Not the per-user g14d daemon.
- ◐ Pipeline (model survey with licences done, [face-unlock.md §2](docs/face-unlock.md#2-models); shortlist YuNet
  (MIT) + SFace (Apache-2.0), both official ONNX + INT8; InsightFace / AdaFace / EdgeFace weights are non-commercial;
  models downloaded 2026-12-13; layer-by-layer NPU analysis done — target path mlir-aie/IRON, runtime = Arch XRT only, see [face-unlock.md](docs/face-unlock.md#comparison-for-g14d); **SFace int8 runs on the NPU** — 27 layers in one dispatch, bit-exact vs the Rust reference, 7.0 ms/frame (shared `g14d-npu` host) + 1.2 ms CPU Gemm, cosine vs fp32 ≥ 0.993, [measured](docs/face-unlock.md#measured-sface-int8-on-the-npu-whole-network-from-rust-2026-12-13); **YuNet int8 runs on the NPU** too (bit-exact; one dataflow device of 17 cores: 0.59 ms, was 5.8 ms layer by layer), and the whole pipeline (YuNet NPU → align → SFace NPU → Gemm) takes 16.4 ms/frame p50, [measured](docs/face-unlock.md#measured-yunet-int8-on-the-npu-and-the-whole-pipeline-on-the-npu-2026-12-13); still to do: per-layer stage cost, Gemm off fp32 CPU, threshold, FAR/FRR): IR frame → face detection → alignment → embedding → cosine distance against enrolled templates, plus a
  liveness check (IR reflectance / several frames). Candidate models in ONNX. **Target: run on the NPU** (decided 2026-12-13); CPU is the
  baseline and fallback while NPU ONNX is blocked (Phase 1a). Plan in [face-unlock.md](docs/face-unlock.md#npu-target). Check each model's **licence** — many face-recognition weights are non-commercial only.
- ◐ Timeouts and no-camera cases: give up after ~2–3 s, return `PAM_AUTHINFO_UNAVAIL` (never `PAM_AUTH_ERR`, so
  `pam_faillock` does not count it), skip over SSH, when the lid is closed, or when the camera is busy. Done 2026-12-15:
  no match is `PAM_AUTHINFO_UNAVAIL` too, the module waits 3.0 s at most (was 3.5), lid closed returns at once; faillock
  counts no face result (test + installed service: 0 records, camera busy → password in 196 ms). Still to try with the
  user: covered camera and stopped service on sudo, polkit, lock screen, greetd ([fallback](docs/face-unlock.md#fallback-the-password-always-runs-faillock-never-counts-the-face-2026-12-15)).
- ◐ PAM conversation: send a `PAM_TEXT_INFO` ("Looking for your face…"). Verify how noctalia-greeter and the Noctalia
  lock screen show it, and whether they start the PAM conversation before a key is pressed (otherwise face unlock
  only starts after Enter). Sent (sudo shows it). Sources read 2026-12-15: the lock helper drops `PAM_TEXT_INFO` (the
  lock screen uses logind `Unlock` anyway); the greeter shows it in its status line and still sends the password;
  both start PAM on submit only. Greeter without `quiet` still to try on the machine.
- ◐ **Keyring.** Decided with the user 2026-12-12: **face only, everywhere, greeter included.** Personal machine, one
  user, one enrolled face; the password stays only as the emergency fallback (camera broken, service down).
  The login keyring is encrypted with a password; face login types none, so `pam_gnome_keyring` has nothing to
  unlock it with. Options weighed: (1) password at the greeter — rejected by the user; (3) empty keyring password —
  keyring stored in plain text, readable by anyone who boots this disk from a USB stick (no disk encryption here);
  (2) **chosen for research:** a random keyring password (not the login password) sealed to this machine's TPM2 with
  `systemd-creds`; after a face match the root service unseals it and the PAM module sets `PAM_AUTHTOK`, so
  `pam_gnome_keyring` unlocks the keyring as if it had been typed. To check:
  - TPM2 present (`/dev/tpmrm0`, version 2). Secure Boot is **off** and nothing is measured (`bootctl`: Measured OS no),
    so a PCR policy has nothing to bind to: the seal then only stops a disk taken out of this laptop, not a USB boot on
    it. Binding to PCR 7 needs Secure Boot on (a user decision, outside g14d).
  - Root is btrfs on `nvme0n1p2`, **not encrypted**; the keyring password is the only thing protecting stored secrets
    at rest.
  - PAM order: in `/etc/pam.d/greetd` a `sufficient` face module would end the auth stack before
    `pam_gnome_keyring.so` runs; it needs `[success=N default=ignore]` to jump over `pam_unix` to the keyring line.
    Proposed: change `auth include system-local-login` to `auth substack system-local-login` (a substack counts as one
    module for jumps) and put `[success=1 default=ignore] pam_g14face.so` above it; exact file in
    [face-unlock.md](docs/face-unlock.md#pam-stacks-the-user-installs-these-g14d-prints-them-and-keeps-the-originals-for-uninstall).
    To test on the machine.
  - How to set the keyring password to the sealed value once (Seahorse / Secret Service `ChangeLock` prompt), and
    create the `login` keyring that does not exist yet.
- ☐ Which services get face auth, as a user setting: lock screen, sudo, polkit, greeter. Each is one
  `auth sufficient pam_g14face.so` line above the existing `include`; g14d prints the exact lines and the user installs
  them (sudo is theirs). An uninstall must restore the original files.

### 7c. Prototype and measure

- ☑ Enrollment from the CLI and the GUI, one face per look (2026-12-14): `g14 face add-look glasses|no-glasses`, `g14 face
  look <id> <look>`, `g14 face list` shows look and samples; the GUI asks the look and suggests the missing one. The
  templates file is v2 (a look byte per face); v1 files load with the look taken from the name. Matching takes the
  best score over all faces, on the NPU as before. Measured with `examples/face-score` (StartPreview, per-frame best
  cosine, 3 × 6 s ≈ 130 frames per case) and 5 × `g14 face test`:

  | Case | One look ("Glasses", 2026-12-13) | Both looks (no-glasses added 2026-12-14) |
  |---|---|---|
  | Without glasses | p50 0.61–0.67, min 0.555, test 0.66–0.72 | p50 0.84–0.92, min 0.774, test 0.81–0.87 |
  | With glasses | p50 0.69–0.80, min 0.517, test 0.64–0.84 | p50 0.70–0.73, min 0.539, test 0.68–0.75 |
  | Another person (2 polkit attempts, 2.5 s each) | — | best 0.372 and 0.390: no match |

  The no-glasses look was enrolled minutes before its measure, same light: optimistic. One impostor, two attempts, is
  not a false-accept rate; the threshold stays 0.50 (0.11 above that person's best; the owner's lowest frame, 0.539, is
  0.15 above it). Details: [face-unlock.md](docs/face-unlock.md#one-face-per-look-glasses-on-and-off-2026-12-14).
- ☐ Benchmark before choosing models: false-reject rate over ≥100 genuine attempts (light, dark, glasses, angles),
  false-accept against other faces and printed / on-screen photos, time from PAM call to result (p50/p99), CPU vs NPU.
  Numbers committed under `bench/face/`. Needs the downloads in [face-unlock.md §5](docs/face-unlock.md#5-downloads-needed-for-the-benchmark)
  YuNet + SFace downloaded 2026-12-12 to `~/.local/share/g14d/face/models/` (sha256 verified); `onnxruntime-cpu` to be
  installed by the user; optional NC `buffalo_s` not fetched.
- ☐ Test each path on the machine: sudo in a terminal, polkit prompt, Noctalia lock screen, greetd login; and that a
  broken camera or service never locks the user out (password still works, no faillock hits).

### 7d. Implementation

Two stages. Stage 1 (sudo, polkit, lock screen) needs only the service, the module and one PAM line each. Stage 2
(greeter + GNOME keyring) also needs the TPM-sealed keyring password. Stage 1 comes first; neither needs the other's
code beyond the shared service.

Shared pieces:
- ☑ PAM module `pam_g14face.so` (`crates/pam-g14face`, branch `claude/face-pam-b37732`, 2026-12-13). Protocol v1,
  `catch_unwind`, `MSG_NOSIGNAL`, `PAM_RHOST` / `SSH_CONNECTION` / `off` refuse before connecting. Tests run real
  Linux-PAM (`pam_start_confdir`) against a scripted fake service as a normal user (18 pass). Built with
  `cargo build --profile pam` (panic = unwind). Behaviour as built: [face-unlock.md §4](docs/face-unlock.md#pam-socket-protocol-v1-2026-12-13).
- ◐ Root service `g14d-faced` (built 2026-12-13, `crates/g14d-face/src/bin/g14d-faced.rs`; tested end to end as the
  user with `--user` and installed as root (`packaging/face/install.sh`); idle exit not implemented, it stays up once started): socket-activated (`g14d-faced.socket` with `root.sock` 0600 and `user.sock` 0666 under
  `/run/g14d-face`), speaks protocol v1, checks `SO_PEERCRED` (root.sock: peer uid 0; user.sock: uid of `<user>` =
  peer uid), opens the camera only during an attempt, runs YuNet + SFace on the NPU (CPU fallback), stops at
  `<timeout_ms>`, exits after idle. Templates in `/var/lib/g14d/face/<uid>.tpl` (root 0600, embeddings only).
- ◐ Liveness as a gate with a pass criterion: refuse printed photos and photos on a screen (IR reflectance, lit/dark
  frame difference, several frames); measured in 7c, not just described. Cues and the measuring tool built 2026-12-15
  (`src/liveness.rs`, `examples/face-liveness`, 0.16 ms per pair on the CPU); the measurement with the user (≥ 30
  genuine, phone / screen / print) and the criterion are still to do.
- ☑ Enrollment path the service owns (D-Bus, used by the GUI page and `g14 face enroll|list|test|rename|remove|status`) (D-Bus `dev.thanhnn.G14d.Face`, polkit `enroll-self`), used by `g14 face enroll`
  and the GUI page.
- ◐ Install / uninstall (`packaging/face/`: `install.sh`, and a PKGBUILD `g14d-face` that builds, passes its
  checks and is installed with pacman on this machine since 2026-12-13 (31 files, `pacman -Qk` clean); removal warns about PAM lines and a face-login keyring; PAM files are
  never edited, so there is nothing to restore): `.so` to `/usr/lib/security/pam_g14face.so` (root 0755), units, `/var/lib/g14d/face`;
  packaged (PKGBUILD) so nothing is copied by hand. Uninstall restores the user's original PAM files. The user runs
  every step that needs root.

Stage 1 — sudo, polkit, lock screen (no secret, `user.sock` or `root.sock` without `SECRET`):
- ☑ sudo: `auth sufficient pam_g14face.so` above the include in `/etc/pam.d/sudo`; test in a terminal. Works
  2026-12-13 with the installed service: no password, match 0.76 in 508 ms.
- ☑ polkit (2026-12-13: `pkexec` with no password, match 0.84 in 387 ms; the helper sandbox reaches `root.sock`): copy `/usr/lib/pam.d/polkit-1` to `/etc/pam.d/polkit-1`, add the line; check that the
  `polkit-agent-helper-1` sandbox (`ProtectSystem=strict`, `RestrictAddressFamilies=AF_UNIX`) can still `connect()` to
  `/run/g14d-face/root.sock`.
- ☑ Lock screen (2026-12-13): noctalia starts PAM only on submit, so `g14d-faced` unlocks through logind instead:
  locked → key press or touch → face → `Session.Unlock`; measured match 0.74 in 643 ms, no password. Resume from
  suspend not tried yet. The PAM `login` line stays as a fallback after the password. Was: confirm `noctalia-pam-helper` uses the `login` service (it runs as the user, so `user.sock`), add the
  line, and check whether it starts PAM before a key is pressed (else face starts only after Enter). The `login`
  line also applies to text-console login.
- ☐ For each: camera unplugged / service stopped / NOMATCH → the password prompt still works and `pam_faillock` is not
  hit.

Stage 2 — greeter + GNOME keyring (done 2026-12-13, measured at boot):
- ☑ `g14d-face-keyring setup` moves the existing `login` keyring to a random password (gnome-keyring
  `ChangeWithMasterPassword`) and prints a recovery key; `restore` moves it back; `recovery-key` shows the key again.
  The GUI's Face unlock page has the same (branch `claude/iced-gui-0c0749`).
- ☑ Sealed with `systemd-creds --with-key=tpm2`, no PCRs (a firmware change must not lock the keyring), in
  `/var/lib/g14d/face/<uid>.keyring.cred`. `pam_g14face.so keyring` asks for it on `root.sock` (`G14FACE1 SECRET`,
  root peers only) after the face or password lines, so both logins open the keyring.
- ☑ greetd stack (`packaging/face/greetd.pam`): face `quiet` with `[success=1]` over a `substack` of the password
  stack, then `keyring`, then `pam_gnome_keyring`. At boot: Enter on an empty field → match 0.67 in 652 ms → desktop
  with `login` and `Default_keyring` unlocked.
- ☐ Test a password login (camera covered) also opens the keyring, and no faillock entry after a face login.
- ☐ Enter is still needed: noctalia-greeter starts PAM only on submit. Starting PAM when the greeter shows needs an
  upstream change (MIT).

## Phase 8 — G14 Camera: camera effects on the NPU

Goal: a virtual camera "G14 Camera" with effects on the XDNA2 NPU; the real camera runs only while an app reads it.
The mic keeps its deadline first. Design and sources: [docs/studio-effects.md](docs/studio-effects.md).

- ☑ 8a. Research (2026-12-16): effects and order, `v4l2loopback` over a PipeWire node (Chrome 159 does not list the
  node by default, measured), model shortlist, CPU budget (decode + composite prototype 5.8 ms at 720p, 10.5 ms at 1080p).
- ☑ 8b. Segmentation (2026-12-16): Longpipe `small` chosen on recorded frames (IoU to MODNet 0.962, MediaPipe 0.541);
  int8 body on the NPU in one 2.5 ms dispatch, bit-exact with the Rust reference, IoU 0.994 to fp32; new CNN planner
  `g14d_npu::ops::cnn`; fp32 ends on the CPU, 0.95 ms.
- ☑ 8c. Background blur (2026-12-16): crate `g14d-camera`; 30 fps at 720p, 11 ms added, 27 % of one core, NPU 2.6 ms a
  frame; idle 0 wakeups and no NPU context; 0 late mic hops in 5 × 30 s.
  Steadier mask (2026-12-16): flicker in still places 0.0011 → 0.0003, bags and chairs behind the person blurred;
  seven small models up to December 2026 compared, Longpipe `small` kept ([table](docs/studio-effects.md#small-models-up-to-december-2026-measured)).
- ☑ 8d. D-Bus `Camera`, child process of the daemon, saved state, `g14 camera`, GUI tile and page with live view.
- ☑ 8e. Automatic framing from the person mask, no second network (head centre within 0.2 % of YuNet's, median).
  Third look with the owner (2026-12-16, approved): the head keeps 38 % of the height near and far, eased like a camera
  operator; on the webcam a person who moved back went from a share of 0.28 to 0.36–0.38 in a few seconds.
- ☑ 8f. Portrait light from the same mask (0.4 ms).
- ☑ 8h. Default devices (2026-12-19): `MakeDefault` on `Mic` (G14 Mic the configured default source, the one before
  restored when off; the capture names a real device so it never records itself; measured before / on / off) and on
  `Camera` (G14 Camera first in the `user_preference_ranking` of Chromium-family profiles, measured in Edge 159 and
  Chrome 159; a running browser waits until it quits); General page and `g14 defaults` ([default-devices.md](docs/default-devices.md)).
  To do: PipeWire camera portal apps (G14 Camera has no WirePlumber node: probed at boot before g14d opened it), Firefox.
- ☐ 8g. Eye contact: research only, last.

## Housekeeping

- ☑ `packaging/xrt-plugin-amdxdna/` build output (1.7 GB) deleted on 2026-12-14, after XRT was removed; only the
  PKGBUILD is kept for the record (g14d no longer needs XRT).

## Open questions

- Does the AMD NPU stack work on Arch without Ubuntu libraries, and at what per-frame latency?
- Can Umbriel change ICC / HDR per output at runtime?
- Do Umbriel / Noctalia support StatusNotifierItem tray and wlr-layer-shell for a quick panel?
- Is the static fit good enough by ear, or does the adaptive 1–5 kHz behaviour matter on real content?
- Why does Umbriel keep the NVIDIA GPU open (runtime-active at idle), and what does it cost on battery?
- Face unlock: does the IR emitter need a UVC control to turn on, and can the keyring be unlocked without the typed password
  (TPM-sealed secret) without weakening it?
