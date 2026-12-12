# Roadmap

Every phase ends with a measurement or a check on the GA403WM itself. A choice is not "done" until its numbers are committed.

Legend: ☐ not started · ◐ in progress · ☑ done

## Phase 0 — Repository and baseline

- ☑ Cargo workspace, README, roadmap.
- ☑ Record the baseline of this machine in `docs/baseline.md`: kernel, PipeWire/WirePlumber versions, ALSA controls of the
  ALC285 + CS35L56, the default mic and speaker nodes, asusctl version.
- ☐ Decide the D-Bus name and config location (`~/.config/g14d/config.toml`).

## Phase 1 — Microphone: benchmark first, NPU first

Goal: choose the noise-suppression engine from data, not opinion. Raw (unprocessed) mic is not a candidate.

### 1a. Bring up the NPU

- ◐ Install `xrt` and `xrt-plugin-amdxdna` (both in the CachyOS repos); confirm `xrt-smi examine` sees the Strix NPU.
  The repo plugin (2.21.75) is ABI-incompatible with repo XRT (2.25): 0 devices found. Fixed by rebuilding the plugin
  from `amd/xdna-driver` matched to the exact XRT commit ([packaging/xrt-plugin-amdxdna](packaging/xrt-plugin-amdxdna/PKGBUILD),
  userspace only, in-tree `amdxdna` kernel driver kept): the plugin now loads. Next blocker: `xrt-smi` needs to lock 64 MB but
  the user's memlock limit was 8 MB; user added to the `realtime` group (memlock unlimited), pending re-login.
  Still to do: report the mismatch to Arch packaging.
  Already confirmed on this machine: `amdxdna` loaded, `/dev/accel/accel0` present, firmware `amdnpu/17f0_10` loaded.
- ☐ Run a trivial ONNX model on the NPU from Rust (`ort` crate, Vitis AI / AMD EP, `load-dynamic`).
  AMD only supports Ubuntu 24.04 officially, so record exactly which libraries were needed and from where.
- ☐ If the native route fails, try the same model in an Ubuntu 24.04 container (distrobox) to separate "NPU can't do it"
  from "Arch packaging can't do it".
- ☐ Measure per-inference dispatch latency (p50 / p99) for an empty and a tiny model. This sets the floor for any NPU denoiser.

### 1b. Candidates

| Candidate | Runs on | Note |
|---|---|---|
| GTCRN | NPU, CPU | 48K params, ONNX, streaming variant, 16 kHz (needs resampling) |
| DeepFilterNet3 | NPU (if ops map), CPU | 48 kHz, Rust implementation, heavier |
| DTLN | NPU, CPU | LSTM; likely partial CPU fallback on NPU |
| RNNoise (nnnoiseless) | CPU | pure Rust, very light |
| WebRTC NS + AGC + AEC | CPU | built into PipeWire `module-echo-cancel`; the only one with echo cancellation |

NPU variants are quantized (BF16 / INT8) and checked for ops silently falling back to CPU.

### 1c. Benchmark (`bench/mic`)

- ☐ Test set:
  - Synthetic: clean speech mixed digitally with noise (laptop fan at Performance profile, keyboard typing, café, HVAC)
    at several SNRs, so a clean reference exists.
  - Real: recordings from the internal mic in the same scenarios, plus speaking while the speakers play (echo).
- ☐ Metrics:
  - Quality with reference: PESQ, STOI, SI-SDR.
  - Quality without reference: DNSMOS on the real recordings; blind ABX listening.
  - Latency: algorithmic latency + measured end-to-end through PipeWire.
  - Cost: CPU % of one core, p99 time per frame, missed deadlines, battery power draw.
- ☐ Publish `bench/mic/RESULTS.md` with the table and the decision.

### 1d. Integration

- ☐ Implement the chosen backend(s) behind `g14d_denoise::Denoiser`; real-time thread never blocks
  (NPU work runs on a worker with a one-frame deadline and a CPU fallback).
- ☐ Expose it as a PipeWire virtual source ("G14 Mic"); WirePlumber makes it the default input.

## Phase 2 — Speakers: rebuild the measured response

Source data: `zephyrus-g14-linux-migration/dolby-capture/data2`. Priority presets: **Dynamic** (default) and **Game + Performance**.

- ☐ Check the kernel speaker fix (CS35L56 woofers on DAC1): both woofers play, `AMP speaker` control level.
- ☐ Measure the Linux speaker path with the same loopback method as on Windows (PipeWire monitor), so curves compare directly.
- ◐ `g14d-core`: measured dynamics of all 19 states, preset → chain mapping, RBJ biquad maths, crossfeed gain from the
  measured correlation, and a filter-chain generator (`g14 speaker render <preset>`). Every preset renders a config that
  PipeWire's own parser accepts (`spa-json-dump`). Intelligent EQ is not fitted yet (empty).
- ◐ `g14d-dsp`: LADSPA plugin in plain Rust (no dependencies), labels `g14d_leveler` and `g14d_limiter`.
  - Leveler: stereo-linked 10 ms RMS detector, measured static curve, expander taper to 0 dB at −90 dBFS so silence is
    not lifted, attack/release smoothing in dB. Matches the measured curve within 0.5 dB on steady sines.
  - Limiter: 1.5 ms look-ahead (72 samples at 48 kHz), sliding minimum + moving average, so no sample exceeds the ceiling.
  - Loaded in a real PipeWire filter-chain (Game + Performance preset, private null sink, no audio to the speakers):
    −40 dBFS in settles near −20 dBFS out, full-scale noise is held at −0.3 dBFS.
  - Known issue for the verification loop: the measured 1 kHz gains already include the virtualizer's effect on a
    centred (L = R) signal, and the crossfeed also lowers centred content (about −3 dB at k = 0.31), so the two are
    partly counted twice. The in-band crossfeed gain is also underestimated (see `Crossfeed::from_correlation`).
- ☐ Linear part with PipeWire built-ins: Intelligent EQ (`param_eq` / `bq_*`), dialog enhancer (`bq_peaking`),
  virtualizer (low-passed out-of-phase crossfeed with `mixer`).
- ☐ Dynamic part in `g14d-dsp` (LADSPA): volume leveler matching the measured curves (+23…+26 dB at −40 dBFS for Movie/Game,
  +4.5 dB for Dynamic, attack < 0.1 s, release ≈ 0.45–0.7 s) and a peak limiter capped at 0 dBFS.
- ☐ Generate one filter-chain preset per profile into `presets/speaker/`.
- ☐ Verification loop: replay the Windows test program on Linux, compare to the Windows captures, tune until within ±2 dB
  (EQ) and ±1 dB (leveler static curve).
- ☐ Preset switching by changing control values on the running filter (no reload, no dropout); measure the switch.

## Phase 3 — Display: per-app colour profiles

Needs the factory ICC files from the Windows backup (`GA403WM_1002_834C419C*.icm`, `ASUS_DCIP3`, `ASUS_DisplayP3`, `ASUS_sRGB`).

- ☐ Check what Umbriel 1.0 allows at runtime. Known so far: `umbriel msg subscribe windows,outputs` streams JSON events,
  so focus changes can be followed. Not yet known: whether ICC and HDR can change without a config reload (`config-replace`).
- ☐ Try switching ICC and HDR on the OLED and check the result (visible change, blanking time, HDR ↔ ICC limits).
- ☐ Rules in config: app id → ICC + HDR mode, with a default. Example: `mpv` → DCI-P3 + HDR auto, `darktable` → sRGB.
- ☐ Debounce focus changes so quick Alt-Tab does not flash the screen.

## Phase 4 — Daemon, CLI, tray

- ☐ `g14d` user service (systemd `--user`): owns presets, display rules, mic backend selection; D-Bus API for clients.
- ☐ `g14` CLI: `g14 speaker set dynamic`, `g14 mic status`, `g14 display rules`.
- ☐ Tray (StatusNotifierItem via `ksni`); check that Noctalia shows it.
- ☐ Measure idle CPU and RSS of the daemon.

## Phase 5 — GUI

- ☐ Pick the toolkit by measurement on this laptop: startup time, idle CPU, RSS, 60 fps spectrum cost.
  Candidates from research: iced 0.14 (current favourite), Slint, GPUI Kit. Rune is too new (first release pending).
- ☐ Settings window: speaker presets with live EQ curve, mic engine and level meter, per-app display rules.
- ☐ Optional quick panel (layer-shell) or a Noctalia plugin talking to the g14d D-Bus API.

## Phase 6 — Gaps in asusctl (only if confirmed)

- ☐ Check the Slash / lightbar on GA403WM: does `asusctl slash` actually drive it?
- ☐ List anything else asusctl cannot do on this model. Prefer upstream patches to asusctl over code in g14d.

## Open questions

- Does the AMD NPU stack work on Arch without Ubuntu libraries, and at what per-frame latency?
- Can Umbriel change ICC / HDR per output at runtime?
- Do Umbriel / Noctalia support StatusNotifierItem tray and wlr-layer-shell for a quick panel?
- Speaker presets on headphones: out of scope until the speaker chain is done.
