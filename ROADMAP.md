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
- ◐ `g14d-core`: measured dynamics of all 19 states, preset → chain mapping, RBJ biquad maths, fitted linear part
  (`fitted.rs`, generated) and a filter-chain generator (`g14 speaker render <preset>`). Every preset renders a config
  that PipeWire's own parser accepts (`spa-json-dump`).
- ◐ `g14d-dsp`: LADSPA plugin in plain Rust (no dependencies), labels `g14d_leveler` and `g14d_limiter`.
  - Leveler: stereo-linked 10 ms RMS detector, measured static curve, expander taper to 0 dB at −90 dBFS so silence is
    not lifted, attack/release smoothing in dB. Matches the measured curve within 0.5 dB on steady sines.
  - Limiter: 1.5 ms look-ahead (72 samples at 48 kHz), sliding minimum + moving average, so no sample exceeds the ceiling.
- ◐ Linear part with PipeWire built-ins, fitted by `tools/fit_eq.py` (standard-library Python) from the Windows captures:
  - Intelligent EQ + dialog enhancer as one per-channel `bq_*` cascade (3–6 bands), fitted to the mono sweep
    (`ref_both`); fit error 0.25–0.4 dB RMS.
  - Virtualizer as a **mid/side widener** (side signal filtered by 3–6 `bq_*` bands, recombined with `mixer`), fitted to
    the side/mid ratio of the uncorrelated pink-noise run (side +10 dB below 800 Hz, −9 dB near 4 kHz, 0 dB above 6 kHz).
    This replaces the out-of-phase crossfeed: mono content passes untouched, so the old crossfeed/leveler double count
    is gone, and the leveler gains only lose the EQ's 1 kHz gain.
  - Not a static filter on Windows: the hard-panned one-channel sweep does not agree with the mono sweep and the
    noise run between 1 and 5 kHz (up to 20 dB in Dynamic), so Dolby adapts to the signal there. The static fit follows
    the mono sweep and the noise run, which are closer to real programme material.
- ◐ Verification in a real PipeWire filter-chain (isolated `pipewire -c filter-chain.conf`, private null sink, the
  recorder checked to be on its monitor, nothing to the speakers), tones at −20 dBFS against the Windows data:

  | Preset | Mono shape (RMS / max) | Side − mid (RMS / max) | Level steps −60…−1 dBFS at 1 kHz |
  |---|---|---|---|
  | Dynamic | 0.31 / 0.6 dB | 0.37 / 0.9 dB | within 0.3 dB |
  | Game + Performance | 0.26 / 0.5 dB | 0.52 / 1.1 dB | within 0.3 dB |
  | Movie | 0.73 / 1.6 dB | 0.58 / 0.9 dB | — |
  | Music | 0.58 dB | 0.02 dB (no widener) | — |
  | Voice | 0.46 dB | 0.05 dB (no widener) | — |

  Linear columns use flat leveler gains; side − mid is ~1.5 dB lower with the leveler on, because a pure side tone
  comes out of the widener 10 dB louder (the Windows run had mid and side present together).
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
