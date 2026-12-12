# Roadmap

Every phase ends with a measurement or a check on the GA403WM itself. A choice is not "done" until its numbers are committed.

Legend: ☐ not started · ◐ in progress · ☑ done · ⚠ blocked

## Status at a glance

Last reviewed 2026-12-12.

| Area | Done | Next | Blocked on |
|---|---|---|---|
| Repo, baseline | Workspace, README (EN/VI), baseline of this machine | D-Bus name, config location | — |
| NPU bring-up | Plugin rebuilt for XRT 2.25 and loads | `xrt-smi examine` with unlimited memlock | Re-login (`realtime` group not active yet, `ulimit -l` = 8192) |
| Mic | `Denoiser` trait only | NPU smoke test, then benchmark | NPU bring-up |
| Speakers | Measured model, fitted EQ + widener, LADSPA leveler/limiter, offline checks in PipeWire | Listen on the real speakers, fixed graph topology, install path | — |
| Display | Rules + debouncer types (`g14d-core::display`), untested at runtime | Check what Umbriel can switch at runtime | ICC files are local only |
| Daemon / CLI / tray / GUI | `g14 speaker list` / `render` (offline) | Daemon after the speaker chain is stable | — |

Nothing is installed on the system by g14d yet. Every speaker test so far ran in an isolated PipeWire filter-chain feeding a
private null sink.

## Phase 0 — Repository and baseline

- ☑ Cargo workspace (edition 2024, no external crates so far), README in English and Vietnamese, roadmap, MIT licence.
- ☑ Record the baseline of this machine in `docs/baseline.md`: kernel, PipeWire/WirePlumber versions, ALSA controls of the
  ALC285 + CS35L56, the default mic and speaker nodes, NPU, display, asusctl state.
- ☐ Decide the D-Bus name and config location (`~/.config/g14d/config.toml`).
- ☐ CI: `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test` on every push.

## Phase 1 — Microphone: benchmark first, NPU first

Goal: choose the noise-suppression engine from data, not opinion. Raw (unprocessed) mic is not a candidate.

### 1a. Bring up the NPU

- ◐ Install `xrt` and `xrt-plugin-amdxdna` (both in the CachyOS repos); confirm `xrt-smi examine` sees the Strix NPU.
  - ☑ Confirmed: `amdxdna` loaded, `/dev/accel/accel0` present, firmware `amdnpu/17f0_10` loaded.
  - ☑ The repo plugin (2.21.75) is ABI-incompatible with repo XRT (2.25): 0 devices found. Fixed by rebuilding the plugin
    from `amd/xdna-driver` matched to the exact XRT commit
    ([packaging/xrt-plugin-amdxdna](packaging/xrt-plugin-amdxdna/PKGBUILD), userspace only, in-tree `amdxdna` kept).
    Installed as `1:2.25.0-100`; the plugin now loads.
  - ⚠ `xrt-smi` needs to lock 64 MB; memlock limit is 8 MB. User added to the `realtime` group (memlock unlimited),
    **not active until re-login**. Then: `ulimit -l` → `unlimited`, rerun `xrt-smi examine`, record the result in
    `docs/baseline.md`.
  - ☐ Report the plugin/XRT mismatch to Arch / CachyOS packaging.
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
  - Record the mixer gains used (Capture and Internal Mic Boost are both at +30 dB at baseline; check for clipping and
    noise floor first).
- ☐ Metrics:
  - Quality with reference: PESQ, STOI, SI-SDR.
  - Quality without reference: DNSMOS on the real recordings; blind ABX listening.
  - Latency: algorithmic latency + measured end-to-end through PipeWire, at the default quantum (1024) and a low one.
  - Cost: CPU % of one core, p99 time per frame, missed deadlines, battery power draw.
- ☐ Publish `bench/mic/RESULTS.md` with the table and the decision.

### 1d. Integration

- ◐ `g14d_denoise::Denoiser` trait (real-time safe: no blocking, no allocation). No backend yet.
- ☐ Implement the chosen backend(s); NPU work runs on a worker with a one-frame deadline and a CPU fallback.
- ☐ Expose it as a PipeWire virtual source ("G14 Mic"); WirePlumber makes it the default input.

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
    −0.3 dBFS ceiling.
- ☑ Offline verification in a real PipeWire filter-chain (isolated `pipewire -c filter-chain.conf`, private null sink, the
  recorder checked to be on its monitor, nothing to the speakers), tones at −20 dBFS against the Windows data:

  | Preset | Mono shape (RMS / max) | Side − mid (RMS / max) | Level steps −60…−1 dBFS at 1 kHz |
  |---|---|---|---|
  | Dynamic | 0.31 / 0.6 dB | 0.37 / 0.9 dB | within 0.3 dB |
  | Game + Performance | 0.26 / 0.5 dB | 0.52 / 1.1 dB | within 0.3 dB |
  | Movie | 0.73 / 1.6 dB | 0.58 / 0.9 dB | not run |
  | Music | 0.58 dB | 0.02 dB (no widener) | not run |
  | Voice | 0.46 dB | 0.05 dB (no widener) | not run |

  Linear columns use flat leveler gains; side − mid is ~1.5 dB lower with the leveler on, because a pure side tone
  comes out of the widener 10 dB louder (the Windows run had mid and side present together).

### To do

- ☐ Check the kernel speaker fix (CS35L56 woofers on DAC1): both woofers play, `AMP speaker` control level.
- ☐ **Listen on the real speakers** (Dynamic and Game + Performance first) at safe volume, with the user's go-ahead.
  Watch for limiter pumping, harshness from +24 dB leveler boost, and the amps' own protection kicking in.
- ☐ Measure the Linux speaker path with the same loopback method as on Windows (PipeWire monitor), so curves compare directly.
- ☐ Level steps through PipeWire for Movie, Music and Voice (only Dynamic and Game + Performance were run).
- ☐ Replay the full Windows test program (`program2.json`) through the Linux chain and compare every feature, not only
  tones: sweeps per level, speech vs noise, correlation, settle times. Targets ±2 dB (EQ) and ±1 dB (leveler).
- ☐ Install path: build and install `libg14d_dsp.so` where PipeWire finds it (`LADSPA_PATH` or an absolute plugin path),
  write the config to `~/.config/pipewire/filter-chain.conf.d/` or load it from the daemon, make the virtual sink the default.
- ☐ Generate one filter-chain preset per profile into `presets/speaker/` (directory is still empty).
- ☐ Preset switching by changing control values on the running filter (no reload, no dropout); measure the switch.
  Needs a fixed graph first (see technical debt).
- ☐ Measure the chain's latency and CPU cost at the default quantum.

### Features measured on Windows but not offered yet

- ☐ Intelligent EQ variants **Detailed**, **Warm** and **Off** for Game, Movie and Music (`*_detailed`, `*_warm`,
  `*_off` in `data2`): only *Balanced* is mapped. Fitting them is a rerun of `tools/fit_eq.py` with more states.
- ☐ Game presets other than Performance (`game_balanced`, …) and the Custom toggles (`custom_virt{0,1}_lev{0,1}`:
  virtualizer and leveler on/off).
- ☐ Dialog enhancer as its own speech-aware stage. Today it is folded into the static EQ at the level it was measured
  (−20 dBFS sweep), so it is always on and does not react to speech.
- ☐ Signal-adaptive behaviour between 1 and 5 kHz: the hard-panned one-channel sweep disagrees with the mono sweep and
  the noise run by up to 20 dB (Dynamic), so Dolby steers or adapts there. Not modelled; would need a dynamic stage
  in `g14d-dsp`. Decide by listening first.
- ☐ Level-dependent EQ: the `lvl_*` sweeps hold a frequency response per input level. Not checked whether Intelligent
  EQ changes with level; only the 1 kHz gain is used.
- Headphones: out of scope until the speaker chain is done.

### Technical debt (speakers)

- The graph topology differs between presets (band count, widener present or not), so switching presets today means
  reloading the filter-chain. Fix: one fixed graph with the maximum band count per stage, unused bands at 0 dB, the
  widener always present (side gain 0 dB = bypass).
- The leveler sits after the EQ and widener, so its detector sees EQ'd and widened signal: wide or bass-heavy content
  is levelled slightly harder than the 1 kHz mono measurement. Decide by listening and the full-program replay whether
  to move the detector before the linear part (side-chain) or leave it.
- The verification scripts (`run.sh`, tone and level-step generators, analysers) only exist in a scratch directory.
  Move them into `tools/verify/` so every result in this file can be rerun.
- `fitted.rs` is generated but nothing checks it is current: add a test or CI step that reruns `tools/fit_eq.py` when
  the measurement repo is present and diffs the output. The fit also depends on a sibling checkout of
  `zephyrus-g14-linux-migration`; pin the commit in the generated header.
- The fitted curves are evaluated at 48 kHz (`preset::SAMPLE_RATE`). PipeWire builtins take Hz so the filters stay
  right at other rates, but the predicted curves and tests assume 48 kHz.
- `Target::ga403wm_speakers()` hard-codes the ALSA sink name; the daemon should find the speaker sink by its port
  (`analog-output-speaker`) instead.
- LADSPA unique IDs 7140601 / 7140602 are self-assigned, not registered.
- `MeasuredState::dialog_2k_db` and `rho_uncorrelated` are no longer used by the chain (kept as data).

## Phase 3 — Display: per-app colour profiles

Needs the factory ICC files from the Windows backup (`GA403WM_1002_834C419C*.icm`, `ASUS_DCIP3`, `ASUS_DisplayP3`,
`ASUS_sRGB`); they stay outside the repo (`~/.local/share/g14d/backup/`).

- ◐ `g14d-core::display`: factory ICC list, HDR modes, app-id rules with a default (case-insensitive, trailing `*` =
  prefix), and a debouncer with a hold time. Unit-tested only; nothing talks to Umbriel yet.
- ☐ Check what Umbriel 1.0 allows at runtime. Known so far: `umbriel msg subscribe windows,outputs` streams JSON events,
  so focus changes can be followed. Not yet known: whether ICC and HDR can change without a config reload (`config-replace`).
- ☐ Try switching ICC and HDR on the OLED and check the result (visible change, blanking time, HDR ↔ ICC limits).
- ☐ Rules in config: app id → ICC + HDR mode, with a default. Example: `mpv` → DCI-P3 + HDR auto, `darktable` → sRGB.
- ☐ Measure the debounce hold time that stops quick Alt-Tab from flashing the screen.

## Phase 4 — Daemon, CLI, tray

- ◐ `g14` CLI: `g14 speaker list`, `g14 speaker render <preset>` (offline only).
- ☐ `g14d` user service (systemd `--user`): owns presets, display rules, mic backend selection; D-Bus API for clients.
  The binary is a stub today.
- ☐ CLI against the daemon: `g14 speaker set dynamic`, `g14 mic status`, `g14 display rules`.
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

## Housekeeping

- ☐ `packaging/xrt-plugin-amdxdna/` holds about 1.7 GB of makepkg build output (sources, `pkg/`, `src/`, the built
  package, `build.log`). It is git-ignored; delete it once the installed package is confirmed working
  (`makepkg` can rebuild from the PKGBUILD).
- ☐ README "Layout" says `g14d-core` holds config; config does not exist yet.

## Open questions

- Does the AMD NPU stack work on Arch without Ubuntu libraries, and at what per-frame latency?
- Can Umbriel change ICC / HDR per output at runtime?
- Do Umbriel / Noctalia support StatusNotifierItem tray and wlr-layer-shell for a quick panel?
- Is the static fit good enough by ear, or does the adaptive 1–5 kHz behaviour matter on real content?
