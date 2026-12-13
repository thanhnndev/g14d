# Roadmap

Every phase ends with a measurement or a check on the GA403WM itself. A choice is not "done" until its numbers are committed.

Legend: ☐ not started · ◐ in progress · ☑ done · ⚠ blocked

## Status at a glance

Last reviewed 2026-12-12.

| Area | Done | Next | Blocked on |
|---|---|---|---|
| Repo, baseline | Workspace, README (EN/VI), baseline of this machine, D-Bus name and config location | CI | — |
| NPU bring-up | Plugin rebuilt for XRT 2.25 and loads | `xrt-smi examine` with unlimited memlock | Re-login (`realtime` group not active yet, `ulimit -l` = 8192) |
| Mic | `Denoiser` trait only | NPU smoke test, then benchmark | NPU bring-up |
| Speakers | Measured model, fitted EQ + widener, LADSPA leveler/limiter, fixed graph with live preset switching, offline checks in PipeWire (`tools/verify`), volume after the chain, installed for the owner and running | Listening test on the real speakers (in progress; `tools/listen/sweep.py` for rattles), package | — |
| Display | Rules + debouncer types (`g14d-core::display`), untested at runtime | Check what Umbriel can switch at runtime | ICC files are local only |
| Daemon / CLI / tray / GUI | `g14d` daemon with the speaker filter-chain and D-Bus API, running as a user service, `g14 speaker get` / `set`, offline `g14` commands; GUI toolkits reviewed from docs | Package; tray; merge the iced GUI branch | — |

Installed for the owner at user level only (2026-12-12, for listening): `~/.local/bin/g14d`, `~/.local/bin/g14`,
`~/.local/lib/ladspa/libg14d_dsp.so`, `~/.config/g14d/config`, `~/.config/systemd/user/g14d.service` (enabled), with
"G14 Speakers" as the default sink. Nothing system-wide. All measurements so far ran in an isolated PipeWire
filter-chain feeding a private null sink (the daemon on a private session bus).

## Phase 0 — Repository and baseline

- ☑ Cargo workspace (edition 2024; the only external crate is zbus, in `g14d` and `g14`), README in English and Vietnamese, roadmap, MIT licence.
- ☑ Record the baseline of this machine in `docs/baseline.md`: kernel, PipeWire/WirePlumber versions, ALSA controls of the
  ALC285 + CS35L56, the default mic and speaker nodes, NPU, display, asusctl state.
- ☑ D-Bus name `dev.thanhnn.G14d` (reverse DNS of the owner's domain thanhnn.dev), object `/dev/thanhnn/G14d`,
  interfaces `dev.thanhnn.G14d1` and `dev.thanhnn.G14d1.Speaker` (constants in `g14d_core::dbus`). Config
  `~/.config/g14d/config` and state `~/.local/state/g14d/state`, plain `key = value` (no TOML crate).
- ◐ CI: `.github/workflows/ci.yml` runs `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test` on every push
  and PR (not run on GitHub yet). `release.yml` builds and publishes the bundle on a `v*` tag.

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

- ☐ Check the kernel speaker fix (CS35L56 woofers on DAC1): both woofers play, `AMP speaker` control level.
- ◐ **Listen on the real speakers** (Dynamic and Game + Performance first) at safe volume: installed and running
  since 2026-12-12, owner listening. Checklist: A/B Off vs Dynamic (level-matched), bass at 30/50/70 %, 2–5 kHz
  harshness (`music`, `voice`), film dialogue vs explosions (pumping), quiet passages at 10–20 % (noise lifted by the
  leveler), clicks while switching, rattles with `python3 -I tools/listen/sweep.py` (90 s log sweep and 1/3-octave
  steps at −20 dBFS, written to `~/.local/share/g14d/listen/`, time→frequency table printed).
  Watch for limiter pumping, harshness from +24 dB leveler boost, and the amps' own protection kicking in.
- ☐ Measure the Linux speaker path with the same loopback method as on Windows (PipeWire monitor), so curves compare directly.
- ☐ Replay the full Windows test program (`program2.json`) through the Linux chain and compare every feature, not only
  tones: sweeps per level, speech vs noise, correlation, settle times. Targets ±2 dB (EQ) and ±1 dB (leveler).
- ◐ Install path: the daemon loads the chain itself (no file in `~/.config/pipewire`), `LADSPA_PATH` from
  `speaker.ladspa_path`. User-level install done by hand for listening; a package (`/usr/bin`, `/usr/lib/ladspa`,
  `/usr/lib/systemd/user`) is still to do. Default sink set once with `pactl set-default-sink g14d.speaker.input`
  (WirePlumber remembers it; if g14d stops, WirePlumber falls back to the hardware sink).
- ☑ Volume after the chain, as on Windows (endpoint volume after the APO): the virtual sink's volume drives two gains
  after the limiter (`capture.volumes`), the stream's software volume stays at 1.0, and preset switches keep it.
  Checked with a −40 dBFS tone: 100 % → 50 % is −18.0 dB (cubic), Dynamic adds +4.5 dB at 50 % as measured on
  Windows. The hardware sink stays at 100 %. Whether Dolby's leveler on Windows saw the volume (volume-aware
  levelling) is not known; check by listening at low volume.
- ☐ Generate one filter-chain preset per profile into `presets/speaker/` (directory is still empty).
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
- ☐ Measure the chain's latency and CPU cost at the default quantum.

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

- ◐ `g14d-core::display`: factory ICC list, HDR modes, app-id rules with a default (case-insensitive, trailing `*` =
  prefix), and a debouncer with a hold time. Unit-tested only; nothing talks to Umbriel yet.
- ☐ Check what Umbriel 1.0 allows at runtime. Known so far: `umbriel msg subscribe windows,outputs` streams JSON events,
  so focus changes can be followed. Not yet known: whether ICC and HDR can change without a config reload (`config-replace`).
- ☐ Try switching ICC and HDR on the OLED and check the result (visible change, blanking time, HDR ↔ ICC limits).
- ☐ Rules in config: app id → ICC + HDR mode, with a default. Example: `mpv` → DCI-P3 + HDR auto, `darktable` → sRGB.
- ☐ Measure the debounce hold time that stops quick Alt-Tab from flashing the screen.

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
  - To do: display rules and mic backend selection; set the default sink from the daemon (today it is a one-off
    `pactl`); graph rate and quantum from PipeWire instead of 48 kHz / 60 ms waits;
    `SetPreset` blocks the bus thread for the ~120 ms of the fade.
- ◐ CLI against the daemon: `g14 speaker get`, `g14 speaker set <preset>` done; `g14 mic status`, `g14 display rules`
  to do.
- ☐ Tray (StatusNotifierItem via `ksni`); check that Noctalia shows it.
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
- ☐ First tagged release (`v0.1.0`): needs the version bump and a tag push; the workflows have not run on GitHub yet.
- ☐ Check that Noctalia loads plugins from `/usr/share/noctalia/plugins` (the package's location; it reads
  `XDG_DATA_DIRS`, not tested).
- ☐ Release bundle built on Ubuntu 22.04 (glibc 2.35): check it runs on CachyOS.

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

- ☐ Benchmark iced and Slint (GPUI Kit only if wanted) with the same small window: 6 presets, a 10-band EQ curve
  (~512 points, log axis) redrawn only when a slider moves, a 60 fps meter on fake data, a 20-row table, dark theme.
  iced in tiny-skia and wgpu (+ `VK_DRIVER_FILES`) mode, Slint in software and Skia/FemtoVG mode. Measure:
  - time to first frame; VmRSS after 5 s and VmHWM;
  - CPU idle with the window open (target < 0.5 %), CPU with the meter at 60 fps at 2880×1800 and at 150 % scale;
  - dGPU contact: `/proc/<pid>/fd` and `/proc/<pid>/maps` must show no `nvidia`; dGPU `runtime_status` (only
    meaningful once Umbriel stops holding it);
  - stripped release binary size, clean build time, one-line rebuild time; fractional scaling at 125 % and 150 %.
  Downloads needed (rough estimate, ask first): iced ~250–350 crates, ~150–250 MB sources, 1.5–3 GB `target/`;
  Slint similar (more if Skia fetches prebuilt binaries); GPUI Kit ~500–700 crates, ~400–600 MB, 4–8 GB `target/`.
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
- Why does Umbriel keep the NVIDIA GPU open (runtime-active at idle), and what does it cost on battery?
