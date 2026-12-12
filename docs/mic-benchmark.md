# Microphone noise suppression: benchmark design and first numbers

Status 2026-12-12. ROADMAP Phase 1b/1c. **No engine is chosen.** Only delay and CPU cost are measured so far, for the two
engines already installed on this machine (RNNoise, WebRTC NS). Quality needs speech, and there is no speech on this
machine yet: it needs the user's own recordings and/or downloads listed at the end, each waiting for a yes.

The NPU route is parked until an ONNX model runs on the NPU ([npu-onnx.md](npu-onnx.md)). Every candidate below is
measured on the CPU first; NPU variants become an extra column later.

## Harness: `bench/mic`

Rust, no crates from the network (its own Cargo workspace so the shipping crates do not need the C libraries). Engines
implement `g14d_denoise::Denoiser`, so the code that wins can move into `crates/g14d-denoise` unchanged.

```sh
cd bench/mic && cargo build --release --offline
target/release/g14d-bench-mic selftest       # checks the metric code
target/release/g14d-bench-mic latency        # algorithmic delay, measured
target/release/g14d-bench-mic noise          # noise-only attenuation (synthetic)
target/release/g14d-bench-mic timing         # per-frame cost + PipeWire-quantum simulation
target/release/g14d-bench-mic eval --clean c.wav (--noise n.wav --snr 0,5,10,20 | --noisy y.wav) [--channel 0|1|mix] [--out dir]
target/release/g14d-bench-mic run --engine rnnoise --in x.wav --out y.wav [--channel 0|1|mix]
```

- Engines today: `passthrough` (harness check), `rnnoise` (system `librnnoise` 0.2, FFI), `webrtc-ns-{low,moderate,high,veryhigh}`
  (system `webrtc-audio-processing-1` 1.3 through a 40-line C++ shim, `bench/mic/shim/`; NS only, no HPF/AGC/AEC).
- Everything runs mono at 48 kHz in 10 ms frames (480 samples). The internal mic is stereo; `--channel` picks 0, 1 or the
  mean. Which one is better is itself a measurement on the real recordings (the two capsules may differ).
- Inputs at other rates are resampled with the harness's own Kaiser-sinc resampler (48k→10k→48k round trip: 64 dB SI-SDR).

### What is measured, and what needs a clean reference

| Metric | Needs clean reference | State |
|---|---|---|
| SI-SDR (dB) | yes | implemented (`metrics.rs`); selftest: pink noise at N dB SNR gives N ± 0.05 dB |
| STOI (0..1) | yes | implemented after Taal 2011 / pystoi layout; selftest: STOI(x,x)=1, falls with SNR. **Not yet cross-checked against pystoi** (download 6) |
| PESQ (WB, MOS-LQO) | yes | not implemented (ITU-T P.862 reference code). Planned through the Python `pesq` package for measurement only (download 6) |
| DNSMOS P.835 (SIG, BAK, OVRL) | **no** | the only automatic score for the user's real recordings. Needs the ONNX models (download 4) |
| Blind ABX listening | no | the user, on the processed files from `run`/`eval --out` |
| Algorithmic latency | — | measured by cross-correlation (`latency`), not taken from papers |
| Frame adapter latency | — | computed and checked by simulation (`timing`) |
| End-to-end latency through PipeWire | — | not yet: needs the engine inside a live graph (see "Next steps") |
| CPU: per-frame p50/p99/p99.9/max, % of one core, missed deadlines per quantum | — | measured (`timing`), offline, pinned to one core |
| Battery power draw | — | not yet; needs on-battery runs of a live graph |

Reference metrics (SI-SDR, STOI, PESQ) only make sense on the synthetic set (clean speech + noise mixed digitally).
DNSMOS and listening are what judge the real recordings, where no clean reference exists.

### Test material

1. **Synthetic, with reference.** Clean speech (public set, download 5) mixed with noise **recorded on this laptop's
   own mic** (fan at Performance profile under load, keyboard typing, room/HVAC) at −5, 0, 5, 10, 20 dB SNR via
   `eval --noise`. The noise is the laptop's real noise; the speech is clean.
2. **Public paired set.** VCTK-DEMAND test set (48 kHz, paired clean/noisy) via `eval --noisy`, so results are
   comparable with published numbers. Its noises are DEMAND, not a laptop.
3. **Real.** The user's own recordings from `alsa_input.pci-0000_65_00.6.analog-stereo` (s32le, 2 ch, 48 kHz), scored by
   DNSMOS and by ear. Never committed (`*.wav` and `bench/**/data/` are git-ignored); only scores are committed.

Recording protocol for (1) and (3) — the user runs these; nothing is changed in the PipeWire config:

```sh
mkdir -p bench/mic/data/real
amixer -c 2 sget Capture; amixer -c 2 sget 'Internal Mic Boost'   # write the gains into the results file
pw-record --target alsa_input.pci-0000_65_00.6.analog-stereo --format s32 --rate 48000 --channels 2 bench/mic/data/real/NAME.wav
```

| File | What | Length |
|---|---|---|
| `00-floor.wav` | silent room, fan quiet (Quiet profile) — noise floor and gain check | 30 s |
| `01-fan.wav` | no speech, Performance profile under CPU load (fan loud) | 60 s |
| `02-typing.wav` | no speech, typing on the built-in keyboard | 60 s |
| `03-room.wav` | no speech, usual room (HVAC/street) | 60 s |
| `10-speech-quiet.wav` | reading a fixed text, quiet room | 60 s |
| `11-speech-fan.wav` | same text, fan loud | 60 s |
| `12-speech-typing.wav` | same text while typing | 60 s |
| `13-speech-echo.wav` | same text while the speakers play music (echo case) | 60 s |

Files 00–03 give the noise for set (1); 10–13 are set (3). Gains first: at baseline both Capture and Internal Mic Boost
are at +30 dB ([baseline.md](baseline.md#audio)); `00-floor` and the loudest speech take show whether that clips or
raises the floor, before any denoiser is compared.

### Latency model

Total added capture latency = engine algorithmic latency + frame-adapter latency + PipeWire graph latency (quantum).
The graph part is the same for every engine; the first two are what the choice changes.

The adapter cost is easy to miss: PipeWire quanta are powers of two, engines want 480-sample frames, and
gcd(480, 2ⁿ) = 32 for every quantum from 32 to 2048, so a FIFO adapter needs **448 samples (9.33 ms)** at *every*
power-of-two quantum (simulated with no underrun at 64, 128, 256, 1024). Running the denoiser node at a quantum that is a
multiple of 480 (e.g. `node.latency = 480/48000`) makes it 0. To be confirmed in a live graph.

## First numbers (CPU, synthetic signals; delay and cost only)

Raw output, conditions and versions: [bench/mic/results/2026-12-12-cpu-rnnoise-webrtc.md](../bench/mic/results/2026-12-12-cpu-rnnoise-webrtc.md)
(Performance profile, AC, governor `performance`, one pinned core).

| Engine | Algorithmic latency (measured) | + adapter at power-of-two quantum | p50 / p99 per 10 ms frame | CPU, % of one core | Pink noise −45 dBFS | Fan-like (tonal) −45 dBFS |
|---|---|---|---|---|---|---|
| RNNoise 0.2 | **959 samples, 20.0 ms** | +9.3 ms | 43 / 50 µs | 0.44 % | −67 dB | −22 dB |
| WebRTC NS (all 4 levels) | **335 samples, 7.0 ms** | +9.3 ms | 7.7 / 9.3 µs | 0.08 % | −9 / −15 / −20 / −23 dB | −8 / −14 / −20 / −22 dB |

What this says, and what it does not:

- Both are far below any deadline: the worst callback at quantum 64 (1.33 ms budget) was 76 µs for RNNoise. Cost will
  not decide between these two; it will matter for DeepFilterNet3.
- RNNoise's delay is twice the 10 ms often quoted for it; measured here on the installed 0.2 library
  (cross-correlation peak 0.99, harness passthrough measures 0).
- RNNoise all but gates broadband stationary noise, but removes only 22 dB of a tonal fan-like signal (180 Hz blade tone
  + harmonics). Real fan noise on this laptop decides whether that matters: recording `01-fan.wav` answers it.
- None of this is quality. The synthetic "voiced" signal is not speech; `eval` was smoke-tested on it end to end, and
  those numbers are deliberately not reported.

## Candidates

| Candidate | On this machine | Licence | Rate | Model | Rust integration path | Bench status |
|---|---|---|---|---|---|---|
| RNNoise | `rnnoise` 0.2 (pacman, pulled in by Telegram): `librnnoise.so`, header, built-in model | BSD-3-Clause | 48 kHz, 480-sample frames | built into the library | FFI to system lib (as in the bench), or the pure-Rust `nnnoiseless` crate (not in the cargo cache; ports the original RNNoise model, not 0.2's) | ◐ delay + cost measured |
| WebRTC NS (+AGC, +AEC) | `webrtc-audio-processing-1` 1.3 (pacman, required by `pipewire-audio`); PipeWire's `libspa-aec-webrtc.so` + `module-echo-cancel` | BSD-3-Clause | 48 kHz (3-band split internally), 10 ms | DSP, no model | C++ shim (as in the bench) or PipeWire's `module-echo-cancel` as its own node. Only candidate with echo cancellation: likely AEC in front of whichever NS wins | ◐ NS delay + cost measured; AEC not yet (needs `13-speech-echo`) |
| GTCRN | nothing | MIT ([Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn)) | 16 kHz → resample 48k↔16k both ways | ~48k params; streaming ONNX `stream/onnx_models/gtcrn_simple.onnx` 535 190 B, `gtcrn.onnx` 352 084 B | `ort` + ONNX Runtime CPU (see below); resampler + STFT in Rust | ⚠ download 1 |
| DeepFilterNet3 | nothing | MIT OR Apache-2.0 ([Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)) | 48 kHz | `models/DeepFilterNet3_onnx.tar.gz` 7 983 136 B; low-latency variant `DeepFilterNet3_ll_onnx.tar.gz` 36 359 660 B | upstream `deep_filter` crate (`libDF`, tract) or its prebuilt LADSPA plugin; porting its DSP to `ort` is real work | ⚠ download 3 |
| DTLN | nothing | MIT ([breizhn/DTLN](https://github.com/breizhn/DTLN)) | 16 kHz → resample | two ONNX stages: `pretrained_model/model_1.onnx` 1 458 237 B + `model_2.onnx` 2 510 010 B | `ort` + ONNX Runtime CPU; two sessions per block, LSTM states carried | ⚠ download 2 |
| `noise-suppression-for-voice` (werman) | not installed | **GPL-3.0** | 48 kHz | RNNoise inside | not a separate candidate: it is RNNoise plus a VAD gate as a LADSPA/LV2 plugin; GPL-3.0 code cannot be linked into the MIT binary | dropped |

Latency figures in the upstream READMEs (e.g. DTLN's 32 ms block / 8 ms shift, DeepFilterNet's ~40 ms with look-ahead)
are not repeated as results: each gets measured by `latency` like the two above.

**ONNX Runtime for the benchmark, without a download:** the cargo cache already has `ort`/`ort-sys` `2.0.0-rc.9`, and a
throw-away crate with `ort = { version = "=2.0.0-rc.9", default-features = false, features = ["load-dynamic", "ndarray"] }`
resolves and builds fully offline. A full ONNX Runtime **1.32** already exists on disk as Microsoft Edge's private copy,
`/opt/microsoft/msedge/libonnxruntime.so` (13 MB, exports `OrtGetApiBase`). Pointing `ORT_DYLIB_PATH` at it is enough to
benchmark GTCRN, DTLN and DNSMOS on the CPU. It is a benchmark-only trick, never a shipping dependency: for shipping,
Arch `extra/onnxruntime-cpu` 1.29 (MIT, 6.97 MiB download, 25.6 MiB installed) is a system install and the user's call.

## Download list (nothing fetched; each needs a yes)

| # | What | From | Size | Licence | Unblocks |
|---|---|---|---|---|---|
| 1 | GTCRN streaming ONNX: `gtcrn_simple.onnx`, `gtcrn.onnx` | github.com/Xiaobin-Rong/gtcrn, `main`, `stream/onnx_models/` | 0.89 MB | MIT | GTCRN on CPU (later the NPU column) |
| 2 | DTLN ONNX: `model_1.onnx`, `model_2.onnx` | github.com/breizhn/DTLN, `master`, `pretrained_model/` | 3.97 MB | MIT | DTLN on CPU |
| 3a | DeepFilterNet3 prebuilt LADSPA: `libdeep_filter_ladspa-0.5.6-x86_64-unknown-linux-gnu.so` | github.com/Rikorose/DeepFilterNet release `v0.5.6` | 52.7 MB | MIT OR Apache-2.0 | DFN3 in the bench (loaded with `dlopen`) and in an isolated filter-chain. A prebuilt binary that would be executed |
| 3b | *or* DeepFilterNet3 ONNX: `models/DeepFilterNet3_onnx.tar.gz` | same repo, `main` | 7.98 MB | MIT OR Apache-2.0 | DFN3 through `ort`, after porting its feature/deep-filter DSP (days, not hours) |
| 4 | DNSMOS P.835 + P.808: `DNSMOS/DNSMOS/sig_bak_ovr.onnx`, `DNSMOS/DNSMOS/model_v8.onnx` | github.com/microsoft/DNS-Challenge, `master` | 1.38 MB | CC-BY-4.0 (repository) | quality scores on the real recordings |
| 5 | VCTK-DEMAND test set: `clean_testset_wav.zip`, `noisy_testset_wav.zip`, `testset_txt.zip` | Edinburgh DataShare, doi:10.7488/ds/2117 | 147.18 + 162.68 + 0.43 MB | page's "End-user Licence" (to be read before use) | clean speech for set (1), paired set (2) |
| 6 | Python reference metrics in a throw-away `uv` venv under the scratch dir (not system-wide): `numpy`, `scipy`, `pesq`, `pystoi` | PyPI | about 50–60 MB of wheels (exact sizes shown by `uv` before install; `pesq` may build from source) | BSD / BSD / MIT wrapper around ITU-T P.862 code / MIT | PESQ, and cross-checking the Rust STOI |

Not needed now: a newer `ort`, `onnxruntime-cpu` (Edge's copy covers the benchmark), `nnnoiseless` (only if a
pure-Rust RNNoise is wanted for shipping), the DFN3 low-latency model (only if DFN3 wins on quality but loses on delay).

## Next steps

1. With the user's recordings 00–03: gain/clipping check, fan noise attenuation per engine (no download needed).
2. With downloads 1, 2, 4: GTCRN and DTLN engines through `ort` + Edge's runtime, DNSMOS on all processed real recordings.
3. With 5 (+6): reference metrics table; STOI cross-check.
4. With 3a or 3b: DeepFilterNet3.
5. Live latency: wrap the leading engine(s) as a LADSPA plugin in `g14d-dsp` and measure end-to-end in an isolated
   filter-chain as `tools/verify` does for the speakers, at quantum 1024, a forced low quantum, and a multiple of 480.
6. `bench/mic/RESULTS.md` with the decision, only once quality and latency numbers for all available candidates are in.
