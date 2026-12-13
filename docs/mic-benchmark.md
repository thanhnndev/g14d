# Microphone noise suppression: benchmark design and first numbers

Status 2026-12-12. ROADMAP Phase 1b/1c. **No engine is chosen.** Delay and CPU cost are measured for RNNoise, WebRTC NS,
GTCRN and DTLN; DNSMOS scoring works. Quality needs speech, and there is no speech on this machine yet: it needs the
user's own recordings and/or the remaining downloads listed at the end, each waiting for a yes.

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
target/release/g14d-bench-mic real --in rec.wav [--channel 0|1|mix] [--out dir]   # every engine, scored by DNSMOS
target/release/g14d-bench-mic dnsmos a.wav b.wav ...
target/release/g14d-bench-mic probe gtcrn/gtcrn.onnx                              # model inputs/outputs
```

The ONNX engines and DNSMOS need `./fetch-models.sh` (pinned commits, sha256-checked, ~5.3 MB, into git-ignored
`data/models/`) and `ORT_DYLIB_PATH` pointing at a full ONNX Runtime ≥ 1.20 (see "ONNX Runtime" below).

- Engines today: `passthrough` (harness check), `rnnoise` (system `librnnoise` 0.2, FFI), `webrtc-ns-{low,moderate,high,veryhigh}`
  (system `webrtc-audio-processing-1` 1.3 through a 40-line C++ shim, `bench/mic/shim/`; NS only, no HPF/AGC/AEC),
  `gtcrn`, `gtcrn-simple`, `dtln` (ONNX, CPU EP, one thread).
- The 16 kHz models are wrapped as 48 kHz engines: 97-tap linear-phase FIR 48k→16k (passband to ~7 kHz, 1 ms delay),
  a FIFO to the model's hop, the model with the upstream streaming DSP ported to Rust (GTCRN: `stream/gtcrn_stream.py`,
  STFT 512 / hop 256 / sqrt-Hann, three caches; DTLN: `real_time_processing_onnx.py`, block 512 / shift 128, two stages),
  a FIFO back, and the same FIR 16k→48k. Consequence: **everything above ~7.6 kHz is removed**, so these engines turn the
  48 kHz mic into a wideband (16 kHz) one. That is part of what DNSMOS and listening judge.
- The ports have not been compared sample by sample with the upstream Python (that needs upstream's test WAVs or a Python
  stack, neither fetched). Evidence they are right so far: measured delay equals the computed one to the sample, and
  both models raise SI-SDR by ~8 dB on a synthetic 0 dB mix (smoke test, not reported as quality).
- Everything runs mono at 48 kHz in 10 ms frames (480 samples). The internal mic is stereo; `--channel` picks 0, 1 or the
  mean. Which one is better is itself a measurement on the real recordings (the two capsules may differ).
- Inputs at other rates are resampled with the harness's own Kaiser-sinc resampler (48k→10k→48k round trip: 64 dB SI-SDR).

### What is measured, and what needs a clean reference

| Metric | Needs clean reference | State |
|---|---|---|
| SI-SDR (dB) | yes | implemented (`metrics.rs`); selftest: pink noise at N dB SNR gives N ± 0.05 dB |
| STOI (0..1) | yes | implemented after Taal 2011 / pystoi layout; selftest: STOI(x,x)=1, falls with SNR. **Not yet cross-checked against pystoi** (download 6) |
| PESQ (WB, MOS-LQO) | yes | not implemented (ITU-T P.862 reference code). Planned through the Python `pesq` package for measurement only (download 6) |
| DNSMOS P.835 (SIG, BAK, OVRL) + P.808 | **no** | the only automatic score for the user's real recordings. ☑ ported from `dnsmos_local.py` (`dnsmos.rs`). P.835 takes raw 16 kHz audio, so it is exact up to resampling; P.808 needs a librosa mel spectrogram, re-implemented and not cross-checked. Smoke test: synthetic voiced signal BAK 3.68, same at 0 dB pink SNR BAK 1.18, after RNNoise 3.51 |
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

Raw output, conditions and versions: [2026-12-12-cpu-rnnoise-webrtc.md](../bench/mic/results/2026-12-12-cpu-rnnoise-webrtc.md),
[2026-12-12-cpu-onnx-gtcrn-dtln.md](../bench/mic/results/2026-12-12-cpu-onnx-gtcrn-dtln.md) (Performance profile, AC,
governor `performance`, one pinned core; ONNX Runtime 1.23.2 CPU EP, one thread).

| Engine | Algorithmic latency (measured) | + adapter at power-of-two quantum | p50 / p99 per 10 ms frame | CPU, % of one core | Pink −45 dBFS | Fan-like (tonal) −45 dBFS | Pink −30 dBFS |
|---|---|---|---|---|---|---|---|
| RNNoise 0.2 | **959 samples, 20.0 ms** | +9.3 ms | 43 / 50 µs | 0.44 % | −67 dB | −22 dB | −80 dB |
| WebRTC NS (low / moderate / high / very high) | **335 samples, 7.0 ms** | +9.3 ms | 7.7 / 9.3 µs | 0.08 % | −9 / −15 / −20 / −23 dB | −8 / −14 / −20 / −22 dB | −9 / −15 / −20 / −22 dB |
| GTCRN (`gtcrn.onnx`; `gtcrn_simple` same output) | **1536 samples, 32.0 ms** (incl. 2 ms resampling) | +9.3 ms | 382 / 436 µs (one call per 16 ms) | 2.5 % | −9 dB | −9 dB | −20 dB |
| DTLN | **1536 samples, 32.0 ms** (incl. 2 ms resampling) | +9.3 ms | 139 / 266 µs (one call per 8 ms) | 1.7 % | −9 dB | −9 dB | −29 dB |

The 32 ms of the two 16 kHz models splits into 2 ms of resampling, a hop FIFO of 6 ms (DTLN) or 14 ms (GTCRN), because
160-sample blocks at 16 kHz do not divide their 128 / 256-sample hops, and a model window of 24 ms (DTLN) or 16 ms
(GTCRN). A wrapper that feeds the model at its own hop (384 or 768 samples at 48 kHz) would save the FIFO part; to
measure live.

What this says, and what it does not:

- All four are far below any deadline: the worst callback at quantum 64 (1.33 ms budget) was 76 µs for RNNoise and
  615 µs for GTCRN (about half the budget, with ORT allocating per call). Cost will not decide between them on AC; it
  matters for battery and for DeepFilterNet3. GTCRN costs more than DTLN here despite far fewer parameters: per-call
  ONNX Runtime overhead dominates such a small graph. Worth re-measuring with bound I/O buffers.
- The neural models remove much less of quiet (−45 dBFS) stationary noise than RNNoise or WebRTC at high levels, and more
  at −30 dBFS: their behaviour depends on input level, so the user's real gain setting matters for the comparison.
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
| GTCRN | models fetched 2026-12-12 (`fetch-models.sh`) | MIT ([Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn)) | 16 kHz → resample 48k↔16k both ways | ~48k params; streaming ONNX `stream/onnx_models/gtcrn_simple.onnx` 535 190 B, `gtcrn.onnx` 352 084 B | `ort` + ONNX Runtime CPU (see below); resampler + STFT in Rust (done in the bench) | ◐ delay + cost measured |
| DeepFilterNet3 | nothing | MIT OR Apache-2.0 ([Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)) | 48 kHz | `models/DeepFilterNet3_onnx.tar.gz` 7 983 136 B; low-latency variant `DeepFilterNet3_ll_onnx.tar.gz` 36 359 660 B | upstream `deep_filter` crate (`libDF`, tract) or its prebuilt LADSPA plugin; porting its DSP to `ort` is real work | ⚠ download 3 |
| DTLN | models fetched 2026-12-12 | MIT ([breizhn/DTLN](https://github.com/breizhn/DTLN)) | 16 kHz → resample | two ONNX stages: `pretrained_model/model_1.onnx` 1 458 237 B + `model_2.onnx` 2 510 010 B | `ort` + ONNX Runtime CPU; two sessions per block, LSTM states carried (done in the bench) | ◐ delay + cost measured |
| `noise-suppression-for-voice` (werman) | not installed | **GPL-3.0** | 48 kHz | RNNoise inside | not a separate candidate: it is RNNoise plus a VAD gate as a LADSPA/LV2 plugin; GPL-3.0 code cannot be linked into the MIT binary | dropped |

Latency figures in the upstream READMEs (e.g. DTLN's 32 ms block / 8 ms shift, DeepFilterNet's ~40 ms with look-ahead)
are not repeated as results: each gets measured by `latency` like the two above.

**ONNX Runtime.** The cargo cache already had `ort`/`ort-sys` `2.0.0-rc.9`; the bench uses it with `load-dynamic`, built
offline. The runtime library itself is chosen with `ORT_DYLIB_PATH`:

- Microsoft Edge's private `/opt/microsoft/msedge/libonnxruntime.so` (ORT 1.32) does **not** work: it is a reduced build
  and none of the six models loads (no kernels for `Pow`(7), `LSTM`(7), `Sqrt`(6), `ReduceMax`(12)).
- The numbers above used a full **ONNX Runtime 1.23.2** (`libonnxruntime.so.1.23.2`, 22 MB) that already sat on this
  disk in another local project, loaded read-only. Benchmark-only; nothing of it is copied into this repo.
- For shipping (or to reproduce on a clean machine): Arch `extra/onnxruntime-cpu` 1.29 (MIT, 6.97 MiB download, 25.6 MiB
  installed, plus `cpuinfo` 0.1 MiB) is a system install and the user's call; or `ort`'s own `download-binaries`.

## DTLN on the NPU (tested 2026-12-13)

DTLN now also runs whole on the NPU, from our own kernel, built and run from Rust (details and design:
[npu-rust.md](npu-rust.md)). Three new `bench/mic` engines and two subcommands:

- `dtln-rs`: DTLN in plain Rust f32 from the ONNX weights, no ONNX Runtime. It equals `dtln` (ORT) at 124 dB SNR. This is
  a reference, not a fast path (naive mat-vec, ~0.9× real time).
- `dtln-npu`: the whole hop on the NPU. It differs from `dtln` by 53.0 dB SNR (48.4 before `conv_even` rounding) with the same DNSMOS and the same 32 ms latency.
- `dtln-cmp [--in x.wav]`: the three DTLN engines on one input (SNR vs ORT, DNSMOS).
- `pace [--engines a,b]`: each engine live-paced (one 10 ms frame every 10 ms), CPU of the whole process:

| engine | CPU % of one core, live-paced | call p50 / p99 / max |
|---|---|---|
| rnnoise | 1.79 | 0.16 / 0.37 / 2.5 ms |
| webrtc-ns-moderate | 0.84 | 0.07 / 0.12 / 0.13 ms |
| gtcrn (ORT) | 10.4 | 1.2 / 2.8 / 6.5 ms |
| dtln (ORT) | 6.5–7.1 | 0.69 / 1.4 / 1.9 ms |
| **dtln-npu** | **1.2–1.9** | 0.83 / 2.1 / 3.1 ms (synchronous here; the node will run it one hop behind) |

Live-paced CPU is higher than the back-to-back figures above because an idle CPU clocks down.

## Stronger filters: the 48 kHz DeepFilterNet family (tested 2026-12-13)

DTLN is not the strongest open filter. On the café quick check (VCTK-DEMAND, 10 files, scored against the clean studio
recording; [results](../bench/mic/results/2026-12-13-vctk-cafe-10-dfn.md)):

| engine | SI-SDR dB | STOI | DNSMOS SIG / BAK / OVRL | P.808 | latency | CPU (ORT, 1 thread, live) |
|---|---|---|---|---|---|---|
| noisy | 9.90 | 0.918 | 3.30 / 2.77 / 2.54 | 2.90 | — | — |
| dtln-npu | 15.55 | 0.927 | 3.21 / 3.78 / 2.85 | 3.19 | 32 ms | 1.2 % (NPU) |
| **dpdfnet2** (Ceva 2026) | **17.02** | **0.932** | 3.36 / 3.98 / 3.07 | **3.52** | 50 ms | 35.6 % |
| dpdfnet8 | 17.18 | 0.929 | 3.38 / 4.02 / 3.11 | 3.52 | 50 ms | 72.3 % |
| opennc v1 (2026) | 16.63 | 0.908 | 3.33 / 4.06 / 3.08 | 3.46 | 10 ms | 28.8 % |
| **dfn3** (2023, whole-file run) | 16.79 | **0.932** | **3.44 / 4.10 / 3.18** | 3.45 | 40 ms | not run live |

The DFN family wins everywhere, most at low SNR (2.5 dB input: DTLN 12.6, DPDFNet2 15.5, DFN3 14.5 dB SI-SDR). On the CPU
they cost 30–70 % of a core, so they need the NPU. Engines in `bench/mic/src/dfn.rs` (`dpdfnet2`, `dpdfnet8`, `opennc`,
`dfn3`; the last runs whole files only). OpenNC's VCTK numbers are optimistic (VCTK test speakers in its training data).

### Real café recording, internal mic (2026-12-13)

30 s recorded by the user in a café on the internal mic (ALC285), scored by DNSMOS (no clean reference). The recording
itself is not committed.

| engine | SIG | BAK | OVRL | P.808 |
|---|---|---|---|---|
| unprocessed | 1.17 | 1.13 | 1.09 | 2.31 |
| dtln-npu | 2.13 | 3.55 | 1.88 | 2.40 |
| **dpdfnet2** | **3.05** | **4.03** | **2.71** | **3.28** |
| dfn3 | 2.58 | 3.84 | 2.23 | 2.87 |

DPDFNet2 is the clear winner on real audio; the user chose it for the NPU.

**Capture gain (finding):** at the default source volume (100 %: Internal Mic Boost +30 dB, Capture at max) the café
recording clipped 70 % of samples. At 45 % (boost 0 dB, Capture still at max) about 0.8 % still hit the ADC ceiling.
**Record raw audio at ~35 %.** g14d must set the capture gain in front of the denoiser; a denoiser cannot undo clipping.

## Will they run on the NPU? (from the ops and AMD's docs; not tested)

Not answered by a run yet: that needs the Ryzen AI SDK's Vitis AI EP ([npu-onnx.md](npu-onnx.md)). What can be said now,
from the op types in each graph (`python3 -I bench/mic/onnx_ops.py`) against AMD's operator table
(<https://ryzenai.docs.amd.com/en/latest/ops_support.html>, page body says 1.8.0, read 2026-12-12):

| Model | Recurrent ops | Other ops not in AMD's table | Expected |
|---|---|---|---|
| GTCRN (`gtcrn_simple.onnx`) | **14 × GRU** — GRU is not in the table at all | PRelu (15) not in the 1.8 table | GRUs on the CPU, Conv/ConvTranspose/MatMul parts on the NPU: the graph is cut into many pieces, each NPU↔CPU hop costs ≥ ~52 µs (measured `xrt-smi` round trip), per 16 ms hop |
| DTLN (`model_1`, `model_2`) | 2 × LSTM in each stage | — | LSTM is listed for **BF16 only**; everything else in both graphs is listed. The best NPU candidate of the three on paper |
| DeepFilterNet3 | GRUs (not fetched, from the paper) | — | same problem as GTCRN |
| RNNoise, WebRTC NS | not ONNX | — | CPU only |

AMD's Linux flow lists CNN INT8/BF16, NLP BF16 and LLMs; none of its examples is an RNN or an audio model, and the docs
say nothing about carrying recurrent state between calls. With ≤ 2.5 % of one core on the CPU for every model so far,
the NPU can only win on battery power, and only if a model runs on it whole (or nearly): a graph split around GRUs
would likely cost more than it saves. DTLN in BF16 is the first thing to try once the EP loads.

## Download list (each needs a yes)

Items 1, 2 and 4 were approved and fetched on 2026-12-12 (sizes and sha256 as listed in `fetch-models.sh`). The rest
are still open.

| # | What | From | Size | Licence | Unblocks |
|---|---|---|---|---|---|
| 1 ☑ | GTCRN streaming ONNX: `gtcrn_simple.onnx`, `gtcrn.onnx` | github.com/Xiaobin-Rong/gtcrn, `main`, `stream/onnx_models/` | 0.89 MB | MIT | GTCRN on CPU (later the NPU column) |
| 2 ☑ | DTLN ONNX: `model_1.onnx`, `model_2.onnx` | github.com/breizhn/DTLN, `master`, `pretrained_model/` | 3.97 MB | MIT | DTLN on CPU |
| 3a | DeepFilterNet3 prebuilt LADSPA: `libdeep_filter_ladspa-0.5.6-x86_64-unknown-linux-gnu.so` | github.com/Rikorose/DeepFilterNet release `v0.5.6` | 52.7 MB | MIT OR Apache-2.0 | DFN3 in the bench (loaded with `dlopen`) and in an isolated filter-chain. A prebuilt binary that would be executed |
| 3b | *or* DeepFilterNet3 ONNX: `models/DeepFilterNet3_onnx.tar.gz` | same repo, `main` | 7.98 MB | MIT OR Apache-2.0 | DFN3 through `ort`, after porting its feature/deep-filter DSP (days, not hours) |
| 4 ☑ | DNSMOS P.835 + P.808: `DNSMOS/DNSMOS/sig_bak_ovr.onnx`, `DNSMOS/DNSMOS/model_v8.onnx` | github.com/microsoft/DNS-Challenge, `master` | 1.38 MB | CC-BY-4.0 (repository) | quality scores on the real recordings |
| 5 | VCTK-DEMAND test set: `clean_testset_wav.zip`, `noisy_testset_wav.zip`, `testset_txt.zip` | Edinburgh DataShare, doi:10.7488/ds/2117 | 147.18 + 162.68 + 0.43 MB | page's "End-user Licence" (to be read before use) | clean speech for set (1), paired set (2) |
| 6 | Python reference metrics in a throw-away `uv` venv under the scratch dir (not system-wide): `numpy`, `scipy`, `pesq`, `pystoi` | PyPI | about 50–60 MB of wheels (exact sizes shown by `uv` before install; `pesq` may build from source) | BSD / BSD / MIT wrapper around ITU-T P.862 code / MIT | PESQ, and cross-checking the Rust STOI |

Optional, small: upstream test WAVs to check the Rust ports sample by sample against the Python output —
GTCRN `stream/test_wavs/mix.wav` + `enh_stream.wav` (same repo; size to be read before fetching).

Not needed now: a newer `ort`, `onnxruntime-cpu` (a full 1.23.2 already on disk covers the benchmark), `nnnoiseless` (only if a
pure-Rust RNNoise is wanted for shipping), the DFN3 low-latency model (only if DFN3 wins on quality but loses on delay).

## Next steps

1. With the user's recordings: gain/clipping check (00–03), then `real --in` on 10–13 → DNSMOS table for every engine
   (no download needed any more), plus listening to the `--out` files.
2. ☑ GTCRN and DTLN engines, DNSMOS scorer (2026-12-12).
3. With 5 (+6): reference metrics table; STOI cross-check.
4. With 3a or 3b: DeepFilterNet3.
5. Live latency: wrap the leading engine(s) as a LADSPA plugin in `g14d-dsp` and measure end-to-end in an isolated
   filter-chain as `tools/verify` does for the speakers, at quantum 1024, a forced low quantum, and a multiple of 480.
6. `bench/mic/RESULTS.md` with the decision, only once quality and latency numbers for all available candidates are in.
