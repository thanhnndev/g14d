# Speaker chain on Linux: latency, CPU, and the Windows test program replayed

Status 2026-12-14. ROADMAP Phase 2. Every number here comes from the isolated filter-chain the `tools/verify` scripts
start (own `pipewire -c filter-chain.conf` process, output to a private null sink, recorder checked to be on that sink's
monitor, nothing played on the speakers, the mic never recorded). Hardware state was read only (`amixer`,
`/proc/asound`); nothing was changed.

## Latency and CPU

`tools/verify/perf.sh <preset> <quantum> 30` (30 s of independent pink noise per channel at −20 dBFS RMS). A
4-channel null sink takes the chain's output on FL/FR and the same signal straight from the player on RL/RR; one
recorder captures both, so the offset between them is the chain's own latency on one clock. The quantum is forced on the
player stream; the null sink drives its own graph (pw-top shows it as driver), so the session's quantum is untouched.
CPU is user + system time of the filter-chain process over the middle 15 s, in % of one core (Ryzen AI 9 HX 370).

| Preset | Added latency (all quanta) | CPU % at 256 / 1024 / 2048 | Chain DSP per cycle (pw-top BUSY, µs) at 256 / 1024 / 2048 | ERR (input + output node) at 256 / 1024 / 2048 |
|---|---|---|---|---|
| Off | 72 samples, 1.50 ms | 1.31 / 0.73 / 1.06 | 21 / 247 / 500 | 4 / 0 / 0 |
| Dynamic | 72 samples, 1.50 ms | 1.31 / 0.81 / 1.19 | 24 / 87 / 473 | 8 / 0 / 0 |
| Game · Performance | 72 samples, 1.50 ms | 0.87 / 1.19 / 1.25 | 45 / 149 / 482 | 5 / 0 / 0 |
| Music · Balanced | 72 samples, 1.50 ms | 0.75 / 1.19 / 1.12 | 31 / 236 / 467 | 2 / 0 / 0 |
| Voice | 72 samples, 1.50 ms | 0.87 / 1.07 / 1.12 | 24 / 121 / 463 | 0 / 0 / 0 |
| Custom | 72 samples, 1.50 ms | 1.06 / 1.31 / 0.69 | 66 / 245 / 260 | 0 / 0 / 0 |

A cycle lasts 5.3 / 21.3 / 42.7 ms at 256 / 1024 / 2048, so the DSP takes 0.4–1.2 % of it. RSS of the filter-chain
process 11.9–12.5 MB while playing. BUSY is one pw-top frame, so it varies run to run (Dynamic 87 µs vs Off 247 µs at
1024 is noise, not a cheaper preset).

- **Added latency is 72 samples (1.50 ms) at every quantum and preset**: the limiter's look-ahead. The chain runs in
  the same graph cycle as its sink, so it adds no quantum of buffering. The EQ adds group delay only where it has steep
  bands: group delay at 100 Hz is 1.4–1.8 ms in the measured presets and 2.95 ms in Custom (its bass
  band); at 1 and 5 kHz it is 1.2–1.7 ms everywhere. On this machine `clock.quantum` is 1024 (default); a 2048 quantum is what a client asking 100 ms
  (pw-play's default) gets.
- CPU while playing is about 1 % of one core, mostly PipeWire's per-cycle work: `off` (same graph, flat values) costs
  about the same as the heaviest preset. pw-top's BUSY for the chain's output node is the DSP itself.
- **Quantum 256 is not clean**: pw-top counted 1–8 errors (xruns) on the chain's nodes in 4 of 6 runs, none at 1024 or
  2048. The isolated chain is a separate process woken by the null sink's timer; at 5.3 ms cycles that scheduling
  sometimes misses (the count is cumulative, so they may also come from the quantum change at start). Not checked yet whether the installed chain on the real ALSA driver shows the same at 256 (that needs
  the speakers' graph at a forced quantum: a change to the live session, so it waits).
- **Idle cost is zero**: when nothing plays, PipeWire suspends the filter (`S` in pw-top). The installed "G14 Speakers"
  chain (the daemon's `pipewire -c filter-chain.conf` child) used 0 CPU ticks over 10 s idle, RSS 9.4 MB.

## The Windows test program replayed through the Linux chain

`program2` is the phase-2 Windows test program (sweeps at −20 and at −60…−1 dBFS with steady pink noise before each,
pink-noise level steps, speech / speech + bed / bed / speech-shaped noise, stereo pink noise at four correlations, loud
low tones). On Windows it was captured by WASAPI loopback of the speaker endpoint, i.e. the APO's digital output. On Linux
the same blocks, at the same start samples and levels, go through the preset in the isolated filter-chain and the null
sink's monitor is recorded: the same digital point, so the curves compare directly.

```bash
cargo build --release -p g14 -p g14d-dsp
(cd bench/speaker && cargo build --release --offline)
B=bench/speaker/target/release/g14d-bench-speaker
D=../zephyrus-g14-linux-migration/dolby-capture/data2
$B gen $D/program2.json speech.f32 program.raw          # speech.f32: any mono speech, float, 48 kHz, ≥ 16 s
tools/verify/run.sh dynamic program.raw rec.raw         # 209 s
$B analyze $D/program2.json program.raw rec.raw dynamic lin.json
$B compare lin.json $D/dynamic/features.json             # every table below, per preset
```

`bench/speaker` is a Rust port of `dolby-capture/analyze2.py` (same blocks, windows, smoothing and `features.json`
keys). Checked on the identity: the program analysed against itself gives 0.00 dB on every gain and the input
correlations back. Differences from the Windows program: the noise realisations (another RNG) and the speech (two clips
of the local FLEURS Vietnamese test set instead of `speech_raw.wav`, which is not in the repository); only statistics
are compared, and the speech features are ratios (speech against noise shaped like that same speech).

Run for Dynamic, Game · Performance, Game · Balanced, Music · Balanced and Voice. Linux − Windows, dB:

| Feature (what is compared) | Dynamic | Game · Perf | Game · Bal | Music · Bal | Voice |
|---|---|---|---|---|---|
| EQ: mono sweep −20 dBFS, shape re 1 kHz, 50 Hz–16 kHz (RMS / max) | 0.36 / 1.12 | 1.86 / 4.60 | 1.78 / 5.12 | 0.66 / 1.69 | 0.76 / 1.77 |
| Leveler + limiter: 1 kHz gain of the sweep at −60…−1 dBFS (RMS / max) | 0.40 / 0.89 | 1.33 / 3.63 | 1.03 / 2.70 | 0.15 / 0.34 | 0.44 / 0.76 |
| Leveler on noise: steady pink noise, broadband gain, 10 levels (RMS / max) | 1.48 / 2.56 | 3.18 / 6.44 | 2.20 / 4.66 | 1.89 / 2.28 | 1.16 / 1.73 |
| Adaptive EQ: pink noise at −24 dBFS, 1/3-oct gain 63 Hz–12.5 kHz (RMS / max) | 2.66 / 3.93 | 2.44 / 6.11 | 2.47 / 4.09 | 2.49 / 4.34 | 1.49 / 1.92 |
| Leveler step: pink −40 dBFS RMS, steady gain W / L | +7.1 / +4.8 | +8.1 / +21.8 | +10.1 / +22.1 | +4.9 / +2.2 | +0.6 / +3.0 |
| Dialog enhancer: speech − speech-shaped noise at 2 / 4 kHz, W | +1.3 / +1.4 | −1.0 / −0.7 | −2.3 / −1.1 | −0.1 / +0.1 | +2.1 / +3.1 |
| … same, L | −0.1 / −0.1 | −1.4 / −3.1 | −1.1 / −3.0 | −0.3 / −0.4 | −0.3 / −0.6 |
| Bed ducking under speech W / L | −1.3 / −1.0 | −2.4 / −8.5 | −4.2 / −8.0 | −2.3 / −0.1 | +1.3 / −0.8 |
| Virtualizer: output ρ for uncorrelated input W / L | −0.57 / −0.72 | −0.53 / −0.66 | −0.71 / −0.73 | +0.00 / +0.03 (off) | +0.01 / +0.00 (off) |
| Virtualizer: side − mid, uncorrelated pink, 100 Hz–10 kHz (RMS / max) | 0.55 / 1.14 | 0.61 / 1.43 | 0.58 / 1.26 | 0.03 / 0.07 | 0.06 / 0.12 |
| Virtualizer: anti-phase pink (ρ = −1), output ρ W / L | +0.99 / −1.00 | +0.99 / −1.00 | +0.99 / −1.00 | −1.00 / −1.00 | −1.00 / −1.00 |
| … its level (L channel gain) W / L | −0.3 / +9.1 | +2.7 / +10.1 | +5.8 / +10.8 | +5.6 / +2.3 | +0.8 / +0.7 |
| Virtualizer: left-only sweep, R − L at 1 kHz / 3 kHz, W | −27.9 / −13.4 | −3.6 / +2.7 | −3.6 / +2.8 | off | off |
| … same, L | −4.4 / −4.0 | −4.6 / −4.1 | −4.6 / −4.1 | off | off |
| Limiter: sweep −1 dBFS at 1 kHz | +0.05 | +0.18 | +0.76 | +0.12 | +0.03 |
| Limiter: sweep −3 / −1 dBFS at 10 kHz | −5.0 / −3.8 | −2.7 / −1.1 | −0.5 / +1.4 | −2.7 / −3.7 | −7.3 / −7.1 |
| Low tones −12 dBFS, 35–220 Hz, fundamental (range) | −0.0…+0.7 | −3.3…−1.5 | −1.4…−0.3 | +0.2…+1.9 | −0.6…+3.6 |
| Low tones: 2nd harmonic W / L (worst, dBc) | −84 / −94 | −90 / −99 | −96 / −103 | −100 / −103 | −101 / −99 |

What the numbers say, per feature:

- **EQ.** Shape on the sweep is within ±2 dB for Dynamic, Music and Voice (max 1.1–1.8 dB). Game shows up to 5 dB,
  but the full-chain sweep at −20 dBFS is the program's first block, where Windows' leveler is still rising from
  silence (Game · Balanced at 1 kHz: +10.1 dB in `ref_both`, +13 dB in the level series at the same level). The EQ alone
  is better judged by `tools/verify/verify.sh --linear` (0.26–0.91 dB RMS, all 19 presets).
- **The Windows EQ adapts to the signal; ours is static.** On steady pink noise Windows' per-band gains differ from its
  own sweep at the same level by up to 5 dB, Linux's do not: Music lifts 63–125 Hz by +8 to +9 dB on noise and +3 to +4 on
  the sweep (Linux +5 on both); Game · Performance does the opposite at 63 Hz (+12 on noise, +15 on the sweep; Linux +18).
  This is the "signal-adaptive behaviour" item: a static EQ cannot match both. On broadband content Music is about
  2 dB quieter on Linux than on Windows (pink noise −1.8 to −2.3 dB from −30 to −1 dBFS), Dynamic up to 2.6 dB quieter
  at −24 dBFS and below.
- **Leveler.** On the sine sweep it matches (1 kHz within 0.9 dB for Dynamic, Music, Voice; Game −2.7 to −3.6 dB at
  −50 dBFS only). On noise it does not: Windows gives steady pink noise at −40 dBFS RMS only +8 / +10 dB in the Game
  presets where its own sine curve (and Linux) gives +22. So on Game, quiet broadband sound (hiss, room tone, rain) is
  lifted about 12 dB more on Linux than on Windows. Windows also rises slowly after loud passages (several seconds),
  Linux within its release time (0.5–0.7 s). Dynamic is the other way: Linux gives noise 2.3 dB less than Windows.
  Time constants: the gain drops within about 0.1 s on both after a +24 dB step; the rise back takes 0.45 s (W) and
  0.7 s (L) to 90 % on Dynamic.
- **Dialog enhancer.** Windows raises speech against speech-shaped noise by +1.3 to +1.4 dB (Dynamic) and +2.1 to +3.1 dB
  (Voice) at 2–4 kHz; Linux, with the enhancer folded into the static EQ, gives 0 to −0.6 dB there (the leveler treats
  speech pauses differently from noise). So the speech-aware part is missing: 1.5 dB (Dynamic) to 3.7 dB (Voice) at
  4 kHz. On Game, Linux ducks the bed under speech by 8 dB where Windows ducks 2–4 dB: the leveler with its +22 dB
  boost reacts harder to the speech onsets.
- **Virtualizer.** For decorrelated sound the widener matches: output correlation within 0.15, side − mid within
  0.6 dB RMS. Two cases do not: anti-phase content (ρ = −1) comes out of Windows **in phase** (ρ +0.99, about mono
  level) while Linux keeps it anti-phase and 5 to 9 dB louder; and a hard-panned source on Dynamic leaks into the other
  speaker at −4.4 dB on Linux and −28 dB on Windows (Game leaks on both, −3.6 / −4.6 dB). Windows steers; our fixed M/S
  widener with +10 dB side gain cannot. Music and Voice have the virtualizer off on both (output ρ equals input ρ).
- **Limiter.** At 1 kHz the loudest sweeps match within 0.8 dB. At high frequencies Windows keeps more level when the
  input is loud (Voice: 10 kHz at −3 dBFS comes out +2.0 dB on Windows, −5.3 dB on Linux): Windows' loud-signal gain
  depends on frequency, ours is broadband (the 1 kHz-driven leveler pulls everything down). Up to 7.3 dB at 10 kHz.
- **Low tones / virtual bass.** No harmonics added on either side (2nd harmonic −84 dBc or lower), so Windows has no
  virtual bass to copy. Fundamentals within 0.7 dB on Dynamic; Game · Performance 1.5–3.3 dB lower on Linux, Music up to
  1.9 dB higher (the adaptive EQ above).

Nothing here was changed in the chain: every gap above is a model difference (adaptive EQ, noise-aware leveler,
speech-aware dialog enhancer, steering virtualizer, frequency-dependent loud gain), not a bug in the current model, and
which of them matter is for the listening test. Bugs found and fixed while measuring: `tools/verify/run.sh` refused
every recording once the G14 Mic chain was linked to `alsa_input` (its check read a neighbouring link); recorders now
have their own node names and only their own sources are checked.

## Kernel speaker fix (read only)

`/proc/asound/card2/codec#0` (Realtek ALC285, subsystem 10431024), kernel 7.3.8-1-cachyos, and `amixer -c 2`:

| What | Read |
|---|---|
| Bass speaker pin 0x17 (`Bass Speaker Playback Switch`) | connection list 0x02* 0x03 0x06, **in-driver connection 0x02 only**: the woofer pin is on DAC1 (0x02), the quirk's remap is active |
| Speaker pin 0x14 | DAC 0x02 too; `Speaker` 87/87 (0 dB), on; `Bass Speaker` switch on (both channels) |
| DAC 0x02 (`Speaker Playback Volume`) | Amp-Out 0x57/0x57 (maximum, 0 dB) |
| `AMP1 Speaker` / `AMP2 Speaker` (CS35L56) | 400 of 448 each: 0.00 dB (scale −100 dB + 0.25 dB per step, so +12 dB is the top) |
| `Master` / `PCM` | 87/87 (0 dB) / 255/255 (0 dB) |
| `Auto-Mute Mode` | Disabled |

So the routing fix is in the running kernel and both amp gains are at 0 dB.

Listening check, 2026-12-15, with the owner's yes, through "G14 Speakers" (Dynamic) at 30 %, nothing changed: tones at
−6 dBFS, 200 Hz and 100 Hz on both channels, then 200 Hz left only and right only. **The owner heard all four, on both
sides**: both woofers play. At −12 dBFS the 100 / 200 Hz tones were too quiet to hear next to a 1 kHz tone at the same
level (small speakers have little output there); a first try at −48 dBFS straight to the hardware sink was inaudible
because the output was muted.

## Files

- `bench/speaker`: `gen`, `analyze`, `compare`, `lag`, `noise` (own Cargo workspace, `rustfft` and `serde_json` from the
  local cache).
- `tools/verify/perf.sh`: latency and CPU per preset and quantum.
- `tools/speaker-presets.sh`: writes `presets/speaker/*.conf` (one per preset, `--check` compares).
