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
of the local FLEURS Vietnamese test set for this first run; eight clean VCTK clips, `p232_001`…`p232_010` from
`bench/mic/data/vctk-demand`, resampled to 48 kHz, from the gap-closing run on, because the FLEURS files are gone;
`speech_raw.wav` is not in the repository); only statistics are compared, and the speech features are ratios (speech
against noise shaped like that same speech).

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

## Closing the gaps: leveler, loud highs, dialog (2026-12-15)

What changed, what it was fitted to, and the replay before and after for all 19 presets.

### How it was measured

`g14d-bench-speaker sim <preset> program.raw out.raw` runs the chain offline: the EQ and widener from the same
`filter_chain::controls` the graph gets, then the shipping `g14d_dsp` leveler and limiter. One replay takes 1.5 s
instead of 3.5 min. Checked against PipeWire: the same program through `tools/verify/run.sh` gives identical numbers on
every row (0.00 dB difference on Dynamic and Game · Performance before the change; after it, 0.00 dB on Game · Performance and within 0.4 dB on Voice, whose dialog shelf is recomputed at block-dependent moments).
`fitall` fits the leveler to the Windows data; the objective is the mean over feature groups of each group's mean
square: sweeps at 50 Hz–10 kHz and ten levels (60 points), the 1 kHz sweep row on its own, steady pink noise at ten
levels, the level steps (low, high and the tail after the step down), speech / SSN / ducking, the correlated pink
blocks (ρ = −1 left out, see the virtualizer below), the low tones. Sweep points are calibrated by `analyze`'s value
minus the fit's own time-domain reading, both on the old chain.

Speech for these runs: eight VCTK clips (the FLEURS clips of the first run are gone), so the "before" numbers here
differ from the first table above by up to 0.5 dB on the speech rows.

### Why the leveler gave quiet noise +22 dB on Game

The Windows data separate three things the Linux leveler had folded into one 1 kHz sine curve:

1. **Noise and sines are read differently.** On Game the Windows leveler gives steady pink noise at −40 dBFS RMS
   +8 dB where its own 1 kHz sine curve (and the old Linux chain, which used it for everything) gives +22. Broadband
   sound reads louder than a sine of the same power: a loudness sum over bands, not a power detector.
2. **Gain moves slowly near its target and fast far from it.** In the steps Windows' gain sits for ~0.6 s and then
   jumps 9 dB in 0.5 s; within a few dB it drifts over seconds. One attack and one release cannot do both.
3. **Loud-level reduction depends on frequency** (the 10 kHz row). With the leveler off (`custom_virt0_lev0`) Windows'
   sweeps still fall at loud levels, by frequency: Voice at −1 dBFS loses 11.7 dB at 1 kHz and 1.0 dB at 10 kHz, Dynamic
   6.1 and 2.1 dB, Music 5.5 and 0.2 dB, and 300 Hz loses the most. Linux applied the 1 kHz reduction to everything.
   It was not the limiter: the replay without the limiter gives the same 10 kHz numbers (Voice −7.3 / −7.0, Dynamic
   −5.0 / −3.8, Music −2.7 / −3.7 dB at −3 / −1 dBFS, with and without it).

Not the expander and not the maximum gain: the old curve's boost below −40 dBFS was right for sines.

### What the leveler is now (`g14d_core::leveler`, `g14d_dsp::leveler`)

- **Detector**: ten octave bands (31.5 Hz–16 kHz, RBJ bandpass, 10 ms power each), level
  `(10/α)·log10 Σ (w_b·p_b)^α`, calibrated so a 1 kHz sine reads its own level. The band weights make the loud-level
  reduction frequency dependent (a 10 kHz sine reads quieter than a 300 Hz one); α < 1 makes broadband sound read
  louder than a sine. The level rises at once and falls with the detector release (0–0.67 s). Updated every 16
  samples. With all weights 0 and α = 1 it is the old plain-power detector.
- **Gain**: slow attack / release (0.5–3 s / 4–10 s) while within the slow range (3–7 dB) of the target, fast
  (5–100 ms / 50 ms–0.8 s) beyond it, so a loud onset is still pulled down within a few ms.
- **Curve**: the six points are fitted with the rest, so they are no longer the 1 kHz sine table.
- **Dialog lift** (below), in the same plugin since it reuses the detector's bands.
- All per preset in `g14d_core::leveler_fit` (19 rows, generated by `bench/speaker fitall`); new LADSPA ports
  (`Fast attack s`, `Fast release s`, `Slow range dB`, `Weight <f> Hz dB`, `Loudness exponent`,
  `Detector release s`, `Dialog lift dB`) written by `filter_chain::leveler_controls`, one list for the graph and for
  the live `Props` update.

### Dialog enhancer

Windows lifts speech against speech-shaped noise with a rising curve (Custom, virtualizer and leveler off: +1.1 dB at
1 kHz, +3.1 at 2 kHz, +4.8 at 4 kHz, +7.0 at 8 kHz, re 500 Hz) and does nothing to stationary noise. Linux had it in
the static EQ, so speech and noise got the same.

Built: a high shelf at 4 kHz, Q 0.4 (fits the Windows shape within 0.7 dB RMS from 500 Hz to 10 kHz), whose gain
follows a speech detector: the voice band (the leveler detector's 500 Hz, 1 kHz and 2 kHz bands) against its 0.2 s mean;
a dip of 4 dB below it then a rise of 2 dB above it is one onset; onsets per second over a 1.5 s leak; lift from 1.2 to
full at 2.5 per second (speech has 3–5 syllables a second). On the replay the lift (Voice, 7 dB set) is fully on in
speech (median 7.0 dB) and speech over the bed (6.85 dB), and 0.00 dB on every sweep, level step, pink block, SSN and
low tone. Per-preset amount fitted to Windows' speech − SSN from 1 to 8 kHz: Voice 7.7 dB, Custom 6.8, Custom
leveler off 7.2, virtualizer off 11.9, both off 10.3; 0 elsewhere (Game, Movie and Music show no lift on Windows).

Dynamic's Windows lift is a 1–4 kHz bump (+1.1 to +1.6 dB) that falls again above 6 kHz; the shelf cannot follow it,
the fit gives 0.3 dB, so Dynamic stays at 0 and keeps that 1.3–1.7 dB gap. A peaking shape per preset would close it.

CPU (`tools/verify/perf.sh`, 20 s, same session; Off keeps the plain detector, so it is the baseline of PipeWire's
own work): Off 1.36 / 1.45 % of one core at quantum 1024 / 256; Dynamic 1.54 / 2.63, Game · Performance 1.63 / 2.63,
Voice (with the dialog lift) 1.54 / 2.36. So the band detector and the dialog stage add about 0.2 % of a core at the
default quantum and about 1 % at 256; idle stays 0 (the filter is suspended), RSS 12.0–12.4 MB. The dialog stage
itself is one shelf per channel and a few operations every 16 samples on bands the detector already has: no
measurable difference between Voice and Dynamic.

### Before → after, Linux − Windows (offline replay, identical to PipeWire)

Columns: RMS over the ten levels for the sweep and pink rows, over the four step plateaus for steps; then values.

| Preset | 1 kHz sweep −60…−1 dBFS, RMS | Pink noise, 10 levels, RMS | Steps, RMS | Step: pink −40 dBFS, W / L | Bed ducking W / L | Speech − SSN 2 / 4 kHz, W / L | 10 kHz at −3 / −1 dBFS |
|---|---|---|---|---|---|---|---|
| dynamic | 0.40 → 0.98 | 1.48 → 0.94 | 1.26 → 1.06 | +7.1 / +4.8 → +6.0 | -1.3 / -0.9 → -2.4 | +1.3/+1.4 / -0.3/-0.1 → -0.4/-0.3 | -5.0/-3.8 → -1.1/-0.9 |
| game-performance | 1.33 → 1.56 | 3.18 → 2.38 | 8.54 → 3.41 | +8.1 / +21.8 → +14.6 | -2.4 / -8.8 → -3.4 | -1.0/-0.7 / -3.9/-1.8 → -0.4/+1.2 | -2.7/-1.1 → -1.1/+0.0 |
| game | 1.03 → 1.94 | 2.20 → 1.91 | 6.80 → 3.11 | +10.1 / +22.1 → +16.3 | -4.2 / -8.5 → -4.3 | -2.3/-1.1 / -4.2/-1.1 → -2.8/-0.2 | -0.5/+1.4 → -0.3/+2.2 |
| game-detailed | 1.02 → 1.80 | 2.40 → 1.95 | 7.11 → 3.09 | +9.4 / +21.7 → +15.4 | -3.8 / -8.3 → -4.1 | -1.7/-0.9 / -3.9/-1.2 → -1.9/+0.3 | -2.0/-1.6 → -1.1/+0.0 |
| game-warm | 1.19 → 1.55 | 1.43 → 1.80 | 5.52 → 2.87 | +11.4 / +21.3 → +17.1 | -4.4 / -8.1 → -4.7 | -2.4/-1.1 / -3.7/-0.7 → -2.3/+0.8 | +0.3/+0.2 → +1.1/+0.1 |
| game-ieq-off | 1.01 → 1.31 | 3.01 → 2.48 | 8.61 → 3.06 | +8.6 / +22.2 → +14.5 | -2.4 / -8.4 → -3.1 | -1.0/-0.7 / -3.7/-1.0 → -0.4/+1.5 | -2.8/-1.3 → -2.0/-0.7 |
| movie | 1.21 → 1.76 | 2.28 → 3.20 | 7.75 → 4.24 | +11.0 / +24.0 → +19.4 | -4.7 / -9.9 → -5.4 | -1.8/-0.8 / -4.9/-1.4 → -2.1/+0.7 | +1.3/+1.3 → +0.3/+1.4 |
| movie-detailed | 1.43 → 1.74 | 2.50 → 3.15 | 8.48 → 4.41 | +10.2 / +24.1 → +18.9 | -4.4 / -9.2 → -5.3 | -1.3/-0.5 / -4.6/-0.6 → -1.7/+0.6 | +0.8/+1.2 → -0.1/+1.2 |
| movie-warm | 1.44 → 1.75 | 2.53 → 3.25 | 6.80 → 4.08 | +11.6 / +23.3 → +19.6 | -4.8 / -10.0 → -5.4 | -2.0/-0.8 / -4.4/-1.0 → -2.6/+1.0 | -0.7/+0.5 → -0.5/+1.2 |
| movie-ieq-off | 1.19 → 2.00 | 2.64 → 4.06 | 10.21 → 4.55 | +8.8 / +24.7 → +17.5 | -3.0 / -10.1 → -4.4 | -0.2/-0.1 / -4.9/-2.2 → -1.3/+0.7 | +0.3/+2.1 → +1.6/+2.6 |
| music | 0.15 → 1.28 | 1.89 → 0.94 | 2.70 → 0.79 | +4.9 / +2.2 → +4.2 | -2.3 / +0.1 → -1.4 | -0.1/+0.1 / -0.3/-0.1 → -0.4/-0.4 | -2.7/-3.7 → +0.5/-0.2 |
| music-detailed | 0.16 → 1.03 | 1.62 → 0.81 | 2.42 → 0.80 | +4.0 / +1.6 → +3.2 | -2.3 / -0.2 → -1.6 | -0.1/+0.1 / -0.3/-0.1 → -0.6/-0.6 | -3.8/-4.7 → +0.3/-0.4 |
| music-warm | 0.30 → 1.50 | 2.01 → 1.16 | 2.88 → 1.11 | +5.6 / +2.7 → +4.4 | -2.4 / +0.2 → -1.0 | -0.1/+0.1 / -0.3/-0.1 → -0.6/-0.6 | -3.0/-3.8 → +0.3/-0.1 |
| music-ieq-off | 0.16 → 0.65 | 0.85 → 0.32 | 0.82 → 0.22 | +1.9 / +1.4 → +1.7 | +0.1 / -0.1 → +0.2 | +0.0/-0.0 / -0.2/-0.0 → -0.1/-0.2 | -5.1/-6.0 → -0.3/-0.7 |
| voice | 0.44 → 0.76 | 1.16 → 0.63 | 1.32 → 0.55 | +0.6 / +3.0 → +1.0 | +1.3 / -0.3 → +2.2 | +2.1/+3.1 / -0.3/+0.1 → +2.7/+4.3 | -7.3/-7.0 → -1.9/-0.2 |
| custom | 2.30 → 1.97 | 3.24 → 3.07 | 11.12 → 4.63 | +7.8 / +25.2 → +16.7 | -2.7 / -9.4 → -2.9 | +1.4/+2.5 / -4.8/-1.9 → +0.1/+2.8 | -1.7/-0.0 → -1.1/+0.2 |
| custom-no-leveler | 0.29 → 0.80 | 1.40 → 0.85 | 0.54 → 0.19 | +6.0 / +5.4 → +6.2 | -1.1 / -1.6 → -0.4 | +3.0/+4.0 / -0.1/+0.1 → +2.3/+3.7 | -4.6/-3.1 → -1.4/-0.1 |
| custom-no-virtualizer | 2.39 → 2.86 | 2.93 → 3.88 | 12.01 → 3.66 | +3.3 / +22.1 → +10.1 | -1.3 / -9.0 → -1.0 | +1.9/+3.7 / -4.5/-2.1 → +1.4/+4.3 | -0.3/+1.4 → +1.6/+1.7 |
| custom-no-virtualizer-no-leveler | 0.31 → 0.73 | 1.37 → 0.53 | 1.27 → 0.33 | +1.0 / +3.3 → +1.0 | -0.1 / -0.7 → +1.0 | +3.1/+4.8 / +0.3/+0.4 → +2.7/+4.7 | -4.6/-3.3 → -2.2/-1.1 |


- **Leveler on noise and steps, the biggest gap.** Game: steps 5.5–8.6 → 2.9–3.4 dB RMS, quiet pink noise at −40 dBFS
  gets +14.5…+17.1 dB instead of +21.3…+22.2 (Windows +8.1…+11.4). Ducking of the bed under speech: −8.1…−8.8 →
  −3.1…−4.7 dB (Windows −2.4…−4.4), within 1 dB on every Game preset. Movie and Custom with the leveler: steps
  6.8–12.0 → 3.7–4.6; noise rows did not improve on Movie (2.3–2.6 → 3.2–4.1): the fit traded them for steps,
  speech and sweeps. **Not within 1–2 dB yet** on Game, Movie and Custom: the low plateau of the −40 → −16 dBFS step (pink at
  −40 dBFS RMS) still gets 6–9 dB more than on Windows.
- **Dynamic, Music, Voice not worse where it matters**: noise, steps and 10 kHz better on all three (Music steps
  2.70 → 0.79, noise 1.89 → 0.94); the 1 kHz sweep row moves from 0.15–0.44 to 0.76–1.28 dB RMS (still under 1.3 dB):
  the price of one curve serving sines and noise. Low tones on Dynamic 0.47 → 1.07 dB RMS.
- **10 kHz at loud levels**: Voice −7.3 / −7.0 → −1.9 / −0.2 dB, Dynamic −5.0 / −3.8 → −1.1 / −0.9, Music −2.7 / −3.7 →
  +0.5 / −0.2; every preset within 2.6 dB.
- **Dialog**: Voice +2.7 / +4.3 against Windows +2.1 / +3.1 (was −0.3 / +0.1); Custom variants within 0.7 dB at 4 kHz.

### Virtualizer: anti-phase, hard-panned sources, highs

First only to be documented; looked into after the owner asked why it was not researched. What the Windows data show
(all 19 states, `corr_-1.0` against `corr_+1.0`, and the left-only sweep `ref_left`, R − L):

| | Windows | Linux before |
|---|---|---|
| Anti-phase pink (ρ = −1), virtualizer on (10 states) | **in phase** (ρ +0.98…+1.00), 3.5–4.0 dB below in-phase input | anti-phase, 3.0–6.4 dB **above** in-phase (pure side, widened by up to +10 dB) |
| Same, virtualizer off (Music, Voice, Custom virt off) | unchanged (ρ −1.00) | unchanged |
| Left-only sweep, R − L at 100 / 300 / 1k / 3k Hz, Dynamic | −7.3 / −12.1 / −27.9 / −13.4 dB | −5.7 / −5.6 / −4.4 / −4.0 dB |
| Same, Game / Movie / Custom (virtualizer on) | −6.2 / −6.2 / −3.6 / +2.7 dB: leaks like Linux | −5.8 / −5.6 / −4.6 / −4.1 dB |
| Same at 6 / 8 / 10 kHz, virtualizer on | −70 / −56 / −57 dB | −14 / −25 / −27 dB |

So Windows folds anti-phase content into phase in every virtualizer state (two speakers a few cm apart cancel
anti-phase sound acoustically); keeps a panned source in its speaker only in Dynamic; and above 6 kHz, where its side
gain is 0 dB, passes the stereo input through unchanged. The Linux side filters match that 0 dB in magnitude, not in
phase, hence the leak there.

Built: `g14d_steer` (LADSPA, `g14d_dsp::steer`), after the widener, fed with the widened signal and with the EQ's
output (the widener's input). Detection from the dry channels, powers and cross power over 30 ms, every 16 samples;
nothing is steered for the first 90 ms after a reset; amounts move over 20 ms and snap to exactly 0 or 1, so ordinary
stereo passes bit-exact.

- **Fold**: correlation from −0.7 to −0.95 crossfades to `(L − R)/2` on both channels at `FOLD_DB` −4.3 dB (Windows'
  −3.7, less the leveler's extra gain on the quieter folded signal). Virtualizer presets only.
- **Keep panned**: a level difference of 12 to 20 dB between the channels crossfades to the dry channels. Dynamic only.
- **Dry above 7 kHz**: Linkwitz–Riley crossover, widened below, dry above. Virtualizer presets only. Tried 5, 7 and
  9 kHz on Game · Performance: 5 kHz cuts the leak most (−25 / −44 / −56 dB at 6 / 8 / 10 kHz) but adds dry signal
  where Windows still cuts the side (−9 dB near 4 kHz): side − mid for uncorrelated noise 0.62 → 1.30 dB RMS. 7 kHz:
  −18 / −34 / −44 dB and 0.81 dB RMS.

Replay after, Linux (Windows):

| | Linux before | Linux after |
|---|---|---|
| Anti-phase, virtualizer presets: output ρ / level re in-phase | −1.00 / +3.0…+6.4 dB | +0.97…+0.99 / −2.9…−3.8 dB (W +0.98…+1.00 / −3.5…−4.0) |
| Left-only, Dynamic, R − L at 100 Hz–10 kHz | −4.0 to −30.6 dB | −62 to −102 dB (W −7 to −71) |
| Left-only, Game/Movie/Custom, at 6 / 8 / 10 kHz | −14 / −25 / −27 dB | −17…−19 / −29…−37 / −41…−59 dB (W −65…−74 / −50…−56 / −51…−57) |
| Side − mid, uncorrelated pink, 100 Hz–10 kHz, vs W | 0.55–0.62 dB RMS | 0.75–0.87 dB RMS |
| Every other row (sweeps, noise, steps, speech, tones) | | unchanged (≤ 0.1 dB) |

Real PipeWire (`tools/verify/run.sh`, then the same analysis): Game · Performance identical to the simulator on every
row; Dynamic within 0.4 dB (steps, block timing), steering rows identical (anti-phase ρ +0.97 at −2.9 dB, left-only
−62…−102 dB).

CPU (`perf.sh`, 20 s, % of one core while playing, quantum 1024 / 256), before → with steering: Off 1.36 / 1.45 →
1.27 / 2.00, Dynamic 1.54 / 2.63 → 1.73 / 2.91, Game · Performance 1.63 / 2.63 → 1.82 / 3.00, Voice 1.54 / 2.36 →
1.54 / 2.82. Off and Voice run no steering, so the run-to-run spread at 256 is about 0.5 %; the steering costs about
0.2 % at 1024. Idle 0, RSS 12 MB.

`tools/verify/verify.sh` (all 19 presets, real PipeWire): mono shape unchanged (0.26–0.91 dB RMS). Side − mid read
11 dB off on every virtualizer preset at first: its side tones are pure anti-phase, which the steering now folds, as
Windows folds anti-phase pink noise; the Windows side gain it compares with comes from uncorrelated pink noise. The
linear run now switches fold and keep-panned off: 0.42 / 0.64 / 0.67 / 0.66 dB RMS on Dynamic / Game · Performance /
Movie / Custom without leveler (main 0.37 / 0.52 / …; the rest is the dry band above 7 kHz); Music 0.02.

**Level steps got worse on that check**: steady 1 kHz sines at −60…−1 dBFS against the Windows sine table, 0.13–0.25
dB RMS on main, now 1.40–2.90 (max 2.5–5.2). The curve is now fitted to the whole replay (noise, sweeps at ten levels,
steps, speech) rather than to the sine table; one curve cannot match both, because Windows reads noise and sines
differently (above). In the replay the 1 kHz sweep row is 0.8–2.0 dB RMS.

Left open: Dynamic is now more separated than Windows at 100–300 Hz (Windows lets −7 to −12 dB through there); Game,
Movie and Custom still leak −4 to −6 dB below 3 kHz as on Windows, and Windows' +2.7 dB at 3 kHz (the right speaker
louder than the left for a left-only source) is not copied.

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

- `bench/speaker`: `gen`, `analyze`, `compare`, `lag`, `noise`, `sim` (offline chain with the shipping crates), `fit` /
  `fitall` (leveler fit; prints the rows of `g14d_core::leveler_fit`) (own Cargo workspace, `rustfft` and `serde_json`
  from the local cache).
- `tools/verify/perf.sh`: latency and CPU per preset and quantum.
- `tools/speaker-presets.sh`: writes `presets/speaker/*.conf` (one per preset, `--check` compares).
