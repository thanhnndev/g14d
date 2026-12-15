# Speaker-chain verification

Checks the generated PipeWire speaker chain against the Windows (Dolby) loopback measurements. Nothing is played on the
speakers and the microphone is never recorded: each run starts its own filter-chain process whose output goes to a
private null sink, and recording stops unless the recorder is linked to that sink's monitor. Everything a run creates is
removed when it ends.

```bash
cargo build --release
tools/verify/verify.sh                       # all presets, about 1 minute each
tools/verify/verify.sh "" dynamic            # default measurements dir, one preset
```

Measurements default to `../zephyrus-g14-linux-migration/dolby-capture/data2` next to this repository.

| File | Does |
|---|---|
| `signals.py` | Writes the test signals: `tones` (mid and side tones at −20 dBFS, 63 Hz–10 kHz), `levels` (1 kHz at −60…−1 dBFS), `steady` (1 kHz at −40 dBFS for 16 s) |
| `run.sh` | Plays one signal through one preset in an isolated filter-chain and records it; `--linear` sets the leveler to 0 dB; `--switch` / `--switch-hard` switch presets while it plays |
| `analyze.py` | Compares a recording with the Windows data and prints a `RESULT` line |
| `verify.sh` | Runs all of the above for every preset |
| `perf.sh` | Added latency and CPU of one preset at one quantum (4-channel null sink: processed and direct on one clock) |

What each check compares:

- **Mono shape**: mid tones relative to 1 kHz against the mono sweep (`tf.ref_both`), linear part only.
- **Side − mid**: side tone level minus mid tone level against the pink-noise run (`corr.corr_+0.0`), linear part only.
  With the leveler on this reads about 1.5 dB low, because a pure side tone leaves the widener 10 dB louder. The linear
  run switches the steering off: a side tone is anti-phase, which the virtualizer presets fold into phase as Windows
  does (the Windows side gain comes from uncorrelated pink noise, which is not folded).
- **Levels**: 1 kHz output gain per input level, full chain, against `g14 speaker measured <preset>`.

Only the Python standard library and the PipeWire command-line tools are used.

The whole Windows test program (`program2`) replayed through a preset, compared feature by feature, and the latency and
CPU numbers: [docs/speaker-linux-measurements.md](../../docs/speaker-linux-measurements.md) (`bench/speaker`, `perf.sh`).

Preset switching on a running filter (no reload):

```bash
python3 -I tools/verify/signals.py steady /tmp/steady
tools/verify/run.sh --switch game-performance@6.5 --switch music@12.5 off /tmp/steady.raw /tmp/rec.raw
python3 -I tools/verify/analyze.py switch /tmp/rec.raw /tmp/steady.json 4.0,10.0
```

`--switch` times count from the start of playback; the analyser's times count from the start of the tone, 2.5 s later.
`--switch-hard` sends the new values in one update instead of the fade sequence, to compare.

## Daemon check

`tools/verify/daemon.sh` builds the debug binaries and runs `g14d` on a private session bus (`dbus-run-session`) with
private config, state and runtime directories and a private null sink as `speaker.sink`. It checks, by printing: the
default preset on a fresh state, the filter output linked to the null sink, `g14 speaker set` and the live control value
it leaves on the node, unknown ids rejected (CLI and raw `busctl`), the saved state, the watchdog restarting a killed
filter-chain, the saved preset after a daemon restart, and no filter nodes left after stopping. It never touches the
speakers, the default devices or the real session bus.
