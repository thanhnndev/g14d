#!/usr/bin/env python3
"""Listening files for finding rattles and buzzes on the speakers (stdlib only).

Writes two 48 kHz 16-bit stereo WAV files (same signal on both channels) to OUT_DIR (default
~/.local/share/g14d/listen):

- sweep.wav: a slow logarithmic sweep 20 Hz -> 20 kHz over 90 s, preceded by 2 s of silence. The frequency at any
  moment is printed as a table, so "it buzzes at 0:31" can be turned into a frequency.
- steps.wav: 1/3-octave tones from 25 Hz to 16 kHz, 3 s each with 0.5 s silence between, the frequency of each step
  printed. Easier to pin down a rattle than the sweep.

Level: LEVEL_DBFS peak (default -20 dBFS). Start at a low volume and raise it slowly.
Usage: python3 -I tools/listen/sweep.py [OUT_DIR] [LEVEL_DBFS]
"""

import math
import os
import struct
import sys
import wave

RATE = 48000
F0, F1 = 20.0, 20000.0
SWEEP_S = 90.0
LEAD_S = 2.0
FADE_S = 0.02
STEP_S, GAP_S = 3.0, 0.5
THIRD_OCTAVES = [25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000,
                 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000]


def write(path, samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        frames = bytearray()
        for x in samples:
            v = max(-32767, min(32767, int(round(x * 32767))))
            frames += struct.pack("<hh", v, v)
        w.writeframes(bytes(frames))


def fade(i, n):
    k = int(FADE_S * RATE)
    return min(1.0, i / k, (n - 1 - i) / k) if k else 1.0


def sweep(amp):
    n = int(SWEEP_S * RATE)
    k = SWEEP_S / math.log(F1 / F0)
    out = [0.0] * int(LEAD_S * RATE)
    for i in range(n):
        t = i / RATE
        phase = 2 * math.pi * F0 * k * (math.exp(t / k) - 1)
        out.append(amp * fade(i, n) * math.sin(phase))
    return out, k


def steps(amp):
    out = [0.0] * int(LEAD_S * RATE)
    table = []
    n = int(STEP_S * RATE)
    for f in THIRD_OCTAVES:
        table.append((len(out) / RATE, f))
        out += [amp * fade(i, n) * math.sin(2 * math.pi * f * i / RATE) for i in range(n)]
        out += [0.0] * int(GAP_S * RATE)
    return out, table


def mmss(s):
    return f"{int(s // 60)}:{int(s % 60):02d}"


def main():
    out_dir = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/.local/share/g14d/listen")
    level = float(sys.argv[2]) if len(sys.argv) > 2 else -20.0
    amp = 10 ** (level / 20)
    os.makedirs(out_dir, exist_ok=True)

    s, k = sweep(amp)
    write(os.path.join(out_dir, "sweep.wav"), s)
    print(f"sweep.wav: {F0:.0f} Hz -> {F1/1000:.0f} kHz in {SWEEP_S:.0f} s after {LEAD_S:.0f} s silence, {level:+.0f} dBFS")
    print("  time  frequency")
    for sec in range(0, int(SWEEP_S) + 1, 5):
        print(f"  {mmss(LEAD_S + sec):>5}  {F0 * math.exp(sec / k):7.0f} Hz")
    print("  (between rows: f = 20 Hz * 1000^((t - 2 s) / 90 s))")

    st, table = steps(amp)
    write(os.path.join(out_dir, "steps.wav"), st)
    print(f"\nsteps.wav: 1/3-octave tones, {STEP_S:.0f} s each, {level:+.0f} dBFS")
    print("  " + "  ".join(f"{mmss(t)} {f:g}" for t, f in table))
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
