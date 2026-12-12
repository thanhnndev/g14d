#!/usr/bin/env python3
"""Test signals for the speaker-chain verification (raw float32, stereo, 48 kHz) plus a JSON segment plan.

    python3 -I signals.py tones  OUT    # mid and side tones at -20 dBFS: EQ shape and widener
    python3 -I signals.py levels OUT    # mono 1 kHz at the measured levels -60..-1 dBFS: leveler static curve
    python3 -I signals.py steady OUT    # mono 1 kHz at -40 dBFS for 16 s: preset switching while it plays

Writes OUT.raw and OUT.json. Every signal starts with 1 s silence, a 0.5 s 1 kHz marker at -20 dBFS and 1 s silence;
the analysers align on the marker's onset. Standard library only.
"""

import json
import math
import struct
import sys

FS = 48000
TONE_FREQS = [63, 100, 160, 250, 400, 630, 1000, 1600, 2500, 4000, 6300, 10000]
TONE_LEVEL_DBFS = -20
TONE_SEG_S = 2.0  # long enough for the leveler to settle between segments
LEVELS_DBFS = [-60, -40, -24, -12, -6, -1]  # g14d_core::measured::LEVELS_DBFS
LEVEL_SEG_S = 7.0  # the slowest measured release needs several seconds at -60 dBFS
MARKER_END_S = 2.5  # 1 s silence + 0.5 s marker + 1 s silence
FADE = 480  # 10 ms


class Writer:
    def __init__(self):
        self.buf = bytearray()

    def frame(self, left, right):
        self.buf.extend(struct.pack("<ff", left, right))

    def silence(self, seconds):
        for _ in range(int(seconds * FS)):
            self.frame(0.0, 0.0)

    def tone(self, freq, level_dbfs, seconds, side=False):
        amp = 10 ** (level_dbfs / 20)
        n = int(seconds * FS)
        for i in range(n):
            v = amp * min(1.0, i / FADE, (n - i) / FADE) * math.sin(2 * math.pi * freq * i / FS)
            self.frame(v, -v if side else v)


def preamble(w):
    w.silence(1.0)
    w.tone(1000, -20, 0.5)
    w.silence(1.0)


def tones(w):
    plan, t = [], MARKER_END_S
    for f in TONE_FREQS:
        for kind in ("mid", "side"):
            plan.append({"freq_hz": f, "kind": kind, "start_s": t, "len_s": TONE_SEG_S, "level_dbfs": TONE_LEVEL_DBFS})
            w.tone(f, TONE_LEVEL_DBFS, TONE_SEG_S, side=kind == "side")
            t += TONE_SEG_S
    return plan


def levels(w):
    plan, t = [], MARKER_END_S
    for lv in LEVELS_DBFS:
        plan.append({"freq_hz": 1000, "kind": "mid", "start_s": t, "len_s": LEVEL_SEG_S, "level_dbfs": lv})
        w.tone(1000, lv, LEVEL_SEG_S)
        t += LEVEL_SEG_S
    return plan


STEADY_S = 16.0


def steady(w):
    w.tone(1000, -40, STEADY_S)
    return [{"freq_hz": 1000, "kind": "mid", "start_s": MARKER_END_S, "len_s": STEADY_S, "level_dbfs": -40}]


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("tones", "levels", "steady"):
        sys.exit(__doc__)
    kind, out = sys.argv[1], sys.argv[2]
    w = Writer()
    preamble(w)
    plan = {"tones": tones, "levels": levels, "steady": steady}[kind](w)
    w.silence(1.0)
    with open(out + ".raw", "wb") as fh:
        fh.write(w.buf)
    with open(out + ".json", "w") as fh:
        json.dump({"kind": kind, "rate": FS, "segments": plan}, fh, indent=1)


if __name__ == "__main__":
    main()
