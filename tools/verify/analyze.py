#!/usr/bin/env python3
"""Compare a recording of the Linux speaker chain with the Windows (Dolby) measurements.

    python3 -I analyze.py tones  REC.raw SIGNAL.json FEATURES.json
    python3 -I analyze.py levels REC.raw SIGNAL.json MEASURED.txt
    python3 -I analyze.py switch REC.raw SIGNAL.json SWITCHES       (SWITCHES: "4.0,10.0", seconds into the tone)

tones:  mono shape (mid tone, relative to 1 kHz) against `ref_both` and side - mid against the pink-noise run
        (`corr.corr_+0.0`) of the state's features.json.
levels: output gain at each input level against `g14 speaker measured <preset>` (lines "level gain").
switch: level of a steady tone every 0.5 s while presets are switched, and the largest jump between samples around each
        switch compared with the tone's own largest step (a click or dropout shows as a much larger jump, or silence).

Levels are sine-peak dBFS (RMS + 3.01 dB). Prints a table and a last line `RESULT ...` with the RMS and max differences.
Standard library only.
"""

import json
import math
import struct
import sys

SETTLE_S = 1.4  # tones: measure 0.5 s starting here inside each 2 s segment
LEVEL_TAIL_S = 1.0  # levels: measure the last second minus this guard
GUARD_S = 0.2


def load(path):
    raw = open(path, "rb").read()
    n = len(raw) // 8
    data = struct.unpack(f"<{2 * n}f", raw[: 8 * n])
    return data[0::2], data[1::2]


def onset_offset(left, rate):
    """Sample index of t = 0 in the signal, from the 1 kHz marker that starts at 1.0 s."""
    thr = 10 ** (-50 / 20)
    for i, v in enumerate(left):
        if abs(v) > thr:
            return i - rate
    sys.exit("no marker found: nothing was recorded")


def level_db(x):
    if not x:
        sys.exit("recording too short")
    return 10 * math.log10(sum(v * v for v in x) / len(x) + 1e-20) + 3.0103


def rms(values):
    return math.sqrt(sum(v * v for v in values) / len(values))


def tones(left, right, sig, features):
    rate = sig["rate"]
    off = onset_offset(left, rate)
    got = {}
    for s in sig["segments"]:
        a = off + int((s["start_s"] + SETTLE_S) * rate)
        b = a + int(0.5 * rate)
        got[(s["freq_hz"], s["kind"])] = level_db(left[a:b])

    d = json.load(open(features))
    fr, tf = d["freqs"], d["tf"]
    both = [(a + b) / 2 for a, b in zip(tf["ref_both>L"], tf["ref_both>R"])]
    corr = d["corr"]["corr_+0.0"]
    oct3 = d["oct3"]

    def near(xs, ys, f):
        return ys[min(range(len(xs)), key=lambda i: abs(xs[i] - f))]

    m1k, w1k = got[(1000, "mid")], near(fr, both, 1000)
    print(f"mid 1 kHz: out {m1k:+.1f} dBFS for {sig['segments'][0]['level_dbfs']} dBFS in "
          f"(Windows mono sweep gain at 1 kHz {w1k:+.1f} dB)")
    print("  f(Hz)  mono shape: Linux  Windows   diff | side-mid: Linux  Windows   diff")
    d_shape, d_side = [], []
    for f in sorted({k[0] for k in got}):
        shape = got[(f, "mid")] - m1k
        w_shape = near(fr, both, f) - w1k
        sm = got[(f, "side")] - got[(f, "mid")]
        w_sm = near(oct3, corr["side_gain"], f) - near(oct3, corr["mid_gain"], f) if corr["side_gain"] else 0.0
        d_shape.append(shape - w_shape)
        d_side.append(sm - w_sm)
        print(f"{f:7}  {shape:+16.1f} {w_shape:+8.1f} {shape - w_shape:+6.1f} | {sm:+14.1f} {w_sm:+8.1f} {sm - w_sm:+6.1f}")
    print(f"RESULT mono_shape rms {rms(d_shape):.2f} max {max(map(abs, d_shape)):.2f} | "
          f"side_mid rms {rms(d_side):.2f} max {max(map(abs, d_side)):.2f} dB")


def levels(left, sig, measured):
    rate = sig["rate"]
    off = onset_offset(left, rate)
    expected = {}
    for line in open(measured):
        if line.strip():
            lv, g = line.split()
            expected[int(float(lv))] = float(g)
    print("  in dBFS   gain: Linux  Windows   diff")
    diffs = []
    for s in sig["segments"]:
        end = off + int((s["start_s"] + s["len_s"] - GUARD_S) * rate)
        out = level_db(left[end - int(LEVEL_TAIL_S * rate):end])
        gain = out - s["level_dbfs"]
        want = expected[s["level_dbfs"]]
        diffs.append(gain - want)
        print(f"{s['level_dbfs']:8}  {gain:+11.1f} {want:+8.1f} {gain - want:+6.1f}")
    print(f"RESULT levels rms {rms(diffs):.2f} max {max(map(abs, diffs)):.2f} dB")


def switch(left, sig, switches):
    rate = sig["rate"]
    off = onset_offset(left, rate)
    seg = sig["segments"][0]
    start = off + int(seg["start_s"] * rate)
    end = start + int(seg["len_s"] * rate)
    times = [float(t) for t in switches.split(",") if t]
    print("  t (s)  out dBFS")
    t = 0.0
    levels = []
    while start + int((t + 0.5) * rate) <= end:
        a = start + int(t * rate)
        lv = level_db(left[a:a + int(0.5 * rate)])
        levels.append(lv)
        mark = "  <- switch" if any(t <= s < t + 0.5 for s in times) else ""
        print(f"{t:7.1f}  {lv:+8.1f}{mark}")
        t += 0.5
    # Reference step: the largest sample-to-sample change in a settled stretch before the first switch.
    ref_a, ref_b = start + int(1.0 * rate), start + int(min(times[0] - 0.2, 3.0) * rate)
    seg_ref = left[ref_a:ref_b]
    step_ref = max(abs(b - a) for a, b in zip(seg_ref, seg_ref[1:]))
    amp_ref = max(abs(v) for v in seg_ref)
    worst = 0.0
    for ts in times:
        # The Props call lands somewhere near `ts`; scan +-0.4 s, normalised by the local amplitude.
        a, b = start + int((ts - 0.4) * rate), start + int((ts + 0.4) * rate)
        w = left[a:b]
        amp = max(max(abs(v) for v in w), 1e-9)
        step = max(abs(y - x) for x, y in zip(w, w[1:])) / amp
        ratio = step / (step_ref / amp_ref)
        gap = min(level_db(left[i:i + 480]) for i in range(a, b - 480, 240))
        worst = max(worst, ratio)
        print(f"switch at {ts:.1f} s: largest step {ratio:.2f}x the tone's own, quietest 10 ms {gap:+.1f} dBFS")
    print(f"RESULT switch worst_step {worst:.2f}x | settled before {levels[int(times[0] / 0.5) - 1]:+.1f} "
          f"after {levels[-1]:+.1f} dBFS")


def main():
    if len(sys.argv) != 5 or sys.argv[1] not in ("tones", "levels", "switch"):
        sys.exit(__doc__)
    kind, rec, sig_path, ref = sys.argv[1:]
    sig = json.load(open(sig_path))
    if kind != "switch" and sig["kind"] != kind:
        sys.exit(f"{sig_path} is a `{sig['kind']}` signal, not `{kind}`")
    left, right = load(rec)
    if kind == "tones":
        tones(left, right, sig, ref)
    elif kind == "levels":
        levels(left, sig, ref)
    else:
        switch(left, sig, ref)


if __name__ == "__main__":
    main()
