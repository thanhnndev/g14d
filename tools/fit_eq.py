#!/usr/bin/env python3
"""Fit the static linear part of each Dolby state to PipeWire biquads, and check the result.

Standard library only. Reads the loopback measurements of the migration repo:

    python3 -I tools/fit_eq.py ~/projects/zephyrus-g14-linux-migration/dolby-capture/data2

Model (what g14d renders as a filter-chain): a mid/side widener followed by a per-channel EQ.

    M = (L + R) / 2,  S = (L - R) / 2
    out_L = EQ(f) * ( M + W(f) * S ),   out_R = EQ(f) * ( M - W(f) * S )

The data shows this structure directly: for uncorrelated noise in, the side gain is ~10 dB above the mid gain below
800 Hz, ~9 dB below it around 4 kHz, and equal above 6 kHz (corr_+0.0 mid_gain / side_gain); for mono in, S = 0.

Targets (magnitude in dB, shapes relative to 1 kHz):
    ref_both>L, ref_both>R            -> EQ     (mono sweep: only M)
    corr_+0.0 side_gain - mid_gain    -> W      (1/3-octave bands)
Checks: ref_left>L and ref_left>R (one-channel sweep: M = S = L/2), and the output correlation for uncorrelated
input against the measured value.

Writes crates/g14d-core/src/fitted.rs (generated) and prints a comparison table.
"""

import cmath
import json
import math
import os
import subprocess
import sys
import tempfile

FS = 48000.0
# Every state measured in phase 2 (dolby-results.md) plus Voice.
STATES = [
    "dynamic",
    "game_perf", "game_balanced", "game_detailed", "game_warm", "game_off",
    "movie_balanced", "movie_detailed", "movie_warm", "movie_off",
    "music_balanced", "music_detailed", "music_warm", "music_off",
    "voice",
    "custom_virt0_lev0", "custom_virt0_lev1", "custom_virt1_lev0", "custom_virt1_lev1",
]
EQ_BANDS = 10
X_BANDS = 6
X_WEIGHT = 0.0  # weight of the one-channel crossfeed ratio in the widener fit
MAX_BOOST_DB = 12.0  # cuts may go deeper; large narrow boosts ring and eat headroom
MAX_Q = 6.0  # crossfeed quieter than this everywhere is treated as absent


# ---------------------------------------------------------------- biquads (RBJ, same as g14d_core::biquad)

def coeffs(kind, f0, q, gain_db):
    w0 = 2 * math.pi * f0 / FS
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2 * q)
    a = 10 ** (gain_db / 40)
    if kind == "lowpass":
        b = ((1 - cw) / 2, 1 - cw, (1 - cw) / 2); den = (1 + alpha, -2 * cw, 1 - alpha)
    elif kind == "peaking":
        b = (1 + alpha * a, -2 * cw, 1 - alpha * a); den = (1 + alpha / a, -2 * cw, 1 - alpha / a)
    elif kind == "lowshelf":
        s = 2 * math.sqrt(a) * alpha
        b = (a * ((a + 1) - (a - 1) * cw + s), 2 * a * ((a - 1) - (a + 1) * cw), a * ((a + 1) - (a - 1) * cw - s))
        den = ((a + 1) + (a - 1) * cw + s, -2 * ((a - 1) + (a + 1) * cw), (a + 1) + (a - 1) * cw - s)
    elif kind == "highshelf":
        s = 2 * math.sqrt(a) * alpha
        b = (a * ((a + 1) + (a - 1) * cw + s), -2 * a * ((a - 1) + (a + 1) * cw), a * ((a + 1) + (a - 1) * cw - s))
        den = ((a + 1) - (a - 1) * cw + s, 2 * ((a - 1) - (a + 1) * cw), (a + 1) - (a - 1) * cw - s)
    else:
        raise ValueError(kind)
    return b, den


def response(bands, f):
    """Complex response of a cascade at frequency f."""
    z1 = cmath.exp(-1j * 2 * math.pi * f / FS)
    z2 = z1 * z1
    h = 1 + 0j
    for kind, f0, q, g in bands:
        b, a = coeffs(kind, f0, q, g)
        h *= (b[0] + b[1] * z1 + b[2] * z2) / (a[0] + a[1] * z1 + a[2] * z2)
    return h


def db(x):
    return 20 * math.log10(max(abs(x), 1e-9))


# ---------------------------------------------------------------- data

def smooth(freqs, vals, frac=6):
    """1/frac-octave moving average in dB."""
    out = []
    for f in freqs:
        lo, hi = f * 2 ** (-0.5 / frac), f * 2 ** (0.5 / frac)
        sel = [v for g, v in zip(freqs, vals) if lo <= g <= hi]
        out.append(sum(sel) / len(sel))
    return out


def at(freqs, vals, f):
    i = min(range(len(freqs)), key=lambda i: abs(freqs[i] - f))
    return vals[i]


# ---------------------------------------------------------------- fitting

def model_db(params, freqs):
    pre, bands = params
    return [pre + db(response(bands, f)) for f in freqs]


def error(params, freqs, target, weight):
    m = model_db(params, freqs)
    num = sum(w * (a - b) ** 2 for a, b, w in zip(m, target, weight))
    return math.sqrt(num / sum(weight))


def refine(params, freqs, target, weight, fixed, sweeps=4, err_fn=None):
    """Coordinate descent over preamp and band parameters; `fixed` band indices keep their kind/Q."""
    if err_fn is None:
        err_fn = lambda p: error(p, freqs, target, weight)
    pre, bands = params
    bands = [list(b) for b in bands]
    best = err_fn((pre, bands))
    steps = [0.5, 0.15, 0.05]
    for step in steps:
        for _ in range(sweeps):
            improved = False
            candidates = [("pre", None, None)]
            for i, b in enumerate(bands):
                candidates.append(("f", i, None))
                if i not in fixed:
                    candidates.append(("g", i, None))
                    candidates.append(("q", i, None))
            for what, i, _ in candidates:
                for sign in (1, -1):
                    trial_pre, trial = pre, [list(b) for b in bands]
                    if what == "pre":
                        if trial_pre is None:
                            continue
                        trial_pre += sign * step * 4
                    elif what == "f":
                        trial[i][1] = min(19000.0, max(25.0, trial[i][1] * 2 ** (sign * step / 3)))
                    elif what == "g":
                        trial[i][3] = min(MAX_BOOST_DB, max(-25.0, trial[i][3] + sign * step * 4))
                    elif what == "q":
                        trial[i][2] = min(MAX_Q, max(0.3, trial[i][2] * 2 ** (sign * step)))
                    e = err_fn((trial_pre, trial))
                    if e < best - 1e-6:
                        best, pre, bands, improved = e, trial_pre, trial, True
            if not improved:
                break
    return (pre, [tuple(b) for b in bands]), best


def fit_eq(freqs, target, weight, n_bands):
    params = (0.0, [("lowshelf", 120.0, 0.7071, 0.0), ("highshelf", 9000.0, 0.7071, 0.0)])
    params, err = refine(params, freqs, target, weight, fixed=set())
    while len(params[1]) < n_bands and err > 0.4:
        m = model_db(params, freqs)
        resid = [(t - v) * w for t, v, w in zip(target, m, weight)]
        i = max(range(len(freqs)), key=lambda i: abs(resid[i]))
        params = (params[0], params[1] + [("peaking", freqs[i], 2.0, min(MAX_BOOST_DB, max(-25.0, resid[i])))])
        params, err = refine(params, freqs, target, weight, fixed=set())
    return params, err


# ---------------------------------------------------------------- per state

def interp_log(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (math.log(x) - math.log(xs[i - 1])) / (math.log(xs[i]) - math.log(xs[i - 1]))
            return ys[i - 1] + t * (ys[i] - ys[i - 1])


def side_err(params, freqs, w_target, w_weight, x_target, x_weight):
    """Joint error: |W| against side/mid (noise), and |1-W|/|1+W| against the one-channel crossfeed ratio."""
    pre, bands = params
    g = 10 ** (pre / 20)
    ea = eb = 0.0
    for f, wt, ww, xt, xw in zip(freqs, w_target, w_weight, x_target, x_weight):
        if ww == 0 and xw == 0:
            continue
        wv = response(bands, f) * g
        if ww:
            ea += ww * (db(wv) - wt) ** 2
        if xw:
            eb += xw * (db((1 - wv) / (1 + wv)) - xt) ** 2
    return math.sqrt(ea / sum(w_weight)) + X_WEIGHT * math.sqrt(eb / max(sum(x_weight), 1e-9))


def fit_side(freqs, w_target, w_weight, x_target, x_weight):
    ef = lambda p: side_err(p, freqs, w_target, w_weight, x_target, x_weight)
    params = (0.0, [("lowshelf", 900.0, 0.7071, w_target[0])])
    params, err = refine(params, freqs, None, None, fixed=set(), err_fn=ef)
    while len(params[1]) < X_BANDS:
        m = model_db(params, freqs)
        resid = [(t - v) * w for t, v, w in zip(w_target, m, w_weight)]
        i = max(range(len(freqs)), key=lambda i: abs(resid[i]))
        trial = (params[0], params[1] + [("peaking", freqs[i], 1.5, min(MAX_BOOST_DB, max(-25.0, resid[i])))])
        trial, terr = refine(trial, freqs, None, None, fixed=set(), err_fn=ef)
        if terr > err - 0.05:
            break
        params, err = trial, terr
    wa = side_err(params, freqs, w_target, w_weight, x_target, [0.0] * len(freqs))
    return params, wa


def fit_state(data_dir, label):
    d = json.load(open(os.path.join(data_dir, label, "features.json")))
    freqs = d["freqs"]
    tf = d["tf"]
    both = smooth(freqs, [(a + b) / 2 for a, b in zip(tf["ref_both>L"], tf["ref_both>R"])])
    direct = smooth(freqs, [(a + b) / 2 for a, b in zip(tf["ref_left>L"], tf["ref_right>R"])])
    cross = smooth(freqs, [(a + b) / 2 for a, b in zip(tf["ref_left>R"], tf["ref_right>L"])])

    ref1k = at(freqs, both, 1000.0)
    eq_target = [v - ref1k for v in both]
    w_full = [1.0 if 40 <= f <= 16000 else 0.0 for f in freqs]
    eq, eq_err = fit_eq(freqs, eq_target, w_full, EQ_BANDS)

    corr = d["corr"]["corr_+0.0"]
    oct3 = d["oct3"]
    side_rel = [sg - mg for mg, sg in zip(corr["mid_gain"], corr["side_gain"] or corr["mid_gain"])]
    w, w_err = None, None
    if max(abs(v) for v in side_rel) > 1.5:
        w_target = [interp_log(oct3, side_rel, f) for f in freqs]
        w_weight = [1.0 if 25 <= f <= 16000 else 0.0 for f in freqs]
        x_target = [max(c - dd, -30.0) for c, dd in zip(cross, direct)]
        x_weight = [1.0 if 40 <= f <= 8000 else 0.0 for f in freqs]
        w, w_err = fit_side(freqs, w_target, w_weight, x_target, x_weight)

    def out_db(f, l_in, r_in):
        e = response(eq[1], f) * 10 ** (eq[0] / 20)
        m, sd = (l_in + r_in) / 2, (l_in - r_in) / 2
        ws = response(w[1], f) * 10 ** (w[0] / 20) if w else 1.0
        return db(e * (m + ws * sd)), db(e * (m - ws * sd))

    def shape_err(pred, meas, weight):
        o = sum(wt * (b - a) for a, b, wt in zip(pred, meas, weight)) / sum(weight)
        return math.sqrt(sum(wt * (a + o - b) ** 2 for a, b, wt in zip(pred, meas, weight)) / sum(weight)), o

    pred_left_l = [out_db(f, 1, 0)[0] for f in freqs]
    pred_left_r = [out_db(f, 1, 0)[1] for f in freqs]
    direct_err, _ = shape_err(pred_left_l, direct, w_full)
    # Crossfeed is only meaningful where it is not buried in the noise floor.
    w_cross = [1.0 if (40 <= f <= 16000 and c - dd > -30) else 0.0 for f, c, dd in zip(freqs, cross, direct)]
    cross_err = shape_err(pred_left_r, cross, w_cross)[0] if sum(w_cross) > 10 else None

    # Output correlation for uncorrelated equal-power L, R (so M and S uncorrelated, equal power), pink noise.
    num = den = 0.0
    for f in oct3:  # same 1/3-octave bands as the measurement (pink noise: equal power per band)
        e2 = abs(response(eq[1], f)) ** 2
        ws2 = abs(response(w[1], f) * 10 ** (w[0] / 20)) ** 2 if w else 1.0
        num += e2 * (1 - ws2)
        den += e2 * (1 + ws2)
    rho_model = num / den

    pred_both = [db(response(eq[1], f) * 10 ** (eq[0] / 20)) for f in freqs]
    _, o = shape_err(pred_both, eq_target, w_full)
    mono_1k = at(freqs, pred_both, 1000.0)
    return {
        "label": label,
        "eq": eq,
        "eq_err": eq_err,
        "w": w,
        "w_err": w_err,
        "direct_err": direct_err,
        "cross_err": cross_err,
        "rho_model": rho_model,
        "rho_measured": corr["rho_out"],
        "mono_1k_db": mono_1k,
        "check": [(f, at(freqs, direct, f) - at(freqs, direct, 1000.0), at(freqs, pred_left_l, f) - at(freqs, pred_left_l, 1000.0),
                   at(freqs, cross, f) - at(freqs, direct, f), at(freqs, pred_left_r, f) - at(freqs, pred_left_l, f))
                  for f in (100, 300, 1000, 2000, 4000, 8000)],
    }


# ---------------------------------------------------------------- output

def rust_bands(bands, indent):
    kinds = {"lowpass": "Lowpass", "peaking": "Peaking", "lowshelf": "Lowshelf", "highshelf": "Highshelf"}
    lines = []
    for kind, f, q, g in bands:
        lines.append(f"{indent}Band {{ kind: Kind::{kinds[kind]}, freq_hz: {f:.1f}, q: {q:.4f}, gain_db: {g:.2f} }},")
    return "\n".join(lines)


def write_rust(results, path, source, commit):
    out = [
        "//! GENERATED by tools/fit_eq.py from the Dolby loopback measurements. Do not edit: rerun the tool.",
        f"//! Source: {source}",
        "//! Regenerate: `python3 -I tools/fit_eq.py && cargo fmt`; check: `python3 -I tools/fit_eq.py --check`.",
        "//!",
        "//! Model: mid/side widener `W` on the side signal, then a per-channel EQ (0 dB at 1 kHz, `eq_gain_db` aside).",
        "//! Errors are RMS dB of shapes (level offset removed) over 40 Hz-16 kHz.",
        "",
        "#![allow(clippy::approx_constant)] // fitted Q values can land near constants like SQRT_2",
        "",
        "use crate::biquad::{Band, Kind};",
        "",
        "#[derive(Debug, Clone, Copy, PartialEq)]",
        "pub struct FittedWidener {",
        "    /// Side gain relative to mid, before `bands`, dB.",
        "    pub gain_db: f64,",
        "    pub bands: &'static [Band],",
        "    /// Fit error of the side/mid curve.",
        "    pub fit_rms_db: f64,",
        "}",
        "",
        "#[derive(Debug, Clone, Copy, PartialEq)]",
        "pub struct FittedState {",
        "    pub label: &'static str,",
        "    pub eq: &'static [Band],",
        "    pub eq_gain_db: f64,",
        "    pub widener: Option<FittedWidener>,",
        "    /// EQ fit against the mono (two-channel) sweep.",
        "    pub eq_fit_rms_db: f64,",
        "    /// Whole model against the one-channel sweep, same-side output (not used for fitting).",
        "    pub direct_check_rms_db: f64,",
        "    /// Whole model against the one-channel sweep, opposite-side output, where it is above the noise.",
        "    pub cross_check_rms_db: Option<f64>,",
        "    /// Output correlation for uncorrelated input: model and measured.",
        "    pub rho_model: f64,",
        "    pub rho_measured: f64,",
        "}",
        "",
        "/// Commit of the measurement repository the fit was made from (`-dirty` if it had local changes).",
        f'pub const SOURCE_COMMIT: &str = "{commit}";',
        "",
        "pub const FITTED: &[FittedState] = &[",
    ]
    for r in results:
        out.append("    FittedState {")
        out.append(f'        label: "{r["label"]}",')
        out.append("        eq: &[")
        out.append(rust_bands(r["eq"][1], "            "))
        out.append("        ],")
        out.append(f"        eq_gain_db: {r['eq'][0]:.2f},")
        if r["w"] is None:
            out.append("        widener: None,")
        else:
            out.append("        widener: Some(FittedWidener {")
            out.append(f"            gain_db: {r['w'][0]:.2f},")
            out.append("            bands: &[")
            out.append(rust_bands(r["w"][1], "                "))
            out.append("            ],")
            out.append(f"            fit_rms_db: {r['w_err']:.2f},")
            out.append("        }),")
        out.append(f"        eq_fit_rms_db: {r['eq_err']:.2f},")
        out.append(f"        direct_check_rms_db: {r['direct_err']:.2f},")
        out.append("        cross_check_rms_db: " + ("None," if r["cross_err"] is None else f"Some({r['cross_err']:.2f}),"))
        out.append(f"        rho_model: {r['rho_model']:.2f},")
        out.append(f"        rho_measured: {r['rho_measured']:.2f},")
        out.append("    },")
    out += ["];", "", "pub fn find(label: &str) -> Option<&'static FittedState> {",
            "    FITTED.iter().find(|s| s.label == label)", "}"]
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


def source_commit(data_dir):
    """Short commit of the measurement repo, with `-dirty` when it has local changes; `unknown` without git."""
    try:
        head = subprocess.run(["git", "-C", data_dir, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", data_dir, "status", "--porcelain", "--", "."],
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    check = "--check" in sys.argv[1:]
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.abspath(os.path.expanduser(args[0] if args else os.path.join(
        repo, "..", "zephyrus-g14-linux-migration", "dolby-capture", "data2")))
    if not os.path.isdir(data_dir):
        sys.exit(f"measurements not found: {data_dir}")
    results = []
    for label in STATES:
        r = fit_state(data_dir, label)
        results.append(r)
        wtxt = "none" if r["w"] is None else f"{r['w_err']:.2f} dB, {len(r['w'][1])} bands"
        ctxt = "n/a" if r["cross_err"] is None else f"{r['cross_err']:.2f}"
        print(f"{label:18s} EQ {r['eq_err']:.2f} dB ({len(r['eq'][1])} bands) | widener {wtxt} | "
              f"check: one-channel same side {r['direct_err']:.2f} dB, other side {ctxt} dB | "
              f"rho model {r['rho_model']:+.2f} vs measured {r['rho_measured']:+.2f}")
    target = os.path.join(repo, "crates/g14d-core/src/fitted.rs")
    source = "zephyrus-g14-linux-migration/dolby-capture/data2/<state>/features.json (tf ref_*, corr)"
    commit = source_commit(data_dir)
    if not check:
        write_rust(results, target, source, commit)
        print("wrote crates/g14d-core/src/fitted.rs (run `cargo fmt` next)")
        return
    # --check: regenerate into a temporary copy of the crate file, format it the same way, and compare.
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "fitted.rs")
        write_rust(results, out, source, commit)
        subprocess.run(["rustfmt", "--edition", "2024", out], check=True)
        same = open(out).read() == open(target).read()
    print("fitted.rs is up to date" if same else "fitted.rs is OUT OF DATE: rerun tools/fit_eq.py and cargo fmt")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
