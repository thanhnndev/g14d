//! Static gain curve, detector and timing of the volume leveler, fitted to the measured states.
//!
//! The curve maps an input level (dBFS, indexed as a sine's peak) to a gain in dB by piecewise-linear interpolation
//! between the measured points. Above the measured range the last gain is held. Below it the boost tapers to 0 dB at
//! [`EXPANDER_FLOOR_DBFS`]: the measurements show less boost at −60 than at −40 dBFS (an expander), so silence and
//! the noise floor must not be pulled up.
//!
//! The level is either the plain power of the signal or a weighted loudness sum over octave bands,
//! `(10/α)·log10 Σ (w_b·p_b)^α`, scaled so a 1 kHz sine reads its own level. The band weights let a sine at 10 kHz
//! read quieter than one at 300 Hz of the same level (the Windows program pulls loud lows and mids down and leaves
//! loud highs alone), and α < 1 makes broadband sound read louder than a sine of the same power. The gain follows its
//! target at the slow attack and release while it is within [`LevelerParams::slow_range_db`] of it, and at the fast
//! times further away. The DSP that applies it lives in `g14d-dsp`.

use crate::biquad::Coeffs;
use crate::measured::{LEVELS_DBFS, MeasuredState};

/// Centre frequencies of the detector's octave bands.
pub const DETECTOR_BANDS_HZ: [f64; 10] = [
    31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0,
];

/// Leveler parameters of one preset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelerParams {
    /// Gain in dB at each level of [`LEVELS_DBFS`].
    pub gain_db: [f32; 6],
    /// Gain smoothing while the gain is within `slow_range_db` of its target.
    pub attack_s: f32,
    pub release_s: f32,
    /// Gain smoothing further from the target (a loud onset, a long drop).
    pub fast_attack_s: f32,
    pub fast_release_s: f32,
    pub slow_range_db: f32,
    /// Detector weight of each band of [`DETECTOR_BANDS_HZ`], dB. All zero with `alpha` 1 means the plain power.
    pub band_weight_db: [f32; 10],
    /// Loudness summation exponent over the bands.
    pub alpha: f32,
    /// The detected level rises at once and falls with this time constant (0: falls at once too).
    pub detector_release_s: f32,
    /// Lift of the speech-gated high shelf (dialog enhancer), dB; 0 is off.
    pub dialog_db: f32,
}

/// Measured attack times above this are treated as outliers to re-check (dolby-results.md, item 7e).
pub const ATTACK_OUTLIER_S: f32 = 0.5;
/// Attack used in place of an outlier or of a zero (too fast to measure) attack.
pub const DEFAULT_ATTACK_S: f32 = 0.05;
/// Shortest release accepted; shorter values would make the gain follow the waveform.
pub const MIN_RELEASE_S: f32 = 0.05;
/// Input level at which the leveler gain has tapered to 0 dB (expander region below the lowest measured level).
pub const EXPANDER_FLOOR_DBFS: f32 = -90.0;

impl LevelerParams {
    /// Build leveler parameters from a measured state, replacing unmeasurable or outlier timings.
    pub fn from_measured(m: &MeasuredState) -> Self {
        let attack_s = if m.attack_s <= 0.0 || m.attack_s > ATTACK_OUTLIER_S {
            DEFAULT_ATTACK_S
        } else {
            m.attack_s
        };
        Self::plain(m.gain_db, attack_s, m.release_s.max(MIN_RELEASE_S))
    }

    /// A plain-power detector with one attack and one release (the first leveler).
    pub fn plain(gain_db: [f32; 6], attack_s: f32, release_s: f32) -> Self {
        Self {
            gain_db,
            attack_s,
            release_s,
            fast_attack_s: attack_s,
            fast_release_s: release_s,
            slow_range_db: f32::MAX,
            band_weight_db: [0.0; 10],
            alpha: 1.0,
            detector_release_s: 0.0,
            dialog_db: 0.0,
        }
    }

    /// Whether the detector is the plain power (no band split needed).
    pub fn plain_detector(&self) -> bool {
        self.alpha == 1.0 && self.band_weight_db.iter().all(|w| *w == 0.0)
    }

    /// Linear band weights and the offset, in dB, that makes a 1 kHz sine read its own level.
    pub fn detector_weights(&self, sample_rate: f64) -> ([f64; 10], f64) {
        let a = f64::from(self.alpha.clamp(0.05, 5.0));
        let w = self.band_weight_db.map(|v| 10f64.powf(f64::from(v) / 10.0));
        let sum: f64 = detector_bands(sample_rate)
            .iter()
            .zip(&w)
            .map(|(k, w)| (10f64.powf(k.magnitude_db(1000.0, sample_rate) / 10.0) * w).powf(a))
            .sum();
        (w, 10.0 / a * sum.log10())
    }

    /// Gain in dB for an input level, interpolated between the measured points.
    pub fn gain_at(&self, input_dbfs: f32) -> f32 {
        let (l, g) = (&LEVELS_DBFS, &self.gain_db);
        if input_dbfs <= EXPANDER_FLOOR_DBFS {
            return 0.0;
        }
        if input_dbfs <= l[0] {
            return g[0] * (input_dbfs - EXPANDER_FLOOR_DBFS) / (l[0] - EXPANDER_FLOOR_DBFS);
        }
        for i in 1..l.len() {
            if input_dbfs <= l[i] {
                let t = (input_dbfs - l[i - 1]) / (l[i] - l[i - 1]);
                return g[i - 1] + t * (g[i] - g[i - 1]);
            }
        }
        g[l.len() - 1]
    }

    /// Output level for an input level.
    pub fn output_at(&self, input_dbfs: f32) -> f32 {
        input_dbfs + self.gain_at(input_dbfs)
    }

    /// Largest boost anywhere on the curve, dB.
    pub fn max_boost_db(&self) -> f32 {
        self.gain_db.iter().copied().fold(f32::MIN, f32::max)
    }
}

/// Detector band filters: constant-peak bandpass (RBJ), one octave wide.
pub fn detector_bands(sample_rate: f64) -> [Coeffs; 10] {
    DETECTOR_BANDS_HZ.map(|fc| {
        let w0 = 2.0 * std::f64::consts::PI * fc.min(0.42 * sample_rate) / sample_rate;
        let alpha = w0.sin() / (2.0 * std::f64::consts::SQRT_2);
        let a0 = 1.0 + alpha;
        Coeffs {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * w0.cos() / a0,
            a2: (1.0 - alpha) / a0,
        }
    })
}

/// One-pole smoothing coefficient for a time constant at a sample rate (per-sample `y += c * (x - y)`).
pub fn smoothing_coeff(time_s: f32, sample_rate: f32) -> f32 {
    if time_s <= 0.0 {
        1.0
    } else {
        1.0 - (-1.0 / (time_s * sample_rate)).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measured::find;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn interpolates_tapers_and_holds() {
        let p = LevelerParams::from_measured(find("movie_balanced").unwrap());
        assert!(approx(p.gain_at(-60.0), 24.0));
        assert!(approx(p.gain_at(-80.0), 24.0 / 3.0), "expander taper");
        assert!(approx(p.gain_at(-120.0), 0.0));
        assert!(approx(p.gain_at(-40.0), 25.9));
        assert!(approx(p.gain_at(-32.0), (25.9 + 18.8) / 2.0));
        assert!(approx(p.gain_at(0.0), -2.9));
    }

    #[test]
    fn heavy_leveler_flattens_output() {
        // Movie/Game: −40 dBFS in comes out within a few dB of −12 dBFS in.
        let p = LevelerParams::from_measured(find("game_perf").unwrap());
        let spread = p.output_at(-12.0) - p.output_at(-40.0);
        assert!(
            spread < 12.0,
            "output spread {spread} dB over a 28 dB input range"
        );
        // Dynamic is light: the output spread stays close to the input spread.
        let d = LevelerParams::from_measured(find("dynamic").unwrap());
        assert!(d.output_at(-12.0) - d.output_at(-40.0) > 20.0);
    }

    #[test]
    fn output_never_exceeds_full_scale_at_measured_points() {
        for s in crate::measured::STATES.iter() {
            let p = LevelerParams::from_measured(s);
            for &l in LEVELS_DBFS.iter() {
                assert!(
                    p.output_at(l) <= 0.0,
                    "{} at {l} dBFS -> {}",
                    s.label,
                    p.output_at(l)
                );
            }
        }
    }

    #[test]
    fn outlier_and_zero_attack_are_replaced() {
        assert!(approx(
            LevelerParams::from_measured(find("movie_off").unwrap()).attack_s,
            DEFAULT_ATTACK_S
        ));
        assert!(approx(
            LevelerParams::from_measured(find("game_perf").unwrap()).attack_s,
            DEFAULT_ATTACK_S
        ));
        assert!(approx(
            LevelerParams::from_measured(find("dynamic").unwrap()).attack_s,
            DEFAULT_ATTACK_S
        ));
        assert!(approx(
            LevelerParams::from_measured(find("game_balanced").unwrap()).attack_s,
            0.06
        ));
    }

    #[test]
    fn smoothing_coeff_matches_time_constant() {
        // After one time constant a one-pole filter reaches 1 - 1/e of a step.
        let fs = 48_000.0;
        let c = smoothing_coeff(0.01, fs);
        let mut y = 0.0f32;
        for _ in 0..480 {
            y += c * (1.0 - y);
        }
        assert!((y - (1.0 - (-1.0f32).exp())).abs() < 1e-3);
        assert!(approx(smoothing_coeff(0.0, fs), 1.0));
    }
}
