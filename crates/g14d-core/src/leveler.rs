//! Static gain curve and timing of the volume leveler + peak limiter, fitted to the measured states.
//!
//! The curve maps an input level (dBFS, RMS-ish detector) to a gain in dB by piecewise-linear interpolation between the
//! measured points. Above the measured range the last gain is held. Below it the boost tapers to 0 dB at
//! [`EXPANDER_FLOOR_DBFS`]: the measurements show less boost at −60 than at −40 dBFS (an expander), so silence and
//! the noise floor must not be pulled up. The DSP that applies it lives in `g14d-dsp`.

use crate::measured::{LEVELS_DBFS, MeasuredState};

/// Leveler parameters derived from one measured state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelerParams {
    /// Gain in dB at each level of [`LEVELS_DBFS`].
    pub gain_db: [f32; 6],
    pub attack_s: f32,
    pub release_s: f32,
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
        Self {
            gain_db: m.gain_db,
            attack_s,
            release_s: m.release_s.max(MIN_RELEASE_S),
        }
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
