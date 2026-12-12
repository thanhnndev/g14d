//! Biquad coefficients (RBJ Audio EQ Cookbook, the same family PipeWire's `bq_*` builtins implement) and their
//! magnitude response, used to predict a filter-chain's curve before it runs and to compare it with the measurements.

use std::f64::consts::PI;

/// Biquad kind, mirroring PipeWire's builtin labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Lowpass,
    Highpass,
    Peaking,
    Lowshelf,
    Highshelf,
}

impl Kind {
    /// PipeWire filter-chain builtin label.
    pub fn label(self) -> &'static str {
        match self {
            Kind::Lowpass => "bq_lowpass",
            Kind::Highpass => "bq_highpass",
            Kind::Peaking => "bq_peaking",
            Kind::Lowshelf => "bq_lowshelf",
            Kind::Highshelf => "bq_highshelf",
        }
    }
}

/// One biquad stage as configured in a filter-chain node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    pub kind: Kind,
    pub freq_hz: f64,
    pub q: f64,
    /// Gain in dB (peaking and shelves only).
    pub gain_db: f64,
}

/// Normalised coefficients, `a0 == 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Band {
    pub fn coeffs(&self, sample_rate: f64) -> Coeffs {
        let w0 = 2.0 * PI * self.freq_hz / sample_rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * self.q);
        let a = 10f64.powf(self.gain_db / 40.0);
        let (b0, b1, b2, a0, a1, a2) = match self.kind {
            Kind::Lowpass => {
                let b = (1.0 - cos) / 2.0;
                (b, 1.0 - cos, b, 1.0 + alpha, -2.0 * cos, 1.0 - alpha)
            }
            Kind::Highpass => {
                let b = (1.0 + cos) / 2.0;
                (b, -(1.0 + cos), b, 1.0 + alpha, -2.0 * cos, 1.0 - alpha)
            }
            Kind::Peaking => (
                1.0 + alpha * a,
                -2.0 * cos,
                1.0 - alpha * a,
                1.0 + alpha / a,
                -2.0 * cos,
                1.0 - alpha / a,
            ),
            Kind::Lowshelf => {
                let s = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) - (a - 1.0) * cos + s),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cos),
                    a * ((a + 1.0) - (a - 1.0) * cos - s),
                    (a + 1.0) + (a - 1.0) * cos + s,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cos),
                    (a + 1.0) + (a - 1.0) * cos - s,
                )
            }
            Kind::Highshelf => {
                let s = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) + (a - 1.0) * cos + s),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cos),
                    a * ((a + 1.0) + (a - 1.0) * cos - s),
                    (a + 1.0) - (a - 1.0) * cos + s,
                    2.0 * ((a - 1.0) - (a + 1.0) * cos),
                    (a + 1.0) - (a - 1.0) * cos - s,
                )
            }
        };
        Coeffs {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }
}

impl Coeffs {
    /// Magnitude response in dB at a frequency.
    pub fn magnitude_db(&self, freq_hz: f64, sample_rate: f64) -> f64 {
        let w = 2.0 * PI * freq_hz / sample_rate;
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let (nr, ni) = (
            self.b0 + self.b1 * c1 + self.b2 * c2,
            -(self.b1 * s1 + self.b2 * s2),
        );
        let (dr, di) = (
            1.0 + self.a1 * c1 + self.a2 * c2,
            -(self.a1 * s1 + self.a2 * s2),
        );
        10.0 * ((nr * nr + ni * ni) / (dr * dr + di * di)).log10()
    }
}

/// Magnitude in dB of a cascade of bands at a frequency.
pub fn cascade_db(bands: &[Band], freq_hz: f64, sample_rate: f64) -> f64 {
    bands
        .iter()
        .map(|b| b.coeffs(sample_rate).magnitude_db(freq_hz, sample_rate))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    fn band(kind: Kind, freq_hz: f64, q: f64, gain_db: f64) -> Band {
        Band {
            kind,
            freq_hz,
            q,
            gain_db,
        }
    }

    #[test]
    fn peaking_hits_its_gain_at_centre_and_is_flat_far_away() {
        let b = band(Kind::Peaking, 2000.0, 1.0, 3.0);
        assert!((b.coeffs(FS).magnitude_db(2000.0, FS) - 3.0).abs() < 1e-9);
        assert!(b.coeffs(FS).magnitude_db(20.0, FS).abs() < 0.01);
    }

    #[test]
    fn butterworth_lowpass_is_minus_3db_at_cutoff() {
        let b = band(Kind::Lowpass, 5500.0, std::f64::consts::FRAC_1_SQRT_2, 0.0);
        let c = b.coeffs(FS);
        assert!((c.magnitude_db(5500.0, FS) + 3.0103).abs() < 0.01);
        assert!(c.magnitude_db(100.0, FS).abs() < 0.01);
        assert!(c.magnitude_db(20_000.0, FS) < -20.0);
    }

    #[test]
    fn shelves_reach_their_gain() {
        let lo = band(Kind::Lowshelf, 200.0, std::f64::consts::FRAC_1_SQRT_2, -6.0);
        assert!((lo.coeffs(FS).magnitude_db(20.0, FS) + 6.0).abs() < 0.1);
        let hi = band(
            Kind::Highshelf,
            8000.0,
            std::f64::consts::FRAC_1_SQRT_2,
            4.0,
        );
        assert!((hi.coeffs(FS).magnitude_db(22_000.0, FS) - 4.0).abs() < 0.2);
    }

    #[test]
    fn cascade_adds_in_db() {
        let bands = [
            band(Kind::Peaking, 1000.0, 1.0, 2.0),
            band(Kind::Peaking, 1000.0, 1.0, 1.5),
        ];
        assert!((cascade_db(&bands, 1000.0, FS) - 3.5).abs() < 1e-9);
    }
}
