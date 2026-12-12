//! Stereo-linked volume leveler: RMS detector, measured static curve, attack/release gain smoothing in dB.

use g14d_core::leveler::{LevelerParams, smoothing_coeff};

/// Detector RMS window. Short enough to follow speech syllables, long enough not to track the waveform.
pub const DETECTOR_S: f32 = 0.010;
/// Floor added to the detector power so silence maps to a finite level well below the expander floor.
const POWER_FLOOR: f32 = 1e-12;

pub struct Leveler {
    sample_rate: f32,
    power: f32,
    gain_db: f32,
    detector_c: f32,
}

impl Leveler {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            power: POWER_FLOOR,
            gain_db: 0.0,
            detector_c: smoothing_coeff(DETECTOR_S, sample_rate),
        }
    }

    pub fn reset(&mut self) {
        self.power = POWER_FLOOR;
        self.gain_db = 0.0;
    }

    /// Current applied gain in dB (for tests and meters).
    pub fn gain_db(&self) -> f32 {
        self.gain_db
    }

    /// Process one block in place on two channels. `l` and `r` must have the same length.
    pub fn process(&mut self, p: &LevelerParams, l: &mut [f32], r: &mut [f32]) {
        let attack_c = smoothing_coeff(p.attack_s, self.sample_rate);
        let release_c = smoothing_coeff(p.release_s, self.sample_rate);
        for (xl, xr) in l.iter_mut().zip(r.iter_mut()) {
            let inst = 0.5 * (*xl * *xl + *xr * *xr);
            self.power += self.detector_c * (inst - self.power);
            // The curve is indexed by sine-sweep level in dBFS peak; a sine's power is peak²/2, hence the factor 2.
            let level_db = 10.0 * (2.0 * self.power + POWER_FLOOR).log10();
            let target = p.gain_at(level_db);
            // Gain going down means the level rose: that is the attack.
            let c = if target < self.gain_db {
                attack_c
            } else {
                release_c
            };
            self.gain_db += c * (target - self.gain_db);
            let g = 10f32.powf(self.gain_db / 20.0);
            *xl *= g;
            *xr *= g;
        }
    }
}
