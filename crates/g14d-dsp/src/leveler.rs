//! Stereo-linked volume leveler: plain-power or band-weighted loudness detector, measured static curve, gain smoothing
//! in dB with slow and fast times. See `g14d_core::leveler` for the model.

use g14d_core::biquad::Coeffs;
use g14d_core::leveler::{LevelerParams, detector_bands, smoothing_coeff};

/// Detector power smoothing. Short enough to follow speech syllables, long enough not to track the waveform.
pub const DETECTOR_S: f32 = 0.010;
/// The level and the gain target are updated once per this many samples (0.33 ms at 48 kHz).
pub const FRAME: usize = 16;
/// Floor added to the detector power so silence maps to a finite level well below the expander floor.
const POWER_FLOOR: f64 = 1e-12;
const BANDS: usize = 10;
/// Detector bands summed for the dialog detector: 500 Hz, 1 kHz, 2 kHz.
const DIALOG_BANDS: [usize; 3] = [4, 5, 6];
/// Local mean of the voice-band level; an onset is a dip of `DIALOG_DIP_DB` below it followed by a rise of
/// `DIALOG_RISE_DB` above it. Steady noise moves about ±1 dB around its mean; syllables 6–20 dB.
const DIALOG_MEAN_S: f32 = 0.2;
const DIALOG_DIP_DB: f64 = 4.0;
const DIALOG_RISE_DB: f64 = 2.0;
/// Onsets are counted with this leak; the lift starts at the first rate (per second) and is full at the second.
/// Speech runs at 3–5 syllables a second; a level sweep or a step gives one event every few seconds.
const DIALOG_COUNT_S: f32 = 1.5;
const DIALOG_RATE: (f64, f64) = (1.2, 2.5);
/// Onsets quieter than this do not count (a noise floor).
const DIALOG_GATE_DBFS: f64 = -70.0;
/// How fast the lift follows.
const DIALOG_LIFT_S: f32 = 0.15;
/// Shelf corner and slope.
pub const DIALOG_SHELF_HZ: f64 = 4000.0;
pub const DIALOG_SHELF_Q: f64 = 0.4;

fn dialog_shelf(gain_db: f64, sample_rate: f64) -> Coeffs {
    g14d_core::biquad::Band {
        kind: g14d_core::biquad::Kind::Highshelf,
        freq_hz: DIALOG_SHELF_HZ,
        q: DIALOG_SHELF_Q,
        gain_db,
    }
    .coeffs(sample_rate)
}

/// Transposed direct form II, f64 state: the 31.5 Hz band sits at 0.07 % of the sample rate.
#[derive(Clone, Copy)]
struct Bq {
    k: Coeffs,
    z1: f64,
    z2: f64,
}

impl Bq {
    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let y = self.k.b0 * x + self.z1;
        self.z1 = self.k.b1 * x - self.k.a1 * y + self.z2;
        self.z2 = self.k.b2 * x - self.k.a2 * y;
        y
    }
}

pub struct Leveler {
    sample_rate: f32,
    detector_c: f64,
    power: f64,
    bands_l: [Bq; BANDS],
    bands_r: [Bq; BANDS],
    band_power: [f64; BANDS],
    /// Weights and calibration for the parameters they were computed from.
    weights: Option<([f32; BANDS], f32, [f64; BANDS], f64)>,
    level_db: f64,
    target_db: f32,
    gain_db: f32,
    phase: usize,
    dialog: Dialog,
}

/// Speech-gated high shelf: the lift follows the rate of syllable-like onsets in the voice band.
#[derive(Clone, Copy)]
struct Dialog {
    /// Voice-band level (dB) and its local mean.
    fast_db: f64,
    mean_db: f64,
    /// A dip below the mean arms the onset detector; a rise above it counts an onset.
    armed: bool,
    /// Leaky onset count; divided by its time constant, an onset rate per second.
    onsets: f64,
    lift_db: f64,
    /// Lift the shelf coefficients were last computed for.
    shelf_db: f64,
    shelf_l: Bq,
    shelf_r: Bq,
}

impl Dialog {
    fn new() -> Self {
        let k = Coeffs {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        };
        Self {
            fast_db: -120.0,
            mean_db: -120.0,
            armed: false,
            onsets: 0.0,
            lift_db: 0.0,
            shelf_db: 0.0,
            shelf_l: Bq {
                k,
                z1: 0.0,
                z2: 0.0,
            },
            shelf_r: Bq {
                k,
                z1: 0.0,
                z2: 0.0,
            },
        }
    }
}

impl Leveler {
    pub fn new(sample_rate: f32) -> Self {
        let bq = detector_bands(f64::from(sample_rate)).map(|k| Bq {
            k,
            z1: 0.0,
            z2: 0.0,
        });
        Self {
            sample_rate,
            detector_c: f64::from(smoothing_coeff(DETECTOR_S, sample_rate)),
            power: POWER_FLOOR,
            bands_l: bq,
            bands_r: bq,
            band_power: [POWER_FLOOR; BANDS],
            weights: None,
            level_db: -120.0,
            target_db: 0.0,
            gain_db: 0.0,
            phase: 0,
            dialog: Dialog::new(),
        }
    }

    /// Current speech lift in dB at the top of the shelf (for tests and meters).
    pub fn dialog_lift_db(&self) -> f32 {
        self.dialog.lift_db as f32
    }

    /// Once per frame: follow the voice band's modulation and move the shelf.
    fn update_dialog(&mut self, p: &LevelerParams, frame_rate: f32) {
        let d = &mut self.dialog;
        let voice: f64 = DIALOG_BANDS.iter().map(|&k| self.band_power[k]).sum();
        d.fast_db = 10.0 * (2.0 * voice + POWER_FLOOR).log10();
        let c = |t: f32| f64::from(smoothing_coeff(t, frame_rate));
        d.mean_db += c(DIALOG_MEAN_S) * (d.fast_db - d.mean_db);
        d.onsets -= c(DIALOG_COUNT_S) * d.onsets;
        if d.fast_db < d.mean_db - DIALOG_DIP_DB {
            d.armed = true;
        } else if d.armed && d.fast_db > d.mean_db + DIALOG_RISE_DB && d.fast_db > DIALOG_GATE_DBFS
        {
            d.armed = false;
            d.onsets += 1.0;
        }
        let rate = d.onsets / f64::from(DIALOG_COUNT_S);
        let on = ((rate - DIALOG_RATE.0) / (DIALOG_RATE.1 - DIALOG_RATE.0)).clamp(0.0, 1.0);
        d.lift_db += c(DIALOG_LIFT_S) * (on * f64::from(p.dialog_db) - d.lift_db);
        if (d.lift_db - d.shelf_db).abs() > 0.05 || (d.lift_db == 0.0) != (d.shelf_db == 0.0) {
            let k = dialog_shelf(d.lift_db, f64::from(self.sample_rate));
            d.shelf_l.k = k;
            d.shelf_r.k = k;
            d.shelf_db = d.lift_db;
        }
    }

    pub fn reset(&mut self) {
        let fresh = Self::new(self.sample_rate);
        *self = Self {
            weights: self.weights.take(),
            ..fresh
        };
    }

    /// Current applied gain in dB (for tests and meters).
    pub fn gain_db(&self) -> f32 {
        self.gain_db
    }

    /// Current detected level in dBFS (sine-peak scale).
    pub fn level_db(&self) -> f32 {
        self.level_db as f32
    }

    fn weights(&mut self, p: &LevelerParams) -> ([f64; BANDS], f64) {
        match self.weights {
            Some((w, a, lin, cal)) if w == p.band_weight_db && a == p.alpha => (lin, cal),
            _ => {
                let (lin, cal) = p.detector_weights(f64::from(self.sample_rate));
                self.weights = Some((p.band_weight_db, p.alpha, lin, cal));
                (lin, cal)
            }
        }
    }

    /// Process one block in place on two channels. `l` and `r` must have the same length.
    pub fn process(&mut self, p: &LevelerParams, l: &mut [f32], r: &mut [f32]) {
        let fs = self.sample_rate;
        let (ac, rc) = (
            smoothing_coeff(p.attack_s, fs),
            smoothing_coeff(p.release_s, fs),
        );
        let (fac, frc) = (
            smoothing_coeff(p.fast_attack_s, fs),
            smoothing_coeff(p.fast_release_s, fs),
        );
        let dc = f64::from(smoothing_coeff(p.detector_release_s, fs / FRAME as f32));
        let plain = p.plain_detector() && p.dialog_db == 0.0;
        let (w, cal) = if plain {
            ([1.0; BANDS], 0.0)
        } else {
            self.weights(p)
        };
        let alpha = f64::from(p.alpha.clamp(0.05, 5.0));
        let c = self.detector_c;
        for (xl, xr) in l.iter_mut().zip(r.iter_mut()) {
            let (a, b) = (f64::from(*xl), f64::from(*xr));
            if plain {
                self.power += c * (0.5 * (a * a + b * b) - self.power);
            } else {
                for k in 0..BANDS {
                    let (ya, yb) = (self.bands_l[k].run(a), self.bands_r[k].run(b));
                    self.band_power[k] += c * (0.5 * (ya * ya + yb * yb) - self.band_power[k]);
                }
            }
            if self.phase == 0 {
                // The curve is indexed by sine level in dBFS peak; a sine's power is peak²/2, hence the 3.01 dB.
                let level = if plain {
                    10.0 * (2.0 * self.power + POWER_FLOOR).log10()
                } else {
                    let s: f64 = self
                        .band_power
                        .iter()
                        .zip(&w)
                        .map(|(p, w)| (p * w + 1e-14).powf(alpha))
                        .sum();
                    10.0 / alpha * s.log10() - cal + 10.0 * 2f64.log10()
                };
                self.level_db = if level >= self.level_db {
                    level
                } else {
                    self.level_db + dc * (level - self.level_db)
                };
                self.target_db = p.gain_at(self.level_db as f32);
                if p.dialog_db != 0.0 || self.dialog.lift_db != 0.0 {
                    self.update_dialog(p, fs / FRAME as f32);
                }
            }
            self.phase = (self.phase + 1) % FRAME;
            let d = self.target_db - self.gain_db;
            // Gain going down means the level rose: that is the attack.
            let k = match (d < 0.0, d.abs() > p.slow_range_db) {
                (true, false) => ac,
                (true, true) => fac,
                (false, false) => rc,
                (false, true) => frc,
            };
            self.gain_db += k * d;
            let g = 10f32.powf(self.gain_db / 20.0);
            if self.dialog.shelf_db != 0.0 {
                *xl = self.dialog.shelf_l.run(*xl as f64) as f32;
                *xr = self.dialog.shelf_r.run(*xr as f64) as f32;
            }
            *xl *= g;
            *xr *= g;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(f: f32, peak: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| peak * (2.0 * std::f32::consts::PI * f * i as f32 / 48_000.0).sin())
            .collect()
    }

    fn params() -> LevelerParams {
        let mut p = LevelerParams::plain([10.0, 10.0, 5.0, 0.0, -2.0, -4.0], 0.05, 0.5);
        p.band_weight_db = [0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, -10.0, -10.0];
        p.alpha = 0.6;
        p
    }

    fn settled_level(p: &LevelerParams, f: f32, peak: f32) -> f32 {
        let mut lev = Leveler::new(48_000.0);
        let mut l = sine(f, peak, 48_000);
        let mut r = l.clone();
        lev.process(p, &mut l, &mut r);
        lev.level_db()
    }

    #[test]
    fn a_1k_sine_reads_its_level_whatever_the_weights() {
        for peak_db in [-40.0f32, -12.0] {
            let peak = 10f32.powf(peak_db / 20.0);
            let plain = settled_level(&LevelerParams::plain([0.0; 6], 0.05, 0.5), 1000.0, peak);
            let banded = settled_level(&params(), 1000.0, peak);
            assert!((plain - peak_db).abs() < 0.2, "plain {plain} at {peak_db}");
            assert!(
                (banded - peak_db).abs() < 0.3,
                "banded {banded} at {peak_db}"
            );
        }
    }

    #[test]
    fn weights_move_the_level_of_other_frequencies() {
        let p = params();
        let peak = 10f32.powf(-12.0 / 20.0);
        let lo = settled_level(&p, 250.0, peak);
        let hi = settled_level(&p, 10_000.0, peak);
        // Neighbouring octave bands overlap, so a +3 dB band moves its own sine by about half that.
        assert!(lo > -12.0 + 1.0, "250 Hz weighted +3 dB reads {lo}");
        assert!(hi < -12.0 - 6.0, "10 kHz weighted -10 dB reads {hi}");
    }

    #[test]
    fn slow_and_fast_times() {
        // A 30 dB jump in level is far outside the slow range: the gain gets most of the way within 50 ms.
        let mut p = LevelerParams::plain([20.0, 20.0, 0.0, -10.0, -10.0, -10.0], 3.0, 3.0);
        p.fast_attack_s = 0.01;
        p.slow_range_db = 6.0;
        let mut lev = Leveler::new(48_000.0);
        let mut l = sine(1000.0, 0.001, 48_000);
        let mut r = l.clone();
        lev.process(&p, &mut l, &mut r);
        let mut l = sine(1000.0, 0.5, 2400);
        let mut r = l.clone();
        lev.process(&p, &mut l, &mut r);
        assert!(lev.gain_db() < 0.0, "fast attack: {}", lev.gain_db());
    }
}
