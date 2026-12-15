//! Steering after the mid/side widener, from the input it widened:
//!
//! - **Fold**: anti-phase input (correlation near −1) comes out in phase, at `fold_db` relative to in-phase input of
//!   the same level, instead of as a widened (louder) pure side signal. Windows does this in every state with the
//!   virtualizer on (output ρ +0.99, 3.5–4.0 dB below in-phase).
//! - **Keep panned**: a source in one channel only bypasses the widener, so it stays in its speaker (Windows Dynamic:
//!   −28 dB in the other speaker at 1 kHz, against −4.4 dB through the widener).
//!
//! Detection is broadband, from the dry (pre-widener) channels: powers and cross power smoothed over [`DETECT_S`],
//! updated every [`FRAME`] samples; the mix moves over [`MOVE_S`].

use g14d_core::biquad::{Band, Coeffs, Kind};
use g14d_core::leveler::smoothing_coeff;
use g14d_core::preset::SteerParams;

pub const DETECT_S: f32 = 0.03;
pub const MOVE_S: f32 = 0.02;
const FRAME: usize = 16;
/// Correlation at which folding starts, and at which it is complete.
pub const FOLD_RHO: (f64, f64) = (-0.7, -0.95);
/// Level difference between the channels (dB) at which a source starts to count as panned, and fully panned.
pub const PANNED_DB: (f64, f64) = (12.0, 20.0);
const FLOOR: f64 = 1e-12;

/// Transposed direct form II, f64 state.
#[derive(Clone, Copy)]
struct Bq {
    k: Coeffs,
    z1: f64,
    z2: f64,
}

impl Bq {
    fn new(k: Coeffs) -> Self {
        Self {
            k,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let y = self.k.b0 * x + self.z1;
        self.z1 = self.k.b1 * x - self.k.a1 * y + self.z2;
        self.z2 = self.k.b2 * x - self.k.a2 * y;
        y
    }
}

/// Linkwitz–Riley (4th order) crossover: low pass of the widened signal plus high pass of the dry one, per channel.
struct Crossover {
    hz: f32,
    /// [channel][stage]
    lp: [[Bq; 2]; 2],
    hp: [[Bq; 2]; 2],
}

impl Crossover {
    fn new(hz: f32, sample_rate: f32) -> Self {
        let k = |kind| {
            Band {
                kind,
                freq_hz: f64::from(hz),
                q: std::f64::consts::FRAC_1_SQRT_2,
                gain_db: 0.0,
            }
            .coeffs(f64::from(sample_rate))
        };
        let (lp, hp) = (Bq::new(k(Kind::Lowpass)), Bq::new(k(Kind::Highpass)));
        Self {
            hz,
            lp: [[lp; 2]; 2],
            hp: [[hp; 2]; 2],
        }
    }

    #[inline]
    fn run(&mut self, ch: usize, widened: f32, dry: f32) -> f32 {
        let lo = self.lp[ch]
            .iter_mut()
            .fold(f64::from(widened), |v, f| f.run(v));
        let hi = self.hp[ch].iter_mut().fold(f64::from(dry), |v, f| f.run(v));
        (lo + hi) as f32
    }
}

pub struct Steer {
    sample_rate: f32,
    pl: f64,
    pr: f64,
    px: f64,
    fold: f32,
    pan: f32,
    fold_target: f32,
    pan_target: f32,
    phase: usize,
    /// Samples seen since reset; nothing is steered before three detector time constants.
    seen: usize,
    crossover: Option<Crossover>,
}

impl Steer {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            pl: FLOOR,
            pr: FLOOR,
            px: 0.0,
            fold: 0.0,
            pan: 0.0,
            fold_target: 0.0,
            pan_target: 0.0,
            phase: 0,
            seen: 0,
            crossover: None,
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.sample_rate);
    }

    /// Current fold and keep-panned amounts, 0..1 (for tests and meters).
    pub fn amounts(&self) -> (f32, f32) {
        (self.fold, self.pan)
    }

    /// `l`, `r`: widened signal, processed in place. `dry_l`, `dry_r`: the same signal before the widener.
    pub fn process(
        &mut self,
        p: &SteerParams,
        dry_l: &[f32],
        dry_r: &[f32],
        l: &mut [f32],
        r: &mut [f32],
    ) {
        if p.dry_above_hz <= 0.0 {
            self.crossover = None;
        } else if self
            .crossover
            .as_ref()
            .is_none_or(|c| c.hz != p.dry_above_hz)
        {
            self.crossover = Some(Crossover::new(p.dry_above_hz, self.sample_rate));
        }
        if p.fold == 0.0
            && p.keep_panned == 0.0
            && self.fold == 0.0
            && self.pan == 0.0
            && self.crossover.is_none()
        {
            return;
        }
        let c = f64::from(smoothing_coeff(DETECT_S, self.sample_rate));
        let m = smoothing_coeff(MOVE_S, self.sample_rate);
        let fold_gain = 10f32.powf(p.fold_db / 20.0);
        for i in 0..l.len() {
            let (a, b) = (f64::from(dry_l[i]), f64::from(dry_r[i]));
            self.pl += c * (a * a - self.pl);
            self.pr += c * (b * b - self.pr);
            self.px += c * (a * b - self.px);
            self.seen = self.seen.saturating_add(1);
            if self.phase == 0 && self.seen as f32 > 3.0 * DETECT_S * self.sample_rate {
                let rho = self.px / (self.pl * self.pr + FLOOR * FLOOR).sqrt();
                let bal = (10.0 * ((self.pl + FLOOR) / (self.pr + FLOOR)).log10()).abs();
                let ramp = |x: f64, (a, b): (f64, f64)| ((x - a) / (b - a)).clamp(0.0, 1.0) as f32;
                self.fold_target = p.fold * ramp(rho, FOLD_RHO);
                self.pan_target = p.keep_panned * ramp(bal, PANNED_DB);
            }
            self.phase = (self.phase + 1) % FRAME;
            // Snap the last 1e-4 so the widened signal passes bit-exact when nothing is steered.
            let ease = |v: f32, t: f32| {
                if (t - v).abs() < 1e-4 {
                    t
                } else {
                    v + m * (t - v)
                }
            };
            self.fold = ease(self.fold, self.fold_target);
            self.pan = ease(self.pan, self.pan_target);
            let (f, k) = (self.fold, self.pan);
            // Folded: the side signal (all there is in anti-phase input) on both channels, in phase.
            let folded = fold_gain * 0.5 * (dry_l[i] - dry_r[i]);
            let (li, ri) = match self.crossover.as_mut() {
                Some(c) => (c.run(0, l[i], dry_l[i]), c.run(1, r[i], dry_r[i])),
                None => (l[i], r[i]),
            };
            let wl = (1.0 - k) * li + k * dry_l[i];
            let wr = (1.0 - k) * ri + k * dry_r[i];
            l[i] = (1.0 - f) * wl + f * folded;
            r[i] = (1.0 - f) * wr + f * folded;
        }
    }
}
