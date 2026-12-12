//! Stereo-linked look-ahead peak limiter that never lets a sample exceed the ceiling.
//!
//! Per sample `n`: required gain `r[n] = min(1, ceiling / max(|L|, |R|))`. A sliding minimum over `W + 1` samples,
//! a release recovery, and a `W + 1`-sample moving average give the gain applied to the input delayed by `W`.
//! Every value averaged at output time covers the delayed sample, so the gain is at most its `r`: no overshoot,
//! and the gain ramps over the look-ahead instead of stepping.
//!
//! After limiting, an output level (0..1) is applied with a linear ramp of [`FADE_S`], so a host can fade the output out
//! and in per sample while it changes coefficients upstream, which would otherwise click.
//!
//! All buffers are allocated in [`Limiter::new`]; [`Limiter::process`] does not allocate.

use g14d_core::leveler::smoothing_coeff;

/// Look-ahead and attack ramp length.
pub const LOOKAHEAD_S: f32 = 0.0015;
/// Gain recovery time constant.
pub const RELEASE_S: f32 = 0.060;
/// Time for the output level to ramp from 1 to 0 (or back).
pub const FADE_S: f32 = 0.010;

pub struct Limiter {
    w: usize,
    // Delay line for the audio (stereo interleaved by index).
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    pos: usize,
    // Monotonic deque for the sliding minimum: (sample index, value), ring buffer of capacity w + 1.
    dq_idx: Vec<u64>,
    dq_val: Vec<f32>,
    dq_head: usize,
    dq_len: usize,
    n: u64,
    // Release-recovered gain and the moving-average ring.
    held: f32,
    avg_ring: Vec<f32>,
    avg_pos: usize,
    avg_sum: f64,
    release_c: f32,
    // Output level ramp.
    level: f32,
    level_step: f32,
}

impl Limiter {
    pub fn new(sample_rate: f32) -> Self {
        let w = ((LOOKAHEAD_S * sample_rate).round() as usize).max(1);
        let mut l = Self {
            w,
            delay_l: vec![0.0; w],
            delay_r: vec![0.0; w],
            pos: 0,
            dq_idx: vec![0; w + 1],
            dq_val: vec![0.0; w + 1],
            dq_head: 0,
            dq_len: 0,
            n: 0,
            held: 1.0,
            avg_ring: vec![1.0; w + 1],
            avg_pos: 0,
            avg_sum: 0.0,
            release_c: smoothing_coeff(RELEASE_S, sample_rate),
            level: 1.0,
            level_step: 1.0 / (FADE_S * sample_rate).max(1.0),
        };
        l.reset();
        l
    }

    /// Latency in samples.
    pub fn latency(&self) -> usize {
        self.w
    }

    pub fn reset(&mut self) {
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.pos = 0;
        self.dq_head = 0;
        self.dq_len = 0;
        self.n = 0;
        self.held = 1.0;
        self.avg_ring.fill(1.0);
        self.avg_pos = 0;
        self.avg_sum = (self.w + 1) as f64;
        self.level = 1.0;
    }

    /// Output level currently applied (moves toward the requested level by the fade ramp).
    pub fn output_level(&self) -> f32 {
        self.level
    }

    fn dq_back(&self) -> usize {
        (self.dq_head + self.dq_len - 1) % self.dq_idx.len()
    }

    /// Sliding minimum over the last `w + 1` required gains.
    fn push_min(&mut self, v: f32) -> f32 {
        let cap = self.dq_idx.len();
        while self.dq_len > 0 && self.dq_val[self.dq_back()] >= v {
            self.dq_len -= 1;
        }
        let back = (self.dq_head + self.dq_len) % cap;
        self.dq_idx[back] = self.n;
        self.dq_val[back] = v;
        self.dq_len += 1;
        let oldest = self.n.saturating_sub(self.w as u64);
        while self.dq_idx[self.dq_head] < oldest {
            self.dq_head = (self.dq_head + 1) % cap;
            self.dq_len -= 1;
        }
        self.dq_val[self.dq_head]
    }

    /// Process one block in place on two channels. `l` and `r` must have the same length. `output_level` (clamped to
    /// 0..1) is reached by a ramp of [`FADE_S`]; since it is at most 1, the ceiling still holds.
    pub fn process(&mut self, ceiling_dbfs: f32, output_level: f32, l: &mut [f32], r: &mut [f32]) {
        let target = output_level.clamp(0.0, 1.0);
        let ceiling = 10f32.powf(ceiling_dbfs.min(0.0) / 20.0);
        let len = (self.w + 1) as f64;
        for (xl, xr) in l.iter_mut().zip(r.iter_mut()) {
            let peak = xl.abs().max(xr.abs());
            let required = if peak > ceiling { ceiling / peak } else { 1.0 };
            let min = self.push_min(required);
            self.n += 1;

            // Drop at once to the held minimum, recover with the release time constant.
            self.held = if min < self.held {
                min
            } else {
                self.held + self.release_c * (min - self.held)
            };

            self.avg_sum += f64::from(self.held) - f64::from(self.avg_ring[self.avg_pos]);
            self.avg_ring[self.avg_pos] = self.held;
            self.avg_pos = (self.avg_pos + 1) % self.avg_ring.len();
            let g = (self.avg_sum / len) as f32;

            let (dl, dr) = (self.delay_l[self.pos], self.delay_r[self.pos]);
            self.delay_l[self.pos] = *xl;
            self.delay_r[self.pos] = *xr;
            self.pos = (self.pos + 1) % self.w;
            let delta = (target - self.level).clamp(-self.level_step, self.level_step);
            self.level += delta;
            *xl = dl * g * self.level;
            *xr = dr * g * self.level;
        }
    }
}
