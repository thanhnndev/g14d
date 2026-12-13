//! Ops along a sequence of positions × 64 channels (DPDFNet2's frequency axis): depthwise 3-tap conv (strided, or
//! with sub-pixel phases for upsampling), skip path, one-output 3-tap head with sigmoid. Global position indices, so
//! each runs on a strip of a sequence too long for a core (rows outside the sequence count as zero).
use super::{bf16, round_bf16};

fn f32_slots(v: &[f32]) -> impl Iterator<Item = u16> + '_ {
    v.iter().flat_map(|b| {
        let u = b.to_bits();
        [u as u16, (u >> 16) as u16]
    })
}

/// `y[o][c] = Σ_t w[o % k][c][t] · x[(o / k)·s + t − 1][c]` (`kernels/dw3_bf16.cc`).
#[derive(Debug, Clone)]
pub struct Dw3 {
    /// Phases (1 = plain conv).
    pub k: usize,
    pub s: usize,
    /// [k][64][3] (per phase, per channel, per tap: the CPU/ONNX layout).
    pub w: Vec<f32>,
}
impl Dw3 {
    pub const CTX: usize = 64;
    pub fn stream(&self, ch: usize) -> Vec<u16> {
        assert!(self.k * 192 <= ch && (self.k == 1 || self.s == 1));
        let mut s: Vec<u16> = (0..self.k)
            .flat_map(|j| (0..3).flat_map(move |t| (0..64).map(move |c| (j, t, c))))
            .map(|(j, t, c)| bf16(self.w[(j * 64 + c) * 3 + t]))
            .collect();
        s.resize(ch, 0);
        s
    }
    /// Input rows x_p0.. (x_n of them) of a sequence of `w_in`; output rows y_p0.. (y_n).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_args(
        &self,
        ctx: usize,
        x: usize,
        x_p0: isize,
        x_n: usize,
        y: usize,
        y_p0: isize,
        y_n: usize,
        w_in: usize,
        f32_out: bool,
    ) -> Vec<i64> {
        vec![
            ctx as i64,
            x as i64,
            x_p0 as i64,
            x_n as i64,
            y as i64,
            y_p0 as i64,
            y_n as i64,
            w_in as i64,
            self.s as i64,
            self.k as i64,
            f32_out as i64,
            0,
        ]
    }
    /// Output length for an input of `w_in` positions.
    pub fn out_len(&self, w_in: usize) -> usize {
        if self.k > 1 {
            w_in * self.k
        } else {
            (w_in - 1) / self.s + 1
        }
    }
    /// Whole sequence: x [w_in][64] → y [out_len][64] (f32, inputs rounded to bf16).
    pub fn reference(&self, x: &[f32], w_in: usize) -> Vec<f32> {
        let n = self.out_len(w_in);
        let mut y = vec![0.0; n * 64];
        for o in 0..n {
            let (j, p) = (o % self.k, (o / self.k) * self.s);
            for c in 0..64 {
                let mut a = 0.0;
                for t in 0..3 {
                    let i = p as isize + t as isize - 1;
                    if i >= 0 && (i as usize) < w_in {
                        a += round_bf16(self.w[(j * 64 + c) * 3 + t])
                            * round_bf16(x[i as usize * 64 + c]);
                    }
                }
                y[o * 64 + c] = a;
            }
        }
        y
    }
}

/// `y[p][c] += relu(s[c]·e[p][c] + b[c])` (`kernels/skip_bf16.cc`).
#[derive(Debug, Clone)]
pub struct Skip {
    pub s: Vec<f32>,
    pub b: Vec<f32>,
}
impl Skip {
    pub const CTX: usize = 64;
    pub fn stream(&self, ch: usize) -> Vec<u16> {
        let mut s: Vec<u16> = f32_slots(&self.s).chain(f32_slots(&self.b)).collect();
        s.resize(ch, 0);
        s
    }
    pub fn begin_args(&self, ctx: usize, e: usize, y: usize, n: usize) -> Vec<i64> {
        vec![ctx as i64, e as i64, y as i64, n as i64]
    }
}

/// `y[o] = sig(b + Σ_c Σ_t w[c][t]·x[o + t − 1][c])` (`kernels/head3_bf16.cc`).
#[derive(Debug, Clone)]
pub struct Head3 {
    /// [64][3] (per channel, per tap).
    pub w: Vec<f32>,
    pub b: f32,
}
impl Head3 {
    pub const CTX: usize = 64;
    pub fn stream(&self, ch: usize) -> Vec<u16> {
        let mut s: Vec<u16> = (0..3)
            .flat_map(|t| (0..64).map(move |c| (t, c)))
            .map(|(t, c)| bf16(self.w[c * 3 + t]))
            .collect();
        s.extend(f32_slots(&[self.b]));
        s.resize(ch, 0);
        s
    }
    #[allow(clippy::too_many_arguments)]
    pub fn begin_args(
        &self,
        ctx: usize,
        x: usize,
        x_p0: isize,
        x_n: usize,
        y: usize,
        y_p0: usize,
        y_n: usize,
        w_in: usize,
    ) -> Vec<i64> {
        vec![
            ctx as i64,
            x as i64,
            x_p0 as i64,
            x_n as i64,
            y as i64,
            y_p0 as i64,
            y_n as i64,
            w_in as i64,
        ]
    }
}
