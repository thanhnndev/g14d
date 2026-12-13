//! Grouped linear with streamed weights (`kernels/linear_bf16.cc`): `y[g·go + o] = b + Σ_i x[g·gi + i]·W[g][i][o]`,
//! optional ReLU. A plain linear layer is `g = 1`. bf16 × bf16 → f32 MACs.
use super::{bf16, round_bf16};

#[derive(Debug, Clone)]
pub struct Linear {
    pub g: usize,
    pub gi: usize,
    /// Output width per group, a multiple of 16 (pad the weights with zero columns otherwise).
    pub go: usize,
    pub relu: bool,
    /// [g][gi][go] and [g·go].
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Linear {
    pub const CTX: usize = 64;
    pub fn n_in(&self) -> usize {
        self.g * self.gi
    }
    pub fn n_out(&self) -> usize {
        self.g * self.go
    }
    /// Pad each group's output width to a multiple of 16 with zero weights and biases.
    pub fn padded(g: usize, gi: usize, go: usize, relu: bool, w: &[f32], b: &[f32]) -> Linear {
        let gp = go.div_ceil(16) * 16;
        let mut wp = vec![0.0; g * gi * gp];
        let mut bp = vec![0.0; g * gp];
        for k in 0..g {
            for i in 0..gi {
                wp[(k * gi + i) * gp..(k * gi + i) * gp + go]
                    .copy_from_slice(&w[(k * gi + i) * go..(k * gi + i + 1) * go]);
            }
            bp[k * gp..k * gp + go].copy_from_slice(&b[k * go..(k + 1) * go]);
        }
        Linear {
            g,
            gi,
            go: gp,
            relu,
            w: wp,
            b: bp,
        }
    }
    /// Arguments of `g14d_lin_begin` after the arena: ctx, x (bf16), y (f32 accumulator), yb (bf16 output or -1).
    pub fn begin_args(&self, ctx: usize, x: usize, y: usize, yb: Option<usize>) -> Vec<i64> {
        assert!(self.go.is_multiple_of(16));
        vec![
            ctx as i64,
            x as i64,
            y as i64,
            yb.map_or(-1, |v| v as i64),
            self.g as i64,
            self.gi as i64,
            self.go as i64,
            self.relu as i64,
        ]
    }
    pub fn stream(&self, ch: usize) -> Vec<u16> {
        let mut s = Vec::with_capacity(2 * self.b.len() + self.w.len());
        for &b in &self.b {
            let u = b.to_bits();
            s.push(u as u16);
            s.push((u >> 16) as u16);
        }
        s.extend(self.w.iter().map(|&v| bf16(v)));
        s.resize(s.len().div_ceil(ch) * ch, 0);
        s
    }
    /// CPU model of the kernel (x and W rounded to bf16, f32 accumulation).
    pub fn reference(&self, x: &[f32], y: &mut [f32]) {
        y.copy_from_slice(&self.b);
        for k in 0..self.g {
            for i in 0..self.gi {
                let a = round_bf16(x[k * self.gi + i]);
                let wr = &self.w[(k * self.gi + i) * self.go..(k * self.gi + i + 1) * self.go];
                for (o, wv) in wr.iter().enumerate() {
                    y[k * self.go + o] += a * round_bf16(*wv);
                }
            }
        }
        if self.relu {
            y.iter_mut().for_each(|v| *v = v.max(0.0));
        }
    }
}
