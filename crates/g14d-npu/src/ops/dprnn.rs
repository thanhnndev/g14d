//! Ops for position-batched layers (DPDFNet2's dual-path RNN tail, also any per-position MLP): position-wise linear,
//! GRU gate update for 16 hidden units at every position, LayerNorm + residual. Activations are bf16 [W][C].
use super::{bf16, round_bf16};

fn f32_slots(v: &[f32]) -> impl Iterator<Item = u16> + '_ {
    v.iter().flat_map(|b| {
        let u = b.to_bits();
        [u as u16, (u >> 16) as u16]
    })
}

/// `y[p][0..go) = b + Σ_k x[p][k]·w[k][0..go)` over x0's k0 then x1's k1 channels (`kernels/pos_linear_bf16.cc`).
#[derive(Debug, Clone)]
pub struct PosLinear {
    pub k0: usize,
    pub k1: usize,
    pub go: usize,
    pub relu: bool,
    /// [k0 + k1][go] (input-major), [go] (empty: no bias, accumulate into y).
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}
impl PosLinear {
    pub const CTX: usize = 64;
    /// Whole k-blocks (8 input channels) per chunk.
    pub fn kblocks_per_chunk(&self, ch: usize) -> usize {
        ch / 64 / (self.go / 8)
    }
    pub fn stream(&self, ch: usize) -> Vec<u16> {
        assert!(
            self.go.is_multiple_of(8) && self.k0.is_multiple_of(8) && self.k1.is_multiple_of(8)
        );
        // no bias: accumulate into y
        let mut s: Vec<u16> = f32_slots(&self.b).collect();
        if !self.b.is_empty() {
            s.resize(ch, 0);
        }
        let (k, nb, kbpc) = (
            (self.k0 + self.k1) / 8,
            self.go / 8,
            self.kblocks_per_chunk(ch),
        );
        for kb0 in (0..k).step_by(kbpc) {
            let at = s.len();
            for kb in kb0..(kb0 + kbpc).min(k) {
                for n in 0..nb {
                    for r in 0..8 {
                        for c in 0..8 {
                            s.push(bf16(self.w[(8 * kb + r) * self.go + 8 * n + c]));
                        }
                    }
                }
            }
            s.resize(at + ch, 0);
        }
        s
    }
    pub fn begin_args(
        &self,
        ctx: usize,
        x0: usize,
        x1: Option<usize>,
        y: usize,
        w: usize,
    ) -> Vec<i64> {
        let flags = self.relu as i64 | (self.b.is_empty() as i64) << 1;
        vec![
            ctx as i64,
            x0 as i64,
            self.k0 as i64,
            x1.map_or(-1, |v| v as i64),
            self.k1 as i64,
            y as i64,
            w as i64,
            self.go as i64,
            flags,
        ]
    }
    /// x0 [w][k0], x1 [w][k1] → y [w][go].
    pub fn reference(&self, x0: &[f32], x1: &[f32], w: usize, y: &mut [f32]) {
        for p in 0..w {
            let yp = &mut y[p * self.go..(p + 1) * self.go];
            yp.copy_from_slice(&self.b);
            for k in 0..self.k0 + self.k1 {
                let xv = round_bf16(if k < self.k0 {
                    x0[p * self.k0 + k]
                } else {
                    x1[p * self.k1 + k - self.k0]
                });
                for (o, v) in yp.iter_mut().enumerate() {
                    *v += xv * round_bf16(self.w[k * self.go + o]);
                }
            }
            if self.relu {
                yp.iter_mut().for_each(|v| *v = v.max(0.0));
            }
        }
    }
}

/// LayerNorm over 64 channels plus residual at every position (`kernels/ln_res_bf16.cc`).
#[derive(Debug, Clone)]
pub struct LnRes {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}
impl LnRes {
    pub const CTX: usize = 64 + 512;
    pub fn stream(&self, ch: usize) -> Vec<u16> {
        let mut s: Vec<u16> = f32_slots(&self.gamma)
            .chain(f32_slots(&self.beta))
            .collect();
        s.resize(s.len().div_ceil(ch) * ch, 0);
        s
    }
    pub fn begin_args(&self, ctx: usize, o: usize, x: usize, y: usize, w: usize) -> Vec<i64> {
        vec![ctx as i64, o as i64, x as i64, y as i64, w as i64]
    }
}

/// A batch of per-position GRU cells (gate rows in PyTorch order r, z, n), run in groups of 16 hidden units:
/// for each group a position-wise projection of x and of h onto that group's 48 gate rows, then the gate update.
#[derive(Debug, Clone)]
pub struct GruBatch {
    /// [192][64] input and recurrent matrices (rows r, z, n), [192] biases.
    pub wi: Vec<f32>,
    pub wh: Vec<f32>,
    pub bi: Vec<f32>,
    pub bh: Vec<f32>,
}
impl GruBatch {
    /// The two projections of group `g` (16 hidden units): rows r[16g..], z[16g..], n[16g..].
    pub fn group(&self, g: usize) -> (PosLinear, PosLinear) {
        let rows: Vec<usize> = (0..3)
            .flat_map(|gate| (0..16).map(move |u| gate * 64 + 16 * g + u))
            .collect();
        let mk = |m: &[f32], b: &[f32]| PosLinear {
            k0: 64,
            k1: 0,
            go: 48,
            relu: false,
            w: (0..64)
                .flat_map(|k| rows.iter().map(move |&r| m[r * 64 + k]))
                .collect(),
            b: rows.iter().map(|&r| b[r]).collect(),
        };
        (mk(&self.wi, &self.bi), mk(&self.wh, &self.bh))
    }
}
