//! One direction of a GRU over a sequence of positions in one dispatch (`kernels/gru_seq_bf16.cc`): R resident,
//! W streamed per tile of positions. Input and hidden size 64; h starts at zero each dispatch.
use super::gru::GateOrder;
use super::{bf16, round_bf16};

#[derive(Debug, Clone)]
pub struct GruSeq {
    /// [192][64] input and recurrent matrices, [192] biases (gate rows in `order`).
    pub w: Vec<f32>,
    pub r: Vec<f32>,
    pub bi: Vec<f32>,
    pub bh: Vec<f32>,
    pub order: GateOrder,
    pub reverse: bool,
    /// Positions per dispatch and per projection tile.
    pub len: usize,
    pub tile: usize,
}

fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl GruSeq {
    pub const CTX: usize = 64 + 4 * 64 + 4 * 192;
    pub const R_BYTES: usize = 2 * 192 * 64;
    pub const BIAS_BYTES: usize = 4 * 384;
    /// gx (tile x 192 f32) and the packed tile inputs (tile x 64 bf16).
    pub fn gx_bytes(&self) -> usize {
        4 * 192 * self.tile + 2 * 64 * self.tile
    }
    pub fn begin_args(
        &self,
        ctx: usize,
        x: usize,
        y: usize,
        r: usize,
        gx: usize,
        bias: usize,
    ) -> Vec<i64> {
        let o = match self.order {
            GateOrder::Torch => 0,
            GateOrder::Onnx => 1,
        };
        vec![ctx, x, y, r, gx, bias]
            .into_iter()
            .map(|v| v as i64)
            .chain([self.len as i64, self.tile as i64, self.reverse as i64, o])
            .collect()
    }
    pub fn stream(&self, ch: usize) -> Vec<u16> {
        let t = |m: &[f32]| -> Vec<u16> {
            (0..64)
                .flat_map(|k| (0..192).map(move |j| bf16(m[j * 64 + k])))
                .collect()
        };
        let mut s: Vec<u16> = t(&self.r);
        for &b in self.bi.iter().chain(&self.bh) {
            let u = b.to_bits();
            s.push(u as u16);
            s.push((u >> 16) as u16);
        }
        s.resize(s.len().div_ceil(ch) * ch, 0);
        // W as 8x8 tiles: [24 column blocks nb][8 k-blocks kb][r][c] = W[8 nb + c][8 kb + r]
        let wt: Vec<u16> = (0..24)
            .flat_map(|nb| {
                (0..8).flat_map(move |kb| {
                    (0..8).flat_map(move |r| (0..8).map(move |c| (nb, kb, r, c)))
                })
            })
            .map(|(nb, kb, r, c)| bf16(self.w[(8 * nb + c) * 64 + 8 * kb + r]))
            .collect();
        assert!(self.tile.is_multiple_of(4));
        for _ in 0..self.len.div_ceil(self.tile) {
            s.extend(&wt);
        }
        s.resize(s.len().div_ceil(ch) * ch, 0);
        s
    }
    /// x: [len][64] → y: [len][64] (rounded to bf16, as stored).
    pub fn reference(&self, x: &[f32], y: &mut [f32]) {
        let (ri, zi) = match self.order {
            GateOrder::Torch => (0, 64),
            GateOrder::Onnx => (64, 0),
        };
        let dot = |m: &[f32], row: usize, v: &[f32]| -> f32 {
            m[row * 64..row * 64 + 64]
                .iter()
                .zip(v)
                .map(|(a, b)| round_bf16(*a) * round_bf16(*b))
                .sum()
        };
        let mut h = [0f32; 64];
        for s in 0..self.len {
            let p = if self.reverse { self.len - 1 - s } else { s };
            let xp = &x[p * 64..p * 64 + 64];
            let mut hn = [0f32; 64];
            for j in 0..64 {
                let g = |b: usize| {
                    (
                        dot(&self.w, b + j, xp) + self.bi[b + j],
                        dot(&self.r, b + j, &h) + self.bh[b + j],
                    )
                };
                let (ir, hr) = g(ri);
                let (iz, hz) = g(zi);
                let (inn, hnn) = g(128);
                let r = sig(ir + hr);
                let z = sig(iz + hz);
                let n = (inn + r * hnn).tanh();
                hn[j] = (h[j] - n) * z + n;
            }
            h = hn;
            for j in 0..64 {
                y[p * 64 + j] = round_bf16(h[j]);
            }
        }
    }
}
