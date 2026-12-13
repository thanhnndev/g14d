//! GRU cell with weights streamed from DDR every step (`kernels/gru_stream_bf16.cc`): for cells too large for core
//! memory. bf16 × bf16 → f32 MACs; gates and state in f32; the state stays on the core between dispatches.
use super::{bf16, round_bf16};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateOrder {
    /// PyTorch `GRUCell`: rows r, z, n.
    Torch,
    /// ONNX `GRU` with `linear_before_reset = 1`: rows z, r, h.
    Onnx,
}

#[derive(Debug, Clone)]
pub struct GruStream {
    pub n_in: usize,
    pub h: usize,
    pub order: GateOrder,
    /// [3h][n_in], [3h][h], [3h], [3h] (f32, as in the source model).
    pub wi: Vec<f32>,
    pub wh: Vec<f32>,
    pub bi: Vec<f32>,
    pub bh: Vec<f32>,
}

fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl GruStream {
    /// Floats in the per-step input buffer: a flags word, 15 pad, then x.
    pub fn in_len(&self) -> usize {
        16 + self.n_in
    }
    pub fn out_len(&self) -> usize {
        self.h
    }
    /// Kernel source and defines; `sym` prefixes the three entry points (`sym_begin`, `sym_chunk`, `sym_end`).
    pub fn kernel(&self, sym: &str, ch: usize) -> (&'static str, Vec<String>) {
        assert!(self.n_in.is_multiple_of(64) && self.h.is_multiple_of(64), "GRU sizes must be multiples of 64");
        let o = match self.order {
            GateOrder::Torch => 0,
            GateOrder::Onnx => 1,
        };
        (
            "gru_stream_bf16.cc",
            vec![
                format!("-DGRU_SYM={sym}"),
                format!("-DGRU_IN={}", self.n_in),
                format!("-DGRU_H={}", self.h),
                format!("-DGRU_ORDER={o}"),
                format!("-DGRU_CH={ch}"),
            ],
        )
    }
    /// The weight stream (bf16 slots), padded to whole chunks of `ch`.
    pub fn stream(&self, ch: usize) -> Vec<u16> {
        let mut s: Vec<u16> = self.wi.iter().chain(&self.wh).map(|&v| bf16(v)).collect();
        for &b in self.bi.iter().chain(&self.bh) {
            let u = b.to_bits();
            s.push(u as u16);
            s.push((u >> 16) as u16);
        }
        s.resize(s.len().div_ceil(ch) * ch, 0);
        s
    }
    /// One step on the CPU, modelling the kernel: weights, x and h rounded to bf16 for the products, f32 elsewhere.
    pub fn reference(&self, x: &[f32], h: &mut [f32]) {
        let (n, k) = (self.h, self.n_in);
        let dot = |w: &[f32], row: usize, v: &[f32], len: usize| -> f32 {
            w[row * len..(row + 1) * len].iter().zip(v).map(|(a, b)| round_bf16(*a) * round_bf16(*b)).sum()
        };
        let (ri, zi) = match self.order {
            GateOrder::Torch => (0, n),
            GateOrder::Onnx => (n, 0),
        };
        let hn: Vec<f32> = (0..n)
            .map(|j| {
                let g = |base: usize| (dot(&self.wi, base + j, x, k) + self.bi[base + j], dot(&self.wh, base + j, h, n) + self.bh[base + j]);
                let (ir, hr) = g(ri);
                let (iz, hz) = g(zi);
                let (inn, hnn) = g(2 * n);
                let r = sig(ir + hr);
                let z = sig(iz + hz);
                let nn = (inn + r * hnn).tanh();
                (h[j] - nn) * z + nn
            })
            .collect();
        h.copy_from_slice(&hn);
    }
}
