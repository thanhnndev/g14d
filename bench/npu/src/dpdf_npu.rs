//! DPDFNet2's embedding GRU and both decoder heads on the NPU, built from `g14d_npu::ops` (three workers, one core
//! each; 2.3 M bf16 weights streamed every hop; GRU states stay on the cores):
//!
//!   host ─xe─▶ W0 ─xd─▶ (erb_fc_emb, df_fc_emb, emb_in, emb GRU 256, emb_out) ─emb─▶ W1, W2
//!   W1: ed_in, 2 × GRU 256, ed_out, ed_fc ─d [40][64]─▶ host
//!   W2: dd_in, 2 × GRU 256, + dd_skip(emb), dd_out, tanh ─coefs [16][64]─▶ host (60 of each 64 used)
use crate::dpdf::{GruCell, Grouped, Mid, Model};
use g14d_npu::ops::gru::{GateOrder, GruStream};
use g14d_npu::ops::linear::Linear;
use g14d_npu::ops::worker::{Builder, Design, End, Ew, Fifo, Session, HDR};
use g14d_npu::ops::bf16;
use g14d_npu::toolchain::Toolchain;
use std::path::Path;

fn lin(g: &Grouped, relu: bool) -> Linear {
    Linear::padded(g.g, g.gi, g.go, relu, &g.w, &g.b)
}
fn gru(c: &GruCell) -> GruStream {
    GruStream { n_in: c.n_in, h: c.h, order: GateOrder::Torch, wi: c.wi.clone(), wh: c.wh.clone(), bi: c.bi.clone(), bh: c.bh.clone() }
}

pub fn design(m: &Model) -> Design {
    const XD: usize = 48 * 64;
    // FIFOs: 0 xe then xd (host → W0, two elements per hop: a core has two input DMA channels, one is the weights),
    // 1 emb (W0 → W1, W2), 2 d (W1 → host), 3 coefs (W2 → host)
    let fifos = vec![
        Fifo { bytes: 2 * XD, count: 2, from: End::Host, to: vec![End::Worker(0)] },
        Fifo { bytes: 2 * 512, count: 1, from: End::Worker(0), to: vec![End::Worker(1), End::Worker(2)] },
        Fifo { bytes: 4 * 2560, count: 1, from: End::Worker(1), to: vec![End::Host] },
        Fifo { bytes: 4 * 1024, count: 1, from: End::Worker(2), to: vec![End::Host] },
    ];
    // W0
    let mut b = Builder::default();
    let x = b.arena.alloc(2 * XD); // xe, then xd, in the same region
    let cat = b.arena.alloc(2 * 1024);
    let y = b.arena.alloc(4 * 1024); // shared f32 accumulator
    let (l_erb, l_df) = (lin(&m.erb_fc_emb, true), lin(&m.df_fc_emb, true));
    b.w.items.push(g14d_npu::ops::worker::Item::In { fifo: 0, off: x });
    let c1 = b.arena.alloc(Linear::CTX);
    b.linear_into(&l_erb, x, c1, y, Some(cat));
    b.w.items.push(g14d_npu::ops::worker::Item::In { fifo: 0, off: x });
    let c2 = b.arena.alloc(Linear::CTX);
    b.linear_into(&l_df, x, c2, y, Some(cat + 2 * l_erb.n_out()));
    let e_in = lin(&m.emb_in, true);
    let (c3, xb) = (b.arena.alloc(Linear::CTX), b.arena.alloc(2 * e_in.n_out()));
    b.linear_into(&e_in, cat, c3, y, Some(xb));
    let (_, hb) = b.gru(&gru(&m.emb_gru), xb, true);
    let e_out = lin(&m.emb_out, true);
    let (c4, emb) = (b.arena.alloc(Linear::CTX), b.arena.alloc(2 * e_out.n_out()));
    b.linear_into(&e_out, hb.unwrap(), c4, y, Some(emb));
    b.output(1, emb);
    let (w0, a0) = b.finish();
    // W1
    let mut b = Builder::default();
    let e = b.input(1, 1024);
    let (_, x) = b.linear(&lin(&m.ed_in, true), e, true);
    let (_, x) = b.gru(&gru(&m.ed_gru[0]), x.unwrap(), true);
    let (_, x) = b.gru(&gru(&m.ed_gru[1]), x.unwrap(), true);
    let (_, x) = b.linear(&lin(&m.ed_out, true), x.unwrap(), true);
    let (d, _) = b.linear(&lin(&m.ed_fc, true), x.unwrap(), false);
    b.output(2, d);
    let (w1, a1) = b.finish();
    // W2
    let mut b = Builder::default();
    let e = b.input(1, 1024);
    let (_, x) = b.linear(&lin(&m.dd_in, true), e, true);
    let (_, x) = b.gru(&gru(&m.dd_gru[0]), x.unwrap(), true);
    let (h, _) = b.gru(&gru(&m.dd_gru[1]), x.unwrap(), false);
    let (s, _) = b.linear(&lin(&m.dd_skip, false), e, false);
    let (_, xs) = b.ew(Ew::Add, h, Some(s), 256, false, true);
    let (o, _) = b.linear(&lin(&m.dd_out, false), xs.unwrap(), false);
    let (t, _) = b.ew(Ew::Tanh, o, None, 1024, true, false);
    b.output(3, t.unwrap());
    let (w2, a2) = b.finish();
    eprintln!("dpdf-npu mid arenas: {a0} {a1} {a2}");
    let arena = a0.max(a1).max(a2).div_ceil(1024) * 1024;
    Design { links: vec![], fifos, workers: vec![w0, w1, w2], arena, stack: 5632 }
}

pub struct NpuMid {
    d: Design,
    s: Session,
    reset: bool,
    pub times: Vec<f64>,
}

impl NpuMid {
    pub fn open(m: &Model, dir: &Path) -> Result<NpuMid, String> {
        let d = design(m);
        let tc = Toolchain::discover()?;
        let (x, i) = d.build(dir, &tc)?;
        let s = Session::open(&d, &x, &i).map_err(|e| format!("NPU open: {}", e.0))?;
        let kb = d.workers.iter().map(|w| w.stream.len()).sum::<usize>() / 512;
        eprintln!("dpdf-npu mid: arena {} B, {kb} KB of weights per hop", d.arena);
        Ok(NpuMid { d, s, reset: true, times: vec![] })
    }
    pub fn reset(&mut self) {
        self.reset = true;
    }
    fn put(&mut self, k: usize, v: &[f32]) {
        let r = self.reset;
        let buf = self.s.input(0, k, &self.d);
        buf[..HDR].fill(0);
        buf[0] = u8::from(r);
        for (i, x) in v.iter().enumerate() {
            buf[HDR + 2 * i..HDR + 2 * i + 2].copy_from_slice(&bf16(*x).to_le_bytes());
        }
    }
    fn get(&self, fifo: usize) -> Vec<f32> {
        self.s.output(fifo, &self.d).chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }
}

impl Mid for NpuMid {
    fn run(&mut self, xe: &[f32], xd: &[f32]) -> (Vec<f32>, Vec<f32>) {
        self.put(0, xe);
        self.put(1, xd);
        self.reset = false;
        let t = std::time::Instant::now();
        self.s.run(1000).expect("NPU dispatch");
        self.times.push(t.elapsed().as_secs_f64() * 1e6);
        let d = self.get(2);
        let c = self.get(3);
        let coefs = (0..960).map(|i| c[(i / 60) * 64 + i % 60]).collect();
        (d, coefs)
    }
}


impl Drop for NpuMid {
    fn drop(&mut self) {
        let mut t = self.times.clone();
        if t.len() > 10 {
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!("dpdf-npu mid: {} hops, dispatch p50 {:.0} µs, p99 {:.0} µs, max {:.0} µs", t.len(), t[t.len() / 2], t[t.len() * 99 / 100], t[t.len() - 1]);
        }
    }
}
