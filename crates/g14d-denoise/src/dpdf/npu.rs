//! DPDFNet2 on the NPU (`g14d_npu::ops`). What runs is [`NpuHop`]: one dispatch per hop, with the designs of
//! [`NpuEnc`], [`NpuRnns`] and [`NpuMidDec`] (a dispatch each, the reference for it) as its stages; the single-stage designs ([`NpuMid`], [`NpuRnn`], [`NpuDec`]) are kept for per-stage checks.
//!
//! First stage written: the embedding GRU and both decoder heads on the NPU, built from `g14d_npu::ops` (three workers, one core
//! each; 2.3 M bf16 weights streamed every hop; GRU states stay on the cores):
//!
//!   host ─xe─▶ W0 ─xd─▶ (erb_fc_emb, df_fc_emb, emb_in, emb GRU 256, emb_out) ─emb─▶ W1, W2
//!   W1: ed_in, 2 × GRU 256, ed_out, ed_fc ─d [40][64]─▶ host
//!   W2: dd_in, 2 × GRU 256, + dd_skip(emb), dd_out, tanh ─coefs [16][64]─▶ host (60 of each 64 used)
use super::Builds;
use super::model::{Grouped, GruCell, Mid, Model};
use g14d_npu::ops::bf16;
use g14d_npu::ops::gru::{GateOrder, GruStream};
use g14d_npu::ops::linear::Linear;
use g14d_npu::ops::worker::{Builder, CH, Design, End, Ew, Fifo, HDR, Session};

fn lin(g: &Grouped, relu: bool) -> Linear {
    Linear::padded(g.g, g.gi, g.go, relu, &g.w, &g.b)
}
fn gru(c: &GruCell) -> GruStream {
    GruStream {
        n_in: c.n_in,
        h: c.h,
        order: GateOrder::Torch,
        wi: c.wi.clone(),
        wh: c.wh.clone(),
        bi: c.bi.clone(),
        bh: c.bh.clone(),
    }
}

pub fn design(m: &Model) -> Design {
    const XD: usize = 48 * 64;
    // FIFOs: 0 xe then xd (host → W0, two elements per hop: a core has two input DMA channels, one is the weights),
    // 1 emb (W0 → W1, W2), 2 d (W1 → host), 3 coefs (W2 → host)
    let fifos = vec![
        Fifo {
            bytes: 2 * XD,
            count: 2,
            from: End::Host,
            to: vec![End::Worker(0)],
        },
        Fifo {
            bytes: 2 * 512,
            count: 1,
            from: End::Worker(0),
            to: vec![End::Worker(1), End::Worker(2)],
        },
        Fifo {
            bytes: 4 * 2560,
            count: 1,
            from: End::Worker(1),
            to: vec![End::Host],
        },
        Fifo {
            bytes: 4 * 1024,
            count: 1,
            from: End::Worker(2),
            to: vec![End::Host],
        },
    ];
    // W0
    let mut b = Builder::default();
    let x = b.arena.alloc(2 * XD); // xe, then xd, in the same region
    let cat = b.arena.alloc(2 * 1024);
    let y = b.arena.alloc(4 * 1024); // shared f32 accumulator
    let (l_erb, l_df) = (lin(&m.erb_fc_emb, true), lin(&m.df_fc_emb, true));
    b.w.items
        .push(g14d_npu::ops::worker::Item::In { fifo: 0, off: x });
    let c1 = b.arena.alloc(Linear::CTX);
    b.linear_into(&l_erb, x, c1, y, Some(cat));
    b.w.items
        .push(g14d_npu::ops::worker::Item::In { fifo: 0, off: x });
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
    if super::verbose() {
        eprintln!("dpdf-npu mid arenas: {a0} {a1} {a2}");
    }
    let arena = a0.max(a1).max(a2).div_ceil(1024) * 1024;
    Design {
        links: vec![],
        fifos,
        workers: vec![w0, w1, w2],
        arena,
        stack: 5632,
        max_columns: 0,
    }
}

pub struct NpuMid {
    d: Design,
    s: Session,
    reset: bool,
    pub times: Vec<f64>,
    /// The first dispatch error; outputs are zeros from then on, and the owner should stop using this design.
    pub fail: Option<String>,
}

#[allow(dead_code)] // single-design runs, kept for per-stage debugging
impl NpuMid {
    pub fn open(m: &Model, b: &Builds) -> Result<NpuMid, String> {
        let d = design(m);
        let built = b.get(&d)?;
        let s = Session::open(&d, &built).map_err(|e| format!("NPU open: {}", e.0))?;
        let kb = d.workers.iter().map(|w| w.stream.len()).sum::<usize>() / 512;
        eprintln!(
            "dpdf-npu mid: arena {} B, {kb} KB of weights per hop",
            d.arena
        );
        Ok(NpuMid {
            d,
            s,
            reset: true,
            times: vec![],
            fail: None,
        })
    }
    pub fn reset(&mut self) {
        self.reset = true;
        self.s.reset_state();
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
        self.s
            .output(fifo, &self.d)
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
}

impl Mid for NpuMid {
    fn run(&mut self, xe: &[f32], xd: &[f32]) -> (Vec<f32>, Vec<f32>) {
        self.put(0, xe);
        self.put(1, xd);
        self.reset = false;
        let t = std::time::Instant::now();
        if self.fail.is_none()
            && let Err(e) = self.s.run(1000)
        {
            self.fail = Some(format!("NPU dispatch: {}", e.0));
        }
        if super::verbose() {
            self.times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let d = self.get(2);
        let c = self.get(3);
        let coefs = (0..960).map(|i| c[(i / 60) * 64 + i % 60]).collect();
        (d, coefs)
    }
}

impl Drop for NpuMid {
    fn drop(&mut self) {
        if !super::verbose() {
            return;
        }
        let mut t = self.times.clone();
        if t.len() > 10 {
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "dpdf-npu mid: {} hops, dispatch p50 {:.0} µs, p99 {:.0} µs, max {:.0} µs",
                t.len(),
                t[t.len() / 2],
                t[t.len() * 99 / 100],
                t[t.len() - 1]
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Dual-path RNN path (two blocks) on the NPU. Per block: two GRU-direction workers (R resident, W streamed per tile
// of positions) and a tail worker D (fc_intra, LN + residual, inter-frame GRU batch with its state on the core,
// fc_inter, LN + residual); a memory tile joins [x | y_fwd | y_bwd] into D's one input FIFO.
//
//   host ─x─▶ {Rf0, Rb0, mem0} ; Rf0, Rb0 ─y─▶ mem0 ─join─▶ D0 ─x─▶ {Rf1, Rb1, mem1} ; … ─▶ D1 ─x─▶ host

use super::model::{Dprnn, Rnn};
use g14d_npu::ops::dprnn::{GruBatch, LnRes, PosLinear};
use g14d_npu::ops::gru_seq::GruSeq;
use g14d_npu::ops::worker::{Item, Worker, bound};

pub fn rnn_design(blocks: &[Dprnn; 2], w: usize) -> Design {
    let bytes = 128 * w;
    let mut fifos = vec![];
    let mut workers: Vec<Worker> = vec![];
    let mut links = vec![];
    let mut arenas = vec![];
    let mut src = End::Host;
    for (bi, blk) in blocks.iter().enumerate() {
        let (rf, rb, dk) = (3 * bi, 3 * bi + 1, 3 * bi + 2);
        let fx = fifos.len();
        // R_f passes x on in its own output element ([x | y_f]), so the tail's output goes to cores only (a state
        // FIFO next to an output that also feeds a memtile join fails aiecc's pool check: "segment has no drainer")
        fifos.push(Fifo {
            bytes,
            count: 1,
            from: src,
            to: vec![End::Worker(rf), End::Worker(rb)],
        });
        let (fyf, fyb, fj) = (fx + 1, fx + 2, fx + 3);
        fifos.push(Fifo {
            bytes: 2 * bytes,
            count: 1,
            from: End::Worker(rf),
            to: vec![End::Mem(bi)],
        });
        fifos.push(Fifo {
            bytes,
            count: 1,
            from: End::Worker(rb),
            to: vec![End::Mem(bi)],
        });
        fifos.push(Fifo {
            bytes: 3 * bytes + HDR,
            count: 1,
            from: End::Mem(bi),
            to: vec![End::Worker(dk)],
        });
        links.push((vec![fyf, fyb], fj));
        // GRU directions
        for (dir, fy) in [(0usize, fyf), (1, fyb)] {
            let g = &blk.intra;
            let o = dir * 192 * 64;
            let gs = GruSeq {
                w: g.w[o..o + 192 * 64].to_vec(),
                r: g.r[o..o + 192 * 64].to_vec(),
                bi: g.b[dir * 384..dir * 384 + 192].to_vec(),
                bh: g.b[dir * 384 + 192..dir * 384 + 384].to_vec(),
                order: GateOrder::Onnx,
                reverse: dir == 1,
                len: w,
                tile: 8,
            };
            let mut b = Builder::default();
            b.w.items.push(Item::Bind {
                fifo: fx,
                slot: 0,
                produce: false,
            });
            b.w.items.push(Item::Bind {
                fifo: fy,
                slot: 1,
                produce: true,
            });
            let y = if dir == 0 {
                b.ew_raw(3, bound(0, 0), None, bound(1, 0), bytes);
                bound(1, bytes)
            } else {
                bound(1, 0)
            };
            b.gru_seq(&gs, bound(0, 0), y);
            b.w.items.push(Item::Release {
                fifo: fx,
                produce: false,
            });
            b.w.items.push(Item::Release {
                fifo: fy,
                produce: true,
            });
            let (mut wk, a) = b.finish();
            if dir == 0 {
                wk.wdepth = 1; // room for its double-size output element
            }
            workers.push(wk);
            arenas.push(a);
        }
        // tail D
        // D produces the next FIFO to be pushed: block 1's input (top of the next iteration) or the host output
        let fo = fifos.len();
        let mut b = Builder::default();
        let hs = b.state(2 * 64 * w);
        let scratch = b.arena.alloc(4 * 96 * w); // o [w][64] f32, or gi | gh [w][48] f32 each
        let (o, gi, gh) = (scratch, scratch, scratch + 4 * 48 * w);
        b.w.items.push(Item::Bind {
            fifo: fj,
            slot: 0,
            produce: false,
        });
        let out_fifo = fo;
        b.w.items.push(Item::Bind {
            fifo: out_fifo,
            slot: 1,
            produce: true,
        });
        let (x, yf, yb, out) = (
            bound(0, 0),
            bound(0, bytes),
            bound(0, 2 * bytes + HDR),
            bound(1, 0),
        );
        let fc_intra = PosLinear {
            k0: 64,
            k1: 64,
            go: 64,
            relu: false,
            w: blk.fc_intra_w.clone(),
            b: blk.fc_intra_b.clone(),
        };
        b.pos_linear(&fc_intra, yf, Some(yb), o, w);
        b.ln_res(
            &LnRes {
                gamma: blk.ln_intra.0.clone(),
                beta: blk.ln_intra.1.clone(),
            },
            o,
            x,
            x,
            w,
        );
        let gb = GruBatch {
            wi: blk.inter.wi.clone(),
            wh: blk.inter.wh.clone(),
            bi: blk.inter.bi.clone(),
            bh: blk.inter.bh.clone(),
        };
        b.gru_batch(&gb, x, hs, out, gi, gh, w);
        let fcw: Vec<f32> = (0..64)
            .flat_map(|i| (0..64).map(move |j| blk.fc_inter_w[j * 64 + i]))
            .collect();
        let fc_inter = PosLinear {
            k0: 64,
            k1: 0,
            go: 64,
            relu: false,
            w: fcw,
            b: blk.fc_inter_b.clone(),
        };
        b.pos_linear(&fc_inter, hs, None, o, w);
        b.ln_res(
            &LnRes {
                gamma: blk.ln_inter.0.clone(),
                beta: blk.ln_inter.1.clone(),
            },
            o,
            x,
            out,
            w,
        );
        b.w.items.push(Item::Release {
            fifo: fj,
            produce: false,
        });
        b.w.items.push(Item::Release {
            fifo: out_fifo,
            produce: true,
        });
        let (mut wk, a) = b.finish();
        wk.wdepth = 1;
        workers.push(wk);
        arenas.push(a);
        if bi == 1 {
            fifos.push(Fifo {
                bytes,
                count: 1,
                from: End::Worker(dk),
                to: vec![End::Host],
            });
        }
        src = End::Worker(dk);
    }
    if super::verbose() {
        eprintln!("dpdf-npu rnn (w {w}) arenas: {arenas:?}");
    }
    let arena = arenas.iter().max().unwrap().div_ceil(1024) * 1024;
    Design {
        fifos,
        links,
        workers,
        arena,
        stack: 5632,
        max_columns: 0,
    }
}

pub struct NpuRnn {
    d: Design,
    s: Session,
    w: usize,
    reset: bool,
    pub times: Vec<f64>,
    /// The first dispatch error; outputs are zeros from then on, and the owner should stop using this design.
    pub fail: Option<String>,
}

#[allow(dead_code)]
impl NpuRnn {
    pub fn open(blocks: &[Dprnn; 2], w: usize, b: &Builds) -> Result<NpuRnn, String> {
        let d = rnn_design(blocks, w);
        let built = b.get(&d)?;
        let s = Session::open(&d, &built).map_err(|e| format!("NPU open: {}", e.0))?;
        Ok(NpuRnn {
            d,
            s,
            w,
            reset: true,
            times: vec![],
            fail: None,
        })
    }
    pub fn reset(&mut self) {
        self.reset = true;
        self.s.reset_state();
    }
}

impl Rnn for NpuRnn {
    fn run(&mut self, x: &mut [f32]) {
        let r = self.reset;
        self.reset = false;
        let buf = self.s.input(0, 0, &self.d);
        buf[..HDR].fill(0);
        buf[0] = u8::from(r);
        for (i, v) in x.iter().enumerate() {
            buf[HDR + 2 * i..HDR + 2 * i + 2].copy_from_slice(&bf16(*v).to_le_bytes());
        }
        let t = std::time::Instant::now();
        if self.fail.is_none()
            && let Err(e) = self.s.run(1000)
        {
            self.fail = Some(format!("NPU dispatch: {}", e.0));
        }
        if super::verbose() {
            self.times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let out_fifo = self.d.fifos.len() - 1;
        let o = self.s.output(out_fifo, &self.d);
        for (i, v) in x.iter_mut().enumerate().take(64 * self.w) {
            *v = g14d_npu::ops::from_bf16(u16::from_le_bytes([o[2 * i], o[2 * i + 1]]));
        }
    }
}

impl Drop for NpuRnn {
    fn drop(&mut self) {
        if !super::verbose() {
            return;
        }
        let mut t = self.times.clone();
        if t.len() > 10 {
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "dpdf-npu rnn (w {}): {} hops, dispatch p50 {:.0} µs, p99 {:.0} µs",
                self.w,
                t.len(),
                t[t.len() / 2],
                t[t.len() * 99 / 100]
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ERB encoder on the NPU: three cores.
//   E0: per strip m (10 per hop) of 48 conv0 positions: conv0 as a position-wise linear on host-made 3x3 patches
//       (rows 48m-1 .. 48m+50, 16 values each), ReLU -> e0 strip (bf16, to the host for the decoder's skip), then the
//       stride-3 depthwise conv + pointwise + ReLU -> e1 rows 16m .. 16m+15 (into the e1 element).
//   E1: e1 -> e2 (stride 2), in two halves of 40 rows; E2: e2 -> e3 (stride 2).
// e1, e2, e3 go to the host and to the next core.

use super::model::{DwPw, Enc};
use g14d_npu::ops::conv::Dw3;
use g14d_npu::ops::worker::Kernel;

const STRIP_ROWS: usize = 52; // e0 rows 48m-1 .. 48m+50 (49 needed, 4-aligned)

fn pw_linear(l: &DwPw) -> PosLinear {
    // CPU pointwise is [out][in]; PosLinear wants input-major
    let w = (0..64)
        .flat_map(|i| (0..64).map(move |o| l.pw[o * 64 + i]))
        .collect();
    PosLinear {
        k0: 64,
        k1: 0,
        go: 64,
        relu: false,
        w,
        b: l.b.clone(),
    }
}

/// dw (stride) + pointwise + ReLU over output rows [o0, o0 + n) of a sequence of `w_in` input rows held at `x`
/// (rows x_p0 .. x_p0 + x_n). `d` bf16 [n][64] and `f` f32 [n][64] are scratch; the result goes to bf16 `y`.
#[allow(clippy::too_many_arguments)]
fn dwpw(
    b: &mut Builder,
    l: &DwPw,
    x: usize,
    x_p0: isize,
    x_n: usize,
    w_in: usize,
    o0: usize,
    n: usize,
    d: usize,
    f: usize,
    y: usize,
) {
    let dw = Dw3 {
        k: 1,
        s: l.s,
        w: l.dw.clone(),
    };
    let s = dw.stream(CH);
    b.op(
        Kernel::Dw3,
        Dw3::CTX,
        |ctx| dw.begin_args(ctx, x, x_p0, x_n, d, o0 as isize, n, w_in, false),
        s,
    );
    let pl = pw_linear(l);
    b.pos_linear(&pl, d, None, f, n);
    b.ew_to(Ew::Relu, f, None, None, Some(y), 64 * n);
}

pub fn enc_design(m: &Model) -> Design {
    let (w0, b0) = &m.erb_conv0;
    // conv0 as a linear over 16 patch values (t*3+k; 9..15 zero) to 64 channels
    let mut cw = vec![0f32; 16 * 64];
    for c in 0..64 {
        for j in 0..9 {
            cw[j * 64 + c] = w0[c * 9 + j];
        }
    }
    let conv0 = PosLinear {
        k0: 16,
        k1: 0,
        go: 64,
        relu: false,
        w: cw,
        b: b0.clone(),
    };
    let fifos = vec![
        Fifo {
            bytes: 2 * 16 * STRIP_ROWS,
            count: 10,
            from: End::Host,
            to: vec![End::Worker(0)],
        }, // 0 patches
        Fifo {
            bytes: 2 * 64 * STRIP_ROWS,
            count: 10,
            from: End::Worker(0),
            to: vec![End::Host],
        }, // 1 e0 strips
        Fifo {
            bytes: 2 * 64 * 160,
            count: 1,
            from: End::Worker(0),
            to: vec![End::Worker(1), End::Host],
        }, // 2 e1
        Fifo {
            bytes: 2 * 64 * 80,
            count: 1,
            from: End::Worker(1),
            to: vec![End::Worker(2), End::Host],
        }, // 3 e2
        Fifo {
            bytes: 2 * 64 * 40,
            count: 1,
            from: End::Worker(2),
            to: vec![End::Host],
        }, // 4 e3
        Fifo {
            bytes: 2 * 24 * 96,
            count: 1,
            from: End::Host,
            to: vec![End::Worker(3)],
        }, // 5 df patches
        Fifo {
            bytes: 2 * 64 * 96,
            count: 1,
            from: End::Worker(3),
            to: vec![End::Host],
        }, // 6 c0
        Fifo {
            bytes: 2 * 64 * 48,
            count: 1,
            from: End::Worker(3),
            to: vec![End::Host],
        }, // 7 xd
    ];
    let mut workers = vec![];
    // E0
    let mut b = Builder::default();
    let f = b.arena.alloc(4 * 64 * STRIP_ROWS);
    let d = b.arena.alloc(2 * 64 * 16);
    b.w.items.push(Item::Bind {
        fifo: 2,
        slot: 2,
        produce: true,
    });
    for s in 0..10 {
        b.w.items.push(Item::Bind {
            fifo: 0,
            slot: 0,
            produce: false,
        });
        b.w.items.push(Item::Bind {
            fifo: 1,
            slot: 1,
            produce: true,
        });
        b.pos_linear(&conv0, bound(0, 0), None, f, STRIP_ROWS);
        b.ew_to(Ew::Relu, f, None, None, Some(bound(1, 0)), 64 * STRIP_ROWS);
        dwpw(
            &mut b,
            &m.erb_conv[0],
            bound(1, 0),
            48 * s as isize - 1,
            STRIP_ROWS,
            480,
            16 * s,
            16,
            d,
            f,
            bound(2, 2 * 64 * 16 * s),
        );
        b.w.items.push(Item::Release {
            fifo: 0,
            produce: false,
        });
        b.w.items.push(Item::Release {
            fifo: 1,
            produce: true,
        });
    }
    b.w.items.push(Item::Release {
        fifo: 2,
        produce: true,
    });
    workers.push(b.finish());
    // E1: two halves of 40 output rows
    let mut b = Builder::default();
    let f = b.arena.alloc(4 * 64 * 40);
    let d = b.arena.alloc(2 * 64 * 40);
    b.w.items.push(Item::Bind {
        fifo: 2,
        slot: 0,
        produce: false,
    });
    b.w.items.push(Item::Bind {
        fifo: 3,
        slot: 1,
        produce: true,
    });
    for h in 0..2 {
        dwpw(
            &mut b,
            &m.erb_conv[1],
            bound(0, 0),
            0,
            160,
            160,
            40 * h,
            40,
            d,
            f,
            bound(1, 2 * 64 * 40 * h),
        );
    }
    b.w.items.push(Item::Release {
        fifo: 2,
        produce: false,
    });
    b.w.items.push(Item::Release {
        fifo: 3,
        produce: true,
    });
    workers.push(b.finish());
    // E2
    let mut b = Builder::default();
    let f = b.arena.alloc(4 * 64 * 40);
    let d = b.arena.alloc(2 * 64 * 40);
    b.w.items.push(Item::Bind {
        fifo: 3,
        slot: 0,
        produce: false,
    });
    b.w.items.push(Item::Bind {
        fifo: 4,
        slot: 1,
        produce: true,
    });
    dwpw(
        &mut b,
        &m.erb_conv[2],
        bound(0, 0),
        0,
        80,
        80,
        0,
        40,
        d,
        f,
        bound(1, 0),
    );
    b.w.items.push(Item::Release {
        fifo: 3,
        produce: false,
    });
    b.w.items.push(Item::Release {
        fifo: 4,
        produce: true,
    });
    workers.push(b.finish());
    // D0: the DF encoder. conv0 (re taps -> channels 0..31, im taps -> 32..63; no bias) as a linear over 24 patch
    // values (re t*3+k at 0..8, im at 9..17), then pointwise + ReLU -> c0, in two halves of 48 positions; then the
    // stride-2 dw + pointwise + ReLU -> xd.
    let (wr, wi, pw, pb) = &m.df_conv0;
    let mut cw = vec![0f32; 24 * 64];
    for c in 0..32 {
        for j in 0..9 {
            cw[j * 64 + c] = wr[c * 9 + j];
            cw[(9 + j) * 64 + 32 + c] = wi[c * 9 + j];
        }
    }
    let conv0 = PosLinear {
        k0: 24,
        k1: 0,
        go: 64,
        relu: false,
        w: cw,
        b: vec![0.0; 64],
    };
    let pwl = pw_linear(&DwPw {
        dw: vec![],
        pw: pw.clone(),
        b: pb.clone(),
        s: 1,
    });
    let mut b = Builder::default();
    let f = b.arena.alloc(4 * 64 * 48);
    let d = b.arena.alloc(2 * 64 * 48);
    b.w.items.push(Item::Bind {
        fifo: 5,
        slot: 0,
        produce: false,
    });
    b.w.items.push(Item::Bind {
        fifo: 6,
        slot: 1,
        produce: true,
    });
    b.w.items.push(Item::Bind {
        fifo: 7,
        slot: 2,
        produce: true,
    });
    for h in 0..2 {
        b.pos_linear(&conv0, bound(0, 2 * 24 * 48 * h), None, f, 48);
        b.ew_to(Ew::Copy, f, None, None, Some(d), 64 * 48);
        b.pos_linear(&pwl, d, None, f, 48);
        b.ew_to(
            Ew::Relu,
            f,
            None,
            None,
            Some(bound(1, 2 * 64 * 48 * h)),
            64 * 48,
        );
    }
    dwpw(
        &mut b,
        &m.df_conv1,
        bound(1, 0),
        0,
        96,
        96,
        0,
        48,
        d,
        f,
        bound(2, 0),
    );
    b.w.items.push(Item::Release {
        fifo: 5,
        produce: false,
    });
    b.w.items.push(Item::Release {
        fifo: 6,
        produce: true,
    });
    b.w.items.push(Item::Release {
        fifo: 7,
        produce: true,
    });
    workers.push(b.finish());
    let arenas: Vec<usize> = workers.iter().map(|w| w.1).collect();
    if super::verbose() {
        eprintln!("dpdf-npu encoders arenas: {arenas:?}");
    }
    let arena = arenas.iter().max().unwrap().div_ceil(1024) * 1024;
    Design {
        fifos,
        links: vec![],
        workers: workers.into_iter().map(|w| w.0).collect(),
        arena,
        stack: 4608,
        max_columns: 0,
    }
}

pub struct NpuEnc {
    d: Design,
    s: Session,
    pub times: Vec<f64>,
    /// The first dispatch error; outputs are zeros from then on, and the owner should stop using this design.
    pub fail: Option<String>,
}

impl NpuEnc {
    pub fn open(m: &Model, b: &Builds) -> Result<NpuEnc, String> {
        let d = enc_design(m);
        let built = b.get(&d)?;
        let s = Session::open(&d, &built).map_err(|e| format!("NPU open: {}", e.0))?;
        Ok(NpuEnc {
            d,
            s,
            times: vec![],
            fail: None,
        })
    }
}

fn get_bf16(b: &[u8], n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| g14d_npu::ops::from_bf16(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])))
        .collect()
}

/// Element `k` of the encoders' input FIFO `fifo` (0: ERB strips, 5: DF) from the last three frames of features: per
/// position the 3×3 taps conv0 sees, as bf16.
fn patches(fifo: usize, k: usize, erb_buf: &[f32], df_buf: &[f32], buf: &mut [u8]) {
    const NB: usize = super::model::NB;
    const NDF: usize = 96;
    buf.fill(0);
    let rows = &mut buf[HDR..];
    if fifo == 5 {
        for (p, row) in rows.chunks_mut(2 * 24).enumerate() {
            for (j, v) in row.chunks_mut(2).take(18).enumerate() {
                let (half, t, k) = (j / 9, (j % 9) / 3, j % 3);
                let i = (p + k).wrapping_sub(1);
                if i < NDF {
                    v.copy_from_slice(&bf16(df_buf[(t * 2 + half) * NDF + i]).to_le_bytes());
                }
            }
        }
        return;
    }
    for (r, row) in rows.chunks_mut(2 * 16).enumerate() {
        let p = (48 * k + r).wrapping_sub(1);
        if p >= 480 {
            continue;
        }
        for (j, v) in row.chunks_mut(2).take(9).enumerate() {
            let i = (p + j % 3).wrapping_sub(1);
            if i < 480 {
                v.copy_from_slice(&bf16(erb_buf[j / 3 * NB + i]).to_le_bytes());
            }
        }
    }
}

impl Enc for NpuEnc {
    fn run(&mut self, erb_buf: &[f32], df_buf: &[f32]) -> ([Vec<f32>; 4], Vec<f32>, Vec<f32>) {
        for (f, count) in [(5, 1), (0, 10)] {
            for k in 0..count {
                patches(f, k, erb_buf, df_buf, self.s.input(f, k, &self.d));
            }
        }
        let t = std::time::Instant::now();
        if self.fail.is_none()
            && let Err(e) = self.s.run(1000)
        {
            self.fail = Some(format!("NPU dispatch: {}", e.0));
        }
        if super::verbose() {
            self.times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let mut e0 = Vec::with_capacity(480 * 64);
        for s in 0..10 {
            let o = self.s.output_k(1, s, &self.d);
            e0.extend(get_bf16(&o[2 * 64..], 48 * 64)); // rows 48s .. 48s+47 are strip rows 1 .. 48
        }
        let e1 = get_bf16(self.s.output(2, &self.d), 160 * 64);
        let e2 = get_bf16(self.s.output(3, &self.d), 80 * 64);
        let e3 = get_bf16(self.s.output(4, &self.d), 40 * 64);
        let c0 = get_bf16(self.s.output(6, &self.d), 96 * 64);
        let xd = get_bf16(self.s.output(7, &self.d), 48 * 64);
        ([e0, e1, e2, e3], c0, xd)
    }
}

impl Drop for NpuEnc {
    fn drop(&mut self) {
        if !super::verbose() {
            return;
        }
        let mut t = self.times.clone();
        if t.len() > 10 {
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "dpdf-npu encoders: {} hops, dispatch p50 {:.0} µs, p99 {:.0} µs",
                t.len(),
                t[t.len() / 2],
                t[t.len() * 99 / 100]
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ERB decoder + DF convp on the NPU: five cores.
//   U0: d += skip0(e3); x0 = bf16(d); x1 = bf16(relu(pw(dw_k2(x0))) + skip1(e2))       (40 -> 80 rows)
//   U1a, U1b: x2 rows [80h, 80h + 80) = bf16(relu(pw(dw_k2(x1))) + skip2(e1))           (80 -> 160)
//   memtile join -> U2: per strip of 32 mask rows: x3 rows 32m-1 .. 32m+34 =
//       bf16(relu(pw(dw_k3(x2))) + skip3(e0)), mask = sig(head3(x3))                    (160 -> 480)
//   P: convp over the last five frames of c0 (one linear per frame, accumulated), pointwise + ReLU.

use super::model::{Dec, Skip as CpuSkip, Up};
use g14d_npu::ops::conv::{Head3, Skip};

const MSTRIP: usize = 32; // mask rows per strip
const XROWS: usize = 36; // x3 rows per strip: 32m-1 .. 32m+34 (34 needed, 4-aligned)

fn skip_op(b: &mut Builder, k: &CpuSkip, e: usize, y: usize, n: usize) {
    let sk = Skip {
        s: k.s.clone(),
        b: k.b.clone(),
    };
    let s = sk.stream(CH);
    b.op(
        Kernel::Skip,
        Skip::CTX,
        |ctx| sk.begin_args(ctx, e, y, n),
        s,
    );
}

/// Output rows [o0, o0 + n) of an Up (k phases) over `x` (x_n rows of a w_in sequence starting at row 0), its skip
/// added (`e`: that skip's input rows for these outputs), rounded to bf16 into `y`. `u` bf16 and `f` f32 scratch.
#[allow(clippy::too_many_arguments)]
fn up_rows(
    b: &mut Builder,
    up: &Up,
    sk: &CpuSkip,
    x: (usize, usize),
    w_in: usize,
    o0: isize,
    n: usize,
    e: usize,
    u: usize,
    f: usize,
    y: usize,
) {
    let k = up.dws.len();
    let dw = Dw3 {
        k,
        s: 1,
        w: up.dws.concat(),
    };
    let s = dw.stream(CH);
    b.op(
        Kernel::Dw3,
        Dw3::CTX,
        |ctx| {
            let mut a = dw.begin_args(ctx, x.0, 0, w_in, u, o0, n, w_in, false);
            a[11] = x.1 as i64; // rows from x.1 on: after a FIFO header
            a
        },
        s,
    );
    let mut pl = pw_linear(&DwPw {
        dw: vec![],
        pw: up.pw.clone(),
        b: up.b.clone(),
        s: 1,
    });
    pl.relu = true;
    b.pos_linear(&pl, u, None, f, n);
    skip_op(b, sk, e, f, n);
    b.ew_to(Ew::Copy, f, None, None, Some(y), 64 * n);
}

pub fn dec_design(m: &Model) -> Design {
    let row = 2 * 64; // bf16 row bytes
    let nst = 480 / MSTRIP;
    let fifos = vec![
        Fifo {
            bytes: row * 40 + row * 80,
            count: 1,
            from: End::Host,
            to: vec![End::Mem(3)],
        }, // 0 [e3 | e2]
        Fifo {
            bytes: row * 80,
            count: 1,
            from: End::Worker(0),
            to: vec![End::Mem(0)],
        }, // 1 x1
        Fifo {
            bytes: row * 160,
            count: 1,
            from: End::Host,
            to: vec![End::Mem(0)],
        }, // 2 e1
        Fifo {
            bytes: row * 240 + HDR,
            count: 1,
            from: End::Mem(0),
            to: vec![End::Worker(1), End::Worker(2)],
        }, // 3 [x1 | e1]
        Fifo {
            bytes: row * 80,
            count: 1,
            from: End::Worker(1),
            to: vec![End::Mem(1)],
        }, // 4 x2a
        Fifo {
            bytes: row * 80,
            count: 1,
            from: End::Worker(2),
            to: vec![End::Mem(1)],
        }, // 5 x2b
        Fifo {
            bytes: row * 160 + HDR,
            count: 1,
            from: End::Mem(1),
            to: vec![End::Worker(3)],
        }, // 6 x2
        Fifo {
            bytes: 4 * 64 * XROWS,
            count: nst,
            from: End::Worker(3),
            to: vec![End::Mem(2)],
        }, // 7 x3 before skip3
        Fifo {
            bytes: row * XROWS,
            count: nst,
            from: End::Host,
            to: vec![End::Mem(2)],
        }, // 8 e0 strips
        Fifo {
            bytes: 4 * 64 * XROWS + HDR + row * XROWS,
            count: nst,
            from: End::Mem(2),
            to: vec![End::Worker(4)],
        }, // 9
        Fifo {
            bytes: 4 * 480,
            count: 1,
            from: End::Worker(4),
            to: vec![End::Host],
        }, // 10 mask
        Fifo {
            bytes: row * 96,
            count: 5,
            from: End::Host,
            to: vec![End::Worker(5)],
        }, // 11 c0 frames
        Fifo {
            bytes: 4 * 16 * 96,
            count: 1,
            from: End::Worker(5),
            to: vec![End::Host],
        }, // 12 qp [96][16]
        Fifo {
            bytes: 4 * 64 * 40,
            count: 1,
            from: End::Host,
            to: vec![End::Mem(3)],
        }, // 13 d f32 (the mid stage's)
        Fifo {
            bytes: row * 120 + HDR + 4 * 64 * 40,
            count: 1,
            from: End::Mem(3),
            to: vec![End::Worker(0)],
        }, // 14 [e3 | e2 | d]
    ];
    let links = vec![
        (vec![1, 2], 3),
        (vec![4, 5], 6),
        (vec![7, 8], 9),
        (vec![0, 13], 14),
    ];
    let mut workers = vec![];
    // U0: d += skip0(e3); x0 = bf16(d); x1 = up0(x0) + skip1(e2)
    let mut b = Builder::default();
    let x0 = b.arena.alloc(row * 40);
    let u = b.arena.alloc(row * 20);
    let f = b.arena.alloc(4 * 64 * 20);
    let (e3, e2, d) = (bound(0, 0), bound(0, row * 40), bound(0, row * 120 + HDR));
    b.w.items.push(Item::Bind {
        fifo: 14,
        slot: 0,
        produce: false,
    });
    b.w.items.push(Item::Bind {
        fifo: 1,
        slot: 1,
        produce: true,
    });
    skip_op(&mut b, &m.skips[0], e3, d, 40);
    b.ew_to(Ew::Copy, d, None, None, Some(x0), 64 * 40);
    for j in 0..4 {
        up_rows(
            &mut b,
            &m.ups[0],
            &m.skips[1],
            (x0, 0),
            40,
            20 * j as isize,
            20,
            e2 + row * 20 * j,
            u,
            f,
            bound(1, row * 20 * j),
        );
    }
    b.w.items.push(Item::Release {
        fifo: 14,
        produce: false,
    });
    b.w.items.push(Item::Release {
        fifo: 1,
        produce: true,
    });
    workers.push(b.finish());
    // U1a, U1b: x2 rows [80h, 80h + 80) = up1(x1) + skip2(e1)
    for h in 0..2 {
        let mut b = Builder::default();
        let u = b.arena.alloc(row * 20);
        let f = b.arena.alloc(4 * 64 * 20);
        b.w.items.push(Item::Bind {
            fifo: 3,
            slot: 0,
            produce: false,
        });
        b.w.items.push(Item::Bind {
            fifo: 4 + h,
            slot: 1,
            produce: true,
        });
        let e1 = bound(0, row * 80 + HDR + row * 80 * h);
        for j in 0..4 {
            up_rows(
                &mut b,
                &m.ups[1],
                &m.skips[2],
                (bound(0, 0), 0),
                80,
                (80 * h + 20 * j) as isize,
                20,
                e1 + row * 20 * j,
                u,
                f,
                bound(1, row * 20 * j),
            );
        }
        b.w.items.push(Item::Release {
            fifo: 3,
            produce: false,
        });
        b.w.items.push(Item::Release {
            fifo: 4 + h,
            produce: true,
        });
        let (mut wk, a) = b.finish();
        wk.wdepth = 1;
        workers.push((wk, a));
    }
    // U2: per strip, x3 rows 32m-1 .. 32m+34 before skip3: relu(pw(dw_k3(x2))) (f32); x2 rows 80.. sit one header on
    let mut b = Builder::default();
    let u = b.arena.alloc(row * XROWS);
    b.w.items.push(Item::Bind {
        fifo: 6,
        slot: 0,
        produce: false,
    });
    let up = &m.ups[2];
    let dw = Dw3 {
        k: up.dws.len(),
        s: 1,
        w: up.dws.concat(),
    };
    let mut pl = pw_linear(&DwPw {
        dw: vec![],
        pw: up.pw.clone(),
        b: up.b.clone(),
        s: 1,
    });
    pl.relu = true;
    for s in 0..nst {
        let r0 = (MSTRIP * s) as isize - 1;
        b.w.items.push(Item::Bind {
            fifo: 7,
            slot: 1,
            produce: true,
        });
        let st = dw.stream(CH);
        b.op(
            Kernel::Dw3,
            Dw3::CTX,
            |ctx| {
                let mut a = dw.begin_args(ctx, bound(0, 0), 0, 160, u, r0, XROWS, 160, false);
                a[11] = 80;
                a
            },
            st,
        );
        b.pos_linear(&pl, u, None, bound(1, 0), XROWS);
        b.w.items.push(Item::Release {
            fifo: 7,
            produce: true,
        });
    }
    b.w.items.push(Item::Release {
        fifo: 6,
        produce: false,
    });
    workers.push(b.finish());
    // U3: per strip, x3 = bf16(pre + skip3(e0)); mask rows 32m .. 32m+31 = sig(head3(x3))
    let mut b = Builder::default();
    let x3 = b.arena.alloc(row * XROWS);
    let (ow, ob) = &m.out_conv;
    let head = Head3 {
        w: ow.clone(),
        b: *ob,
    };
    b.w.items.push(Item::Bind {
        fifo: 10,
        slot: 1,
        produce: true,
    });
    for s in 0..nst {
        let r0 = (MSTRIP * s) as isize - 1;
        b.w.items.push(Item::Bind {
            fifo: 9,
            slot: 0,
            produce: false,
        });
        skip_op(
            &mut b,
            &m.skips[3],
            bound(0, 4 * 64 * XROWS + HDR),
            bound(0, 0),
            XROWS,
        );
        b.ew_to(Ew::Copy, bound(0, 0), None, None, Some(x3), 64 * XROWS);
        let hs = head.stream(CH);
        b.op(
            Kernel::Head3,
            Head3::CTX,
            |ctx| {
                head.begin_args(
                    ctx,
                    x3,
                    r0,
                    XROWS,
                    bound(1, 4 * MSTRIP * s),
                    MSTRIP * s,
                    MSTRIP,
                    480,
                )
            },
            hs,
        );
        b.w.items.push(Item::Release {
            fifo: 9,
            produce: false,
        });
    }
    b.w.items.push(Item::Release {
        fifo: 10,
        produce: true,
    });
    workers.push(b.finish());
    // P: convp
    let (k0, k1, pw, pb) = &m.convp;
    let mut b = Builder::default();
    let f = b.arena.alloc(4 * 16 * 96);
    let xb = b.arena.alloc(2 * 16 * 96);
    b.w.items.push(Item::Bind {
        fifo: 12,
        slot: 0,
        produce: true,
    });
    for t in 0..5 {
        let mut w = vec![0f32; 64 * 16];
        for (half, k) in [(0usize, k0), (1, k1)] {
            for o in 0..5 {
                for ci in 0..32 {
                    w[(half * 32 + ci) * 16 + half * 5 + o] = k[(o * 32 + ci) * 5 + t];
                }
            }
        }
        let l = PosLinear {
            k0: 64,
            k1: 0,
            go: 16,
            relu: false,
            w,
            b: if t == 0 { vec![0.0; 16] } else { vec![] },
        };
        b.w.items.push(Item::Bind {
            fifo: 11,
            slot: 1,
            produce: false,
        });
        b.pos_linear(&l, bound(1, 0), None, f, 96);
        b.w.items.push(Item::Release {
            fifo: 11,
            produce: false,
        });
    }
    b.ew_to(Ew::Copy, f, None, None, Some(xb), 16 * 96);
    let mut w = vec![0f32; 16 * 16];
    let mut bias = vec![0f32; 16];
    for o in 0..10 {
        for i in 0..10 {
            w[i * 16 + o] = pw[o * 10 + i];
        }
        bias[o] = pb[o];
    }
    b.pos_linear(
        &PosLinear {
            k0: 16,
            k1: 0,
            go: 16,
            relu: true,
            w,
            b: bias,
        },
        xb,
        None,
        bound(0, 0),
        96,
    );
    b.w.items.push(Item::Release {
        fifo: 12,
        produce: true,
    });
    workers.push(b.finish());
    let arenas: Vec<usize> = workers.iter().map(|w| w.1).collect();
    if super::verbose() {
        eprintln!("dpdf-npu decoder arenas: {arenas:?}");
    }
    let arena = arenas.iter().max().unwrap().div_ceil(1024) * 1024;
    Design {
        fifos,
        links,
        workers: workers.into_iter().map(|w| w.0).collect(),
        arena,
        stack: 4608,
        max_columns: 0,
    }
}

pub struct NpuDec {
    d: Design,
    s: Session,
    pub times: Vec<f64>,
    /// The first dispatch error; outputs are zeros from then on, and the owner should stop using this design.
    pub fail: Option<String>,
}

#[allow(dead_code)]
impl NpuDec {
    pub fn open(m: &Model, b: &Builds) -> Result<NpuDec, String> {
        let d = dec_design(m);
        let built = b.get(&d)?;
        let s = Session::open(&d, &built).map_err(|e| format!("NPU open: {}", e.0))?;
        Ok(NpuDec {
            d,
            s,
            times: vec![],
            fail: None,
        })
    }
    fn put(&mut self, fifo: usize, k: usize, v: &[f32], f32: bool) {
        let buf = self.s.input(fifo, k, &self.d);
        buf[..HDR].fill(0);
        for (i, x) in v.iter().enumerate() {
            if f32 {
                buf[HDR + 4 * i..HDR + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
            } else {
                buf[HDR + 2 * i..HDR + 2 * i + 2].copy_from_slice(&bf16(*x).to_le_bytes());
            }
        }
    }
}

impl Dec for NpuDec {
    fn run(&mut self, d: &[f32], e: &[Vec<f32>; 4], c0_hist: &[f32]) -> (Vec<f32>, Vec<f32>) {
        self.put(13, 0, d, true);
        let e32: Vec<f32> = e[3].iter().chain(&e[2]).copied().collect();
        self.put(0, 0, &e32, false);
        self.put(2, 0, &e[1], false);
        for s in 0..480 / MSTRIP {
            let rows: Vec<f32> = (0..XROWS)
                .flat_map(|r| {
                    let p = (MSTRIP * s + r) as isize - 1;
                    (0..64).map(move |c| {
                        if (0..480).contains(&p) {
                            e[0][p as usize * 64 + c]
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            self.put(8, s, &rows, false);
        }
        for t in 0..5 {
            self.put(11, t, &c0_hist[t * 96 * 64..(t + 1) * 96 * 64], false);
        }
        let t = std::time::Instant::now();
        if self.fail.is_none()
            && let Err(e) = self.s.run(1000)
        {
            self.fail = Some(format!("NPU dispatch: {}", e.0));
        }
        if super::verbose() {
            self.times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let o = self.s.output(10, &self.d);
        let mut mask: Vec<f32> = (0..480)
            .map(|i| f32::from_le_bytes(o[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        mask.push(mask[478]);
        let o = self.s.output(12, &self.d);
        let qp = (0..96)
            .flat_map(|p| (0..10).map(move |j| (p, j)))
            .map(|(p, j)| {
                f32::from_le_bytes(
                    o[4 * (p * 16 + j)..4 * (p * 16 + j) + 4]
                        .try_into()
                        .unwrap(),
                )
            })
            .collect();
        (mask, qp)
    }
}

impl Drop for NpuDec {
    fn drop(&mut self) {
        if !super::verbose() {
            return;
        }
        let mut t = self.times.clone();
        if t.len() > 10 {
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "dpdf-npu decoder: {} hops, dispatch p50 {:.0} µs, p99 {:.0} µs",
                t.len(),
                t[t.len() / 2],
                t[t.len() * 99 / 100]
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Combined designs (one dispatch each): both RNN paths side by side; mid stage + ERB decoder + convp with the mid
// stage's d fed straight into the decoder.

use super::model::{MidDec, Rnns};

fn open_session(d: &Design, b: &Builds) -> Result<Session, String> {
    let built = b.get(d)?;
    Session::open(d, &built).map_err(|e| format!("NPU open: {}", e.0))
}

fn put_bf16(s: &mut Session, d: &Design, fifo: usize, k: usize, v: &[f32], reset: bool) {
    let buf = s.input(fifo, k, d);
    buf[..HDR].fill(0);
    buf[0] = u8::from(reset);
    for (i, x) in v.iter().enumerate() {
        buf[HDR + 2 * i..HDR + 2 * i + 2].copy_from_slice(&bf16(*x).to_le_bytes());
    }
}

fn report(name: &str, t: &[f64]) {
    let mut t = t.to_vec();
    if t.len() > 10 {
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "dpdf-npu {name}: {} hops, dispatch p50 {:.0} µs, p99 {:.0} µs",
            t.len(),
            t[t.len() / 2],
            t[t.len() * 99 / 100]
        );
    }
}

pub struct NpuRnns {
    d: Design,
    s: Session,
    io: [(usize, usize); 2], // (input, output) FIFO of the erb and df paths
    reset: bool,
    pub times: Vec<f64>,
    /// The first dispatch error; outputs are zeros from then on, and the owner should stop using this design.
    pub fail: Option<String>,
}

impl NpuRnns {
    pub fn open(m: &Model, b: &Builds) -> Result<NpuRnns, String> {
        let (de, dd) = (rnn_design(&m.dprnn_erb, 40), rnn_design(&m.dprnn_df, 48));
        let (na, nb) = (de.fifos.len(), dd.fifos.len());
        let (d, base) = Design::combine(vec![de, dd]);
        let s = open_session(&d, b)?;
        Ok(NpuRnns {
            d,
            s,
            io: [(0, na - 1), (base[1], base[1] + nb - 1)],
            reset: true,
            times: vec![],
            fail: None,
        })
    }
    pub fn reset(&mut self) {
        self.reset = true;
        self.s.reset_state();
    }
}

impl Rnns for NpuRnns {
    fn run(&mut self, xe: &mut [f32], xd: &mut [f32]) {
        let r = self.reset;
        self.reset = false;
        put_bf16(&mut self.s, &self.d, self.io[0].0, 0, xe, r);
        put_bf16(&mut self.s, &self.d, self.io[1].0, 0, xd, r);
        let t = std::time::Instant::now();
        if self.fail.is_none()
            && let Err(e) = self.s.run(1000)
        {
            self.fail = Some(format!("NPU dispatch: {}", e.0));
        }
        if super::verbose() {
            self.times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        for (x, (_, out)) in [xe, xd].into_iter().zip(self.io) {
            let n = x.len();
            x.copy_from_slice(&get_bf16(self.s.output(out, &self.d), n));
        }
    }
}

impl Drop for NpuRnns {
    fn drop(&mut self) {
        if !super::verbose() {
            return;
        }
        report("rnns", &self.times);
    }
}

pub struct NpuMidDec {
    d: Design,
    s: Session,
    mid: usize, // the mid stage's first FIFO
    reset: bool,
    pub times: Vec<f64>,
    /// The first dispatch error; outputs are zeros from then on, and the owner should stop using this design.
    pub fail: Option<String>,
}

impl NpuMidDec {
    pub fn open(m: &Model, b: &Builds) -> Result<NpuMidDec, String> {
        let (mut d, base) = Design::combine(vec![dec_design(m), design(m)]);
        d.connect(base[1] + 2, 13); // the mid stage's d (W1 -> host) into the decoder's d input
        let s = open_session(&d, b)?;
        Ok(NpuMidDec {
            d,
            s,
            mid: base[1] - 1,
            reset: true,
            times: vec![],
            fail: None,
        })
    }
    pub fn reset(&mut self) {
        self.reset = true;
        self.s.reset_state();
    }
}

impl MidDec for NpuMidDec {
    fn run(
        &mut self,
        xe: &[f32],
        xd: &[f32],
        e: &[Vec<f32>; 4],
        c0_hist: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        // decoder FIFOs below 13 keep their index; the mid stage's sit one lower (FIFO 13 was removed)
        let (r, b, mid) = (self.reset, 0, self.mid);
        self.reset = false;
        let (d, s) = (&self.d, &mut self.s);
        put_bf16(s, d, mid, 0, xe, r);
        put_bf16(s, d, mid, 1, xd, r);
        let e32: Vec<f32> = e[3].iter().chain(&e[2]).copied().collect();
        put_bf16(s, d, b, 0, &e32, false);
        put_bf16(s, d, b + 2, 0, &e[1], false);
        for st in 0..480 / MSTRIP {
            let rows: Vec<f32> = (0..XROWS)
                .flat_map(|r| {
                    let p = (MSTRIP * st + r) as isize - 1;
                    (0..64).map(move |c| {
                        if (0..480).contains(&p) {
                            e[0][p as usize * 64 + c]
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            put_bf16(s, d, b + 8, st, &rows, false);
        }
        for t in 0..5 {
            put_bf16(
                s,
                d,
                b + 11,
                t,
                &c0_hist[t * 96 * 64..(t + 1) * 96 * 64],
                false,
            );
        }
        let t = std::time::Instant::now();
        if self.fail.is_none()
            && let Err(e) = s.run(1000)
        {
            self.fail = Some(format!("NPU dispatch: {}", e.0));
        }
        if super::verbose() {
            self.times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let f32s = |o: &[u8]| -> Vec<f32> {
            o.chunks(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let c = f32s(s.output(mid + 3, d));
        let coefs = (0..960).map(|i| c[(i / 60) * 64 + i % 60]).collect();
        let mut mask = f32s(s.output(b + 10, d));
        mask.push(mask[478]);
        let q = f32s(s.output(b + 12, d));
        let qp = (0..96 * 10).map(|i| q[(i / 10) * 16 + i % 10]).collect();
        (coefs, mask, qp)
    }
}

impl Drop for NpuMidDec {
    fn drop(&mut self) {
        if !super::verbose() {
            return;
        }
        report("mid+dec", &self.times);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The whole hop in one dispatch: the three combined designs as the stages of one program, each reading the earlier
// stages' outputs in DDR. This is what runs; the three designs above are the reference it is checked against.

use super::model::Whole;
use g14d_npu::ops::program::{Feed, Piece, Program, Session as ProgramSession};

const ENC: usize = 0;
const RNN: usize = 1;
const DEC: usize = 2;
/// (stage, fifo) of what the host fills and reads.
const ERB: (usize, usize) = (ENC, 0);
const DF: (usize, usize) = (ENC, 5);
const C0: (usize, usize) = (ENC, 6);
/// The last four frames of c0, oldest first (the fifth comes from the encoders).
const C0_HIST: (usize, usize) = (DEC, 11);
const MASK: (usize, usize) = (DEC, 10);
const QP: (usize, usize) = (DEC, 12);

/// The program, and the FIFO of the mid stage's coefficients in its last stage.
pub fn hop_program(m: &Model) -> Result<(Program, usize), String> {
    let enc = enc_design(m);
    let (de, dd) = (rnn_design(&m.dprnn_erb, 40), rnn_design(&m.dprnn_df, 48));
    let (na, nb) = (de.fifos.len(), dd.fifos.len());
    let (rnns, base) = Design::combine(vec![de, dd]);
    let (rnn_in, rnn_out) = ([0, base[1]], [na - 1, base[1] + nb - 1]);
    let (mut dec, base) = Design::combine(vec![dec_design(m), design(m)]);
    dec.connect(base[1] + 2, 13); // the mid stage's d into the decoder
    let mid = base[1] - 1; // one lower: FIFO 13 was removed
    let mut stages = vec![enc, rnns, dec];
    let cols = stages.iter().map(Design::min_columns).max().unwrap();
    for d in &mut stages {
        d.cap_columns(cols)?;
    }
    let row = 2 * 64; // bytes of a bf16 row of 64 channels
    let (e0, e1, e2, e3, xd) = (1, 2, 3, 4, 7);
    let part = |from, off, len| Piece {
        from: Some(from),
        off,
        len,
    };
    let own = |off, len| Piece {
        from: None,
        off,
        len,
    };
    let once = |stage, fifo, pieces| Feed {
        stage,
        fifo,
        pieces,
        repeat: 1,
        step: 0,
    };
    let el = |rows: usize| HDR + rows * row;
    let strip = el(STRIP_ROWS);
    let feeds = vec![
        // The header carries the reset flag. The first ERB core writes the header of e1 before it has read its own,
        // so the flag does not come through with e3: take the DF path's.
        once(
            RNN,
            rnn_in[0],
            vec![part((ENC, xd), 0, HDR), part((ENC, e3), HDR, 40 * row)],
        ),
        once(RNN, rnn_in[1], vec![part((ENC, xd), 0, el(48))]),
        // xe, filled up with zeros to the size of xd, then xd
        once(
            DEC,
            mid,
            vec![
                part((RNN, rnn_out[0]), 0, el(40)),
                own(0, 8 * row),
                part((RNN, rnn_out[1]), 0, el(48)),
            ],
        ),
        once(
            DEC,
            0,
            vec![part((ENC, e3), 0, el(40)), part((ENC, e2), HDR, 80 * row)],
        ),
        once(DEC, 2, vec![part((ENC, e1), 0, el(160))]),
        // The decoder's 15 strips (rows 32m-1 .. 32m+34) out of the encoder's 10 (rows 48s-1 .. 48s+50): three of
        // them lie in two of the encoder's. The 64 bytes before the first row stand in for the header, which the
        // decoder does not read.
        Feed {
            stage: DEC,
            fifo: 8,
            pieces: vec![
                part((ENC, e0), 0, el(XROWS)),
                part((ENC, e0), 32 * row, el(20)),
                part((ENC, e0), strip + HDR + 4 * row, 16 * row),
                part((ENC, e0), strip + 16 * row, el(XROWS)),
            ],
            repeat: 5,
            step: 2 * strip,
        },
        once(
            DEC,
            C0_HIST.1,
            vec![own(0, 4 * el(96)), part(C0, 0, el(96))],
        ),
    ];
    Ok((Program { stages, feeds }, mid + 3))
}

pub struct NpuHop {
    s: ProgramSession,
    coefs: (usize, usize),
    reset: bool,
    pub times: Vec<f64>,
    /// The first dispatch error; the outputs are not usable from then on.
    pub fail: Option<String>,
}

impl NpuHop {
    pub fn open(m: &Model, b: &Builds) -> Result<NpuHop, String> {
        let (p, coefs) = hop_program(m)?;
        let elf = p.cached_build(b.cache, b.tc)?;
        let coefs = (DEC, coefs);
        let s = ProgramSession::open(&p, &elf, &[C0, MASK, QP, coefs])
            .map_err(|e| format!("NPU open: {}", e.0))?;
        Ok(NpuHop {
            s,
            coefs,
            reset: true,
            times: vec![],
            fail: None,
        })
    }
    pub fn reset(&mut self) {
        self.reset = true;
        self.s.reset_state();
        self.s.input(C0_HIST).fill(0);
    }
}

impl Whole for NpuHop {
    fn run(
        &mut self,
        erb_buf: &[f32],
        df_buf: &[f32],
        coefs: &mut [f32],
        mask: &mut [f32],
        qp: &mut [f32],
    ) {
        for (f, n) in [(ERB, 10), (DF, 1)] {
            let buf = self.s.input(f);
            let el = buf.len() / n;
            for (k, b) in buf.chunks_mut(el).enumerate() {
                patches(f.1, k, erb_buf, df_buf, b);
                b[0] = u8::from(self.reset); // passed on from stage to stage with the header
            }
        }
        self.reset = false;
        let t = std::time::Instant::now();
        if self.fail.is_none()
            && let Err(e) = self.s.run(1000)
        {
            self.fail = Some(format!("NPU dispatch: {}", e.0));
        }
        if super::verbose() {
            self.times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        // rows of 64 (16) f32 values, the first `n` of each used
        let rows = |k, w: usize, n: usize, out: &mut [f32]| {
            let b = &self.s.output(k)[HDR..];
            for (r, o) in b.chunks_exact(4 * w).zip(out.chunks_exact_mut(n)) {
                for (v, o) in r.as_chunks::<4>().0.iter().zip(o) {
                    *o = f32::from_le_bytes(*v);
                }
            }
        };
        rows(self.coefs, 64, 60, coefs);
        rows(QP, 16, 10, qp);
        rows(MASK, 480, 480, &mut mask[..480]);
        mask[480] = mask[478];
        // c0 history, one frame on
        let hist = self.s.input(C0_HIST);
        let el = hist.len() / 5;
        hist.copy_within(el..4 * el, 0);
        self.s.carry(C0, C0_HIST, 3 * el);
    }
}

impl Drop for NpuHop {
    fn drop(&mut self) {
        if super::verbose() {
            report("hop", &self.times);
        }
    }
}
