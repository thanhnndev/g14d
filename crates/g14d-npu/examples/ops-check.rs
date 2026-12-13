//! Check `g14d_npu::ops` on the NPU against the Rust references, one small design per test (random weights).
//!
//!   ops-check gru <in> <h> <torch|onnx> [steps]   GRU cell; state kept on the core (reset flag on step 0 only)
//!   ops-check lin <g> <gi> <go> [steps]           grouped linear + ReLU (go padded to 16)
//!   ops-check chain [steps]                       linear 512→256 ReLU → GRU 256 → linear [16,16,32]: three ops on one core
//!
//! Prints the worst one-step error (reference run from the NPU's previous state) and dispatch times.
use g14d_npu::ops::gru::{GateOrder, GruStream};
use g14d_npu::ops::linear::Linear;
use g14d_npu::ops::worker::{Arena, CH, Design, End, Fifo, Item, Kernel, Session, Worker};
use g14d_npu::ops::{Rng, bf16};
use g14d_npu::toolchain::Toolchain;
use std::time::Instant;

type R<T> = Result<T, Box<dyn std::error::Error>>;

enum Op {
    Gru(GruStream),
    Lin(Linear),
}

/// One worker: host → x (bf16) → ops in order → last output (f32) → host. Returns the design and the f32 offset of
/// each op's state/output in the arena (for nothing but the record).
fn one_core(ops: &[Op], n_in: usize) -> Design {
    let mut a = Arena::default();
    let x = a.alloc(2 * n_in);
    let mut w = Worker::default();
    w.items.push(Item::In { fifo: 0, off: x });
    let mut cur = x; // bf16 input of the next op
    let mut out = (0, 0);
    for (i, op) in ops.iter().enumerate() {
        let last = i + 1 == ops.len();
        match op {
            Op::Gru(g) => {
                let (ctx, hs, work, z) = (
                    a.alloc(GruStream::CTX),
                    a.alloc(4 * g.h),
                    a.alloc(g.work_bytes()),
                    a.alloc(2 * (g.n_in + g.h)),
                );
                let hb = if last { None } else { Some(a.alloc(2 * g.h)) };
                let s = g.stream(CH);
                w.items.push(Item::Op {
                    kernel: Kernel::Gru,
                    args: g.begin_args(ctx, cur, hs, hb, work, z),
                    chunks: s.len() / CH,
                    ctx,
                });
                w.stream.extend(s);
                out = (hs, 4 * g.h);
                cur = hb.unwrap_or(0);
            }
            Op::Lin(l) => {
                let (ctx, y) = (a.alloc(Linear::CTX), a.alloc(4 * l.n_out()));
                let yb = if last {
                    None
                } else {
                    Some(a.alloc(2 * l.n_out()))
                };
                let s = l.stream(CH);
                w.items.push(Item::Op {
                    kernel: Kernel::Linear,
                    args: l.begin_args(ctx, cur, y, yb),
                    chunks: s.len() / CH,
                    ctx,
                });
                w.stream.extend(s);
                out = (y, 4 * l.n_out());
                cur = yb.unwrap_or(0);
            }
        }
    }
    w.items.push(Item::Out {
        fifo: 1,
        off: out.0,
    });
    Design {
        links: vec![],
        fifos: vec![
            Fifo {
                bytes: 2 * n_in,
                count: 1,
                from: End::Host,
                to: vec![End::Worker(0)],
            },
            Fifo {
                bytes: out.1,
                count: 1,
                from: End::Worker(0),
                to: vec![End::Host],
            },
        ],
        workers: vec![w],
        arena: a.0.div_ceil(1024) * 1024,
        stack: 6144,
        max_columns: 0,
    }
}

fn reference(ops: &[Op], x: &[f32], state: &mut [Vec<f32>]) -> Vec<f32> {
    let mut v = x.to_vec();
    for (i, op) in ops.iter().enumerate() {
        v = match op {
            Op::Gru(g) => {
                g.reference(&v, &mut state[i]);
                state[i].clone()
            }
            Op::Lin(l) => {
                let mut y = vec![0.0; l.n_out()];
                l.reference(&v, &mut y);
                y
            }
        };
    }
    v
}

fn check(name: &str, ops: Vec<Op>, n_in: usize, steps: usize) -> R<()> {
    let d = one_core(&ops, n_in);
    let tc = Toolchain::discover()?;
    let dir = std::env::temp_dir().join(format!("g14d-ops-{name}"));
    let (xclbin, insts) = d.build(&dir, &tc)?;
    let mut s = Session::open(&d, &xclbin, &insts)?;
    println!(
        "{name}: arena {} B, {} weight chunks ({} KB per step)",
        d.arena,
        d.workers[0].stream.len() / CH,
        d.workers[0].stream.len() / 512
    );
    let mut st: Vec<Vec<f32>> = ops
        .iter()
        .map(|o| {
            if let Op::Gru(g) = o {
                vec![0.0; g.h]
            } else {
                vec![]
            }
        })
        .collect();
    let mut rng = Rng(0x5eed);
    let (mut worst, mut times) = (0f32, vec![]);
    for t in 0..steps {
        let x = rng.vec(n_in, 1.5);
        let buf = s.input(0, 0, &d);
        buf.fill(0);
        buf[0] = u8::from(t == 0);
        for (i, v) in x.iter().enumerate() {
            buf[64 + 2 * i..66 + 2 * i].copy_from_slice(&bf16(*v).to_le_bytes());
        }
        let t0 = Instant::now();
        s.run(1000)?;
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        let got: Vec<f32> = s
            .output(1, &d)
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let want = reference(&ops, &x, &mut st);
        let e = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        worst = worst.max(e);
        if t < 2 || t + 1 == steps {
            println!("  step {t:3}: max err {e:.2e} (output max {scale:.3})");
        }
        // continue the reference from the NPU's state (one-step error)
        if let Some(Op::Gru(_)) = ops.last() {
            let k = ops.len() - 1;
            st[k].copy_from_slice(&got);
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "  worst {worst:.2e} over {steps} steps; dispatch p50 {:.0} µs, max {:.0} µs",
        times[times.len() / 2],
        times[times.len() - 1]
    );
    Ok(())
}

/// One GRU direction over `len` positions, x and y bound in place in their FIFO elements.
/// A batch of `w` per-position GRU cells (hidden 64, PyTorch gate order), state on the core across dispatches.
fn gbatch(w: usize, steps: usize) -> R<()> {
    use g14d_npu::ops::dprnn::GruBatch;
    use g14d_npu::ops::round_bf16 as rb;
    use g14d_npu::ops::worker::{Builder, bound};
    let mut rng = Rng(0x2468_ace0);
    let sc = 2.0 / 8.0;
    let g = GruBatch {
        wi: rng.vec(192 * 64, sc),
        wh: rng.vec(192 * 64, sc),
        bi: rng.vec(192, 0.5),
        bh: rng.vec(192, 0.5),
    };
    let mut b = Builder::default();
    let hs = b.state(128 * w);
    let gi = b.arena.alloc(4 * 96 * w);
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
    b.gru_batch(&g, bound(0, 0), hs, bound(1, 0), gi, gi + 4 * 48 * w, w);
    b.w.items.push(Item::Release {
        fifo: 0,
        produce: false,
    });
    b.w.items.push(Item::Release {
        fifo: 1,
        produce: true,
    });
    let (wk, arena) = b.finish();
    let d = Design {
        fifos: vec![
            Fifo {
                bytes: 128 * w,
                count: 1,
                from: End::Host,
                to: vec![End::Worker(0)],
            },
            Fifo {
                bytes: 128 * w,
                count: 1,
                from: End::Worker(0),
                to: vec![End::Host],
            },
        ],
        links: vec![],
        workers: vec![wk],
        arena: arena.div_ceil(1024) * 1024,
        stack: 5632,
        max_columns: 0,
    };
    let tc = Toolchain::discover()?;
    let (xclbin, insts) = d.build(
        &std::env::temp_dir().join(format!("g14d-ops-gbatch-{w}")),
        &tc,
    )?;
    let mut s = Session::open(&d, &xclbin, &insts)?;
    println!(
        "gbatch w {w}: arena {} B, {} KB weights per dispatch",
        d.arena,
        d.workers[0].stream.len() / 512
    );
    let mut h = vec![0f32; 64 * w];
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    let (mut worst, mut times) = (0f32, vec![]);
    for t in 0..steps {
        let x: Vec<f32> = rng.vec(64 * w, 1.5).into_iter().map(rb).collect();
        let buf = s.input(0, 0, &d);
        buf.fill(0);
        buf[0] = u8::from(t == 0);
        for (i, v) in x.iter().enumerate() {
            buf[64 + 2 * i..66 + 2 * i].copy_from_slice(&bf16(*v).to_le_bytes());
        }
        let t0 = Instant::now();
        s.run(1000)?;
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        let got: Vec<f32> = s
            .output(1, &d)
            .chunks(2)
            .map(|b| g14d_npu::ops::from_bf16(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let mut e = 0f32;
        for p in 0..w {
            let (xp, hp) = (&x[64 * p..64 * p + 64], &h[64 * p..64 * p + 64]);
            let mv = |m: &[f32], r: usize, v: &[f32]| -> f32 {
                (0..64).map(|k| rb(m[r * 64 + k]) * rb(v[k])).sum()
            };
            let mut hn = [0f32; 64];
            for j in 0..64 {
                let r = sig(mv(&g.wi, j, xp) + g.bi[j] + mv(&g.wh, j, hp) + g.bh[j]);
                let z = sig(mv(&g.wi, 64 + j, xp)
                    + g.bi[64 + j]
                    + mv(&g.wh, 64 + j, hp)
                    + g.bh[64 + j]);
                let n = (mv(&g.wi, 128 + j, xp)
                    + g.bi[128 + j]
                    + r * (mv(&g.wh, 128 + j, hp) + g.bh[128 + j]))
                    .tanh();
                hn[j] = (hp[j] - n) * z + n;
            }
            for j in 0..64 {
                e = e.max((hn[j] - got[64 * p + j]).abs());
            }
        }
        if t < 4 {
            println!("  step {t}: max err {e:.2e}; got[0..4] {:?}", &got[..4]);
        }
        worst = worst.max(e);
        h.copy_from_slice(&got); // one-step error: continue from the NPU's state
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "  worst {worst:.2e} over {steps} steps; dispatch p50 {:.0} µs",
        times[times.len() / 2]
    );
    Ok(())
}

fn gseq(len: usize, tile: usize, reverse: bool, steps: usize) -> R<()> {
    use g14d_npu::ops::gru_seq::GruSeq;
    use g14d_npu::ops::worker::{Builder, bound};
    let mut rng = Rng(0x1234_5678);
    let sc = 2.0 / 8.0;
    let g = GruSeq {
        w: rng.vec(192 * 64, sc),
        r: rng.vec(192 * 64, sc),
        bi: rng.vec(192, 0.5),
        bh: rng.vec(192, 0.5),
        order: GateOrder::Onnx,
        reverse,
        len,
        tile,
    };
    let mut b = Builder::default();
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
    b.gru_seq(&g, bound(0, 0), bound(1, 0));
    b.w.items.push(Item::Release {
        fifo: 0,
        produce: false,
    });
    b.w.items.push(Item::Release {
        fifo: 1,
        produce: true,
    });
    let (w, arena) = b.finish();
    let d = Design {
        fifos: vec![
            Fifo {
                bytes: 128 * len,
                count: 1,
                from: End::Host,
                to: vec![End::Worker(0)],
            },
            Fifo {
                bytes: 128 * len,
                count: 1,
                from: End::Worker(0),
                to: vec![End::Host],
            },
        ],
        links: vec![],
        workers: vec![w],
        arena: arena.div_ceil(1024) * 1024,
        stack: 5632,
        max_columns: 0,
    };
    let tc = Toolchain::discover()?;
    let (xclbin, insts) = d.build(
        &std::env::temp_dir().join(format!("g14d-ops-gseq-{len}-{tile}-{reverse}")),
        &tc,
    )?;
    let mut s = Session::open(&d, &xclbin, &insts)?;
    println!(
        "gseq len {len} tile {tile} reverse {reverse}: arena {} B, {} KB weights per dispatch",
        d.arena,
        d.workers[0].stream.len() / 512
    );
    let (mut worst, mut times) = (0f32, vec![]);
    for t in 0..steps {
        let x: Vec<f32> = rng
            .vec(64 * len, 1.5)
            .into_iter()
            .map(g14d_npu::ops::round_bf16)
            .collect();
        let buf = s.input(0, 0, &d);
        buf.fill(0);
        for (i, v) in x.iter().enumerate() {
            buf[64 + 2 * i..66 + 2 * i].copy_from_slice(&bf16(*v).to_le_bytes());
        }
        let t0 = Instant::now();
        s.run(1000)?;
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        if std::env::var("G14D_OPS_DEFINES").is_ok_and(|d| d.contains("PROFILE")) && t == 0 {
            let o = s.output(1, &d);
            let c: Vec<u32> = (0..4)
                .map(|i| u32::from_le_bytes(o[4 * i..4 * i + 4].try_into().unwrap()))
                .collect();
            println!(
                "  cycles: projection {} gh {} gates {} marker {:x}",
                c[0], c[1], c[2], c[3]
            );
        }
        let got: Vec<f32> = s
            .output(1, &d)
            .chunks(2)
            .map(|b| g14d_npu::ops::from_bf16(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let mut want = vec![0f32; 64 * len];
        g.reference(&x, &mut want);
        let e = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let nbad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        worst = worst.max(e);
        if t < 2 {
            println!(
                "  dispatch {t}: max err {e:.2e} ({nbad} of {} values differ from the bf16 reference)",
                got.len()
            );
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "  worst {worst:.2e}; dispatch p50 {:.0} µs, max {:.0} µs",
        times[times.len() / 2],
        times[times.len() - 1]
    );
    Ok(())
}

fn gru(rng: &mut Rng, n_in: usize, h: usize, order: GateOrder) -> GruStream {
    let sc = 2.0 / (n_in.max(h) as f32).sqrt();
    GruStream {
        n_in,
        h,
        order,
        wi: rng.vec(3 * h * n_in, sc),
        wh: rng.vec(3 * h * h, sc),
        bi: rng.vec(3 * h, 0.5),
        bh: rng.vec(3 * h, 0.5),
    }
}
fn lin(rng: &mut Rng, g: usize, gi: usize, go: usize, relu: bool) -> Linear {
    let w = rng.vec(g * gi * go, 2.0 / (gi as f32).sqrt());
    let b = rng.vec(g * go, 0.3);
    Linear::padded(g, gi, go, relu, &w, &b)
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let mut rng = Rng(0x9e3779b97f4a7c15);
    match a.first().map(String::as_str) {
        Some("gru") => {
            let order = if a[3] == "onnx" { GateOrder::Onnx } else { GateOrder::Torch };
            let (i, h) = (n(1, 64), n(2, 64));
            check(&format!("gru-{i}-{h}-{}", a[3]), vec![Op::Gru(gru(&mut rng, i, h, order))], i, n(4, 30))
        }
        Some("lin") => {
            let (g, gi, go) = (n(1, 16), n(2, 16), n(3, 32));
            check(&format!("lin-{g}-{gi}-{go}"), vec![Op::Lin(lin(&mut rng, g, gi, go, true))], g * gi, n(4, 10))
        }
        Some("gbatch") => gbatch(n(1, 40), 10),
        Some("gseq") => gseq(n(1, 48), n(2, 8), a.get(3).is_some_and(|v| v == "rev"), 10),
        Some("chain") => {
            let ops = vec![Op::Lin(lin(&mut rng, 1, 512, 256, true)), Op::Gru(gru(&mut rng, 256, 256, GateOrder::Torch)), Op::Lin(lin(&mut rng, 16, 16, 32, true))];
            check("chain", ops, 512, n(1, 30))
        }
        _ => Err("usage: ops-check gru <in> <h> <torch|onnx> [steps] | lin <g> <gi> <go> [steps] | chain [steps]".into()),
    }
}
