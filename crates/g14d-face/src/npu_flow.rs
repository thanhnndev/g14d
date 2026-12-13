//! YuNet as one spatial dataflow design: one `aie.device`, no reconfiguration, no DDR round trips between layers.
//!
//! Layers are grouped into workers, one core each: an optional input stage (rows as they are, a 2×2 max-pool, or the
//! FPN up-add), one or more pointwise convs, then a depthwise 3×3. Rows stream core to core through ObjectFifos;
//! weights are baked into each core's memory at build time (the design is built per calibration anyway). The FPN
//! skip tensors (P3, P4) are held in a memtile FIFO deep enough for the pipeline lag. The three heads stream to the
//! shim. This is how mlir-aie's MobileNet / YOLO examples run whole networks (one configuration, workers on cores).
//!
//! Same kernels and parameter blobs as the layer-by-layer design, so results are bit-identical to `qyunet`.

use crate::npu::{Kind, Layer, YuPlan, wp};
use crate::qyunet::{NOp, QYuNet};
use g14d_npu::mlir::{bd, contiguous, memref};
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Debug, Clone)]
pub enum Input {
    /// Rows of a tensor as they come.
    Rows(usize),
    /// 2×2 max-pool of a tensor (step index of the pool).
    Pool { t: usize, step: usize },
    /// up2(low) + high (step index of the UpAdd).
    UpAdd {
        low: usize,
        high: usize,
        step: usize,
    },
}

#[derive(Debug, Clone)]
pub struct Worker {
    pub input: Input,
    /// Pointwise steps, in order.
    pub pws: Vec<usize>,
    /// The depthwise step that ends the worker, if any (a worker split off the front of a chain has none).
    pub dw: Option<usize>,
}

impl Worker {
    pub fn out(&self) -> usize {
        self.dw.unwrap_or(*self.pws.last().unwrap()) + 1
    }
}

/// Group the steps into workers: [pool | upadd]? pw+ dw. With `split`, a worker with several pointwise convs gives
/// its first one to a worker of its own (balances the pipeline: the first worker of YuNet is its slowest).
pub fn workers(q: &QYuNet, split: bool) -> Result<Vec<Worker>, String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < q.steps.len() {
        let s = &q.steps[i];
        let input = match s.op {
            NOp::MaxPool2 => {
                i += 1;
                Input::Pool {
                    t: s.inputs[0],
                    step: i - 1,
                }
            }
            NOp::UpAdd => {
                i += 1;
                Input::UpAdd {
                    low: s.inputs[0],
                    high: s.inputs[1],
                    step: i - 1,
                }
            }
            NOp::Conv(_) => Input::Rows(s.inputs[0]),
        };
        let mut pws = Vec::new();
        loop {
            let st = q.steps.get(i).ok_or("network ends inside a worker")?;
            match &st.op {
                NOp::Conv(c) if c.k == 1 || st.inputs[0] == 0 => pws.push(i),
                NOp::Conv(_) => break,
                op => return Err(format!("step {i}: {op:?} inside a worker")),
            }
            i += 1;
        }
        if pws.is_empty() {
            return Err(format!("step {i}: worker without a pointwise conv"));
        }
        if split && pws.len() > 1 {
            out.push(Worker {
                input,
                pws: vec![pws[0]],
                dw: None,
            });
            out.push(Worker {
                input: Input::Rows(pws[0] + 1),
                pws: pws[1..].to_vec(),
                dw: Some(i),
            });
        } else {
            out.push(Worker {
                input,
                pws,
                dw: Some(i),
            });
        }
        i += 1;
    }
    Ok(out)
}

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(2 + 2 * b.len());
    s += "0x";
    for v in b {
        let _ = write!(s, "{v:02X}");
    }
    s
}

/// Unique SSA names inside one core body.
struct Names(usize);
impl Names {
    fn next(&mut self, p: &str) -> String {
        self.0 += 1;
        format!("%{p}{}", self.0)
    }
}

/// Lag rows to hold for an up-add's high input: set generously; a FIFO that is too shallow deadlocks.
pub struct FlowOptions {
    pub skip_depth: HashMap<usize, usize>,
    pub split: bool,
    pub target: String,
}

pub fn mlir(q: &QYuNet, yp: &YuPlan, opt: &FlowOptions) -> Result<String, String> {
    let ws = workers(q, opt.split)?;
    let layers: &[Layer] = &yp.plan.layers;
    for l in layers {
        if l.blocks() != 1 {
            return Err(format!(
                "{:?}: channel blocks are not supported in the dataflow design",
                l.kind
            ));
        }
    }
    let row_bytes = |t: usize| {
        let (c, _, w) = yp.shapes[t];
        c * wp(w)
    };
    // consumers of every worker output (and of the network input)
    let mut uses: HashMap<usize, Vec<(usize, &'static str)>> = HashMap::new();
    for (k, w) in ws.iter().enumerate() {
        match w.input {
            Input::Rows(t) => uses.entry(t).or_default().push((k, "rows")),
            Input::Pool { t, .. } => uses.entry(t).or_default().push((k, "pool")),
            Input::UpAdd { low, high, .. } => {
                uses.entry(low).or_default().push((k, "low"));
                uses.entry(high).or_default().push((k, "high"));
            }
        }
    }
    let mut heads: Vec<usize> = q.heads.to_vec();
    heads.dedup();
    let mut s = String::new();
    let _ = writeln!(s, "  aie.device({}) @flow {{", opt.target);
    for k in 0..ws.len() {
        let _ = writeln!(s, "    %core{k} = aie.logical_tile<CoreTile>(?, ?)");
    }
    let _ = writeln!(s, "    %shim_in = aie.logical_tile<ShimNOCTile>(?, ?)");
    for (j, _) in heads.iter().enumerate() {
        let _ = writeln!(s, "    %shim_o{j} = aie.logical_tile<ShimNOCTile>(?, ?)");
    }

    // FIFOs between workers. Name: @t<tensor> (main), @t<tensor>_h (memtile hold for a late up-add input).
    let mut tensors: Vec<usize> = uses.keys().cloned().collect();
    tensors.extend(heads.iter().cloned());
    tensors.sort();
    tensors.dedup();
    let mut mt = 0;
    for &t in &tensors {
        let ty = format!("!aie.objectfifo<{}>", memref(row_bytes(t), "i8"));
        let prod = if t == 0 {
            "%shim_in".to_string()
        } else {
            let k = ws
                .iter()
                .position(|w| w.out() == t)
                .ok_or(format!("tensor {t} has no producer"))?;
            format!("%core{k}")
        };
        let mut cons: Vec<String> = Vec::new();
        let mut depths: Vec<usize> = vec![2];
        let mut hold: Option<(usize, usize)> = None; // (consumer worker, depth)
        for &(k, kind) in uses.get(&t).map(|v| v.as_slice()).unwrap_or(&[]) {
            match kind {
                "high" => {
                    let d = *opt.skip_depth.get(&t).unwrap_or(&8);
                    let _ = writeln!(s, "    %mt{mt} = aie.logical_tile<MemTile>(?, ?)");
                    cons.push(format!("%mt{mt}"));
                    depths.push(d);
                    hold = Some((k, d));
                }
                "pool" => {
                    cons.push(format!("%core{k}"));
                    depths.push(3);
                }
                _ => {
                    cons.push(format!("%core{k}"));
                    depths.push(2);
                }
            }
        }
        if let Some(j) = heads.iter().position(|&h| h == t) {
            cons.push(format!("%shim_o{j}"));
            depths.push(2);
        }
        let d: Vec<String> = depths.iter().map(|d| d.to_string()).collect();
        let _ = writeln!(
            s,
            "    aie.objectfifo @t{t}({prod}, {{{}}}, [{}]) : {ty}",
            cons.join(", "),
            d.join(", ")
        );
        if let Some((k, d)) = hold {
            let _ = writeln!(
                s,
                "    aie.objectfifo @t{t}_h(%mt{mt}, {{%core{k}}}, [{d}, 2]) : {ty}"
            );
            let _ = writeln!(s, "    aie.objectfifo.link [@t{t}] -> [@t{t}_h] ([] [])");
            mt += 1;
        }
    }

    // workers
    for (k, w) in ws.iter().enumerate() {
        let (_, h, wd) = yp.shapes[w.out()];
        let last_pw = *w.pws.last().unwrap();
        let mid_bytes = row_bytes(last_pw + 1); // output of the last pw (the dw input)
        if w.dw.is_some() {
            let _ = writeln!(
                s,
                "    aie.objectfifo @m{k}(%core{k}, {{%core{k}}}, 4 : i32) : !aie.objectfifo<{}>",
                memref(mid_bytes, "i8")
            );
        }
        // weights, and scratch rows for the pool / up-add output and between pws
        let mut decl = String::new();
        let mut wbuf: HashMap<usize, String> = HashMap::new();
        for &st in w.pws.iter().chain(w.dw.iter()) {
            let l = &layers[st];
            let blob = &yp.plan.params[l.prm_off..l.prm_off + l.prm_len];
            let _ = writeln!(
                decl,
                "    %w{st} = aie.buffer(%core{k}) {{sym_name = \"w{st}\"}} : {} = dense<\"{}\">",
                memref(blob.len(), "i8"),
                hex(blob)
            );
            wbuf.insert(st, format!("%w{st}"));
        }
        let first_in = match w.input {
            Input::Rows(_) => None,
            Input::Pool { step, .. } | Input::UpAdd { step, .. } => Some(row_bytes(step + 1)),
        };
        if let Some(n) = first_in {
            let _ = writeln!(
                decl,
                "    %x{k} = aie.buffer(%core{k}) {{sym_name = \"x{k}\"}} : {}",
                memref(n, "i8")
            );
        }
        for &st in &w.pws[..w.pws.len() - 1] {
            let n = row_bytes(st + 1);
            let _ = writeln!(
                decl,
                "    %p{st} = aie.buffer(%core{k}) {{sym_name = \"p{st}\"}} : {}",
                memref(n, "i8")
            );
        }
        s += &decl;
        // kernel declarations
        let mut sigs: HashMap<usize, String> = HashMap::new();
        let all_steps: Vec<usize> = match w.input {
            Input::Rows(_) => vec![],
            Input::Pool { step, .. } | Input::UpAdd { step, .. } => vec![step],
        }
        .into_iter()
        .chain(w.pws.iter().cloned())
        .chain(w.dw)
        .collect();
        for &st in &all_steps {
            let l = &layers[st];
            let m = |t: usize| memref(row_bytes(t), "i8");
            let wm = memref(l.prm_len.max(1), "i8");
            let sig = match l.kind {
                Kind::Pw { .. } => format!("{}, {wm}, {}, i32", m(l_in(q, st)), m(st + 1)),
                Kind::Dw { .. } => format!(
                    "{0}, {0}, {0}, {wm}, {1}, i32, i32",
                    m(l_in(q, st)),
                    m(st + 1)
                ),
                Kind::MaxPool { .. } => format!("{0}, {0}, {1}", m(l_in(q, st)), m(st + 1)),
                Kind::UpAdd { .. } => {
                    let NOp::UpAdd = q.steps[st].op else {
                        unreachable!()
                    };
                    format!(
                        "{}, {}, {}, i32, i32, i32",
                        m(q.steps[st].inputs[0]),
                        m(q.steps[st].inputs[1]),
                        m(st + 1)
                    )
                }
            };
            let sym = l.symbol(st);
            let _ = writeln!(
                s,
                "    func.func private @{sym}({sig}) attributes {{link_with = \"{sym}.o\"}}"
            );
            sigs.insert(st, sig);
        }

        // core body
        let mut n = Names(0);
        let mut b = String::new();
        let _ = writeln!(b, "    %cp{k} = aie.core(%core{k}) {{");
        b += "      %c0 = arith.constant 0 : index\n      %c1 = arith.constant 1 : index\n      %c2 = arith.constant 2 : index\n";
        for &st in &all_steps {
            let _ = writeln!(
                b,
                "      %sh{st} = arith.constant {} : i32",
                layers[st].shift
            );
        }
        if let Input::UpAdd { step, .. } = w.input {
            let Kind::UpAdd { ma, mb, .. } = layers[step].kind else {
                unreachable!()
            };
            let _ = writeln!(
                b,
                "      %ma = arith.constant {ma} : i32\n      %mb = arith.constant {mb} : i32"
            );
        }
        b += "      scf.while : () -> () {\n        %true = arith.constant true\n        scf.condition(%true)\n      } do {\n";
        let ind = "        ";
        // produce one row of the dw input into @m: `parity` for the up-add (0: first of a pair, 1: second, None: n/a)
        let produce = |b: &mut String, n: &mut Names, ind: &str, parity: Option<u8>| {
            let x = match w.input {
                Input::Rows(t) => {
                    let v = n.next("in");
                    let _ = writeln!(
                        b,
                        "{ind}{v} = aie.objectfifo.acquire @t{t}(Consume, 1) : {}",
                        memref(row_bytes(t), "i8")
                    );
                    v
                }
                Input::Pool { t, step } => {
                    let (a, c) = (n.next("pa"), n.next("pb"));
                    let ty = memref(row_bytes(t), "i8");
                    let _ = writeln!(
                        b,
                        "{ind}{a}, {c} = aie.objectfifo.acquire @t{t}(Consume, 2) : {ty}, {ty}"
                    );
                    let _ = writeln!(
                        b,
                        "{ind}func.call @{}({a}, {c}, %x{k}) : ({}) -> ()",
                        layers[step].symbol(step),
                        sigs[&step]
                    );
                    let _ = writeln!(b, "{ind}aie.objectfifo.release @t{t}(Consume, 2)");
                    format!("%x{k}")
                }
                Input::UpAdd { low, high, step } => {
                    let p = parity.expect("up-add rows come in pairs");
                    let lo = n.next("lo");
                    let _ = writeln!(
                        b,
                        "{ind}{lo} = aie.objectfifo.acquire @t{low}(Consume, 1) : {}",
                        memref(row_bytes(low), "i8")
                    );
                    let hi = n.next("hi");
                    let _ = writeln!(
                        b,
                        "{ind}{hi} = aie.objectfifo.acquire @t{high}_h(Consume, 1) : {}",
                        memref(row_bytes(high), "i8")
                    );
                    let _ = writeln!(
                        b,
                        "{ind}func.call @{}({lo}, {hi}, %x{k}, %ma, %mb, %sh{step}) : ({}) -> ()",
                        layers[step].symbol(step),
                        sigs[&step]
                    );
                    let _ = writeln!(b, "{ind}aie.objectfifo.release @t{high}_h(Consume, 1)");
                    if p == 1 {
                        let _ = writeln!(b, "{ind}aie.objectfifo.release @t{low}(Consume, 1)");
                    }
                    format!("%x{k}")
                }
            };
            let mut x = x;
            for (j, &st) in w.pws.iter().enumerate() {
                let last = j + 1 == w.pws.len();
                let fifo = if w.dw.is_some() {
                    format!("m{k}")
                } else {
                    format!("t{}", w.out())
                };
                let dst = if last {
                    let m = n.next("mo");
                    let _ = writeln!(
                        b,
                        "{ind}{m} = aie.objectfifo.acquire @{fifo}(Produce, 1) : {}",
                        memref(mid_bytes, "i8")
                    );
                    m
                } else {
                    format!("%p{st}")
                };
                let _ = writeln!(
                    b,
                    "{ind}func.call @{}({x}, {}, {dst}, %sh{st}) : ({}) -> ()",
                    layers[st].symbol(st),
                    wbuf[&st],
                    sigs[&st]
                );
                if last {
                    let _ = writeln!(b, "{ind}aie.objectfifo.release @{fifo}(Produce, 1)");
                }
                x = dst;
            }
            if let Input::Rows(t) = w.input {
                let _ = writeln!(b, "{ind}aie.objectfifo.release @t{t}(Consume, 1)");
            }
        };
        let ot = w.out();
        let dws = w.dw.unwrap_or(0);
        let dwl = &layers[dws];
        let consume =
            |b: &mut String, n: &mut Names, ind: &str, rows: usize, flags: u32, release: usize| {
                let ty = memref(mid_bytes, "i8");
                let names: Vec<String> = (0..rows).map(|_| n.next("r")).collect();
                let _ = writeln!(
                    b,
                    "{ind}{} = aie.objectfifo.acquire @m{k}(Consume, {rows}) : {}",
                    names.join(", "),
                    vec![ty.as_str(); rows].join(", ")
                );
                let (t, m, bo) = match rows {
                    2 if flags == 1 => (&names[0], &names[0], &names[1]),
                    2 => (&names[0], &names[1], &names[1]),
                    _ => (&names[0], &names[1], &names[2]),
                };
                let o = n.next("o");
                let f = n.next("f");
                let _ = writeln!(
                    b,
                    "{ind}{o} = aie.objectfifo.acquire @t{ot}(Produce, 1) : {}",
                    memref(row_bytes(ot), "i8")
                );
                let _ = writeln!(b, "{ind}{f} = arith.constant {flags} : i32");
                let _ = writeln!(
                    b,
                    "{ind}func.call @{}({t}, {m}, {bo}, {}, {o}, %sh{}, {f}) : ({}) -> ()",
                    dwl.symbol(dws),
                    wbuf[&dws],
                    dws,
                    sigs[&dws]
                );
                let _ = writeln!(b, "{ind}aie.objectfifo.release @t{ot}(Produce, 1)");
                if release > 0 {
                    let _ = writeln!(b, "{ind}aie.objectfifo.release @m{k}(Consume, {release})");
                }
            };
        let paired = matches!(w.input, Input::UpAdd { .. });
        if paired && h % 2 != 0 {
            return Err(format!("worker {k}: up-add needs an even height"));
        }
        let _ = wd;
        if w.dw.is_none() {
            let step = if paired { 2 } else { 1 };
            let _ = writeln!(b, "{ind}%rows = arith.constant {h} : index");
            let _ = writeln!(b, "{ind}scf.for %r = %c0 to %rows step %c{step} {{");
            for p in 0..step {
                produce(&mut b, &mut n, "          ", paired.then_some(p as u8));
            }
            let _ = writeln!(b, "{ind}}}");
            b += "        scf.yield\n      }\n      aie.end\n    } ";
            b += &g14d_npu::mlir::core_attrs(&[("stack_size", 4096)]);
            b += "\n";
            s += &b;
            continue;
        }
        // rows 0, 1 → output row 0
        produce(&mut b, &mut n, ind, paired.then_some(0));
        produce(&mut b, &mut n, ind, paired.then_some(1));
        consume(&mut b, &mut n, ind, 2, 1, 0);
        // rows 2..h-1 → output rows 1..h-2
        if h > 2 {
            let step = if paired { 2 } else { 1 };
            let _ = writeln!(b, "{ind}%rows = arith.constant {} : index", h - 2);
            let _ = writeln!(b, "{ind}scf.for %r = %c0 to %rows step %c{step} {{");
            let ind2 = "          ";
            for p in 0..step {
                produce(&mut b, &mut n, ind2, paired.then_some(p as u8));
                consume(&mut b, &mut n, ind2, 3, 0, 1);
            }
            let _ = writeln!(b, "{ind}}}");
        }
        // last output row
        consume(&mut b, &mut n, ind, 2, 2, 2);
        b += "        scf.yield\n      }\n      aie.end\n    } ";
        b += &g14d_npu::mlir::core_attrs(&[("stack_size", 4096)]);
        b += "\n";
        s += &b;
    }

    // runtime sequence: input in, three heads out
    let sz = yp.plan.sizes();
    let _ = writeln!(
        s,
        "    aie.runtime_sequence @s0(%in: {}, %prm: {}, %out: {}, %scr: {}) {{",
        memref(sz.input, "i8"),
        memref(sz.params, "i8"),
        memref(sz.out, "i8"),
        memref(sz.scratch, "i8")
    );
    let _ = writeln!(
        s,
        "      %ti = aiex.dma_configure_task_for @t0 {{\n        {}\n        aie.end\n      }}\n      aiex.dma_start_task(%ti)",
        bd("%in", sz.input, 0, contiguous(yp.plan.in_bytes, 1))
    );
    for (j, &t) in heads.iter().enumerate() {
        let (c, h, w) = yp.shapes[t];
        let _ = writeln!(
            s,
            "      %to{j} = aiex.dma_configure_task_for @t{t} {{\n        {}\n        aie.end\n      }} {{issue_token = true}}\n      aiex.dma_start_task(%to{j})",
            bd("%out", sz.out, yp.locs[t].off, contiguous(h * c * wp(w), 1))
        );
    }
    for j in 0..heads.len() {
        let _ = writeln!(s, "      aiex.dma_await_task(%to{j})");
    }
    s += "      aiex.dma_free_task(%ti)\n";
    for j in 0..heads.len() {
        let _ = writeln!(s, "      aiex.dma_free_task(%to{j})");
    }
    s += "    }\n  }\n";
    // the entry device configures the dataflow device once and runs its sequence (a main device with cores of its
    // own is not loaded by the full-ELF flow)
    let types = [
        memref(sz.input, "i8"),
        memref(sz.params, "i8"),
        memref(sz.out, "i8"),
        memref(sz.scratch, "i8"),
    ];
    let mut chain = g14d_npu::mlir::Chain::new();
    chain.stage("flow", "s0", &s, &["%in", "%prm", "%out", "%scr"], &types);
    let names = ["%in", "%prm", "%out", "%scr"];
    let params: Vec<(&str, String)> = names.iter().zip(types).map(|(n, t)| (*n, t)).collect();
    Ok(chain.module("main", &opt.target, &params))
}

/// The tensor a step reads first.
fn l_in(q: &QYuNet, st: usize) -> usize {
    q.steps[st].inputs[0]
}

/// Compile the kernels and the dataflow module into `dir/design.elf`.
pub fn build(
    q: &QYuNet,
    yp: &YuPlan,
    opt: &FlowOptions,
    dir: &std::path::Path,
    tc: &g14d_npu::toolchain::Toolchain,
) -> Result<std::path::PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("design.mlir"), mlir(q, yp, opt)?).map_err(|e| e.to_string())?;
    let kdir = crate::npu::kernel_dir(dir)?;
    let kdir = &kdir;
    std::thread::scope(|s| {
        let jobs: Vec<_> = yp
            .plan
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                s.spawn(move || {
                    let (src, defs) = l.kernel(i);
                    let mut extra: Vec<String> = defs.split(' ').map(String::from).collect();
                    if let Ok(more) = std::env::var("G14D_NPU_KERNEL_DEFS") {
                        extra.extend(more.split_whitespace().map(String::from));
                    }
                    tc.compile_kernel(
                        &kdir.join(src),
                        &dir.join(format!("{}.o", l.symbol(i))),
                        &extra,
                    )
                })
            })
            .collect();
        jobs.into_iter().try_for_each(|j| j.join().unwrap())
    })?;
    tc.build_full_elf(dir, "design.mlir", "design.elf")
}
