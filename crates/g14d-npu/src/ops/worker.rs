//! Workers: one core each, running a fixed sequence of ops per dispatch in its arena, fed by FIFOs (from the host
//! or another worker) and by one weight FIFO streaming all its ops' weights in canonical chunks. Emits the whole
//! design (one `aie.device`, every worker a core, one dispatch per step) as MLIR text, and the kernel objects to
//! build. State (GRU h, …) stays in the arenas between dispatches.
use crate::mlir::{bd, contiguous, memref};
use std::fmt::Write;

/// Canonical weight chunk, in bf16 elements (`G14D_CH` in the kernels).
pub const CH: usize = 2048;
/// Bytes of a FIFO element's control header.
pub const HDR: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    Host,
    Worker(usize),
}

/// A FIFO of `bytes` payload (+ the header) from one producer to one or more consumers.
#[derive(Debug, Clone)]
pub struct Fifo {
    pub bytes: usize,
    pub from: End,
    pub to: Vec<End>,
}

#[derive(Debug, Clone)]
pub enum Item {
    /// Acquire FIFO `fifo`, copy header + payload to the arena at `off`.
    In { fifo: usize, off: usize },
    /// Write header + arena[off..off + payload) into FIFO `fifo`.
    Out { fifo: usize, off: usize },
    /// `begin(arena, args…)`, then `chunks` × `chunk(arena, w, ctx)`.
    Op { kernel: Kernel, args: Vec<i64>, chunks: usize, ctx: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Gru,
    Linear,
}
impl Kernel {
    fn file(self) -> &'static str {
        match self {
            Kernel::Gru => "gru_bf16.cc",
            Kernel::Linear => "linear_bf16.cc",
        }
    }
    fn obj(self) -> &'static str {
        match self {
            Kernel::Gru => "gru_bf16.o",
            Kernel::Linear => "linear_bf16.o",
        }
    }
    fn sym(self) -> &'static str {
        match self {
            Kernel::Gru => "g14d_gru",
            Kernel::Linear => "g14d_lin",
        }
    }
    fn n_args(self) -> usize {
        match self {
            Kernel::Gru => 9,
            Kernel::Linear => 8,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Worker {
    pub items: Vec<Item>,
    /// All its ops' weight streams, in item order (bf16 bits).
    pub stream: Vec<u16>,
}

/// Bump allocator for a worker's arena (64-byte aligned; bytes 0..64 are the control header).
#[derive(Debug, Clone)]
pub struct Arena(pub usize);
impl Default for Arena {
    fn default() -> Self {
        Arena(HDR)
    }
}
impl Arena {
    pub fn alloc(&mut self, bytes: usize) -> usize {
        let o = self.0;
        self.0 += bytes.div_ceil(64) * 64;
        o
    }
}

#[derive(Debug, Clone, Default)]
pub struct Design {
    pub fifos: Vec<Fifo>,
    pub workers: Vec<Worker>,
    /// Arena bytes (the same on every core).
    pub arena: usize,
    pub stack: usize,
}

/// Byte layout of the three host buffers: inputs, weights, outputs.
#[derive(Debug, Clone)]
pub struct HostLayout {
    /// (fifo, offset) of each host → array FIFO in the input buffer, and the buffer's size.
    pub ins: Vec<(usize, usize)>,
    pub in_bytes: usize,
    /// (worker, offset, bytes) of each weight stream in the weight buffer.
    pub weights: Vec<(usize, usize, usize)>,
    pub w_bytes: usize,
    pub outs: Vec<(usize, usize)>,
    pub out_bytes: usize,
}

impl Design {
    pub fn host_layout(&self) -> HostLayout {
        let (mut ins, mut outs, mut weights) = (vec![], vec![], vec![]);
        let (mut ib, mut ob, mut wb) = (0, 0, 0);
        for (i, f) in self.fifos.iter().enumerate() {
            if f.from == End::Host {
                ins.push((i, ib));
                ib += HDR + f.bytes;
            }
            if f.to.contains(&End::Host) {
                outs.push((i, ob));
                ob += HDR + f.bytes;
            }
        }
        for (k, w) in self.workers.iter().enumerate() {
            if !w.stream.is_empty() {
                weights.push((k, wb, 2 * w.stream.len()));
                wb += 2 * w.stream.len();
            }
        }
        HostLayout { ins, in_bytes: ib.max(64), weights, w_bytes: wb.max(64), outs, out_bytes: ob.max(64) }
    }

    /// The weight buffer's contents.
    pub fn weight_blob(&self) -> Vec<u8> {
        let mut b: Vec<u8> = self.workers.iter().flat_map(|w| w.stream.iter().flat_map(|v| v.to_le_bytes())).collect();
        b.resize(self.host_layout().w_bytes, 0);
        b
    }

    /// Kernel objects to compile: (source file, object name, extra defines).
    pub fn kernels(&self) -> Vec<(String, String, Vec<String>)> {
        let mut v: Vec<(String, String, Vec<String>)> = Vec::new();
        for w in &self.workers {
            for it in &w.items {
                if let Item::Op { kernel, .. } = it {
                    if !v.iter().any(|(_, o, _)| o == kernel.obj()) {
                        v.push((kernel.file().into(), kernel.obj().into(), vec![]));
                    }
                }
            }
        }
        for (i, f) in self.fifos.iter().enumerate() {
            v.push(("io.cc".into(), format!("io_f{i}.o"), vec![format!("-DIO_SYM=g14d_io_f{i}"), format!("-DIO_N={}", HDR + f.bytes)]));
        }
        v
    }

    pub fn mlir(&self) -> String {
        let ar = memref(self.arena, "i8");
        let wt = memref(2 * CH, "i8");
        let el = |i: usize| memref(HDR + self.fifos[i].bytes, "i8");
        let lay = self.host_layout();
        let mut m = String::new();
        let _ = writeln!(m, "module {{\n  aie.device(npu2) {{");
        for k in 0..self.workers.len() {
            let _ = writeln!(m, "    %core{k} = aie.logical_tile<CoreTile>(?, ?)");
        }
        let mut shims = 0;
        let mut shim = |m: &mut String| {
            let s = format!("%shim{shims}");
            let _ = writeln!(m, "    {s} = aie.logical_tile<ShimNOCTile>(?, ?)");
            shims += 1;
            s
        };
        let tile = |e: End, m: &mut String, shim: &mut dyn FnMut(&mut String) -> String| match e {
            End::Host => shim(m),
            End::Worker(k) => format!("%core{k}"),
        };
        for (i, f) in self.fifos.iter().enumerate() {
            let from = tile(f.from, &mut m, &mut shim);
            let to: Vec<String> = f.to.iter().map(|&e| tile(e, &mut m, &mut shim)).collect();
            let _ = writeln!(m, "    aie.objectfifo @f{i}({from}, {{{}}}, 1 : i32) : !aie.objectfifo<{}>", to.join(", "), el(i));
        }
        for (k, w) in self.workers.iter().enumerate() {
            if !w.stream.is_empty() {
                let s = shim(&mut m);
                let _ = writeln!(m, "    aie.objectfifo @w{k}({s}, {{%core{k}}}, 2 : i32) : !aie.objectfifo<{wt}>");
            }
            let _ = writeln!(m, "    %arena{k} = aie.buffer(%core{k}) {{sym_name = \"arena{k}\"}} : {ar}");
        }
        // declarations
        let mut kinds: Vec<Kernel> = vec![];
        for w in &self.workers {
            for it in &w.items {
                if let Item::Op { kernel, .. } = it {
                    if !kinds.contains(kernel) {
                        kinds.push(*kernel);
                    }
                }
            }
        }
        for k in &kinds {
            let ints = vec!["i32"; k.n_args()].join(", ");
            let _ = writeln!(m, "    func.func private @{}_begin({ar}, {ints}) attributes {{link_with = \"{}\"}}", k.sym(), k.obj());
            let _ = writeln!(m, "    func.func private @{}_chunk({ar}, {wt}, i32) attributes {{link_with = \"{}\"}}", k.sym(), k.obj());
        }
        for i in 0..self.fifos.len() {
            for d in ["in", "out"] {
                let _ = writeln!(m, "    func.func private @g14d_io_f{i}_{d}({ar}, {}, i32, i32) attributes {{link_with = \"io_f{i}.o\"}}", el(i));
            }
        }
        // cores
        for (k, w) in self.workers.iter().enumerate() {
            let _ = writeln!(m, "    %c{k} = aie.core(%core{k}) {{\n      %i0 = arith.constant 0 : index\n      %i1 = arith.constant 1 : index");
            let _ = writeln!(m, "      scf.while : () -> () {{\n        %true = arith.constant true\n        scf.condition(%true)\n      }} do {{");
            let mut n = 0;
            let mut cst = |m: &mut String, v: i64| {
                n += 1;
                let _ = writeln!(m, "        %k{n} = arith.constant {v} : i32");
                format!("%k{n}")
            };
            for (j, it) in w.items.iter().enumerate() {
                match it {
                    Item::In { fifo, off } | Item::Out { fifo, off } => {
                        let (d, mode) = if matches!(it, Item::In { .. }) { ("in", "Consume") } else { ("out", "Produce") };
                        let (a, b) = (cst(&mut m, *off as i64), cst(&mut m, self.fifos[*fifo].bytes as i64));
                        let e = el(*fifo);
                        let _ = writeln!(m, "        %b{j} = aie.objectfifo.acquire @f{fifo}({mode}, 1) : {e}");
                        let _ = writeln!(m, "        func.call @g14d_io_f{fifo}_{d}(%arena{k}, %b{j}, {a}, {b}) : ({ar}, {e}, i32, i32) -> ()");
                        let _ = writeln!(m, "        aie.objectfifo.release @f{fifo}({mode}, 1)");
                    }
                    Item::Op { kernel, args, chunks, ctx } => {
                        let a: Vec<String> = args.iter().map(|&v| cst(&mut m, v)).collect();
                        let ints = vec!["i32"; a.len()].join(", ");
                        let _ = writeln!(m, "        func.call @{}_begin(%arena{k}, {}) : ({ar}, {ints}) -> ()", kernel.sym(), a.join(", "));
                        if *chunks > 0 {
                            let c = cst(&mut m, *ctx as i64);
                            let _ = writeln!(m, "        %n{j} = arith.constant {chunks} : index");
                            let _ = writeln!(m, "        scf.for %q{j} = %i0 to %n{j} step %i1 {{");
                            let _ = writeln!(m, "          %w{j} = aie.objectfifo.acquire @w{k}(Consume, 1) : {wt}");
                            let _ = writeln!(m, "          func.call @{}_chunk(%arena{k}, %w{j}, {c}) : ({ar}, {wt}, i32) -> ()", kernel.sym());
                            let _ = writeln!(m, "          aie.objectfifo.release @w{k}(Consume, 1)\n        }}");
                        }
                    }
                }
            }
            let _ = writeln!(m, "        scf.yield\n      }}\n      aie.end\n    }} {{stack_size = {} : i32}}", self.stack);
        }
        // runtime sequence
        let (ti, tw, to) = (lay.in_bytes, lay.w_bytes, lay.out_bytes);
        let _ = writeln!(m, "    aie.runtime_sequence(%in: {}, %wts: {}, %out: {}) {{", memref(ti, "i8"), memref(tw, "i8"), memref(to, "i8"));
        let mut tasks = vec![];
        let mut t = 0;
        let mut task = |m: &mut String, fifo: String, b: String, token: bool| {
            t += 1;
            let tok = if token { " {issue_token = true}" } else { "" };
            let _ = writeln!(m, "      %t{t} = aiex.dma_configure_task_for @{fifo} {{\n        {b}\n        aie.end\n      }}{tok}\n      aiex.dma_start_task(%t{t})");
            t
        };
        for &(f, off) in &lay.ins {
            let n = HDR + self.fifos[f].bytes;
            tasks.push((task(&mut m, format!("f{f}"), bd("%in", ti, off, contiguous(n, 1)), false), false));
        }
        for &(k, off, n) in &lay.weights {
            tasks.push((task(&mut m, format!("w{k}"), bd("%wts", tw, off, contiguous(n, 1)), false), false));
        }
        for &(f, off) in &lay.outs {
            let n = HDR + self.fifos[f].bytes;
            tasks.push((task(&mut m, format!("f{f}"), bd("%out", to, off, contiguous(n, 1)), true), true));
        }
        for &(id, out) in &tasks {
            if out {
                let _ = writeln!(m, "      aiex.dma_await_task(%t{id})");
            }
        }
        for &(id, _) in &tasks {
            let _ = writeln!(m, "      aiex.dma_free_task(%t{id})");
        }
        let _ = writeln!(m, "    }}\n  }}\n}}");
        m
    }

    /// Compile the kernels and the design into `dir` (xclbin + instruction stream).
    pub fn build(&self, dir: &std::path::Path, tc: &crate::toolchain::Toolchain) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        for (src, obj, defs) in self.kernels() {
            tc.compile_kernel(&super::kernel_dir().join(src), &dir.join(obj), &defs)?;
        }
        std::fs::write(dir.join("aie.mlir"), self.mlir()).map_err(|e| e.to_string())?;
        tc.build_xclbin(dir, "aie.mlir")
    }
}

/// A built design open on the NPU: weights synced once, then one dispatch per step.
#[cfg(feature = "xrt")]
pub struct Session {
    pub design: crate::xrt::Design,
    pub layout: HostLayout,
    first: bool,
}

#[cfg(feature = "xrt")]
impl Session {
    const IN: usize = 0;
    const W: usize = 1;
    const OUT: usize = 2;
    pub fn open(d: &Design, xclbin: &std::path::Path, insts: &std::path::Path) -> crate::xrt::Result<Session> {
        let layout = d.host_layout();
        let mut design = crate::xrt::Design::xclbin_insts(xclbin, insts, "MLIR_AIE")?;
        design.add_buffer(layout.in_bytes)?;
        design.add_buffer(layout.w_bytes)?;
        design.add_buffer(layout.out_bytes)?;
        design.buffer_mut(Self::W).copy_from_slice(&d.weight_blob());
        Ok(Session { design, layout, first: true })
    }
    /// Payload of host input FIFO `fifo` (after its header), to fill before `run`.
    pub fn input(&mut self, fifo: usize, d: &Design) -> &mut [u8] {
        let off = self.layout.ins.iter().find(|x| x.0 == fifo).expect("not a host input").1;
        &mut self.design.buffer_mut(Self::IN)[off..off + HDR + d.fifos[fifo].bytes]
    }
    pub fn output(&self, fifo: usize, d: &Design) -> &[u8] {
        let off = self.layout.outs.iter().find(|x| x.0 == fifo).expect("not a host output").1;
        &self.design.buffer(Self::OUT)[off + HDR..off + HDR + d.fifos[fifo].bytes]
    }
    pub fn run(&mut self, timeout_ms: u32) -> crate::xrt::Result<()> {
        let to = if self.first { 1 << Self::IN | 1 << Self::W } else { 1 << Self::IN };
        self.first = false;
        self.design.dispatch(to, 1 << Self::OUT, timeout_ms)
    }
}
