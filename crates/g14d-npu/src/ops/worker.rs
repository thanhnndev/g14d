//! Workers: one core each, running a fixed sequence of ops per dispatch in its arena, fed by FIFOs (from the host
//! or another worker) and by one weight FIFO streaming all its ops' weights in canonical chunks. Emits the whole
//! design (one `aie.device`, every worker a core, one dispatch per step) as MLIR text, and the kernel objects to
//! build. Nothing persists in core memory between dispatches: the driver time-shares all columns between hardware
//! contexts (npu4 firmware ≥ 6.12, `AIE2_TEMPORAL_ONLY`), so another context's dispatch overwrites it. State that
//! carries from one dispatch to the next (GRU h, …) lives in a worker's state element instead ([`Builder::state`]): read
//! from host memory at the start of a dispatch, written back at the end.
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
    /// A memory tile; FIFOs into it are joined into one FIFO out of it by a [`Design::links`] entry.
    Mem(usize),
}

/// Offset argument referring to byte `off` of the payload of the FIFO element bound to `slot` (see `Item::Bind`).
pub fn bound(slot: usize, off: usize) -> usize {
    assert!(slot < 16 && off < 1 << 20);
    ((slot + 1) << 20) | off
}

/// A FIFO of `bytes` payload (+ the header) from one producer to one or more consumers.
#[derive(Debug, Clone)]
pub struct Fifo {
    pub bytes: usize,
    /// Elements per dispatch (a host input may carry several, e.g. two tensors through one DMA channel).
    pub count: usize,
    pub from: End,
    pub to: Vec<End>,
}

#[derive(Debug, Clone)]
pub enum Item {
    /// Acquire FIFO `fifo`, copy header + payload to the arena at `off`.
    In {
        fifo: usize,
        off: usize,
    },
    /// Write header + arena[off..off + payload) into FIFO `fifo`.
    Out {
        fifo: usize,
        off: usize,
    },
    /// Acquire an element of `fifo` (as consumer, or as producer if `produce`) and bind it to arena slot `slot`, so
    /// ops address it in place through [`bound`]. Pair with `Release`.
    Bind {
        fifo: usize,
        slot: usize,
        produce: bool,
    },
    Release {
        fifo: usize,
        produce: bool,
    },
    /// `begin(arena, args…)`, then `chunks` × `chunk(arena, w, ctx)`.
    Op {
        kernel: Kernel,
        args: Vec<i64>,
        chunks: usize,
        ctx: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Gru,
    Linear,
    /// Element-wise (no weights): add / tanh / relu.
    Ew,
    GruSeq,
    PosLinear,
    Gates,
    LnRes,
    Dw3,
    Skip,
    Head3,
}
impl Kernel {
    fn file(self) -> &'static str {
        match self {
            Kernel::Gru => "gru_bf16.cc",
            Kernel::Linear => "linear_bf16.cc",
            Kernel::Ew => "ew_bf16.cc",
            Kernel::GruSeq => "gru_seq_bf16.cc",
            Kernel::PosLinear => "pos_linear_bf16.cc",
            Kernel::Gates => "gru_gates_bf16.cc",
            Kernel::LnRes => "ln_res_bf16.cc",
            Kernel::Dw3 => "dw3_bf16.cc",
            Kernel::Skip => "skip_bf16.cc",
            Kernel::Head3 => "head3_bf16.cc",
        }
    }
    fn obj(self) -> &'static str {
        match self {
            Kernel::Gru => "gru_bf16.o",
            Kernel::Linear => "linear_bf16.o",
            Kernel::Ew => "ew_bf16.o",
            Kernel::GruSeq => "gru_seq_bf16.o",
            Kernel::PosLinear => "pos_linear_bf16.o",
            Kernel::Gates => "gru_gates_bf16.o",
            Kernel::LnRes => "ln_res_bf16.o",
            Kernel::Dw3 => "dw3_bf16.o",
            Kernel::Skip => "skip_bf16.o",
            Kernel::Head3 => "head3_bf16.o",
        }
    }
    fn sym(self) -> &'static str {
        match self {
            Kernel::Gru => "g14d_gru",
            Kernel::Linear => "g14d_lin",
            Kernel::Ew => "g14d_ew",
            Kernel::GruSeq => "g14d_gseq",
            Kernel::PosLinear => "g14d_posl",
            Kernel::Gates => "g14d_gates",
            Kernel::LnRes => "g14d_lnres",
            Kernel::Dw3 => "g14d_dw3",
            Kernel::Skip => "g14d_skip",
            Kernel::Head3 => "g14d_head3",
        }
    }
    fn n_args(self) -> usize {
        match self {
            Kernel::Gru => 9,
            Kernel::Linear => 8,
            Kernel::Ew => 6,
            Kernel::GruSeq => 10,
            Kernel::PosLinear => 9,
            Kernel::Gates => 7,
            Kernel::LnRes => 5,
            Kernel::Dw3 => 12,
            Kernel::Skip => 4,
            Kernel::Head3 => 8,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Worker {
    pub items: Vec<Item>,
    /// Weight FIFO depth (0 = default 2; 1 saves a chunk buffer of core memory at the cost of overlap).
    pub wdepth: usize,
    /// Arena bytes of this core (0 = the design's `arena`).
    pub arena: usize,
    /// All its ops' weight streams, in item order (bf16 bits).
    pub stream: Vec<u16>,
    /// Bytes of its state element's payload (a multiple of a weight chunk; 0 = none), see [`Builder::state`].
    pub state: usize,
}

/// Bump allocator for a worker's arena (64-byte aligned; bytes 0..64 are the control header).
#[derive(Debug, Clone)]
pub struct Arena(pub usize);
impl Default for Arena {
    fn default() -> Self {
        Arena(2 * HDR)
    }
}
impl Arena {
    pub fn alloc(&mut self, bytes: usize) -> usize {
        let o = self.0;
        self.0 += bytes.div_ceil(64) * 64;
        o
    }
}

/// Element-wise op codes of `Kernel::Ew`.
#[derive(Debug, Clone, Copy)]
pub enum Ew {
    Add = 0,
    Tanh = 1,
    Relu = 2,
    /// Identity (f32 → bf16 through the bf16 output).
    Copy = 5,
}

/// Builds one worker: allocates its arena and appends items. Offsets returned are arena byte offsets.
#[derive(Debug, Default)]
pub struct Builder {
    pub arena: Arena,
    pub w: Worker,
    /// Temporaries shared by the ops of this worker (they run one after another): (offset, bytes).
    scratch: Vec<(usize, usize)>,
    state: usize,
}
/// Arena slot holding the state element.
pub const STATE_SLOT: usize = 15;

impl Builder {
    /// `bytes` of state carried from one dispatch to the next (zero after `Session::reset_state`): a bound offset.
    pub fn state(&mut self, bytes: usize) -> usize {
        let o = self.state;
        self.state += bytes.div_ceil(64) * 64;
        bound(STATE_SLOT, o)
    }
    /// An op context: ops run one after another, so they all share one region (each begin re-initialises it).
    fn ctx(&mut self, bytes: usize) -> usize {
        self.tmp(15, bytes.max(1152))
    }
    /// A temporary region of at least `bytes`, valid until the next op that uses scratch slot `slot`.
    fn tmp(&mut self, slot: usize, bytes: usize) -> usize {
        while self.scratch.len() <= slot {
            self.scratch.push((0, 0));
        }
        if self.scratch[slot].1 < bytes {
            self.scratch[slot] = (self.arena.alloc(bytes), bytes);
        }
        self.scratch[slot].0
    }
    /// Receive FIFO `fifo` of `bytes` payload into a new arena region; returns its offset.
    pub fn input(&mut self, fifo: usize, bytes: usize) -> usize {
        let off = self.arena.alloc(bytes);
        self.w.items.push(Item::In { fifo, off });
        off
    }
    pub fn output(&mut self, fifo: usize, off: usize) {
        self.w.items.push(Item::Out { fifo, off });
    }
    /// Linear on the bf16 input at `x`; returns (f32 output, bf16 output if `bf16_out`).
    pub fn linear(
        &mut self,
        l: &super::linear::Linear,
        x: usize,
        bf16_out: bool,
    ) -> (usize, Option<usize>) {
        // with a bf16 output the f32 accumulator is a temporary
        let ctx = self.ctx(super::linear::Linear::CTX);
        let y = if bf16_out {
            self.tmp(0, 4 * l.n_out())
        } else {
            self.arena.alloc(4 * l.n_out())
        };
        let yb = bf16_out.then(|| self.arena.alloc(2 * l.n_out()));
        self.linear_into(l, x, ctx, y, yb);
        (y, yb)
    }
    /// Linear writing to given regions (e.g. a slice of a larger buffer).
    pub fn linear_into(
        &mut self,
        l: &super::linear::Linear,
        x: usize,
        ctx: usize,
        y: usize,
        yb: Option<usize>,
    ) {
        let s = l.stream(CH);
        self.w.items.push(Item::Op {
            kernel: Kernel::Linear,
            args: l.begin_args(ctx, x, y, yb),
            chunks: s.len() / CH,
            ctx,
        });
        self.w.stream.extend(s);
    }
    /// GRU step on the bf16 input at `x`; returns (f32 state, bf16 copy of the new state if `bf16_out`).
    pub fn gru(
        &mut self,
        g: &super::gru::GruStream,
        x: usize,
        bf16_out: bool,
    ) -> (usize, Option<usize>) {
        let (ctx, hs) = (self.ctx(super::gru::GruStream::CTX), self.state(4 * g.h));
        let (work, z) = (self.tmp(1, g.work_bytes()), self.tmp(2, 2 * (g.n_in + g.h)));
        let hb = bf16_out.then(|| self.arena.alloc(2 * g.h));
        let s = g.stream(CH);
        self.w.items.push(Item::Op {
            kernel: Kernel::Gru,
            args: g.begin_args(ctx, x, hs, hb, work, z),
            chunks: s.len() / CH,
            ctx,
        });
        self.w.stream.extend(s);
        (hs, hb)
    }
    /// Element-wise op on f32 inputs; returns (f32 output, bf16 output) as requested.
    pub fn ew(
        &mut self,
        op: Ew,
        x0: usize,
        x1: Option<usize>,
        n: usize,
        f32_out: bool,
        bf16_out: bool,
    ) -> (Option<usize>, Option<usize>) {
        let y = f32_out.then(|| self.arena.alloc(4 * n));
        let yb = bf16_out.then(|| self.arena.alloc(2 * n));
        let o = |v: Option<usize>| v.map_or(-1, |v| v as i64);
        self.w.items.push(Item::Op {
            kernel: Kernel::Ew,
            args: vec![op as i64, x0 as i64, o(x1), o(y), o(yb), n as i64],
            chunks: 0,
            ctx: 0,
        });
        (y, yb)
    }
    /// One GRU direction over a sequence: x, y may be bound references. Returns nothing (y is the output).
    pub fn gru_seq(&mut self, g: &super::gru_seq::GruSeq, x: usize, y: usize) {
        let ctx = self.ctx(super::gru_seq::GruSeq::CTX);
        let (r, gx, bias) = (
            self.tmp(3, super::gru_seq::GruSeq::R_BYTES),
            self.tmp(4, g.gx_bytes()),
            self.tmp(5, super::gru_seq::GruSeq::BIAS_BYTES),
        );
        let s = g.stream(CH);
        self.w.items.push(Item::Op {
            kernel: Kernel::GruSeq,
            args: g.begin_args(ctx, x, y, r, gx, bias),
            chunks: s.len() / CH,
            ctx,
        });
        self.w.stream.extend(s);
    }
    /// Any op: `begin(ctx, args…)` then its weight stream, chunk by chunk (`args` gets the context offset).
    pub fn op(
        &mut self,
        kernel: Kernel,
        ctx_bytes: usize,
        args: impl FnOnce(usize) -> Vec<i64>,
        stream: Vec<u16>,
    ) {
        let ctx = self.ctx(ctx_bytes);
        assert!(stream.len().is_multiple_of(CH));
        self.w.items.push(Item::Op {
            kernel,
            args: args(ctx),
            chunks: stream.len() / CH,
            ctx,
        });
        self.w.stream.extend(stream);
    }
    /// Position-wise linear into `y` (f32 [w][go]).
    pub fn pos_linear(
        &mut self,
        l: &super::dprnn::PosLinear,
        x0: usize,
        x1: Option<usize>,
        y: usize,
        w: usize,
    ) {
        let ctx = self.ctx(super::dprnn::PosLinear::CTX);
        let s = l.stream(CH);
        self.w.items.push(Item::Op {
            kernel: Kernel::PosLinear,
            args: l.begin_args(ctx, x0, x1, y, w),
            chunks: s.len() / CH,
            ctx,
        });
        self.w.stream.extend(s);
    }
    /// LayerNorm(o) + x → y (bf16 [w][64]).
    pub fn ln_res(&mut self, l: &super::dprnn::LnRes, o: usize, x: usize, y: usize, w: usize) {
        let ctx = self.ctx(super::dprnn::LnRes::CTX);
        let s = l.stream(CH);
        self.w.items.push(Item::Op {
            kernel: Kernel::LnRes,
            args: l.begin_args(ctx, o, x, y, w),
            chunks: s.len() / CH,
            ctx,
        });
        self.w.stream.extend(s);
    }
    /// A batch of per-position GRU cells: state `hs` (bf16 [w][64], persistent), input `x` (bf16 [w][64]); `hn` is a
    /// [w][64] bf16 temporary, `gi`/`gh` f32 [w][48] temporaries. The new state ends up in `hs`.
    #[allow(clippy::too_many_arguments)]
    pub fn gru_batch(
        &mut self,
        g: &super::dprnn::GruBatch,
        x: usize,
        hs: usize,
        hn: usize,
        gi: usize,
        gh: usize,
        w: usize,
    ) {
        self.ew_raw(4, 0, None, hs, 128 * w); // zero the state on reset
        for k in 0..4 {
            let (pi, ph) = g.group(k);
            self.pos_linear(&pi, x, None, gi, w);
            self.pos_linear(&ph, hs, None, gh, w);
            let args = vec![
                gi as i64,
                gh as i64,
                hs as i64,
                hn as i64,
                16 * k as i64,
                w as i64,
                (k == 3) as i64,
            ];
            self.w.items.push(Item::Op {
                kernel: Kernel::Gates,
                args,
                chunks: 0,
                ctx: 0,
            });
        }
    }
    /// Element-wise op with explicit outputs (f32 `y`, bf16 `yb`; either may be absent).
    pub fn ew_to(
        &mut self,
        op: Ew,
        x0: usize,
        x1: Option<usize>,
        y: Option<usize>,
        yb: Option<usize>,
        n: usize,
    ) {
        let o = |v: Option<usize>| v.map_or(-1, |v| v as i64);
        self.w.items.push(Item::Op {
            kernel: Kernel::Ew,
            args: vec![op as i64, x0 as i64, o(x1), o(y), o(yb), n as i64],
            chunks: 0,
            ctx: 0,
        });
    }
    /// Raw element-wise call (ops 3 copy / 4 zero-on-reset take byte counts).
    pub fn ew_raw(&mut self, op: i64, x0: usize, x1: Option<usize>, y: usize, n: usize) {
        let o = |v: Option<usize>| v.map_or(-1, |v| v as i64);
        self.w.items.push(Item::Op {
            kernel: Kernel::Ew,
            args: vec![op, x0 as i64, o(x1), y as i64, -1, n as i64],
            chunks: 0,
            ctx: 0,
        });
    }
    /// The worker (its arena sized to what was allocated) and that size.
    pub fn finish(mut self) -> (Worker, usize) {
        self.w.arena = self.arena.0;
        self.w.state = self.state.div_ceil(2 * CH) * 2 * CH;
        (self.w, self.arena.0)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Design {
    pub fifos: Vec<Fifo>,
    /// Memory-tile joins: the source FIFOs' elements (each header + payload) concatenated into the target FIFO's.
    pub links: Vec<(Vec<usize>, usize)>,
    pub workers: Vec<Worker>,
    /// Arena bytes (the same on every core).
    pub arena: usize,
    pub stack: usize,
    /// Column cap: at most this many of the NPU's columns (`aie.device(npu2_<n>col)`), so another user (face unlock
    /// and the mic share Strix's 8) can be placed beside it; 0 = the whole array. See [`Design::cap_columns`].
    pub max_columns: usize,
}

/// Columns of the XDNA2 array (Strix), and core tiles per column.
pub const COLUMNS: usize = 8;
pub const CORES_PER_COLUMN: usize = 4;

/// Byte layout of the three host buffers: inputs, weights, outputs.
#[derive(Debug, Clone)]
pub struct HostLayout {
    /// (fifo, offset) of each host → array FIFO in the input buffer, and the buffer's size.
    pub ins: Vec<(usize, usize)>,
    pub in_bytes: usize,
    /// (worker, offset, bytes) of each weight stream in the weight buffer.
    pub weights: Vec<(usize, usize, usize)>,
    /// (worker, offset, payload bytes) of each state element (header + payload) in the weight buffer.
    pub states: Vec<(usize, usize, usize)>,
    pub w_bytes: usize,
    pub outs: Vec<(usize, usize)>,
    pub out_bytes: usize,
}

impl Design {
    /// Cap the design at `n` columns (0 or ≥ 8: no cap). Fails when its cores do not fit.
    pub fn cap_columns(&mut self, n: usize) -> Result<(), String> {
        let n = if n >= COLUMNS { 0 } else { n };
        if n > 0 && self.workers.len() > n * CORES_PER_COLUMN {
            return Err(format!(
                "{} cores do not fit in {n} columns ({CORES_PER_COLUMN} cores each)",
                self.workers.len()
            ));
        }
        self.max_columns = n;
        Ok(())
    }

    /// Fewest columns that can hold this design: its cores (4 per column), its memory tiles (1 per column) and its
    /// shim DMA channels (2 host → array and 2 array → host per column: one per host FIFO each way, plus per worker
    /// the weight stream down and the state back up).
    pub fn min_columns(&self) -> usize {
        let n_mem = self
            .fifos
            .iter()
            .flat_map(|f| f.to.iter().chain([&f.from]))
            .filter_map(|e| {
                if let End::Mem(i) = e {
                    Some(i + 1)
                } else {
                    None
                }
            })
            .max()
            .unwrap_or(0);
        let down = self.fifos.iter().filter(|f| f.from == End::Host).count()
            + self
                .workers
                .iter()
                .filter(|w| !w.stream.is_empty() || w.state > 0)
                .count();
        let up = self
            .fifos
            .iter()
            .filter(|f| f.to.contains(&End::Host))
            .count()
            + self.workers.iter().filter(|w| w.state > 0).count();
        [
            self.workers.len().div_ceil(CORES_PER_COLUMN),
            n_mem,
            down.div_ceil(2),
            up.div_ceil(2),
            1,
        ]
        .into_iter()
        .max()
        .unwrap_or(1)
    }

    /// The `aie.device` this design targets.
    pub fn device(&self) -> String {
        match self.max_columns {
            0 => "npu2".into(),
            n => format!("npu2_{n}col"),
        }
    }

    /// One design running `parts` side by side in one dispatch; returns it and each part's first FIFO index (a
    /// part's FIFO `i` is `base + i` in the result). Workers and memory tiles are renumbered the same way.
    pub fn combine(parts: Vec<Design>) -> (Design, Vec<usize>) {
        let (mut fifos, mut links, mut workers, mut bases) = (vec![], vec![], vec![], vec![]);
        let (mut arena, mut stack, mut mem_base) = (0, 0, 0);
        for p in parts {
            let (fb, wb) = (fifos.len(), workers.len());
            let n_mem = p
                .fifos
                .iter()
                .flat_map(|f| f.to.iter().chain([&f.from]))
                .filter_map(|e| {
                    if let End::Mem(i) = e {
                        Some(i + 1)
                    } else {
                        None
                    }
                })
                .max()
                .unwrap_or(0);
            let end = |e: End| match e {
                End::Worker(k) => End::Worker(k + wb),
                End::Mem(i) => End::Mem(i + mem_base),
                h => h,
            };
            for f in &p.fifos {
                fifos.push(Fifo {
                    bytes: f.bytes,
                    count: f.count,
                    from: end(f.from),
                    to: f.to.iter().map(|&e| end(e)).collect(),
                });
            }
            for (srcs, dst) in &p.links {
                links.push((srcs.iter().map(|i| i + fb).collect(), dst + fb));
            }
            for w in &p.workers {
                let mut w = w.clone();
                if w.arena == 0 {
                    w.arena = p.arena;
                }
                for it in w.items.iter_mut() {
                    match it {
                        Item::In { fifo, .. }
                        | Item::Out { fifo, .. }
                        | Item::Bind { fifo, .. }
                        | Item::Release { fifo, .. } => *fifo += fb,
                        Item::Op { .. } => {}
                    }
                }
                workers.push(w);
            }
            arena = arena.max(p.arena);
            stack = stack.max(p.stack);
            mem_base += n_mem;
            bases.push(fb);
        }
        (
            Design {
                fifos,
                links,
                workers,
                arena,
                stack,
                max_columns: 0,
            },
            bases,
        )
    }

    /// Feed host input FIFO `input` from host output FIFO `output` instead (same element size and count): `output`
    /// goes to `input`'s consumers, `input` is removed (FIFOs after it move down by one).
    pub fn connect(&mut self, output: usize, input: usize) {
        let (o, i) = (&self.fifos[output], &self.fifos[input]);
        assert!(
            o.to == [End::Host] && i.from == End::Host && o.bytes == i.bytes && o.count == i.count,
            "connect: {o:?} -> {i:?}"
        );
        self.fifos[output].to = self.fifos[input].to.clone();
        self.fifos.remove(input);
        let re = |f: usize| {
            if f == input {
                if output > input { output - 1 } else { output }
            } else if f > input {
                f - 1
            } else {
                f
            }
        };
        for (srcs, dst) in self.links.iter_mut() {
            srcs.iter_mut().for_each(|f| *f = re(*f));
            *dst = re(*dst);
        }
        for w in self.workers.iter_mut() {
            for it in w.items.iter_mut() {
                match it {
                    Item::In { fifo, .. }
                    | Item::Out { fifo, .. }
                    | Item::Bind { fifo, .. }
                    | Item::Release { fifo, .. } => *fifo = re(*fifo),
                    Item::Op { .. } => {}
                }
            }
        }
    }

    pub fn host_layout(&self) -> HostLayout {
        let (mut ins, mut outs, mut weights, mut states) = (vec![], vec![], vec![], vec![]);
        let (mut ib, mut ob, mut wb) = (0, 0, 0);
        for (i, f) in self.fifos.iter().enumerate() {
            if f.from == End::Host {
                ins.push((i, ib));
                ib += f.count * (HDR + f.bytes);
            }
            if f.to.contains(&End::Host) {
                outs.push((i, ob));
                ob += f.count * (HDR + f.bytes);
            }
        }
        for (k, w) in self.workers.iter().enumerate() {
            if w.state > 0 {
                states.push((k, wb, w.state));
                wb += HDR + w.state;
            }
            if !w.stream.is_empty() {
                weights.push((k, wb, 2 * w.stream.len()));
                wb += 2 * w.stream.len();
            }
        }
        HostLayout {
            ins,
            in_bytes: ib.max(64),
            weights,
            states,
            w_bytes: wb.max(64),
            outs,
            out_bytes: ob.max(64),
        }
    }

    /// The weight buffer's contents.
    pub fn weight_blob(&self) -> Vec<u8> {
        let lay = self.host_layout();
        let mut b = vec![0u8; lay.w_bytes];
        for &(k, off, n) in &lay.weights {
            for (d, v) in b[off..off + n].chunks_mut(2).zip(&self.workers[k].stream) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        b
    }

    /// Kernel objects to compile: (source file, object name, extra defines).
    pub fn kernels(&self) -> Vec<(String, String, Vec<String>)> {
        let mut v: Vec<(String, String, Vec<String>)> = Vec::new();
        for w in &self.workers {
            for it in &w.items {
                if let Item::Op { kernel, .. } = it
                    && !v.iter().any(|(_, o, _)| o == kernel.obj())
                {
                    // G14D_OPS_DEFINES: extra -D flags for the op kernels (e.g. -DPROFILE), for experiments
                    let defs = std::env::var("G14D_OPS_DEFINES")
                        .map(|d| d.split_whitespace().map(String::from).collect())
                        .unwrap_or_default();
                    v.push((kernel.file().into(), kernel.obj().into(), defs));
                }
            }
        }
        for (i, f) in self.fifos.iter().enumerate() {
            v.push((
                "io.cc".into(),
                format!("io_f{i}.o"),
                vec![
                    format!("-DIO_SYM=g14d_io_f{i}"),
                    format!("-DIO_N={}", HDR + f.bytes),
                ],
            ));
        }
        for (k, w) in self.workers.iter().enumerate() {
            if w.state > 0 {
                v.push((
                    "io.cc".into(),
                    format!("io_s{k}.o"),
                    vec![
                        format!("-DIO_SYM=g14d_io_s{k}"),
                        format!("-DIO_N={}", HDR + w.state),
                    ],
                ));
            }
        }
        if self.workers.iter().any(|w| w.state > 0) {
            v.push(("state.cc".into(), "state.o".into(), vec![]));
        }
        v
    }

    pub fn mlir(&self) -> String {
        self.mlir_with(&self.own_io())
    }

    fn mlir_with(&self, io: &HostIo) -> String {
        // kernels take the arena as a fixed nominal type (they get a bare pointer and are told offsets), and each core
        // reinterprets its own arena, of its own size, to that type
        let ar = "memref<64xi8>".to_string();
        let wt = memref(2 * CH, "i8");
        let el = |i: usize| memref(HDR + self.fifos[i].bytes, "i8");
        let mut m = String::new();
        let _ = writeln!(m, "module {{\n  aie.device({}) {{", self.device());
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
        let n_mem = self
            .fifos
            .iter()
            .flat_map(|f| f.to.iter().chain([&f.from]))
            .filter_map(|e| {
                if let End::Mem(i) = e {
                    Some(i + 1)
                } else {
                    None
                }
            })
            .max()
            .unwrap_or(0);
        for i in 0..n_mem {
            let _ = writeln!(m, "    %mem{i} = aie.logical_tile<MemTile>(?, ?)");
        }
        let tile = |e: End, m: &mut String, shim: &mut dyn FnMut(&mut String) -> String| match e {
            End::Host => shim(m),
            End::Worker(k) => format!("%core{k}"),
            End::Mem(i) => format!("%mem{i}"),
        };
        for (i, f) in self.fifos.iter().enumerate() {
            let from = tile(f.from, &mut m, &mut shim);
            let to: Vec<String> = f.to.iter().map(|&e| tile(e, &mut m, &mut shim)).collect();
            let _ = writeln!(
                m,
                "    aie.objectfifo @f{i}({from}, {{{}}}, 1 : i32) : !aie.objectfifo<{}>",
                to.join(", "),
                el(i)
            );
        }
        for (srcs, dst) in &self.links {
            let names: Vec<String> = srcs.iter().map(|i| format!("@f{i}")).collect();
            let mut offs = vec![];
            let mut o = 0;
            for &i in srcs {
                offs.push(o.to_string());
                o += HDR + self.fifos[i].bytes;
            }
            assert_eq!(o, HDR + self.fifos[*dst].bytes, "join size");
            let _ = writeln!(
                m,
                "    aie.objectfifo.link [{}] -> [@f{dst}] ([{}] [])",
                names.join(", "),
                offs.join(", ")
            );
        }
        for (k, w) in self.workers.iter().enumerate() {
            if !w.stream.is_empty() || w.state > 0 {
                // one shim tile per worker: weights (and the state's way in) down, the state back up
                let s = shim(&mut m);
                if w.state > 0 {
                    let _ = writeln!(
                        m,
                        "    aie.objectfifo @s{k}(%core{k}, {{{s}}}, 1 : i32) : !aie.objectfifo<{}>",
                        memref(HDR + w.state, "i8")
                    );
                }
                let depth = if w.wdepth == 0 { 2 } else { w.wdepth };
                let _ = writeln!(
                    m,
                    "    aie.objectfifo @w{k}({s}, {{%core{k}}}, {depth} : i32) : !aie.objectfifo<{wt}>"
                );
            }
            let n = if w.arena == 0 {
                self.arena
            } else {
                w.arena.div_ceil(64) * 64
            };
            let _ = writeln!(
                m,
                "    %arenas{k} = aie.buffer(%core{k}) {{sym_name = \"arena{k}\"}} : {}",
                memref(n, "i8")
            );
        }
        // declarations
        let mut kinds: Vec<Kernel> = vec![];
        for w in &self.workers {
            for it in &w.items {
                if let Item::Op { kernel, .. } = it
                    && !kinds.contains(kernel)
                {
                    kinds.push(*kernel);
                }
            }
        }
        for k in &kinds {
            let ints = vec!["i32"; k.n_args()].join(", ");
            let _ = writeln!(
                m,
                "    func.func private @{}_begin({ar}, {ints}) attributes {{link_with = \"{}\"}}",
                k.sym(),
                k.obj()
            );
            let _ = writeln!(
                m,
                "    func.func private @{}_chunk({ar}, {wt}, i32) attributes {{link_with = \"{}\"}}",
                k.sym(),
                k.obj()
            );
        }
        for (k, w) in self.workers.iter().enumerate() {
            if w.state > 0 {
                let _ = writeln!(
                    m,
                    "    func.func private @g14d_io_s{k}_bind({ar}, {}, i32, i32) attributes {{link_with = \"io_s{k}.o\"}}",
                    memref(HDR + w.state, "i8")
                );
            }
        }
        if self.workers.iter().any(|w| w.state > 0) {
            let _ = writeln!(
                m,
                "    func.func private @g14d_state_in({ar}, {wt}, i32) attributes {{link_with = \"state.o\"}}"
            );
        }
        for i in 0..self.fifos.len() {
            for d in ["in", "out", "bind"] {
                let _ = writeln!(
                    m,
                    "    func.func private @g14d_io_f{i}_{d}({ar}, {}, i32, i32) attributes {{link_with = \"io_f{i}.o\"}}",
                    el(i)
                );
            }
        }
        // cores
        for (k, w) in self.workers.iter().enumerate() {
            let n = if w.arena == 0 {
                self.arena
            } else {
                w.arena.div_ceil(64) * 64
            };
            let _ = writeln!(
                m,
                "    %c{k} = aie.core(%core{k}) {{\n      %i0 = arith.constant 0 : index\n      %i1 = arith.constant 1 : index"
            );
            let _ = writeln!(
                m,
                "      %arena{k} = memref.reinterpret_cast %arenas{k} to offset: [0], sizes: [64], strides: [1] : {} to {ar}",
                memref(n, "i8")
            );
            let _ = writeln!(
                m,
                "      scf.while : () -> () {{\n        %true = arith.constant true\n        scf.condition(%true)\n      }} do {{"
            );
            let mut n = 0;
            let mut cst = |m: &mut String, v: i64| {
                n += 1;
                let _ = writeln!(m, "        %k{n} = arith.constant {v} : i32");
                format!("%k{n}")
            };
            if w.state > 0 {
                // bind the state element (producer side) to its slot, fill it from the head of the weight stream
                let e = memref(HDR + w.state, "i8");
                let (a, b) = (cst(&mut m, STATE_SLOT as i64), cst(&mut m, 2));
                let _ = writeln!(
                    m,
                    "        %sb = aie.objectfifo.acquire @s{k}(Produce, 1) : {e}"
                );
                let _ = writeln!(
                    m,
                    "        func.call @g14d_io_s{k}_bind(%arena{k}, %sb, {a}, {b}) : ({ar}, {e}, i32, i32) -> ()"
                );
                for c in 0..w.state / (2 * CH) {
                    let o = cst(&mut m, (c * 2 * CH) as i64);
                    let _ = writeln!(
                        m,
                        "        %sw{c} = aie.objectfifo.acquire @w{k}(Consume, 1) : {wt}"
                    );
                    let _ = writeln!(
                        m,
                        "        func.call @g14d_state_in(%arena{k}, %sw{c}, {o}) : ({ar}, {wt}, i32) -> ()"
                    );
                    let _ = writeln!(m, "        aie.objectfifo.release @w{k}(Consume, 1)");
                }
            }
            for (j, it) in w.items.iter().enumerate() {
                match it {
                    Item::In { fifo, off } | Item::Out { fifo, off } => {
                        let (d, mode) = if matches!(it, Item::In { .. }) {
                            ("in", "Consume")
                        } else {
                            ("out", "Produce")
                        };
                        let (a, b) = (
                            cst(&mut m, *off as i64),
                            cst(&mut m, self.fifos[*fifo].bytes as i64),
                        );
                        let e = el(*fifo);
                        let _ = writeln!(
                            m,
                            "        %b{j} = aie.objectfifo.acquire @f{fifo}({mode}, 1) : {e}"
                        );
                        let _ = writeln!(
                            m,
                            "        func.call @g14d_io_f{fifo}_{d}(%arena{k}, %b{j}, {a}, {b}) : ({ar}, {e}, i32, i32) -> ()"
                        );
                        let _ = writeln!(m, "        aie.objectfifo.release @f{fifo}({mode}, 1)");
                    }
                    Item::Bind {
                        fifo,
                        slot,
                        produce,
                    } => {
                        let mode = if *produce { "Produce" } else { "Consume" };
                        let (a, b) = (
                            cst(&mut m, *slot as i64),
                            cst(&mut m, if *produce { 2 } else { 1 }),
                        );
                        let e = el(*fifo);
                        let _ = writeln!(
                            m,
                            "        %b{j} = aie.objectfifo.acquire @f{fifo}({mode}, 1) : {e}"
                        );
                        let _ = writeln!(
                            m,
                            "        func.call @g14d_io_f{fifo}_bind(%arena{k}, %b{j}, {a}, {b}) : ({ar}, {e}, i32, i32) -> ()"
                        );
                    }
                    Item::Release { fifo, produce } => {
                        let mode = if *produce { "Produce" } else { "Consume" };
                        let _ = writeln!(m, "        aie.objectfifo.release @f{fifo}({mode}, 1)");
                    }
                    Item::Op {
                        kernel,
                        args,
                        chunks,
                        ctx,
                    } => {
                        let a: Vec<String> = args.iter().map(|&v| cst(&mut m, v)).collect();
                        let ints = vec!["i32"; a.len()].join(", ");
                        let _ = writeln!(
                            m,
                            "        func.call @{}_begin(%arena{k}, {}) : ({ar}, {ints}) -> ()",
                            kernel.sym(),
                            a.join(", ")
                        );
                        if *chunks > 0 {
                            let c = cst(&mut m, *ctx as i64);
                            let _ = writeln!(m, "        %n{j} = arith.constant {chunks} : index");
                            let _ = writeln!(m, "        scf.for %q{j} = %i0 to %n{j} step %i1 {{");
                            let _ = writeln!(
                                m,
                                "          %w{j} = aie.objectfifo.acquire @w{k}(Consume, 1) : {wt}"
                            );
                            let _ = writeln!(
                                m,
                                "          func.call @{}_chunk(%arena{k}, %w{j}, {c}) : ({ar}, {wt}, i32) -> ()",
                                kernel.sym()
                            );
                            let _ = writeln!(
                                m,
                                "          aie.objectfifo.release @w{k}(Consume, 1)\n        }}"
                            );
                        }
                    }
                }
            }
            if w.state > 0 {
                let _ = writeln!(m, "        aie.objectfifo.release @s{k}(Produce, 1)");
            }
            let _ = writeln!(
                m,
                "        scf.yield\n      }}\n      aie.end\n    }} {{stack_size = {} : i32}}",
                self.stack
            );
        }
        // runtime sequence
        let params: Vec<String> = io
            .args
            .iter()
            .map(|(a, n)| format!("{a}: {}", memref(*n, "i8")))
            .collect();
        let _ = writeln!(m, "    aie.runtime_sequence({}) {{", params.join(", "));
        for (i, t) in io.tasks.iter().enumerate() {
            let t = t.text(&io.args);
            let _ = writeln!(
                m,
                "      %t{n} = {t}\n      aiex.dma_start_task(%t{n})",
                n = i + 1
            );
        }
        for (i, t) in io.tasks.iter().enumerate() {
            if t.out {
                let _ = writeln!(m, "      aiex.dma_await_task(%t{})", i + 1);
            }
        }
        for i in 0..io.tasks.len() {
            let _ = writeln!(m, "      aiex.dma_free_task(%t{})", i + 1);
        }
        let _ = writeln!(m, "    }}\n  }}\n}}");
        m
    }

    /// The runtime sequence of a design run on its own: three buffers (inputs, weights, outputs), one transfer per
    /// FIFO.
    fn own_io(&self) -> HostIo {
        let lay = self.host_layout();
        let mut tasks = vec![];
        let size = |f: usize| self.fifos[f].count * (HDR + self.fifos[f].bytes);
        for &(f, off) in &lay.ins {
            tasks.push(Task::one(format!("f{f}"), 0, off, size(f), false));
        }
        self.weight_tasks(&lay, 1, 0, &mut tasks);
        for &(f, off) in &lay.outs {
            tasks.push(Task::one(format!("f{f}"), 2, off, size(f), true));
        }
        self.state_tasks(&lay, 1, 0, &mut tasks);
        HostIo {
            args: vec![
                ("%in", lay.in_bytes),
                ("%wts", lay.w_bytes),
                ("%out", lay.out_bytes),
            ],
            tasks,
        }
    }

    /// Per worker the state payload, then the weights, through its weight FIFO, from `base` on in argument `arg`.
    pub(super) fn weight_tasks(
        &self,
        lay: &HostLayout,
        arg: usize,
        base: usize,
        tasks: &mut Vec<Task>,
    ) {
        for k in 0..self.workers.len() {
            if let Some(&(_, off, n)) = lay.states.iter().find(|s| s.0 == k) {
                tasks.push(Task::one(format!("w{k}"), arg, base + off + HDR, n, false));
            }
            if let Some(&(_, off, n)) = lay.weights.iter().find(|s| s.0 == k) {
                tasks.push(Task::one(format!("w{k}"), arg, base + off, n, false));
            }
        }
    }

    pub(super) fn state_tasks(
        &self,
        lay: &HostLayout,
        arg: usize,
        base: usize,
        tasks: &mut Vec<Task>,
    ) {
        for &(k, off, n) in &lay.states {
            tasks.push(Task::one(format!("s{k}"), arg, base + off, HDR + n, true));
        }
    }

    /// A stable key for what [`Self::build`] produces: [`super::cache::key`] over the MLIR and every kernel source
    /// and its defines (weights are not part of it; they are streamed at run time).
    pub fn build_key(&self) -> String {
        let objects: Vec<super::cache::Object> = self
            .kernels()
            .into_iter()
            .map(|(src, obj, defs)| super::cache::Object { src, obj, defs })
            .collect();
        super::cache::key(&self.mlir(), &objects, super::KERNEL_SOURCES, &[])
    }

    /// The built design under `root/<build key>/`: `design.elf` when it is there; else, with `tc`, built now (the
    /// legacy `final.xclbin` + `insts.bin` of the same key are then removed); else, without `tc`, a legacy xclbin
    /// build of the same key if there is one (made before designs became full ELFs; the MLIR, and so the key, did
    /// not change); else an error saying it is not built.
    pub fn cached_build(
        &self,
        root: &std::path::Path,
        tc: Option<&crate::toolchain::Toolchain>,
    ) -> Result<Built, String> {
        let key = self.build_key();
        let dir = root.join(&key);
        let (elf, xclbin, insts) = (
            dir.join(ELF_FILE),
            dir.join("final.xclbin"),
            dir.join("insts.bin"),
        );
        if elf.is_file() {
            return Ok(Built::Elf(elf));
        }
        if tc.is_none() && xclbin.is_file() && insts.is_file() {
            return Ok(Built::Xclbin { xclbin, insts });
        }
        let build = |d: &std::path::Path| tc.map(|tc| self.build(d, tc).map(|_| ())).unwrap();
        let dir = super::cache::get(
            root,
            &key,
            &[ELF_FILE, "design.mlir", "aie.mlir"],
            tc.is_some().then_some(&build as super::cache::BuildFn),
        )?;
        let _ = std::fs::remove_file(&xclbin);
        let _ = std::fs::remove_file(&insts);
        Ok(Built::Elf(dir.join(ELF_FILE)))
    }

    /// Compile the kernels and the design into `dir` as a full ELF (`design.elf`, kernel [`ELF_KERNEL`], from
    /// [`Self::elf_mlir`] in `design.mlir`; `aie.mlir` is kept too). Needs only aiecc and Peano (no `xclbinutil`).
    pub fn build(
        &self,
        dir: &std::path::Path,
        tc: &crate::toolchain::Toolchain,
    ) -> Result<Built, String> {
        self.compile(dir, tc)?;
        std::fs::write(dir.join("design.mlir"), self.elf_mlir()).map_err(|e| e.to_string())?;
        tc.build_full_elf_with(dir, "design.mlir", ELF_FILE, ELF_FLAGS)
            .map(Built::Elf)
    }

    /// [`Self::mlir`] as the one stage of a [`crate::mlir::Chain`]: the device becomes `@w` with sequence `@s`, run by
    /// an entry device `@main` whose sequence `@run` configures it. A plain device in a full ELF has no PDI load in
    /// its control code (the run never starts, with XRT too); `aiex.configure` puts the load there, as for chains.
    pub fn elf_mlir(&self) -> String {
        let io = self.own_io();
        let mut c = crate::mlir::Chain::new();
        let t: Vec<String> = io.args.iter().map(|(_, n)| memref(*n, "i8")).collect();
        let names: Vec<&str> = io.args.iter().map(|a| a.0).collect();
        c.stage("w", "s", &self.stage_device("w", &io), &names, &t);
        let params: Vec<(&str, String)> = names.into_iter().zip(t).collect();
        c.module("main", &self.device(), &params)
    }

    /// The device of [`Self::mlir_with`] as a stage of a [`crate::mlir::Chain`]: named, with the sequence `@s`.
    pub(super) fn stage_device(&self, name: &str, io: &HostIo) -> String {
        let m = self.mlir_with(io);
        let head = format!("module {{\n  aie.device({}) {{\n", self.device());
        let body = m
            .strip_prefix(&head)
            .and_then(|b| b.trim_end().strip_suffix('}'))
            .expect("worker MLIR shape");
        format!(
            "  aie.device({}) @{name} {{\n{}",
            self.device(),
            body.replacen("aie.runtime_sequence(", "aie.runtime_sequence @s(", 1)
        )
    }

    /// [`Self::build`] as xclbin + instruction stream (the packaging before full ELFs; aiecc needs `xclbinutil`
    /// from XRT for it). Kept for comparisons.
    pub fn build_xclbin(
        &self,
        dir: &std::path::Path,
        tc: &crate::toolchain::Toolchain,
    ) -> Result<Built, String> {
        self.compile(dir, tc)?;
        let (xclbin, insts) = tc.build_xclbin(dir, "aie.mlir")?;
        Ok(Built::Xclbin { xclbin, insts })
    }

    fn compile(
        &self,
        dir: &std::path::Path,
        tc: &crate::toolchain::Toolchain,
    ) -> Result<(), String> {
        compile_kernels(&self.kernels(), dir, tc)?;
        std::fs::write(dir.join("aie.mlir"), self.mlir()).map_err(|e| e.to_string())
    }
}

pub(super) fn compile_kernels(
    kernels: &[(String, String, Vec<String>)],
    dir: &std::path::Path,
    tc: &crate::toolchain::Toolchain,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let src_dir = dir.join("src");
    super::write_kernel_sources(&src_dir).map_err(|e| e.to_string())?;
    for (src, obj, defs) in kernels {
        tc.compile_kernel(&src_dir.join(src), &dir.join(obj), defs)?;
    }
    Ok(())
}

/// The host side of a design's runtime sequence: its buffer arguments and the shim transfers, in order.
pub(super) struct HostIo {
    /// (SSA name, bytes)
    pub(super) args: Vec<(&'static str, usize)>,
    pub(super) tasks: Vec<Task>,
}

/// One shim transfer: the pieces (argument, offset, bytes) one after another, the whole list `repeat` times with every
/// offset `step` bytes further on each time.
pub(super) struct Task {
    pub(super) fifo: String,
    pub(super) pieces: Vec<(usize, usize, usize)>,
    pub(super) repeat: usize,
    pub(super) step: usize,
    pub(super) out: bool,
}

impl Task {
    pub(super) fn one(fifo: String, arg: usize, off: usize, len: usize, out: bool) -> Task {
        Task {
            fifo,
            pieces: vec![(arg, off, len)],
            repeat: 1,
            step: 0,
            out,
        }
    }
    /// A chain of buffer descriptors. The repeats are the descriptors' iteration dimension: each descriptor steps once
    /// per run of the chain (`repeat_count` + 1 runs).
    pub(super) fn text(&self, args: &[(&'static str, usize)]) -> String {
        let mut s = format!("aiex.dma_configure_task_for @{} {{\n", self.fifo);
        for (i, &(a, off, len)) in self.pieces.iter().enumerate() {
            let (name, total) = args[a];
            assert!(off + (self.repeat - 1) * self.step + len <= total);
            let (sizes, mut strides) = contiguous(len, self.repeat);
            strides[0] = self.step;
            if i > 0 {
                let _ = writeln!(s, "      ^bb{i}:");
            }
            let _ = writeln!(s, "        {}", bd(name, total, off, (sizes, strides)));
            if i + 1 < self.pieces.len() {
                let _ = writeln!(s, "        aie.next_bd ^bb{}", i + 1);
            }
        }
        let _ = write!(s, "        aie.end\n      }}");
        let mut at = vec![];
        if self.out {
            at.push("issue_token = true".to_string());
        }
        if self.repeat > 1 {
            at.push(format!("repeat_count = {} : i32", self.repeat - 1));
        }
        if !at.is_empty() {
            let _ = write!(s, " {{{}}}", at.join(", "));
        }
        s
    }
}

/// File name of a built design's full ELF in its cache directory.
pub const ELF_FILE: &str = "design.elf";
/// Kernel of a worker design's full ELF ([`Design::elf_mlir`]).
pub const ELF_KERNEL: &str = "main:run";
/// aiecc flags for a worker design's full ELF.
pub const ELF_FLAGS: &[&str] = &[];

/// A built worker design, as [`Design::cached_build`] / [`Design::build`] give it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Built {
    /// AIE2P full ELF (kernel [`ELF_KERNEL`]): what is built now.
    Elf(std::path::PathBuf),
    /// xclbin + instruction stream (kernel `MLIR_AIE`): legacy caches and comparisons.
    Xclbin {
        xclbin: std::path::PathBuf,
        insts: std::path::PathBuf,
    },
}

/// A built design open on the NPU: weights synced once, then one dispatch per step.
#[cfg(any(feature = "xdna", feature = "xrt"))]
pub struct Session {
    pub design: crate::host::Design,
    pub layout: HostLayout,
    first: bool,
}

#[cfg(any(feature = "xdna", feature = "xrt"))]
impl Session {
    const IN: usize = 0;
    const W: usize = 1;
    const OUT: usize = 2;
    pub fn open(d: &Design, built: &Built) -> crate::host::Result<Session> {
        let layout = d.host_layout();
        let mut design = match built {
            Built::Elf(elf) => crate::host::Design::full_elf(elf, ELF_KERNEL)?,
            Built::Xclbin { xclbin, insts } => {
                crate::host::Design::xclbin_insts(xclbin, insts, "MLIR_AIE")?
            }
        };
        design.add_buffer(layout.in_bytes)?;
        design.add_buffer(layout.w_bytes)?;
        design.add_buffer(layout.out_bytes)?;
        design.buffer_mut(Self::W).copy_from_slice(&d.weight_blob());
        Ok(Session {
            design,
            layout,
            first: true,
        })
    }
    /// Element `k` (header + payload) of host input FIFO `fifo`, to fill before `run`.
    pub fn input(&mut self, fifo: usize, k: usize, d: &Design) -> &mut [u8] {
        let off = self
            .layout
            .ins
            .iter()
            .find(|x| x.0 == fifo)
            .expect("not a host input")
            .1;
        let e = HDR + d.fifos[fifo].bytes;
        &mut self.design.buffer_mut(Self::IN)[off + k * e..off + (k + 1) * e]
    }
    pub fn output(&self, fifo: usize, d: &Design) -> &[u8] {
        self.output_k(fifo, 0, d)
    }
    /// Payload of element `k` of host output FIFO `fifo`.
    pub fn output_k(&self, fifo: usize, k: usize, d: &Design) -> &[u8] {
        let off = self
            .layout
            .outs
            .iter()
            .find(|x| x.0 == fifo)
            .expect("not a host output")
            .1
            + k * (HDR + d.fifos[fifo].bytes);
        &self.design.buffer(Self::OUT)[off + HDR..off + HDR + d.fifos[fifo].bytes]
    }
    /// Zero every worker's state: the next run syncs the weight buffer again.
    pub fn reset_state(&mut self) {
        for &(_, off, n) in &self.layout.states {
            // written, not only synced: a sync of lines the host has not touched leaves what the NPU wrote
            self.design.buffer_mut(Self::W)[off..off + HDR + n].fill(0);
        }
        self.first = true;
    }
    pub fn run(&mut self, timeout_ms: u32) -> crate::host::Result<()> {
        let to = if self.first {
            1 << Self::IN | 1 << Self::W
        } else {
            1 << Self::IN
        };
        self.first = false;
        self.design.dispatch(to, 1 << Self::OUT, timeout_ms)
    }
}
