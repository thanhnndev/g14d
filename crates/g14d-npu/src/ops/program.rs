//! Several worker designs ([`super::worker`]) run one after another in one dispatch, in one hardware context.
//!
//! Each design with its own context costs the NPU a context switch per dispatch (DPDFNet2: 1.9 ms of a hop with three
//! designs, 3 ms with the machine loaded) and the CPU a wakeup, two cache syncs and the conversion of every tensor
//! that goes from one design to the next. Here the array is reconfigured between the stages by the control code, and
//! a stage reads its inputs where an earlier stage wrote them in DDR ([`Feed`]).
//!
//! Two host buffers: `io` (every stage's host inputs, then every stage's outputs) and the weights with the states.
use super::worker::{Design, HDR, HostIo, HostLayout, Task};
use std::ops::Range;

/// A run of bytes in the stream of a fed input.
#[derive(Debug, Clone, Copy)]
pub struct Piece {
    /// Output FIFO (stage, fifo) the bytes come from; `None`: this input's own region, filled by the host.
    pub from: Option<(usize, usize)>,
    /// Offset in that FIFO's region: its elements, each header + payload, one after another.
    pub off: usize,
    pub len: usize,
}

/// Where a stage's host input takes its elements (headers and payloads) from: `pieces` in order, the whole list
/// `repeat` times, every offset `step` bytes further on each time.
#[derive(Debug, Clone)]
pub struct Feed {
    pub stage: usize,
    pub fifo: usize,
    pub pieces: Vec<Piece>,
    pub repeat: usize,
    pub step: usize,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub stages: Vec<Design>,
    /// Host inputs not listed here are filled by the host whole.
    pub feeds: Vec<Feed>,
}

/// Byte layout of the two host buffers.
#[derive(Debug, Clone)]
pub struct Layout {
    /// ((stage, fifo), bytes) of every input region the host fills, and of every output.
    pub ins: Vec<((usize, usize), Range<usize>)>,
    pub outs: Vec<((usize, usize), Range<usize>)>,
    pub io_bytes: usize,
    /// Start of each stage's weights and states.
    pub weights: Vec<usize>,
    pub w_bytes: usize,
}

const IO: usize = 0;
const W: usize = 1;

/// aiecc flags of a program: switching stages with explicit register and memory writes takes 0.35 ms per switch less
/// than a PDI load by the firmware (DPDFNet2: 4.9 against 5.95 ms a dispatch). Every variant with
/// `--reconfig-teardown` hung in the second dispatch, and control packets (`--load-pdi-to-ctrl-pkt`) took 5.2 ms.
pub const FLAGS: &[&str] = &["--expand-load-pdis"];

impl Program {
    fn size(&self, (s, f): (usize, usize)) -> usize {
        let f = &self.stages[s].fifos[f];
        f.count * (HDR + f.bytes)
    }

    pub fn layout(&self) -> Layout {
        let lays: Vec<HostLayout> = self.stages.iter().map(Design::host_layout).collect();
        let mut at = 0;
        let mut take = |k: (usize, usize)| {
            at += self.size(k);
            (k, at - self.size(k)..at)
        };
        let own = |k: (usize, usize)| {
            self.feeds
                .iter()
                .find(|f| (f.stage, f.fifo) == k)
                .is_none_or(|f| f.pieces.iter().any(|p| p.from.is_none()))
        };
        let (mut ins, mut outs) = (vec![], vec![]);
        for (s, l) in lays.iter().enumerate() {
            ins.extend(
                l.ins
                    .iter()
                    .map(|i| (s, i.0))
                    .filter(|&k| own(k))
                    .map(&mut take),
            );
        }
        for (s, l) in lays.iter().enumerate() {
            outs.extend(l.outs.iter().map(|o| (s, o.0)).map(&mut take));
        }
        let mut w_bytes = 0;
        let weights = lays
            .iter()
            .map(|l| {
                w_bytes += l.w_bytes;
                w_bytes - l.w_bytes
            })
            .collect();
        Layout {
            ins,
            outs,
            io_bytes: at,
            weights,
            w_bytes,
        }
    }

    pub fn weight_blob(&self) -> Vec<u8> {
        self.stages.iter().flat_map(Design::weight_blob).collect()
    }

    fn host_io(&self, s: usize, lay: &Layout) -> HostIo {
        let d = &self.stages[s];
        let dl = d.host_layout();
        let at = |v: &[((usize, usize), Range<usize>)], k| {
            let r = v.iter().find(|x| x.0 == k).expect("no such host FIFO");
            r.1.clone()
        };
        let mut tasks = vec![];
        for &(f, _) in &dl.ins {
            let k = (s, f);
            let name = format!("f{f}");
            match self.feeds.iter().find(|x| (x.stage, x.fifo) == k) {
                None => tasks.push(Task::one(
                    name,
                    IO,
                    at(&lay.ins, k).start,
                    self.size(k),
                    false,
                )),
                Some(x) => {
                    let n = x.repeat * x.pieces.iter().map(|p| p.len).sum::<usize>();
                    assert_eq!(n, self.size(k), "feed of stage {s} FIFO {f}");
                    let piece = |p: &Piece| {
                        let r = match p.from {
                            Some(o) => {
                                assert!(o.0 < s, "stage {s} reads a stage that has not run");
                                at(&lay.outs, o)
                            }
                            None => at(&lay.ins, k),
                        };
                        assert!(p.off + (x.repeat - 1) * x.step + p.len <= r.len());
                        (IO, r.start + p.off, p.len)
                    };
                    tasks.push(Task {
                        fifo: name,
                        pieces: x.pieces.iter().map(piece).collect(),
                        repeat: x.repeat,
                        step: x.step,
                        out: false,
                    });
                }
            }
        }
        d.weight_tasks(&dl, W, lay.weights[s], &mut tasks);
        for &(f, _) in &dl.outs {
            let r = at(&lay.outs, (s, f));
            tasks.push(Task::one(format!("f{f}"), IO, r.start, r.len(), true));
        }
        d.state_tasks(&dl, W, lay.weights[s], &mut tasks);
        HostIo {
            args: vec![("%io", lay.io_bytes), ("%wts", lay.w_bytes)],
            tasks,
        }
    }

    /// One device per stage, configured and run in turn by the entry `main:run`.
    pub fn mlir(&self) -> String {
        let lay = self.layout();
        let t = [lay.io_bytes, lay.w_bytes].map(|n| crate::mlir::memref(n, "i8"));
        let mut c = crate::mlir::Chain::new();
        for (s, d) in self.stages.iter().enumerate() {
            let name = format!("w{s}");
            let dev = d.stage_device(&name, &self.host_io(s, &lay));
            c.stage(&name, "s", &dev, &["%io", "%wts"], &t);
        }
        let [a, b] = t;
        c.module("main", &self.stages[0].device(), &[("%io", a), ("%wts", b)])
    }

    /// Every stage's kernel objects, once each.
    fn kernels(&self) -> Vec<(String, String, Vec<String>)> {
        let mut v: Vec<(String, String, Vec<String>)> = vec![];
        for k in self.stages.iter().flat_map(Design::kernels) {
            // the same object name is the same code in every stage (`io.cc` gets its sizes at run time)
            if !v.iter().any(|x| x.1 == k.1) {
                v.push(k);
            }
        }
        v
    }

    /// The built full ELF (kernel [`super::worker::ELF_KERNEL`]) under `root/<key>/`, built now with `tc` when it is
    /// missing. All stages must target the same device ([`Design::cap_columns`]).
    pub fn cached_build(
        &self,
        root: &std::path::Path,
        tc: Option<&crate::toolchain::Toolchain>,
    ) -> Result<std::path::PathBuf, String> {
        use super::worker::{ELF_FILE, compile_kernels};
        let mlir = self.mlir();
        let kernels = self.kernels();
        let objects: Vec<super::cache::Object> = kernels
            .iter()
            .cloned()
            .map(|(src, obj, defs)| super::cache::Object { src, obj, defs })
            .collect();
        let key = super::cache::key(&mlir, &objects, super::KERNEL_SOURCES, FLAGS);
        let build = |d: &std::path::Path| {
            let tc = tc.expect("only called with a toolchain");
            compile_kernels(&kernels, d, tc)?;
            std::fs::write(d.join("design.mlir"), &mlir).map_err(|e| e.to_string())?;
            tc.build_full_elf_with(d, "design.mlir", ELF_FILE, FLAGS)
                .map(|_| ())
        };
        let dir = super::cache::get(
            root,
            &key,
            &[ELF_FILE, "design.mlir"],
            tc.is_some().then_some(&build as super::cache::BuildFn),
        )?;
        Ok(dir.join(ELF_FILE))
    }
}

/// A built program open on the NPU.
#[cfg(any(feature = "xdna", feature = "xrt"))]
pub struct Session {
    design: crate::host::Design,
    lay: Layout,
    /// The states (header + payload) in the weight buffer.
    states: Vec<Range<usize>>,
    /// What the host reads after a run.
    read: Vec<(usize, Range<usize>)>,
    /// Parts of the weight buffer to sync before the next run.
    sync: Vec<(usize, Range<usize>)>,
}

#[cfg(any(feature = "xdna", feature = "xrt"))]
impl Session {
    /// `read`: the outputs (stage, fifo) the host wants back.
    pub fn open(
        p: &Program,
        elf: &std::path::Path,
        read: &[(usize, usize)],
    ) -> crate::host::Result<Session> {
        let lay = p.layout();
        let mut design = crate::host::Design::full_elf(elf, super::worker::ELF_KERNEL)?;
        design.add_buffer(lay.io_bytes)?;
        design.add_buffer(lay.w_bytes)?;
        design.buffer_mut(W).copy_from_slice(&p.weight_blob());
        let read = lay
            .outs
            .iter()
            .filter(|o| read.contains(&o.0))
            .map(|o| (IO, o.1.clone()))
            .collect();
        let states = (p.stages.iter().zip(&lay.weights))
            .flat_map(|(d, &base)| {
                let s = d.host_layout().states;
                s.into_iter()
                    .map(move |(_, off, n)| base + off..base + off + HDR + n)
            })
            .collect();
        let sync = vec![(W, 0..lay.w_bytes)];
        Ok(Session {
            design,
            lay,
            states,
            read,
            sync,
        })
    }
    fn at(v: &[((usize, usize), Range<usize>)], k: (usize, usize)) -> Range<usize> {
        let r = v.iter().find(|x| x.0 == k).expect("no such host FIFO");
        r.1.clone()
    }
    /// Region (elements: header + payload) of host input `k` = (stage, fifo), to fill before [`Self::run`].
    pub fn input(&mut self, k: (usize, usize)) -> &mut [u8] {
        let r = Self::at(&self.lay.ins, k);
        &mut self.design.buffer_mut(IO)[r]
    }
    /// Region (elements: header + payload) of output `k`, one of the `read` ones.
    pub fn output(&self, k: (usize, usize)) -> &[u8] {
        let r = Self::at(&self.lay.outs, k);
        &self.design.buffer(IO)[r]
    }
    /// Copy bytes of output `k` to `to` in the region of input `i` (for the next run).
    pub fn carry(&mut self, k: (usize, usize), i: (usize, usize), to: usize) {
        let (r, t) = (Self::at(&self.lay.outs, k), Self::at(&self.lay.ins, i));
        assert!(to + r.len() <= t.len());
        self.design.buffer_mut(IO).copy_within(r, t.start + to);
    }
    /// Zero every state.
    pub fn reset_state(&mut self) {
        for r in &self.states {
            // written, not only synced: a sync of lines the host has not touched leaves what the NPU wrote
            self.design.buffer_mut(W)[r.clone()].fill(0);
            self.sync.push((W, r.clone()));
        }
    }
    pub fn run(&mut self, timeout_ms: u32) -> crate::host::Result<()> {
        let ins = self.lay.ins.last().map_or(0, |i| i.1.end);
        self.sync.push((IO, 0..ins));
        let r = self
            .design
            .dispatch_ranges(&self.sync, &self.read, timeout_ms);
        self.sync.clear();
        r
    }
}

#[cfg(test)]
mod tests {
    use super::super::worker::{End, Fifo};
    use super::*;

    fn stage(ins: &[usize], outs: &[usize]) -> Design {
        let fifo = |&bytes: &usize, from, to| Fifo {
            bytes,
            count: 1,
            from,
            to: vec![to],
        };
        let mut d = Design::default();
        let core = End::Worker(0);
        d.fifos.extend(ins.iter().map(|b| fifo(b, End::Host, core)));
        d.fifos
            .extend(outs.iter().map(|b| fifo(b, core, End::Host)));
        d
    }

    fn piece(from: Option<(usize, usize)>, off: usize, len: usize) -> Piece {
        Piece { from, off, len }
    }

    #[test]
    fn fed_inputs_read_the_earlier_stage() {
        // the second stage: one input out of two parts of the first one's output, one half from the host
        let mut p = Program {
            stages: vec![stage(&[256], &[960]), stage(&[448, 192], &[64])],
            feeds: vec![
                Feed {
                    stage: 1,
                    fifo: 0,
                    pieces: vec![piece(Some((0, 1)), 0, 128), piece(Some((0, 1)), 192, 128)],
                    repeat: 2,
                    step: 512,
                },
                Feed {
                    stage: 1,
                    fifo: 1,
                    pieces: vec![piece(None, 0, 128), piece(Some((0, 1)), 64, 128)],
                    repeat: 1,
                    step: 0,
                },
            ],
        };
        let l = p.layout();
        assert_eq!(l.ins, vec![((0, 0), 0..320), ((1, 1), 320..576)]);
        assert_eq!(l.outs, vec![((0, 1), 576..1600), ((1, 2), 1600..1728)]);
        assert_eq!(l.io_bytes, 1728);
        let io = p.host_io(1, &l);
        assert_eq!(io.tasks[0].pieces, vec![(IO, 576, 128), (IO, 768, 128)]);
        assert_eq!(io.tasks[1].pieces, vec![(IO, 320, 128), (IO, 640, 128)]);
        let t = io.tasks[0].text(&io.args);
        assert!(
            t.contains("offset = 768 len = 128 sizes = [2, 1, 1, 128] strides = [512,"),
            "{t}"
        );
        assert!(
            t.contains("aie.next_bd ^bb1") && t.ends_with("{repeat_count = 1 : i32}"),
            "{t}"
        );
        // reading a stage that has not run yet is refused
        p.feeds[0].pieces[0].from = Some((1, 2));
        assert!(std::panic::catch_unwind(|| p.host_io(1, &l)).is_err());
    }
}
