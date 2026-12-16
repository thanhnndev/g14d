//! Person segmentation with its body on the NPU, and the thread that runs it beside the video.

use crate::ends::Ends;
use crate::segment::{Model, SIZE};
use g14d_npu::host::Design;
use g14d_npu::ops::cnn::{self, Plan, Shape};
use g14d_npu::toolchain::Toolchain;
use std::path::Path;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::time::{Duration, Instant};

/// A dispatch takes 2.5 ms; one that takes this long will not end.
const DISPATCH_TIMEOUT_MS: u32 = 500;

/// The network's plan and what the CPU needs of it. Building the NPU design needs no NPU.
pub struct Prepared {
    ends: Ends,
    plan: Plan,
    shapes: (Shape, Shape),
    scales: (f32, f32),
}

impl Prepared {
    pub fn new(model: &Path) -> Result<Prepared, String> {
        let onnx = std::fs::read(model).map_err(|e| format!("{}: {e}", model.display()))?;
        let m = Model::load(&onnx)?;
        let q = m.quantised()?;
        Ok(Prepared {
            ends: Ends::new(&m.graph, SIZE)?,
            plan: cnn::plan(&q.shapes, &q.steps, 4)?,
            shapes: (q.shapes[0], *q.shapes.last().unwrap()),
            scales: (q.scales[0][0], q.scales.last().unwrap()[0]),
        })
    }

    /// The design in the cache `root`, built there first when `tc` is given.
    pub fn design(
        &self,
        root: &Path,
        tc: Option<&Toolchain>,
    ) -> Result<std::path::PathBuf, String> {
        self.plan.build(0..self.plan.stages(), &[], root, tc)
    }
}

pub struct Segmenter {
    p: Prepared,
    design: Design,
    half: Vec<f32>,
    /// Time of the last dispatch.
    pub npu: Duration,
}

impl Segmenter {
    pub fn open(model: &Path, root: &Path) -> Result<Segmenter, String> {
        let p = Prepared::new(model)?;
        let elf = p.design(root, None)?;
        let mut d = Design::full_elf(&elf, "main:run").map_err(|e| e.to_string())?;
        for n in p.plan.sizes {
            d.add_buffer(n).map_err(|e| e.to_string())?;
        }
        d.buffer_mut(cnn::PRM)[..p.plan.params.len()].copy_from_slice(&p.plan.params);
        let mut s = Segmenter {
            half: vec![0.0; 2 * SIZE.0 * SIZE.1 / 4],
            p,
            design: d,
            npu: Duration::ZERO,
        };
        // The first dispatch loads the parameters and is slow.
        s.dispatch(0b1111)?;
        Ok(s)
    }

    fn dispatch(&mut self, to_device: u64) -> Result<(), String> {
        let t = Instant::now();
        self.design
            .dispatch(to_device, 1 << cnn::OUT, DISPATCH_TIMEOUT_MS)
            .map_err(|e| e.to_string())?;
        self.npu = t.elapsed();
        Ok(())
    }

    /// Planar RGB 0..1 at [`SIZE`] → the person mask, 0..255.
    pub fn run(&mut self, rgb: &[f32]) -> Result<Vec<u8>, String> {
        let x = self.p.ends.front(rgb);
        // Planes [c][y][x] → the NPU's rows along the picture's height: [x][c/8][y][8].
        let (c, long, short) = self.p.shapes.0;
        let k = 1.0 / self.p.scales.0;
        let buf = self.design.buffer_mut(cnn::IN);
        for (ch, plane) in x.chunks(long * short).enumerate() {
            for (y, row) in plane.chunks(long).enumerate() {
                let at = (ch / 8 * short + y) * 8 + ch % 8;
                for (o, v) in buf[at..].iter_mut().step_by(c * short).zip(row) {
                    *o = (v * k + 0.5) as i8 as u8;
                }
            }
        }
        self.dispatch(1)?;
        // Out: [x][1][y][8], channel = plane · 4 + phase along the picture's width · 2 + phase along its height.
        let k = self.p.scales.1;
        let w = 2 * long;
        let (_, rows, cols) = self.p.shapes.1;
        for (x, row) in self
            .design
            .buffer(cnn::OUT)
            .chunks(cols * 8)
            .take(rows)
            .enumerate()
        {
            for (y, v) in row.chunks(8).enumerate() {
                for (ch, v) in v.iter().enumerate() {
                    let at = ((ch / 4 * 2 * short) + 2 * y + ch % 2) * w + 2 * x + ch / 2 % 2;
                    self.half[at] = *v as i8 as f32 * k;
                }
            }
        }
        Ok(self.p.ends.back(&self.half, rgb))
    }
}

pub struct Mask {
    pub mask: Vec<u8>,
    pub npu: Duration,
    /// The picture it was made from.
    pub rgb: Vec<f32>,
}

/// The segmenter on its own thread, at most one image at a time. Dropping it closes the NPU.
pub struct Worker {
    jobs: Option<SyncSender<Vec<f32>>>,
    masks: Receiver<Result<Mask, String>>,
    thread: Option<std::thread::JoinHandle<()>>,
    busy: bool,
}

impl Worker {
    pub fn start(model: &Path, root: &Path) -> Result<Worker, String> {
        let (jobs, jobs_in) = sync_channel::<Vec<f32>>(1);
        let (out, masks) = sync_channel(2);
        let (model, root) = (model.to_owned(), root.to_owned());
        let thread = std::thread::Builder::new()
            .name("segment".into())
            .spawn(move || {
                let mut s = match Segmenter::open(&model, &root) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = out.send(Err(e));
                        return;
                    }
                };
                crate::sched::realtime(true);
                for rgb in jobs_in {
                    let r = s.run(&rgb).map(|mask| Mask {
                        mask,
                        npu: s.npu,
                        rgb,
                    });
                    let failed = r.is_err();
                    if out.send(r).is_err() || failed {
                        return;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Worker {
            jobs: Some(jobs),
            masks,
            thread: Some(thread),
            busy: false,
        })
    }

    /// Hand over an image unless the previous one is still being worked on.
    pub fn submit(&mut self, rgb: Vec<f32>) -> bool {
        if self.busy {
            return false;
        }
        self.busy = self.jobs.as_ref().is_some_and(|j| j.try_send(rgb).is_ok());
        self.busy
    }

    pub fn busy(&self) -> bool {
        self.busy
    }

    /// The mask, if it is ready within `wait`. An error means the worker has ended.
    pub fn mask(&mut self, wait: Duration) -> Result<Option<Mask>, String> {
        match self.masks.recv_timeout(wait) {
            Ok(r) => {
                self.busy = false;
                r.map(Some)
            }
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err("the segmentation thread ended".into()),
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.jobs.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
