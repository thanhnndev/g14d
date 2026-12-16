//! Real-time wrapper: the audio thread only copies samples and moves whole hops through two lock-free rings; DPDFNet2
//! runs on its own worker thread (on the NPU, or on the CPU as the fallback).
//!
//! Timing. Hop k is handed to the worker in the callback that completes it; its output is played `extra` samples
//! later than the model alone would (`extra` = one hop + max(callback size, one hop) + [`SLACK`]), so the worker always
//! has at least one callback period plus `SLACK`, and at least two hops, to deliver it. A hop that is not back in
//! time is replaced by the input, delayed to line up exactly and turned down as much as the model turned down the hops
//! before it (see [`LateGain`]; counted in [`Status::late_hops`]). While disabled, starting or after an error, the
//! output is the delayed input as it is: the node keeps one fixed latency, so switching never jumps in time.
#[cfg(feature = "npu")]
use crate::dpdf;
use crate::dpdf::{Dpdfnet, FRAME as HOP, LATENCY};
use std::cell::UnsafeCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

/// Hops the rings hold (far more than the worker ever lags by when it keeps up).
const RING: usize = 32;

/// Which engine to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Engine {
    /// The NPU when it can be used, else the CPU.
    Auto = 0,
    Npu = 1,
    Cpu = 2,
}

impl Engine {
    pub fn id(self) -> &'static str {
        match self {
            Engine::Auto => "auto",
            Engine::Npu => "npu-dpdfnet2",
            Engine::Cpu => "cpu-dpdfnet2",
        }
    }
    pub fn from_id(s: &str) -> Option<Engine> {
        [Engine::Auto, Engine::Npu, Engine::Cpu]
            .into_iter()
            .find(|e| e.id() == s)
    }
    fn from_u8(v: u8) -> Engine {
        match v {
            1 => Engine::Npu,
            2 => Engine::Cpu,
            _ => Engine::Auto,
        }
    }
}

/// What is running now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Active {
    /// Disabled, or not started yet: delayed input.
    Off = 0,
    Npu = 1,
    Cpu = 2,
    /// The model could not be loaded: delayed input (see [`Status::error`]).
    Failed = 3,
}

impl Active {
    pub fn id(self) -> &'static str {
        match self {
            Active::Off => "off",
            Active::Npu => "npu-dpdfnet2",
            Active::Cpu => "cpu-dpdfnet2",
            Active::Failed => "failed",
        }
    }
}

pub struct Config {
    /// `dpdfnet2_48khz_hr.onnx`.
    pub model: PathBuf,
    /// Built NPU designs (see [`dpdf::Builds`]); only prebuilt ones are used.
    pub npu_cache: PathBuf,
    pub engine: Engine,
    pub enabled: bool,
    /// Wet/dry mix, 0–1.
    pub strength: f32,
}

impl Config {
    /// `$G14D_MIC_MODEL`, else `$XDG_DATA_HOME/g14d/models/dpdfnet2_48khz_hr.onnx`; `$G14D_NPU_CACHE`, else
    /// `$XDG_DATA_HOME/g14d/npu/designs`.
    pub fn default_paths() -> (PathBuf, PathBuf) {
        let data = std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
            .unwrap_or_else(|| PathBuf::from("/nonexistent"))
            .join("g14d");
        let model = std::env::var_os("G14D_MIC_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| data.join("models/dpdfnet2_48khz_hr.onnx"));
        let cache = std::env::var_os("G14D_NPU_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| data.join("npu/designs"));
        (model, cache)
    }
}

/// Settings and status shared between the audio thread, the worker and the control side.
pub struct Status {
    enabled: AtomicBool,
    engine: AtomicU8,
    strength: AtomicU32,
    active: AtomicU8,
    late: AtomicU64,
    opens: AtomicU64,
    npu_ok: AtomicBool,
    generation: AtomicU64,
    error: Mutex<String>,
    /// The worker, woken by the setters (it parks with no timeout while disabled, asleep or failed).
    worker: OnceLock<Thread>,
}

impl Status {
    pub fn set_enabled(&self, v: bool) {
        self.enabled.store(v, Ordering::Relaxed);
        self.wake();
    }
    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }
    /// Takes effect on the worker's next hop (the model restarts from its initial state).
    pub fn set_engine(&self, e: Engine) {
        if self.engine.swap(e as u8, Ordering::Relaxed) != e as u8 {
            self.generation.fetch_add(1, Ordering::Relaxed);
            self.wake();
        }
    }
    pub fn engine(&self) -> Engine {
        Engine::from_u8(self.engine.load(Ordering::Relaxed))
    }
    pub fn set_strength(&self, v: f32) {
        self.strength
            .store(v.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }
    pub fn strength(&self) -> f32 {
        f32::from_bits(self.strength.load(Ordering::Relaxed))
    }
    pub fn active(&self) -> Active {
        match self.active.load(Ordering::Relaxed) {
            1 => Active::Npu,
            2 => Active::Cpu,
            3 => Active::Failed,
            _ => Active::Off,
        }
    }
    /// Hops that came back too late and were replaced by the input.
    pub fn late_hops(&self) -> u64 {
        self.late.load(Ordering::Relaxed)
    }
    /// How many times the worker has opened the engine (model load + NPU open): at start, after each engine switch
    /// or enable, and after each sleep. A failed open is not retried until a setting changes.
    pub fn open_attempts(&self) -> u64 {
        self.opens.load(Ordering::Relaxed)
    }
    /// The NPU designs opened (last time it was tried).
    pub fn npu_available(&self) -> bool {
        self.npu_ok.load(Ordering::Relaxed)
    }
    /// The last error (model load, NPU open or dispatch), empty when none.
    pub fn error(&self) -> String {
        self.error.lock().map(|e| e.clone()).unwrap_or_default()
    }
    fn wake(&self) {
        if let Some(t) = self.worker.get() {
            t.unpark();
        }
    }
    fn set_error(&self, e: &str) {
        if let Ok(mut s) = self.error.lock() {
            if !e.is_empty() && *s != e {
                eprintln!("g14d-denoise: {e}");
            }
            *s = e.to_string();
        }
    }
}

/// Single-producer single-consumer ring of hops, each tagged with its sequence number.
struct Ring {
    slots: Box<[UnsafeCell<(u64, [f32; HOP])>]>,
    head: AtomicUsize, // next to write (producer)
    tail: AtomicUsize, // next to read (consumer)
}

// SAFETY: one producer writes a slot only while it is free (head - tail < RING) and publishes it with a release
// store of `head`; one consumer reads it only after an acquire load of `head` and frees it with a release store of
// `tail`. No slot is ever accessed by both sides at once.
unsafe impl Sync for Ring {}

impl Ring {
    fn new() -> Ring {
        Ring {
            slots: (0..RING)
                .map(|_| UnsafeCell::new((0, [0.0; HOP])))
                .collect(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }
    /// Producer side. False when full.
    fn push(&self, seq: u64, v: &[f32]) -> bool {
        let (h, t) = (
            self.head.load(Ordering::Relaxed),
            self.tail.load(Ordering::Acquire),
        );
        if h.wrapping_sub(t) >= RING {
            return false;
        }
        // SAFETY: see `unsafe impl Sync`.
        let slot = unsafe { &mut *self.slots[h % RING].get() };
        slot.0 = seq;
        slot.1.copy_from_slice(&v[..HOP]);
        self.head.store(h.wrapping_add(1), Ordering::Release);
        true
    }
    /// Consumer side: the oldest entry's sequence number, without taking it.
    fn peek(&self) -> Option<u64> {
        let (t, h) = (
            self.tail.load(Ordering::Relaxed),
            self.head.load(Ordering::Acquire),
        );
        if t == h {
            return None;
        }
        // SAFETY: see `unsafe impl Sync`.
        Some(unsafe { (*self.slots[t % RING].get()).0 })
    }
    /// Consumer side: take the oldest entry into `out`.
    fn pop(&self, out: &mut [f32]) -> Option<u64> {
        let (t, h) = (
            self.tail.load(Ordering::Relaxed),
            self.head.load(Ordering::Acquire),
        );
        if t == h {
            return None;
        }
        // SAFETY: see `unsafe impl Sync`.
        let slot = unsafe { &*self.slots[t % RING].get() };
        out[..HOP].copy_from_slice(&slot.1);
        let seq = slot.0;
        self.tail.store(t.wrapping_add(1), Ordering::Release);
        Some(seq)
    }
    fn skip(&self) {
        let t = self.tail.load(Ordering::Relaxed);
        if t != self.head.load(Ordering::Acquire) {
            self.tail.store(t.wrapping_add(1), Ordering::Release);
        }
    }
}

struct Shared {
    status: Status,
    to_worker: Ring,
    from_worker: Ring,
    /// The first hop the audio side can still play (sequence number): hops below it are dropped by the worker
    /// unprocessed, so after a stall (another NPU user, a slow hop) it catches up at once instead of running every
    /// stale hop and staying late.
    wanted: AtomicU64,
    stop: AtomicBool,
}

/// How loud the delayed input is played in a late hop: at the level ratio (processed / input, at most 1) of the last
/// hop that came back in time. The plain input made every late hop a burst of the noise the model had been removing
/// (+19 dB against the processed sound); scaled it stays at that level, with no loss in SI-SDR, and silence would cut
/// speech (docs/npu-dpdfnet.md). The ratio goes stale, so in a long stall the gain returns to 1: held for
/// [`LateGain::HOLD`] hops, then over [`LateGain::RETURN`] hops.
struct LateGain {
    gain: f32,
    /// Late hops in a row.
    run: u32,
    /// Energy of the hop being played, processed and input.
    wet: f32,
    dry: f32,
}

impl LateGain {
    const HOLD: u32 = 5;
    const RETURN: u32 = 20;
    const NEW: LateGain = LateGain {
        gain: 1.0,
        run: 0,
        wet: 0.0,
        dry: 0.0,
    };
    /// A hop starts: the gain to play it at if it is `late`.
    fn start(&mut self, late: bool) -> f32 {
        // the hop before, if it was played processed (digital silence says nothing: keep the gain)
        if self.dry > 1e-9 {
            self.gain = (self.wet / self.dry).sqrt().min(1.0);
        }
        (self.wet, self.dry) = (0.0, 0.0);
        if !late {
            self.run = 0;
            return 1.0;
        }
        let back = self.run.saturating_sub(Self::HOLD) as f32 / Self::RETURN as f32;
        self.run = self.run.saturating_add(1);
        self.gain + (1.0 - self.gain) * back.min(1.0)
    }
    fn on_time(&mut self, wet: f32, dry: f32) {
        self.wet += wet * wet;
        self.dry += dry * dry;
    }
}

/// The audio-thread side. `run` never blocks, never allocates and never takes a lock.
pub struct Threaded {
    sh: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    worker_thread: Thread,
    acc: [f32; HOP],
    acc_n: usize,
    seq_in: u64,
    /// Dry input, delayed: a ring long enough for the model latency + `extra`.
    dry: Vec<f32>,
    dry_pos: usize,
    /// Processed output not played yet: the current hop and its sequence number.
    wet: [f32; HOP],
    wet_seq: Option<u64>,
    late: LateGain,
    /// The gain of the current hop when it is late.
    late_gain: f32,
    /// Index of the next output sample in the processed stream (input sample index − `extra`).
    out_pos: i64,
    in_pos: i64,
    extra: usize,
    max_block: usize,
    /// Restarts so far; the high bits of every hop's sequence number, so hops from before a restart sort first and
    /// are dropped.
    epoch: u64,
}

/// Maximum callback size the dry delay line is sized for; a larger block restarts with that size.
const DRY_MAX: usize = LATENCY + 2 * HOP + SLACK + 8192;

/// Extra time the worker gets beyond one callback period. Without it a 1024-sample callback (two or three hops at
/// once, due within 21.3 ms) left the NPU path (~6.8 ms per hop on battery) a margin of ~1 ms, and one slow hop
/// (13–17 ms, a few per thousand on battery) made it late: about one late hop per second on battery.
pub const SLACK: usize = HOP;

impl Threaded {
    pub fn new(cfg: Config) -> Threaded {
        let sh = Arc::new(Shared {
            status: Status {
                enabled: AtomicBool::new(cfg.enabled),
                engine: AtomicU8::new(cfg.engine as u8),
                strength: AtomicU32::new(cfg.strength.clamp(0.0, 1.0).to_bits()),
                active: AtomicU8::new(Active::Off as u8),
                late: AtomicU64::new(0),
                opens: AtomicU64::new(0),
                npu_ok: AtomicBool::new(false),
                generation: AtomicU64::new(0),
                error: Mutex::new(String::new()),
                worker: OnceLock::new(),
            },
            to_worker: Ring::new(),
            from_worker: Ring::new(),
            wanted: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        });
        let s2 = sh.clone();
        let worker = thread::Builder::new()
            .name("g14d-denoise".into())
            .spawn(move || work(s2, cfg))
            .expect("spawn the denoise worker");
        let worker_thread = worker.thread().clone();
        let _ = sh.status.worker.set(worker_thread.clone());
        Threaded {
            sh,
            worker: Some(worker),
            worker_thread,
            acc: [0.0; HOP],
            acc_n: 0,
            seq_in: 0,
            dry: vec![0.0; DRY_MAX],
            dry_pos: 0,
            wet: [0.0; HOP],
            wet_seq: None,
            late: LateGain::NEW,
            late_gain: 1.0,
            out_pos: 0,
            in_pos: 0,
            extra: 2 * HOP + SLACK,
            max_block: 0,
            epoch: 0,
        }
    }

    pub fn status(&self) -> &Status {
        &self.sh.status
    }

    /// A handle to the status that outlives `self` (for a control thread).
    pub fn status_handle(&self) -> StatusHandle {
        StatusHandle(self.sh.clone())
    }

    /// Total latency in samples (model + the worker's slack) for blocks of at most `block` samples.
    pub fn latency_for(block: usize) -> usize {
        LATENCY + HOP + block.max(HOP) + SLACK
    }

    pub fn latency(&self) -> usize {
        LATENCY + self.extra
    }

    fn restart(&mut self, block: usize) {
        self.max_block = block;
        self.extra = HOP + block.max(HOP) + SLACK;
        self.acc_n = 0;
        self.epoch += 1;
        self.seq_in = self.epoch << 40;
        self.wet_seq = None;
        self.late = LateGain::NEW;
        self.late_gain = 1.0;
        self.in_pos = 0;
        self.out_pos = -(self.extra as i64);
        self.dry.fill(0.0);
        self.dry_pos = 0;
    }

    /// Process any number of samples (`input` and `output` the same length, 48 kHz mono).
    pub fn run(&mut self, input: &[f32], output: &mut [f32]) {
        let n = input.len().min(output.len());
        if n == 0 {
            return;
        }
        if n > self.max_block {
            if n + LATENCY + 2 * HOP + SLACK > DRY_MAX {
                // larger than anything PipeWire uses; pass through rather than resize on this thread
                output[..n].copy_from_slice(&input[..n]);
                return;
            }
            self.restart(n);
        }
        let st = &self.sh.status;
        let on = st.enabled() && matches!(st.active(), Active::Npu | Active::Cpu);
        // hops go to the worker also while it is off (starting, or asleep with the NPU released: a hop wakes it)
        let feed = st.enabled() && st.active() != Active::Failed;
        let strength = st.strength();
        if !on {
            // starts over at the plain input
            self.late = LateGain::NEW;
            self.late_gain = 1.0;
        }
        let delay = LATENCY + self.extra; // dry lines up with the processed stream
        let mut fed = false;
        for i in 0..n {
            let x = input[i];
            // dry delay line
            let len = self.dry.len();
            self.dry[self.dry_pos] = x;
            let dry = self.dry[(self.dry_pos + len - delay) % len];
            self.dry_pos = (self.dry_pos + 1) % len;
            // input hops to the worker
            self.acc[self.acc_n] = x;
            self.acc_n += 1;
            if self.acc_n == HOP {
                self.acc_n = 0;
                if feed {
                    if self.sh.to_worker.push(self.seq_in, &self.acc) {
                        fed = true;
                    } else {
                        self.sh.status.late.fetch_add(1, Ordering::Relaxed);
                    }
                }
                self.seq_in += 1;
            }
            self.in_pos += 1;
            // output: processed sample `out_pos` if its hop is back, else the delayed input at the last gain
            let p = self.out_pos;
            self.out_pos += 1;
            let mut y = dry;
            if on && p >= 0 {
                let (k, j) = (
                    (self.epoch << 40) + (p as u64) / HOP as u64,
                    (p as usize) % HOP,
                );
                if j == 0 {
                    // a new hop starts: drop older ones, take hop k if it is back
                    self.wet_seq = None;
                    while let Some(s) = self.sh.from_worker.peek() {
                        if s < k {
                            self.sh.from_worker.skip();
                            continue;
                        }
                        if s == k {
                            self.sh.from_worker.pop(&mut self.wet);
                            self.wet_seq = Some(k);
                        }
                        break;
                    }
                    self.late_gain = self.late.start(self.wet_seq.is_none());
                    if self.wet_seq.is_none() {
                        self.sh.status.late.fetch_add(1, Ordering::Relaxed);
                    }
                    self.sh.wanted.store(k + 1, Ordering::Relaxed);
                }
                let wet = if self.wet_seq == Some(k) {
                    self.late.on_time(self.wet[j], dry);
                    self.wet[j]
                } else {
                    self.late_gain * dry
                };
                y = strength * wet + (1.0 - strength) * dry;
            }
            output[i] = y;
        }
        if fed {
            self.worker_thread.unpark();
        }
    }
}

/// Shared ownership of a [`Threaded`]'s [`Status`].
#[derive(Clone)]
pub struct StatusHandle(Arc<Shared>);

impl std::ops::Deref for StatusHandle {
    type Target = Status;
    fn deref(&self) -> &Status {
        &self.0.status
    }
}

impl Drop for Threaded {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::Release);
        self.worker_thread.unpark();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

/// Open the engine the settings ask for: (model, what runs).
fn open(cfg: &Config, want: Engine, st: &Status, base: &mut Option<Dpdfnet>) -> Active {
    st.opens.fetch_add(1, Ordering::Relaxed);
    let m = match base.take() {
        Some(m) => Ok(m),
        None => Dpdfnet::load(&cfg.model),
    };
    let mut m = match m {
        Ok(m) => m,
        Err(e) => {
            st.set_error(&format!("cannot load the model: {e}"));
            return Active::Failed;
        }
    };
    m.close_npu();
    let mut active = Active::Cpu;
    if want != Engine::Cpu {
        match open_npu(&mut m, cfg) {
            Ok(()) => {
                st.npu_ok.store(true, Ordering::Relaxed);
                st.set_error("");
                active = Active::Npu;
            }
            Err(e) => {
                st.npu_ok.store(false, Ordering::Relaxed);
                st.set_error(&format!("NPU not used: {e}"));
            }
        }
    } else {
        st.set_error("");
    }
    *base = Some(m);
    active
}

#[cfg(feature = "npu")]
fn open_npu(m: &mut Dpdfnet, cfg: &Config) -> crate::onnx::Result<()> {
    m.open_npu(&dpdf::Builds {
        cache: &cfg.npu_cache,
        tc: None,
    })
}

#[cfg(not(feature = "npu"))]
fn open_npu(_: &mut Dpdfnet, _: &Config) -> crate::onnx::Result<()> {
    Err("built without NPU support".into())
}

/// No hop for this long (nothing records from the source): the model is dropped with its NPU contexts (so other users,
/// face unlock, get the NPU whole), the freed heap is trimmed, and the worker parks with no timeout (no wakeups while
/// idle, either engine); the next hop loads the model and opens the engine again (those first hops pass through).
pub const NPU_IDLE: Duration = Duration::from_secs(3);

fn work(sh: Arc<Shared>, cfg: Config) {
    keep_heap_trimmable();
    let st = &sh.status;
    let mut model: Option<Dpdfnet> = None;
    let mut gen_seen = u64::MAX;
    let mut epoch = 0u64;
    let (mut x, mut y) = ([0f32; HOP], [0f32; HOP]);
    let mut active = Active::Off;
    // NPU released while idle; reopened on the next hop
    let mut asleep = false;
    let mut last_hop = std::time::Instant::now();
    // realtime only with an engine open and hops coming: never while a model loads or while nothing records
    let mut rt = false;
    let mut realtime = |on: bool| {
        if rt != on {
            crate::sched::realtime(on);
            rt = on;
        }
    };
    // idle: drop the whole model (NPU contexts and the ~14 MB of weights) and give the freed heap back, so the
    // PipeWire process returns to its never-used size; the next hop reloads it (~9 ms + the NPU open)
    let release = |model: &mut Option<Dpdfnet>| {
        if let Some(m) = model.take() {
            drop(m);
            trim_heap();
            if crate::dpdf::verbose() {
                eprintln!("g14d-denoise: idle, model and NPU released");
            }
        }
    };
    while !sh.stop.load(Ordering::Acquire) {
        if !st.enabled() {
            realtime(false);
            if active != Active::Off {
                active = Active::Off;
                st.active.store(Active::Off as u8, Ordering::Relaxed);
            }
            release(&mut model);
            while sh.to_worker.pop(&mut x).is_some() {}
            // no timeout: `set_enabled` wakes it
            thread::park();
            continue;
        }
        if asleep {
            if sh.to_worker.pop(&mut x).is_none() {
                // no timeout: the next hop (`Threaded::run`) or a setter wakes it
                thread::park();
                continue;
            }
            asleep = false;
            active = Active::Off;
        }
        let g = st.generation.load(Ordering::Relaxed);
        if g != gen_seen || active == Active::Off {
            gen_seen = g;
            realtime(false);
            st.active.store(Active::Off as u8, Ordering::Relaxed);
            active = open(&cfg, st.engine(), st, &mut model);
            if let Some(m) = model.as_mut() {
                m.reset();
            }
            while sh.to_worker.pop(&mut x).is_some() {}
            st.active.store(active as u8, Ordering::Relaxed);
            last_hop = std::time::Instant::now();
        }
        let Some(m) = model
            .as_mut()
            .filter(|_| matches!(active, Active::Npu | Active::Cpu))
        else {
            realtime(false);
            // failed: wait for a new setting. Not retried on hops: `active` stays Failed (only Off or a new
            // generation reopens), and `Threaded::run` feeds no hops while Failed
            while sh.to_worker.pop(&mut x).is_some() {}
            thread::park();
            continue;
        };
        let Some(seq) = sh.to_worker.pop(&mut x) else {
            let idle = last_hop.elapsed();
            if idle >= NPU_IDLE {
                realtime(false);
                // nothing records: release the NPU (the CPU engine has nothing to release) and park until a hop
                release(&mut model);
                asleep = true;
                st.active.store(Active::Off as u8, Ordering::Relaxed);
                continue;
            }
            // hops wake it (`Threaded::run` unparks); the timeout is only for going to sleep
            thread::park_timeout(NPU_IDLE - idle);
            continue;
        };
        last_hop = std::time::Instant::now();
        realtime(true);
        if seq >> 40 != epoch {
            // the audio side restarted its stream: this is its first hop
            epoch = seq >> 40;
            m.reset();
        }
        if seq < sh.wanted.load(Ordering::Relaxed) {
            // already played as the delayed input: skip it. The model's state misses this hop, so the first hops
            // after a stall are slightly off; running stale hops instead kept the worker late for seconds.
            continue;
        }
        match m.hop(&x, &mut y) {
            Ok(()) => {
                let _ = sh.from_worker.push(seq, &y);
            }
            Err(e) => {
                // NPU failed: go on on the CPU (state starts over)
                st.set_error(&format!("NPU failed, using the CPU: {e}"));
                st.npu_ok.store(false, Ordering::Relaxed);
                m.close_npu();
                active = Active::Cpu;
                st.active.store(Active::Cpu as u8, Ordering::Relaxed);
            }
        }
    }
}

/// Keep glibc's trim threshold at its default, 128 KiB. glibc raises it after every large `free`, and `malloc_trim`
/// does not give back the free top of a thread's arena, so after a few model loads up to 10 MB stayed resident while
/// idle (25 MB when the plugin was dropped with the model loaded). With it fixed, under 1 MB stays.
fn keep_heap_trimmable() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: a valid parameter and value; mallopt takes the allocator's own locks.
    unsafe {
        libc::mallopt(libc::M_TRIM_THRESHOLD, 128 * 1024);
    }
}

/// Return freed heap pages to the system (glibc keeps them in its arenas otherwise).
fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: malloc_trim has no preconditions.
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(test)]
mod tests {
    use super::LateGain;

    #[test]
    fn late_gain_holds_then_returns() {
        let mut g = LateGain::NEW;
        // nothing processed yet: the plain input
        assert_eq!(g.start(true), 1.0);
        g.start(false);
        (0..480).for_each(|_| g.on_time(0.01, 0.1));
        let late: Vec<f32> = (0..40).map(|_| g.start(true)).collect();
        let hold = LateGain::HOLD as usize;
        assert!(late[..=hold].iter().all(|v| (v - 0.1).abs() < 1e-3));
        assert!(late.windows(2).all(|w| w[1] >= w[0]));
        assert_eq!(late[hold + LateGain::RETURN as usize], 1.0);
        // back in time, then late again: held again; louder than the input never counts
        g.start(false);
        (0..480).for_each(|_| g.on_time(0.2, 0.1));
        assert_eq!(g.start(true), 1.0);
    }
}
