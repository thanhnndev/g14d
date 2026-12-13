//! LADSPA plugin `g14d_denoise`: DPDFNet2 noise suppression for the "G14 Mic" virtual source (mono, 48 kHz).
//!
//! The audio thread only moves samples (`g14d_denoise::rt::Threaded`); the model runs on a worker thread, on the NPU
//! when its designs are built, else on the CPU. Settings are control ports (changed live with `pw-cli set-param`);
//! status goes to a small text file a second thread rewrites ten times a second, at `$G14D_MIC_STATUS` when set
//! (see [`status_text`]): the filter-chain runs in its own process, so the daemon reads it there.
//!
//! Paths: the model and the built NPU designs, see `g14d_denoise::rt::Config::default_paths`.

pub mod ladspa;

use g14d_denoise::rt::{Config, Engine, StatusHandle, Threaded};
use ladspa::{Data, Descriptor, Handle, Port};
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_ulong};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// LADSPA unique id (next to g14d-dsp's 7 140 601/602; not registered with ladspa.org).
pub const DENOISE_ID: c_ulong = 7_140_611;
pub const LABEL: &str = "g14d_denoise";
pub const IN: &str = "In";
pub const OUT: &str = "Out";
/// 0 off (the input, delayed by the same latency), 1 on.
pub const ENABLED: &str = "Enabled";
/// 0 auto (NPU if usable, else CPU), 1 NPU, 2 CPU.
pub const ENGINE: &str = "Engine";
/// Wet/dry mix, 0–1.
pub const STRENGTH: &str = "Strength";
const PORTS: usize = 5;
const RATE: c_ulong = 48_000;

/// Engine control value ↔ id.
pub fn engine_value(e: Engine) -> f32 {
    e as u8 as f32
}

struct Levels {
    sum_in: AtomicU64, // f64 bits: Σ x² since the last report
    sum_out: AtomicU64,
    n: AtomicU64,
    latency: AtomicU64,
}

struct Instance {
    ports: [*mut Data; PORTS],
    t: Option<Threaded>,
    levels: Arc<Levels>,
    stop: Arc<AtomicBool>,
    reporter: Option<std::thread::JoinHandle<()>>,
    /// The input, copied (hosts may run in place); sized once, larger blocks pass through.
    scratch: Vec<f32>,
}

/// Largest block processed (PipeWire's quantum is at most 8192).
const MAX_BLOCK: usize = 8192;

/// The status file's text: `key=value` lines (`active`, `engine`, `enabled`, `late_hops`, `npu_available`,
/// `latency_ms`, `level_in_db`, `level_out_db`, `error`).
pub fn status_text(st: &StatusHandle, latency: usize, level_in: f64, level_out: f64) -> String {
    format!(
        "active={}\nengine={}\nenabled={}\nlate_hops={}\nnpu_available={}\nlatency_ms={:.1}\nlevel_in_db={level_in:.1}\nlevel_out_db={level_out:.1}\nerror={}\n",
        st.active().id(),
        st.engine().id(),
        u8::from(st.enabled()),
        st.late_hops(),
        u8::from(st.npu_available()),
        latency as f64 / 48.0,
        st.error().replace('\n', " "),
    )
}

fn db(sum: f64, n: u64) -> f64 {
    if n == 0 {
        -120.0
    } else {
        (10.0 * (sum / n as f64 + 1e-12).log10()).max(-120.0)
    }
}

fn report(st: StatusHandle, levels: Arc<Levels>, stop: Arc<AtomicBool>, path: std::path::PathBuf) {
    let tmp = path.with_extension("tmp");
    while !stop.load(Ordering::Acquire) {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let n = levels.n.swap(0, Ordering::Relaxed);
        let li = f64::from_bits(levels.sum_in.swap(0, Ordering::Relaxed));
        let lo = f64::from_bits(levels.sum_out.swap(0, Ordering::Relaxed));
        let text = status_text(
            &st,
            levels.latency.load(Ordering::Relaxed) as usize,
            db(li, n),
            db(lo, n),
        );
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
    let _ = std::fs::remove_file(&path);
}

/// Owned storage behind a [`Descriptor`]'s raw pointers.
struct Built {
    desc: Descriptor,
    _strings: Vec<CString>,
    _names: Vec<*const c_char>,
    _kinds: Vec<c_int>,
    _hints: Vec<ladspa::PortRangeHint>,
}

// SAFETY: built once, never mutated, only read through shared references.
unsafe impl Sync for Built {}
unsafe impl Send for Built {}

fn descriptor() -> &'static Built {
    static D: OnceLock<Built> = OnceLock::new();
    D.get_or_init(|| {
        let ports = [
            Port::audio(IN, false),
            Port::audio(OUT, true),
            Port::control(ENABLED, 0.0, 1.0, ladspa::HINT_DEFAULT_1),
            Port::control(ENGINE, 0.0, 2.0, ladspa::HINT_DEFAULT_0),
            Port::control(STRENGTH, 0.0, 1.0, ladspa::HINT_DEFAULT_1),
        ];
        let mut strings = Vec::new();
        let mut cstr = |s: &str| {
            let c = CString::new(s).expect("no NUL in names");
            let p = c.as_ptr();
            strings.push(c);
            p
        };
        let label_p = cstr(LABEL);
        let name_p = cstr("g14d DPDFNet2 noise suppression (mono, 48 kHz)");
        let maker_p = cstr("g14d");
        let copyright_p = cstr("MIT (model: Apache-2.0, Ceva)");
        let names: Vec<*const c_char> = ports.iter().map(|p| cstr(p.name)).collect();
        let kinds: Vec<c_int> = ports.iter().map(|p| p.kind).collect();
        let hints: Vec<ladspa::PortRangeHint> = ports.iter().map(|p| p.hint).collect();
        let desc = Descriptor {
            unique_id: DENOISE_ID,
            label: label_p,
            properties: ladspa::PROPERTY_REALTIME | ladspa::PROPERTY_HARD_RT_CAPABLE,
            name: name_p,
            maker: maker_p,
            copyright: copyright_p,
            port_count: PORTS as c_ulong,
            port_descriptors: kinds.as_ptr(),
            port_names: names.as_ptr(),
            port_range_hints: hints.as_ptr(),
            implementation_data: ptr::null_mut(),
            instantiate: Some(instantiate),
            connect_port: Some(connect_port),
            activate: None,
            run: Some(run),
            run_adding: None,
            set_run_adding_gain: None,
            deactivate: None,
            cleanup: Some(cleanup),
        };
        Built {
            desc,
            _strings: strings,
            _names: names,
            _kinds: kinds,
            _hints: hints,
        }
    })
}

/// LADSPA entry point.
///
/// # Safety
/// Called by the host; returns a pointer to a static descriptor or null.
#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const Descriptor {
    match index {
        0 => &descriptor().desc,
        _ => ptr::null(),
    }
}

unsafe extern "C" fn instantiate(_desc: *const Descriptor, sample_rate: c_ulong) -> Handle {
    let levels = Arc::new(Levels {
        sum_in: AtomicU64::new(0),
        sum_out: AtomicU64::new(0),
        n: AtomicU64::new(0),
        latency: AtomicU64::new(0),
    });
    let stop = Arc::new(AtomicBool::new(false));
    // DPDFNet2 runs at 48 kHz only; at another rate the plugin passes audio through
    let t = (sample_rate == RATE).then(|| {
        let (model, npu_cache) = Config::default_paths();
        Threaded::new(Config {
            model,
            npu_cache,
            engine: Engine::Auto,
            enabled: true,
            strength: 1.0,
        })
    });
    if sample_rate != RATE {
        eprintln!("g14d_denoise: sample rate {sample_rate}, needs {RATE}: passing audio through");
    }
    let reporter = match (&t, std::env::var_os("G14D_MIC_STATUS")) {
        (Some(t), Some(path)) => {
            let (st, lv, sp) = (t.status_handle(), levels.clone(), stop.clone());
            std::thread::Builder::new()
                .name("g14d-mic-status".into())
                .spawn(move || report(st, lv, sp, path.into()))
                .ok()
        }
        _ => None,
    };
    Box::into_raw(Box::new(Instance {
        ports: [ptr::null_mut(); PORTS],
        t,
        levels,
        stop,
        reporter,
        scratch: vec![0.0; MAX_BLOCK],
    }))
    .cast()
}

unsafe extern "C" fn connect_port(h: Handle, port: c_ulong, data: *mut Data) {
    // SAFETY: `h` comes from `instantiate`.
    let inst = unsafe { &mut *h.cast::<Instance>() };
    if let Some(p) = inst.ports.get_mut(port as usize) {
        *p = data;
    }
}

unsafe fn control(p: *mut Data, default: f32) -> f32 {
    // SAFETY: the host connected the control port to a valid float, or left it null.
    if p.is_null() { default } else { unsafe { *p } }
}

unsafe extern "C" fn run(h: Handle, n: c_ulong) {
    // SAFETY: `h` comes from `instantiate`; audio ports point to at least `n` samples (LADSPA contract).
    let inst = unsafe { &mut *h.cast::<Instance>() };
    let n = n as usize;
    let p = inst.ports;
    if p[0].is_null() || p[1].is_null() {
        return;
    }
    let Some(t) = inst.t.as_mut() else {
        // SAFETY: as above; `ptr::copy` handles in-place hosts.
        unsafe { ptr::copy(p[0], p[1], n) };
        return;
    };
    let st = t.status();
    // SAFETY: control ports are valid floats or null.
    let (en, eng, s) = unsafe { (control(p[2], 1.0), control(p[3], 0.0), control(p[4], 1.0)) };
    st.set_enabled(en >= 0.5);
    st.set_engine(match eng.round() as i32 {
        1 => Engine::Npu,
        2 => Engine::Cpu,
        _ => Engine::Auto,
    });
    st.set_strength(s);
    if n > MAX_BLOCK {
        // SAFETY: as above.
        unsafe { ptr::copy(p[0], p[1], n) };
        return;
    }
    // The whole block in one call: the worker's deadline is counted in host blocks. Hosts may run in place, so
    // the input is copied first.
    let buf = &mut inst.scratch[..n];
    // SAFETY: both ports hold `n` samples; `scratch` is our own memory.
    unsafe { ptr::copy_nonoverlapping(p[0], buf.as_mut_ptr(), n) };
    let out = unsafe { std::slice::from_raw_parts_mut(p[1], n) };
    t.run(buf, out);
    let (mut si, mut so) = (0f64, 0f64);
    for i in 0..n {
        si += (buf[i] as f64).powi(2);
        so += (out[i] as f64).powi(2);
    }
    let lv = &inst.levels;
    lv.latency.store(t.latency() as u64, Ordering::Relaxed);
    lv.sum_in.store(
        (f64::from_bits(lv.sum_in.load(Ordering::Relaxed)) + si).to_bits(),
        Ordering::Relaxed,
    );
    lv.sum_out.store(
        (f64::from_bits(lv.sum_out.load(Ordering::Relaxed)) + so).to_bits(),
        Ordering::Relaxed,
    );
    lv.n.fetch_add(n as u64, Ordering::Relaxed);
}

unsafe extern "C" fn cleanup(h: Handle) {
    if h.is_null() {
        return;
    }
    // SAFETY: `h` comes from `instantiate` and is freed once.
    let mut inst = unsafe { Box::from_raw(h.cast::<Instance>()) };
    inst.stop.store(true, Ordering::Release);
    if let Some(r) = inst.reporter.take() {
        let _ = r.join();
    }
}
