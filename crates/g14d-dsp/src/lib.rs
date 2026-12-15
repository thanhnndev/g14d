//! LADSPA plugins for the parts of the speaker chain PipeWire's built-in filter-chain nodes cannot do:
//! steering after the widener (anti-phase fold, panned sources kept), a stereo-linked volume leveler with the fitted
//! curve and speech-gated dialog shelf, and a look-ahead peak limiter.
//!
//! Labels and port names come from `g14d_core::filter_chain::dsp`, so generated presets and the plugin cannot drift.

pub mod ladspa;
pub mod leveler;
pub mod limiter;
pub mod steer;

use g14d_core::filter_chain::dsp;
use g14d_core::leveler::{DETECTOR_BANDS_HZ, LevelerParams};
use g14d_core::measured::LEVELS_DBFS;
use ladspa::{Data, Descriptor, Handle, Port};
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_ulong};
use std::ptr;
use std::sync::OnceLock;

/// LADSPA unique ids. Not registered with ladspa.org; chosen outside the 1–1000 test range.
pub const LEVELER_ID: c_ulong = 7_140_601;
pub const LIMITER_ID: c_ulong = 7_140_602;
pub const STEER_ID: c_ulong = 7_140_603;

const AUDIO_PORTS: usize = 4; // In L, In R, Out L, Out R
/// Leveler controls, in this order: gains, then the rest as `g14d_core::filter_chain::leveler_controls` lists them.
const LEVELER_PORTS: usize = AUDIO_PORTS + LEVELS_DBFS.len() + 5 + DETECTOR_BANDS_HZ.len() + 3;
const LIMITER_PORTS: usize = AUDIO_PORTS + 2; // ceiling, output level
const STEER_PORTS: usize = AUDIO_PORTS + 2 + 4; // dry L, dry R; fold, fold level, keep panned, dry above

enum Kind {
    Leveler(Box<leveler::Leveler>),
    Limiter(Box<limiter::Limiter>),
    Steer(Box<steer::Steer>),
}

struct Instance {
    ports: Vec<*mut Data>,
    kind: Kind,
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

fn audio_ports() -> Vec<Port> {
    vec![
        Port::audio(dsp::IN_L, false),
        Port::audio(dsp::IN_R, false),
        Port::audio(dsp::OUT_L, true),
        Port::audio(dsp::OUT_R, true),
    ]
}

fn build(id: c_ulong, label: &str, name: &str, ports: Vec<(String, Port)>) -> Built {
    let mut strings = Vec::new();
    let mut cstr = |s: &str| {
        let c = CString::new(s).expect("no NUL in names");
        let p = c.as_ptr();
        strings.push(c);
        p
    };
    let label_p = cstr(label);
    let name_p = cstr(name);
    let maker_p = cstr("g14d");
    let copyright_p = cstr("MIT");
    let names: Vec<*const c_char> = ports.iter().map(|(n, _)| cstr(n)).collect();
    let kinds: Vec<c_int> = ports.iter().map(|(_, p)| p.kind).collect();
    let hints: Vec<ladspa::PortRangeHint> = ports.iter().map(|(_, p)| p.hint).collect();
    let desc = Descriptor {
        unique_id: id,
        label: label_p,
        properties: ladspa::PROPERTY_REALTIME | ladspa::PROPERTY_HARD_RT_CAPABLE,
        name: name_p,
        maker: maker_p,
        copyright: copyright_p,
        port_count: ports.len() as c_ulong,
        port_descriptors: kinds.as_ptr(),
        port_names: names.as_ptr(),
        port_range_hints: hints.as_ptr(),
        implementation_data: ptr::null_mut(),
        instantiate: Some(instantiate),
        connect_port: Some(connect_port),
        activate: Some(activate),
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
}

fn leveler_descriptor() -> &'static Built {
    static D: OnceLock<Built> = OnceLock::new();
    D.get_or_init(|| {
        let mut ports: Vec<(String, Port)> = audio_ports()
            .into_iter()
            .map(|p| (p.name.to_string(), p))
            .collect();
        for level in LEVELS_DBFS {
            ports.push((
                dsp::leveler_gain_port(level),
                Port::control("", -30.0, 40.0, ladspa::HINT_DEFAULT_0),
            ));
        }
        ports.push((
            dsp::ATTACK.into(),
            Port::control("", 0.001, 2.0, ladspa::HINT_DEFAULT_MIDDLE),
        ));
        ports.push((
            dsp::RELEASE.into(),
            Port::control("", 0.01, 20.0, ladspa::HINT_DEFAULT_MIDDLE),
        ));
        ports.push((
            dsp::FAST_ATTACK.into(),
            Port::control("", 0.001, 2.0, ladspa::HINT_DEFAULT_MIDDLE),
        ));
        ports.push((
            dsp::FAST_RELEASE.into(),
            Port::control("", 0.01, 5.0, ladspa::HINT_DEFAULT_MIDDLE),
        ));
        ports.push((
            dsp::SLOW_RANGE.into(),
            Port::control("", 0.0, 100.0, ladspa::HINT_DEFAULT_MAXIMUM),
        ));
        for hz in DETECTOR_BANDS_HZ {
            ports.push((
                dsp::leveler_weight_port(hz),
                Port::control("", -40.0, 20.0, ladspa::HINT_DEFAULT_0),
            ));
        }
        ports.push((
            dsp::ALPHA.into(),
            Port::control("", 0.1, 4.0, ladspa::HINT_DEFAULT_1),
        ));
        ports.push((
            dsp::DETECTOR_RELEASE.into(),
            Port::control("", 0.0, 20.0, ladspa::HINT_DEFAULT_0),
        ));
        ports.push((
            dsp::DIALOG.into(),
            Port::control("", 0.0, 12.0, ladspa::HINT_DEFAULT_0),
        ));
        debug_assert_eq!(ports.len(), LEVELER_PORTS);
        build(
            LEVELER_ID,
            dsp::LEVELER_LABEL,
            "g14d volume leveler (stereo)",
            ports,
        )
    })
}

fn limiter_descriptor() -> &'static Built {
    static D: OnceLock<Built> = OnceLock::new();
    D.get_or_init(|| {
        let mut ports: Vec<(String, Port)> = audio_ports()
            .into_iter()
            .map(|p| (p.name.to_string(), p))
            .collect();
        ports.push((
            dsp::CEILING.into(),
            Port::control("", -20.0, 0.0, ladspa::HINT_DEFAULT_0),
        ));
        ports.push((
            dsp::OUTPUT_LEVEL.into(),
            Port::control("", 0.0, 1.0, ladspa::HINT_DEFAULT_1),
        ));
        debug_assert_eq!(ports.len(), LIMITER_PORTS);
        build(
            LIMITER_ID,
            dsp::LIMITER_LABEL,
            "g14d look-ahead peak limiter (stereo)",
            ports,
        )
    })
}

fn steer_descriptor() -> &'static Built {
    static D: OnceLock<Built> = OnceLock::new();
    D.get_or_init(|| {
        let mut ports: Vec<(String, Port)> = audio_ports()
            .into_iter()
            .map(|p| (p.name.to_string(), p))
            .collect();
        for name in [dsp::DRY_L, dsp::DRY_R] {
            ports.push((name.into(), Port::audio(name, false)));
        }
        ports.push((
            dsp::FOLD.into(),
            Port::control("", 0.0, 1.0, ladspa::HINT_DEFAULT_0),
        ));
        ports.push((
            dsp::FOLD_LEVEL.into(),
            Port::control("", -20.0, 6.0, ladspa::HINT_DEFAULT_0),
        ));
        ports.push((
            dsp::KEEP_PANNED.into(),
            Port::control("", 0.0, 1.0, ladspa::HINT_DEFAULT_0),
        ));
        ports.push((
            dsp::DRY_ABOVE.into(),
            Port::control("", 0.0, 20_000.0, ladspa::HINT_DEFAULT_0),
        ));
        debug_assert_eq!(ports.len(), STEER_PORTS);
        build(
            STEER_ID,
            dsp::STEER_LABEL,
            "g14d widener steering (stereo)",
            ports,
        )
    })
}

/// LADSPA entry point.
///
/// # Safety
/// Called by the host; returns a pointer to a static descriptor or null.
#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const Descriptor {
    match index {
        0 => &leveler_descriptor().desc,
        1 => &limiter_descriptor().desc,
        2 => &steer_descriptor().desc,
        _ => ptr::null(),
    }
}

unsafe extern "C" fn instantiate(desc: *const Descriptor, sample_rate: c_ulong) -> Handle {
    // SAFETY: the host passes back one of our descriptors.
    let id = unsafe { (*desc).unique_id };
    let fs = sample_rate as f32;
    let (kind, n) = match id {
        LEVELER_ID => (
            Kind::Leveler(Box::new(leveler::Leveler::new(fs))),
            LEVELER_PORTS,
        ),
        LIMITER_ID => (
            Kind::Limiter(Box::new(limiter::Limiter::new(fs))),
            LIMITER_PORTS,
        ),
        STEER_ID => (Kind::Steer(Box::new(steer::Steer::new(fs))), STEER_PORTS),
        _ => return ptr::null_mut(),
    };
    Box::into_raw(Box::new(Instance {
        ports: vec![ptr::null_mut(); n],
        kind,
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

unsafe extern "C" fn activate(h: Handle) {
    // SAFETY: `h` comes from `instantiate`.
    let inst = unsafe { &mut *h.cast::<Instance>() };
    match &mut inst.kind {
        Kind::Leveler(l) => l.reset(),
        Kind::Limiter(l) => l.reset(),
        Kind::Steer(s) => s.reset(),
    }
}

unsafe fn control(ports: &[*mut Data], i: usize, default: f32) -> f32 {
    let p = ports[i];
    // SAFETY: the host connected the control port to a valid float, or left it null.
    if p.is_null() { default } else { unsafe { *p } }
}

unsafe extern "C" fn run(h: Handle, n: c_ulong) {
    // SAFETY: `h` comes from `instantiate`; audio ports point to at least `n` samples (LADSPA contract).
    let inst = unsafe { &mut *h.cast::<Instance>() };
    let n = n as usize;
    let p = &inst.ports;
    if p[..AUDIO_PORTS].iter().any(|x| x.is_null()) {
        return;
    }
    // Copy inputs to outputs (ptr::copy handles in-place hosts), then process the outputs in place.
    let (out_l, out_r) = unsafe {
        ptr::copy(p[0], p[2], n);
        ptr::copy(p[1], p[3], n);
        (
            std::slice::from_raw_parts_mut(p[2], n),
            std::slice::from_raw_parts_mut(p[3], n),
        )
    };
    match &mut inst.kind {
        Kind::Leveler(lev) => {
            let mut gain_db = [0.0; 6];
            for (i, g) in gain_db.iter_mut().enumerate() {
                *g = unsafe { control(p, AUDIO_PORTS + i, 0.0) };
            }
            let c = |i: usize, d: f32| unsafe { control(p, AUDIO_PORTS + 6 + i, d) };
            let mut params =
                LevelerParams::plain(gain_db, c(0, 0.05).max(0.001), c(1, 0.5).max(0.01));
            params.fast_attack_s = c(2, params.attack_s).max(0.001);
            params.fast_release_s = c(3, params.release_s).max(0.01);
            params.slow_range_db = c(4, 100.0).max(0.0);
            for (k, w) in params.band_weight_db.iter_mut().enumerate() {
                *w = c(5 + k, 0.0);
            }
            params.alpha = c(15, 1.0).clamp(0.1, 4.0);
            params.detector_release_s = c(16, 0.0).max(0.0);
            params.dialog_db = c(17, 0.0).clamp(0.0, 12.0);
            lev.process(&params, out_l, out_r);
        }
        Kind::Limiter(lim) => {
            let ceiling = unsafe { control(p, AUDIO_PORTS, -0.3) };
            let level = unsafe { control(p, AUDIO_PORTS + 1, 1.0) };
            lim.process(ceiling, level, out_l, out_r);
        }
        Kind::Steer(st) => {
            if p[AUDIO_PORTS].is_null() || p[AUDIO_PORTS + 1].is_null() {
                return;
            }
            // SAFETY: the dry inputs point to `n` samples, in buffers of their own (the EQ's outputs).
            let (dry_l, dry_r) = unsafe {
                (
                    std::slice::from_raw_parts(p[AUDIO_PORTS], n),
                    std::slice::from_raw_parts(p[AUDIO_PORTS + 1], n),
                )
            };
            let c = |i: usize, d: f32| unsafe { control(p, AUDIO_PORTS + 2 + i, d) };
            let params = g14d_core::preset::SteerParams {
                fold: c(0, 0.0).clamp(0.0, 1.0),
                fold_db: c(1, 0.0).clamp(-20.0, 6.0),
                keep_panned: c(2, 0.0).clamp(0.0, 1.0),
                // Below 0.45 of the sample rate, or off.
                dry_above_hz: c(3, 0.0).clamp(0.0, 0.45 * fs_of(st)),
            };
            st.process(&params, dry_l, dry_r, out_l, out_r);
        }
    }
}

fn fs_of(st: &steer::Steer) -> f32 {
    st.sample_rate()
}

unsafe extern "C" fn cleanup(h: Handle) {
    if !h.is_null() {
        // SAFETY: `h` comes from `instantiate` and is freed once.
        drop(unsafe { Box::from_raw(h.cast::<Instance>()) });
    }
}
