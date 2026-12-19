//! g14d: user-session daemon (no root). Runs the speaker filter-chain and serves presets on the session bus as
//! `dev.thanhnn.G14d` (see `g14d_core::dbus`): speaker presets, mic noise suppression, the virtual camera, and per-app display profiles
//! through the Umbriel compositor (ROADMAP.md).

mod browsers;
mod camera;
mod config;
mod display;
mod mic;
mod speaker;

use config::{CameraSettings, DisplaySettings, MicSettings, SpeakerSettings};
use g14d_core::{SpeakerPreset, dbus};
use speaker::FilterChain;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;
use zbus::{fdo, interface, object_server::SignalEmitter};

/// Windows' default profile, used when nothing was saved yet.
const DEFAULT_PRESET: SpeakerPreset = SpeakerPreset::Dynamic;
const STATE_KEY: &str = "speaker.preset";
const WATCH_INTERVAL: Duration = Duration::from_secs(2);

struct Speaker {
    settings: SpeakerSettings,
    preset: SpeakerPreset,
    chain: Option<FilterChain>,
    runtime_dir: PathBuf,
    state_path: PathBuf,
    last_error: String,
}

impl Speaker {
    /// Start the filter-chain if it is enabled and not running; records the error otherwise.
    fn ensure_running(&mut self) {
        if !self.settings.enabled {
            return;
        }
        if let Some(c) = &mut self.chain
            && c.is_running()
        {
            return;
        }
        if self.chain.take().is_some() {
            eprintln!("g14d: speaker filter-chain stopped, restarting");
        }
        match FilterChain::start(&self.settings, self.preset, &self.runtime_dir) {
            Ok(c) => {
                eprintln!(
                    "g14d: speaker filter-chain running (node {}, preset {})",
                    c.node_id(),
                    self.preset.id()
                );
                self.chain = Some(c);
                self.last_error.clear();
            }
            Err(e) => {
                let msg = format!("cannot start the speaker filter-chain: {e}");
                if msg != self.last_error {
                    eprintln!("g14d: {msg}");
                }
                self.last_error = msg;
            }
        }
    }

    fn set_preset(&mut self, preset: SpeakerPreset) -> Result<(), String> {
        if let Some(c) = &mut self.chain
            && c.is_running()
        {
            c.switch(preset)
                .map_err(|e| format!("switching to {}: {e}", preset.id()))?;
            self.preset = preset;
        } else {
            // Not running: the next start renders the new preset directly.
            self.preset = preset;
            self.ensure_running();
        }
        config::set_state(&self.state_path, STATE_KEY, &preset.id())
            .map_err(|e| format!("saving {}: {e}", self.state_path.display()))
    }
}

/// `dev.thanhnn.G14d1`: the daemon itself.
struct Daemon;

#[interface(name = "dev.thanhnn.G14d1")]
impl Daemon {
    #[zbus(property(emits_changed_signal = "const"))]
    fn version(&self) -> String {
        env!("CARGO_PKG_VERSION").into()
    }
}

/// `dev.thanhnn.G14d1.Speaker`: speaker presets.
struct SpeakerIface(Arc<Mutex<Speaker>>);

impl SpeakerIface {
    fn lock(&self) -> MutexGuard<'_, Speaker> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
}

#[interface(name = "dev.thanhnn.G14d1.Speaker")]
impl SpeakerIface {
    /// Every preset as (id, profile, name), in display order.
    fn list_presets(&self) -> Vec<(String, String, String)> {
        SpeakerPreset::ALL
            .iter()
            .map(|p| (p.id(), p.profile().name().to_string(), p.name()))
            .collect()
    }

    /// Switch preset (click-free; returns after about 120 ms) and remember it.
    async fn set_preset(
        &self,
        id: &str,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> fdo::Result<()> {
        let preset = SpeakerPreset::from_id(id)
            .ok_or_else(|| fdo::Error::InvalidArgs(format!("unknown preset `{id}`")))?;
        let result = self.lock().set_preset(preset);
        self.preset_changed(&emitter).await?;
        result.map_err(fdo::Error::Failed)
    }

    #[zbus(property)]
    fn preset(&self) -> String {
        self.lock().preset.id()
    }

    /// Whether the filter-chain is running (polled every 2 s; read it, it does not signal).
    #[zbus(property(emits_changed_signal = "false"))]
    fn running(&self) -> bool {
        self.lock()
            .chain
            .as_mut()
            .is_some_and(FilterChain::is_running)
    }

    /// Last error starting the filter-chain, empty when it runs.
    #[zbus(property(emits_changed_signal = "false"))]
    fn last_error(&self) -> String {
        self.lock().last_error.clone()
    }
}

fn load() -> Result<Speaker, String> {
    let config_path = config::config_dir().join("config");
    let settings_map = config::read(&config_path).map_err(|e| e.to_string())?;
    let settings = SpeakerSettings::from_map(&settings_map)
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
    let state_path = config::state_dir().join("state");
    let state: BTreeMap<String, String> = config::read(&state_path).unwrap_or_else(|e| {
        eprintln!("g14d: ignoring {}: {e}", state_path.display());
        BTreeMap::new()
    });
    let preset = match state.get(STATE_KEY) {
        None => DEFAULT_PRESET,
        Some(id) => SpeakerPreset::from_id(id).unwrap_or_else(|| {
            eprintln!(
                "g14d: unknown saved preset `{id}`, using {}",
                DEFAULT_PRESET.id()
            );
            DEFAULT_PRESET
        }),
    };
    Ok(Speaker {
        settings,
        preset,
        chain: None,
        runtime_dir: config::runtime_dir(),
        state_path,
        last_error: String::new(),
    })
}

fn load_mic() -> Result<mic::Mic, String> {
    let config_path = config::config_dir().join("config");
    let settings_map = config::read(&config_path).map_err(|e| e.to_string())?;
    let settings = MicSettings::from_map(&settings_map)
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
    let state_path = config::state_dir().join("state");
    let state = config::read(&state_path).unwrap_or_default();
    Ok(mic::Mic::new(
        settings,
        &state,
        config::runtime_dir(),
        state_path,
    ))
}

fn load_camera() -> Result<camera::Camera, String> {
    let config_path = config::config_dir().join("config");
    let settings_map = config::read(&config_path).map_err(|e| e.to_string())?;
    let settings = CameraSettings::from_map(&settings_map)
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
    let state_path = config::state_dir().join("state");
    let state = config::read(&state_path).unwrap_or_default();
    Ok(camera::Camera::new(
        settings,
        &state,
        config::runtime_dir(),
        state_path,
    ))
}

fn load_display() -> Result<Option<display::Display>, String> {
    let config_path = config::config_dir().join("config");
    let settings_map = config::read(&config_path).map_err(|e| e.to_string())?;
    let settings = DisplaySettings::from_map(&settings_map)
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
    let state_path = config::state_dir().join("state");
    let state = config::read(&state_path).unwrap_or_default();
    Ok(display::Display::start(settings, &state, state_path))
}

/// On SIGTERM, SIGINT or SIGHUP run `then`, then exit. The handler only writes a byte to a pipe; a thread does the
/// work. Before this the signals killed the daemon outright; children still get their PR_SET_PDEATHSIG.
fn on_quit_signal(then: impl FnOnce() + Send + 'static) {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicI32, Ordering};
    static PIPE_W: AtomicI32 = AtomicI32::new(-1);
    unsafe extern "C" {
        fn pipe2(fds: *mut i32, flags: i32) -> i32;
        fn read(fd: i32, buf: *mut c_void, n: usize) -> isize;
        fn write(fd: i32, buf: *const c_void, n: usize) -> isize;
        fn signal(sig: i32, handler: usize) -> usize;
    }
    extern "C" fn on_signal(_: i32) {
        let b = 1u8;
        // SAFETY: write(2) is async-signal-safe; the fd stays open for the life of the process.
        unsafe { write(PIPE_W.load(Ordering::Relaxed), (&raw const b).cast(), 1) };
    }
    const O_CLOEXEC: i32 = 0o2_000_000;
    let mut fds = [-1i32; 2];
    // SAFETY: fds has room for the two descriptors.
    if unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) } != 0 {
        eprintln!("g14d: no pipe for signals; the display is not restored on exit");
        return;
    }
    PIPE_W.store(fds[1], Ordering::Relaxed);
    let read_fd = fds[0];
    let spawned = thread::Builder::new()
        .name("signals".into())
        .spawn(move || {
            let mut b = 0u8;
            // SAFETY: reads one byte into a local.
            while unsafe { read(read_fd, (&raw mut b).cast(), 1) } < 0 {}
            then();
            std::process::exit(0);
        });
    if spawned.is_ok() {
        for sig in [1, 2, 15] {
            // SAFETY: installs a handler that only calls write(2); handlers reset to default across exec.
            unsafe { signal(sig, on_signal as extern "C" fn(i32) as usize) };
        }
    }
}

fn main() {
    if std::env::args().nth(1).is_some_and(|a| a == "--version") {
        println!("g14d {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    let mut speaker = match load() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("g14d: {e}");
            std::process::exit(1);
        }
    };
    speaker.ensure_running();
    let speaker = Arc::new(Mutex::new(speaker));
    let mut mic = match load_mic() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("g14d: {e}");
            std::process::exit(1);
        }
    };
    mic.ensure_running();
    let mic = Arc::new(Mutex::new(mic));
    let mut camera = match load_camera() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("g14d: {e}");
            std::process::exit(1);
        }
    };
    if camera.make_default {
        camera.apply_browsers();
    }
    camera.ensure_running();
    let camera = Arc::new(Mutex::new(camera));
    let display = match load_display() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("g14d: {e}");
            std::process::exit(1);
        }
    };
    if let Some(d) = display.clone() {
        on_quit_signal(move || d.restore(Duration::from_secs(4)));
    }

    // Restart the filter-chain if it stops (PipeWire restart, crash). The lock is held only between checks.
    let watched = Arc::clone(&speaker);
    let watched_mic = Arc::clone(&mic);
    let watched_camera = Arc::clone(&camera);
    thread::spawn(move || {
        loop {
            thread::sleep(WATCH_INTERVAL);
            watched
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .ensure_running();
            watched_mic
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .ensure_running();
            watched_camera
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .ensure_running();
        }
    });

    let served = zbus::block_on(async {
        let mut builder = zbus::connection::Builder::session()
            .name(dbus::NAME)
            .serve_at(dbus::PATH, Daemon)
            .serve_at(dbus::PATH, SpeakerIface(speaker))
            .serve_at(dbus::PATH, mic::MicIface(mic))
            .serve_at(dbus::PATH, camera::CameraIface(camera));
        if let Some(d) = display {
            builder = builder.serve_at(dbus::PATH, display::DisplayIface(d));
        }
        let _connection = builder.build().await?;
        eprintln!("g14d: serving {} on the session bus", dbus::NAME);
        std::future::pending::<()>().await;
        Ok::<(), zbus::Error>(())
    });
    if let Err(e) = served {
        eprintln!("g14d: D-Bus: {e}");
        std::process::exit(1);
    }
}
