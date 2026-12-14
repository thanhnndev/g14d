//! Per-app display profiles through Umbriel's IPC socket (`$UMBRIEL_SOCKET`): follow the focused window, and when it
//! matches a rule switch the panel's ICC and HDR mode with runtime overrides (`config-set`); switch back with
//! `config-unset` (or the override that was there before) when it loses focus.
//!
//! The socket speaks one JSON request per line, `{"cmd":"…","args":[…]}`, and answers `{"ok":…}` or `{"err":"…"}`
//! (read from what `umbriel` 1.0 sends; not a documented API). `subscribe` keeps the connection and streams events.
//! Talking to it directly costs nothing at idle; a resident `umbriel subscribe` child would cost 18.5 MB RSS.
//!
//! Two threads: one reads the event stream, one applies (it waits for the debounce hold). The overrides g14d has set
//! are recorded in `$XDG_RUNTIME_DIR/g14d/display-overrides`, so a restarted daemon can tell its own overrides from the
//! user's and still put back what was there. SIGTERM restores before the daemon exits (see `main.rs`).

use crate::config::{self, DisplaySettings};
use g14d_core::display::{
    self, DisplayProfile, FactoryIcc, FocusTracker, Key, Overrides, Rule, Rules,
    parse_windows_event,
};
use g14d_core::json::{self, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};
use zbus::{fdo, interface};

const RECONNECT: Duration = Duration::from_secs(2);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const STATE_RULES: &str = "display.rules";
const STATE_ENABLED: &str = "display.enabled";

/// The compositor's IPC socket: `$UMBRIEL_SOCKET`, else `$XDG_RUNTIME_DIR/umbriel-$WAYLAND_DISPLAY.sock`.
pub fn umbriel_socket() -> PathBuf {
    if let Some(p) = std::env::var_os("UMBRIEL_SOCKET") {
        return PathBuf::from(p);
    }
    let run = std::env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| "/tmp".into());
    let wl = std::env::var("WAYLAND_DISPLAY").unwrap_or_else(|_| "wayland-0".into());
    PathBuf::from(run).join(format!("umbriel-{wl}.sock"))
}

fn connect(sock: &Path) -> Result<UnixStream, String> {
    UnixStream::connect(sock).map_err(|e| format!("{}: {e}", sock.display()))
}

/// One request, one reply: the `ok` value, or the compositor's error text.
fn request(sock: &Path, cmd: &str, args: &[&str]) -> Result<Value, String> {
    let mut s = connect(sock)?;
    s.set_read_timeout(Some(REQUEST_TIMEOUT)).ok();
    s.set_write_timeout(Some(REQUEST_TIMEOUT)).ok();
    let args: Vec<String> = args.iter().map(|a| json::quote(a)).collect();
    let line = format!(
        "{{\"cmd\":{},\"args\":[{}]}}\n",
        json::quote(cmd),
        args.join(",")
    );
    s.write_all(line.as_bytes())
        .map_err(|e| format!("{cmd}: {e}"))?;
    let mut reply = String::new();
    BufReader::new(s)
        .read_line(&mut reply)
        .map_err(|e| format!("{cmd}: {e}"))?;
    let v = json::parse(&reply).map_err(|e| format!("{cmd}: reply: {e}"))?;
    if let Some(e) = v.get("err") {
        return Err(e.as_str().unwrap_or("error").to_string());
    }
    v.get("ok")
        .cloned()
        .ok_or_else(|| format!("{cmd}: reply without ok"))
}

/// A JSON value from `config-get` as the TOML literal `config-set` takes back.
fn toml_literal(v: &Value) -> Option<String> {
    match v {
        Value::Str(s) => Some(json::quote(s)),
        Value::Bool(b) => Some(b.to_string()),
        Value::Num(n) => Some(n.to_string()),
        _ => None,
    }
}

/// The runtime override of each key, `None` where the config file (or the default) applies.
fn read_overrides(sock: &Path, output: &str) -> Result<Overrides, String> {
    let mut out: Overrides = [None, None, None];
    for (slot, key) in out.iter_mut().zip(Key::ALL) {
        let k = key.config_key(output);
        match request(sock, "config-get", &[&k]) {
            Ok(v) => {
                if v.get("override").and_then(Value::as_bool) == Some(true) {
                    *slot = v.get("value").and_then(toml_literal);
                }
            }
            // A key the config file does not set (color_profile, sdr_gamut) is "unknown" until something sets it.
            Err(e) if e.starts_with("unknown config key") => {}
            Err(e) => return Err(format!("reading {k}: {e}")),
        }
    }
    Ok(out)
}

/// What the D-Bus side reads and writes.
pub struct Shared {
    pub rules: Vec<Rule>,
    pub enabled: bool,
    pub output: String,
    pub hold: Duration,
    pub icc_dir: Option<PathBuf>,
    pub focused_app: String,
    pub open_apps: Vec<String>,
    /// The rule shown now (its app pattern), empty for the compositor's own config.
    pub active_rule: String,
    pub applied: DisplayProfile,
    pub connected: bool,
    pub last_error: String,
    state_path: PathBuf,
}

impl Shared {
    fn icc_path(&self, icc: FactoryIcc) -> Option<PathBuf> {
        let p = self.icc_dir.as_ref()?.join(icc.file_name());
        p.is_file().then_some(p)
    }
}

enum Event {
    /// Connected to the event stream (again).
    Connected,
    Disconnected,
    /// The app that counts changed.
    Focus(Option<String>),
    /// Rules or the switch changed: apply now, without the hold.
    Wake,
    /// Put the compositor config back, then acknowledge.
    Quit(Sender<()>),
}

/// The running display part: its state and a way to reach the applying thread.
#[derive(Clone)]
pub struct Display {
    shared: Arc<Mutex<Shared>>,
    tx: Sender<Event>,
}

fn lock(s: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    s.lock().unwrap_or_else(|p| p.into_inner())
}

impl Display {
    /// Start following focus; `None` when `display.enabled = false` in the config.
    pub fn start(
        settings: DisplaySettings,
        state: &BTreeMap<String, String>,
        state_path: PathBuf,
    ) -> Option<Self> {
        if !settings.run {
            return None;
        }
        let rules = state.get(STATE_RULES).map_or_else(Vec::new, |t| {
            display::parse_rules(t).unwrap_or_else(|e| {
                eprintln!("g14d: ignoring saved display rules: {e}");
                Vec::new()
            })
        });
        let shared = Arc::new(Mutex::new(Shared {
            rules,
            enabled: state.get(STATE_ENABLED).is_none_or(|v| v != "false"),
            output: settings.output.clone(),
            hold: settings.hold,
            icc_dir: settings.icc_dir.clone(),
            focused_app: String::new(),
            open_apps: Vec::new(),
            active_rule: String::new(),
            applied: DisplayProfile::LEAVE,
            connected: false,
            last_error: String::new(),
            state_path,
        }));
        let (tx, rx) = mpsc::channel();
        let sock = umbriel_socket();
        {
            let (shared, tx, sock, output) = (
                Arc::clone(&shared),
                tx.clone(),
                sock.clone(),
                settings.output.clone(),
            );
            thread::Builder::new()
                .name("display-events".into())
                .spawn(move || read_events(&sock, &output, &shared, &tx))
                .ok()?;
        }
        {
            let shared = Arc::clone(&shared);
            let record = config::runtime_dir().join("display-overrides");
            thread::Builder::new()
                .name("display-apply".into())
                .spawn(move || Applier::new(sock, shared, record, settings.hold).run(rx))
                .ok()?;
        }
        Some(Self { shared, tx })
    }

    /// Put the compositor config back (waits up to `timeout`; an HDR switch takes about 1.2 s).
    pub fn restore(&self, timeout: Duration) {
        let (ack, done) = mpsc::channel();
        if self.tx.send(Event::Quit(ack)).is_ok() {
            let _ = done.recv_timeout(timeout);
        }
    }
}

/// Follow the window list; reconnect every 2 s while the compositor is away.
fn read_events(sock: &Path, output: &str, shared: &Mutex<Shared>, tx: &Sender<Event>) {
    let mut logged = String::new();
    loop {
        match subscribe(sock) {
            Ok(stream) => {
                logged.clear();
                if tx.send(Event::Connected).is_err() {
                    return;
                }
                let mut tracker = FocusTracker::default();
                let mut sent: Option<Option<String>> = None;
                for line in BufReader::new(stream).lines() {
                    let Ok(line) = line else { break };
                    let Some(windows) = parse_windows_event(&line) else {
                        continue;
                    };
                    let app = tracker.update(&windows, output);
                    {
                        let mut s = lock(shared);
                        s.focused_app = app.clone().unwrap_or_default();
                        let mut apps: Vec<String> = windows
                            .iter()
                            .map(|w| w.app_id.clone())
                            .filter(|a| !a.is_empty())
                            .collect();
                        apps.sort();
                        apps.dedup();
                        s.open_apps = apps;
                    }
                    if sent.as_ref() != Some(&app) {
                        if tx.send(Event::Focus(app.clone())).is_err() {
                            return;
                        }
                        sent = Some(app);
                    }
                }
                if tx.send(Event::Disconnected).is_err() {
                    return;
                }
            }
            Err(e) => {
                if e != logged {
                    eprintln!("g14d: display: {e}");
                    lock(shared).last_error = format!("compositor: {e}");
                    logged = e;
                }
            }
        }
        thread::sleep(RECONNECT);
    }
}

fn subscribe(sock: &Path) -> Result<UnixStream, String> {
    let mut s = connect(sock)?;
    s.write_all(b"{\"cmd\":\"subscribe\",\"events\":[\"windows\"]}\n")
        .map_err(|e| format!("subscribe: {e}"))?;
    Ok(s)
}

struct Applier {
    sock: PathBuf,
    shared: Arc<Mutex<Shared>>,
    record: PathBuf,
    debouncer: display::Debouncer,
    /// The overrides as g14d believes they are live.
    current: Overrides,
    /// What was there before g14d changed anything (put back by the default profile).
    original: Overrides,
    connected: bool,
    focus: Option<String>,
}

impl Applier {
    fn new(sock: PathBuf, shared: Arc<Mutex<Shared>>, record: PathBuf, hold: Duration) -> Self {
        // A previous run's overrides, if it did not get to restore them.
        let (current, original) = read_record(&record);
        Self {
            sock,
            shared,
            record,
            debouncer: display::Debouncer::new(hold),
            current,
            original,
            connected: false,
            focus: None,
        }
    }

    fn run(mut self, rx: Receiver<Event>) {
        loop {
            let wait = self
                .debouncer
                .due_at()
                .map_or(Duration::from_secs(3600), |t| {
                    t.saturating_duration_since(Instant::now())
                });
            match rx.recv_timeout(wait) {
                Ok(Event::Connected) => self.adopt(),
                Ok(Event::Disconnected) => {
                    self.connected = false;
                    lock(&self.shared).connected = false;
                }
                Ok(Event::Focus(app)) => self.focus = app,
                Ok(Event::Wake) => self.debouncer.reset(),
                Ok(Event::Quit(ack)) => {
                    if self.connected {
                        self.apply(DisplayProfile::LEAVE, None);
                    }
                    let _ = ack.send(());
                    return;
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            self.evaluate();
        }
    }

    /// (Re)connected: read the live overrides. Where they still are what g14d set, the recorded original stands;
    /// anywhere else (the compositor restarted, or the user changed it) the live value becomes the original.
    fn adopt(&mut self) {
        let output = lock(&self.shared).output.clone();
        match read_overrides(&self.sock, &output) {
            Ok(live) => {
                for i in 0..live.len() {
                    if live[i] != self.current[i] {
                        self.original[i] = live[i].clone();
                    }
                }
                self.current = live;
                self.connected = true;
                self.debouncer.reset();
                let mut s = lock(&self.shared);
                s.connected = true;
                s.last_error.clear();
            }
            Err(e) => {
                eprintln!("g14d: display: {e}");
                lock(&self.shared).last_error = e;
            }
        }
    }

    fn evaluate(&mut self) {
        if !self.connected {
            return;
        }
        let (wanted, rule) = {
            let s = lock(&self.shared);
            let rules = Rules {
                default: DisplayProfile::LEAVE,
                rules: s.rules.clone(),
            };
            match rules.matching(self.focus.as_deref()).filter(|_| s.enabled) {
                Some(r) => (r.profile, Some(r.app.as_str().to_string())),
                None => (DisplayProfile::LEAVE, None),
            }
        };
        if let Some(p) = self.debouncer.update(wanted, Instant::now()) {
            self.apply(p, rule);
        }
    }

    fn apply(&mut self, mut profile: DisplayProfile, rule: Option<String>) {
        let (output, icc_path) = {
            let s = lock(&self.shared);
            (s.output.clone(), profile.icc.map(|i| (i, s.icc_path(i))))
        };
        let mut errors = Vec::new();
        if let Some((icc, None)) = icc_path {
            errors.push(format!("ICC file {} not found", icc.file_name()));
            profile.icc = None;
        }
        let path = icc_path.and_then(|(_, p)| p).unwrap_or_default();
        let wanted = display::wanted_overrides(profile, &self.original, |_| {
            path.to_string_lossy().into_owned()
        });
        let started = Instant::now();
        let changes = display::changes(&self.current, &wanted);
        let changed = !changes.is_empty();
        for (key, value) in changes {
            let k = key.config_key(&output);
            let r = match &value {
                Some(v) => request(&self.sock, "config-set", &[&k, v]),
                None => request(&self.sock, "config-unset", &[&k]),
            };
            match r {
                Ok(_) => self.current[Key::ALL.iter().position(|x| *x == key).unwrap_or(0)] = value,
                Err(e) => errors.push(format!("{k}: {e}")),
            }
        }
        if let Err(e) = write_record(&self.record, &self.current, &self.original) {
            errors.push(format!("{}: {e}", self.record.display()));
        }
        let mut s = lock(&self.shared);
        s.applied = profile;
        s.active_rule = rule.unwrap_or_default();
        s.last_error = errors.join("; ");
        if !s.last_error.is_empty() {
            eprintln!("g14d: display: {}", s.last_error);
        }
        if !changed {
            return;
        }
        eprintln!(
            "g14d: display: {} ({} ms)",
            if s.active_rule.is_empty() {
                "compositor config"
            } else {
                &s.active_rule
            },
            started.elapsed().as_millis()
        );
    }
}

/// `<leaf>` = override g14d set, `<leaf>.original` = what was there before; `-` for none.
fn write_record(path: &Path, current: &Overrides, original: &Overrides) -> std::io::Result<()> {
    if current == original {
        return match std::fs::remove_file(path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        };
    }
    let mut m = BTreeMap::new();
    let show = |v: &Option<String>| v.clone().unwrap_or_else(|| "-".into());
    for (i, key) in Key::ALL.iter().enumerate() {
        let leaf = key
            .config_key("x")
            .trim_start_matches("output.x.")
            .to_string();
        m.insert(leaf.clone(), show(&current[i]));
        m.insert(format!("{leaf}.original"), show(&original[i]));
    }
    config::write(
        path,
        "overrides g14d set on the compositor; removed once restored",
        &m,
    )
}

fn read_record(path: &Path) -> (Overrides, Overrides) {
    let m = config::read(path).unwrap_or_default();
    let mut current: Overrides = [None, None, None];
    let mut original: Overrides = [None, None, None];
    for (i, key) in Key::ALL.iter().enumerate() {
        let leaf = key
            .config_key("x")
            .trim_start_matches("output.x.")
            .to_string();
        let get = |k: &str| m.get(k).filter(|v| v.as_str() != "-").cloned();
        current[i] = get(&leaf);
        original[i] = get(&format!("{leaf}.original"));
    }
    (current, original)
}

/// `dev.thanhnn.G14d1.Display`: per-app colour profiles.
pub struct DisplayIface(pub Display);

impl DisplayIface {
    fn lock(&self) -> MutexGuard<'_, Shared> {
        lock(&self.0.shared)
    }

    fn save(&self, key: &str, value: &str) -> fdo::Result<()> {
        let path = self.lock().state_path.clone();
        config::set_state(&path, key, value)
            .map_err(|e| fdo::Error::Failed(format!("saving {}: {e}", path.display())))
    }
}

#[interface(name = "dev.thanhnn.G14d1.Display")]
impl DisplayIface {
    /// Every factory profile as (id, name, its file is present in the ICC folder).
    fn icc_profiles(&self) -> Vec<(String, String, bool)> {
        let s = self.lock();
        FactoryIcc::ALL
            .iter()
            .map(|i| (i.id().into(), i.name().into(), s.icc_path(*i).is_some()))
            .collect()
    }

    /// Rules in order as (app id pattern, ICC id or "", HDR mode or ""); the first match wins.
    #[zbus(property(emits_changed_signal = "false"))]
    fn rules(&self) -> Vec<(String, String, String)> {
        self.lock().rules.iter().map(Rule::parts).collect()
    }

    #[zbus(property)]
    fn set_rules(&self, v: Vec<(String, String, String)>) -> fdo::Result<()> {
        let rules = v
            .iter()
            .map(|(a, i, h)| Rule::from_parts(a, i, h))
            .collect::<Result<Vec<_>, _>>()
            .map_err(fdo::Error::InvalidArgs)?;
        let text = display::encode_rules(&rules);
        self.lock().rules = rules;
        let _ = self.0.tx.send(Event::Wake);
        self.save(STATE_RULES, &text)
    }

    /// Off: the compositor config applies whatever has focus.
    #[zbus(property(emits_changed_signal = "false"))]
    fn enabled(&self) -> bool {
        self.lock().enabled
    }

    #[zbus(property)]
    fn set_enabled(&self, v: bool) -> fdo::Result<()> {
        self.lock().enabled = v;
        let _ = self.0.tx.send(Event::Wake);
        self.save(STATE_ENABLED, if v { "true" } else { "false" })
    }

    /// App id of the window that counts now (focused, on the panel), empty when none.
    #[zbus(property(emits_changed_signal = "false"))]
    fn focused_app(&self) -> String {
        self.lock().focused_app.clone()
    }

    /// App ids of the open windows, sorted (to pick a rule from).
    #[zbus(property(emits_changed_signal = "false"))]
    fn open_apps(&self) -> Vec<String> {
        self.lock().open_apps.clone()
    }

    /// The rule applied now, its app pattern; empty when the compositor config applies.
    #[zbus(property(emits_changed_signal = "false"))]
    fn active_rule(&self) -> String {
        self.lock().active_rule.clone()
    }

    /// (ICC id or "", HDR mode or "") applied now; "" where the compositor config applies.
    #[zbus(property(emits_changed_signal = "false"))]
    fn applied(&self) -> (String, String) {
        let p = self.lock().applied;
        (
            p.icc.map_or("", FactoryIcc::id).into(),
            p.hdr.map_or("", display::HdrMode::as_str).into(),
        )
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn connected(&self) -> bool {
        self.lock().connected
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn last_error(&self) -> String {
        self.lock().last_error.clone()
    }

    #[zbus(property(emits_changed_signal = "const"))]
    fn output(&self) -> String {
        self.lock().output.clone()
    }

    /// How long focus must stay before the profile switches.
    #[zbus(property(emits_changed_signal = "const"))]
    fn hold_ms(&self) -> u32 {
        u32::try_from(self.lock().hold.as_millis()).unwrap_or(u32::MAX)
    }

    /// The folder the ICC files are read from, empty when none was found.
    #[zbus(property(emits_changed_signal = "const"))]
    fn icc_dir(&self) -> String {
        self.lock()
            .icc_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;

    #[test]
    fn record_round_trips_and_disappears_once_restored() {
        let dir = std::env::temp_dir().join(format!("g14d-display-test-{}", std::process::id()));
        let path = dir.join("display-overrides");
        let cur: Overrides = [
            Some("\"/i/a b.icm\"".into()),
            Some("\"srgb\"".into()),
            Some("\"off\"".into()),
        ];
        let orig: Overrides = [None, None, Some("\"auto\"".into())];
        write_record(&path, &cur, &orig).unwrap();
        assert_eq!(read_record(&path), (cur, orig.clone()));
        write_record(&path, &orig, &orig).unwrap();
        assert!(!path.exists());
        assert_eq!(read_record(&path), ([None, None, None], [None, None, None]));
        std::fs::remove_dir_all(dir).ok();
    }

    /// A stand-in compositor: answers each request line from `reply`, and records the requests.
    fn fake_compositor(
        dir: &Path,
        reply: impl Fn(&str) -> String + Send + 'static,
    ) -> (PathBuf, Arc<Mutex<Vec<String>>>) {
        let sock = dir.join("umbriel.sock");
        let _ = std::fs::remove_file(&sock);
        let l = UnixListener::bind(&sock).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        thread::spawn(move || {
            for c in l.incoming() {
                let Ok(mut c) = c else { return };
                let mut line = String::new();
                BufReader::new(c.try_clone().unwrap())
                    .read_line(&mut line)
                    .unwrap();
                log.lock().unwrap().push(line.trim().to_string());
                let _ = c.write_all(reply(line.trim()).as_bytes());
            }
        });
        (sock, seen)
    }

    #[test]
    fn talks_the_socket_protocol() {
        let dir = std::env::temp_dir().join(format!("g14d-display-sock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (sock, seen) = fake_compositor(&dir, |req| {
            if req.contains("output.eDP-1.hdr") && req.contains("config-get") {
                r#"{"ok":{"override":true,"value":"auto"}}"#.into()
            } else if req.contains("config-get") && req.contains("sdr_gamut") {
                r#"{"ok":{"override":false,"value":"native"}}"#.into()
            } else if req.contains("config-get") {
                r#"{"err":"unknown config key: output.eDP-1.color_profile"}"#.into()
            } else if req.contains("bogus") {
                r#"{"err":"ignoring output.eDP-1.hdr \"bogus\""}"#.into()
            } else {
                "{\"ok\":null}\n".into()
            }
        });
        assert_eq!(
            read_overrides(&sock, "eDP-1").unwrap(),
            [None, None, Some("\"auto\"".into())]
        );
        request(&sock, "config-set", &["output.eDP-1.hdr", "\"off\""]).unwrap();
        let e = request(&sock, "config-set", &["output.eDP-1.hdr", "\"bogus\""]).unwrap_err();
        assert!(e.starts_with("ignoring"), "{e}");
        let log = seen.lock().unwrap();
        assert_eq!(
            log[0],
            r#"{"cmd":"config-get","args":["output.eDP-1.color_profile"]}"#
        );
        assert_eq!(
            log[3],
            r#"{"cmd":"config-set","args":["output.eDP-1.hdr","\"off\""]}"#
        );
        drop(log);
        std::fs::remove_dir_all(dir).ok();
    }
}
