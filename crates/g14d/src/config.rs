//! Locations and the plain `key = value` config and state files (no TOML parser: the workspace keeps its
//! dependencies to zbus).
//!
//! - config: `$XDG_CONFIG_HOME/g14d/config` (default `~/.config/g14d/config`), written by the user;
//! - state: `$XDG_STATE_HOME/g14d/state` (default `~/.local/state/g14d/state`), written by the daemon;
//! - runtime: `$XDG_RUNTIME_DIR/g14d/` for the generated filter-chain config and its log.
//!
//! `G14D_CONFIG_DIR`, `G14D_STATE_DIR` and `G14D_RUNTIME_DIR` override the three directories (tests use them).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

fn dir(override_var: &str, xdg_var: &str, home_fallback: &str) -> PathBuf {
    if let Some(d) = env::var_os(override_var) {
        return PathBuf::from(d);
    }
    let base = env::var_os(xdg_var).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env::var_os("HOME").unwrap_or_default()).join(home_fallback)
    });
    base.join("g14d")
}

pub fn config_dir() -> PathBuf {
    dir("G14D_CONFIG_DIR", "XDG_CONFIG_HOME", ".config")
}

pub fn state_dir() -> PathBuf {
    dir("G14D_STATE_DIR", "XDG_STATE_HOME", ".local/state")
}

pub fn runtime_dir() -> PathBuf {
    if let Some(d) = env::var_os("G14D_RUNTIME_DIR") {
        return PathBuf::from(d);
    }
    // Without XDG_RUNTIME_DIR there is no PipeWire session either; /tmp keeps the error readable.
    PathBuf::from(env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| "/tmp".into())).join("g14d")
}

/// Parse `key = value` lines; `#` starts a comment line; later keys win. Unparsable lines are returned as errors with
/// their line number so a typo is reported instead of silently ignored.
pub fn parse(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(format!(
                "line {}: expected `key = value`, got `{line}`",
                n + 1
            ));
        };
        out.insert(k.trim().to_string(), v.trim().to_string());
    }
    Ok(out)
}

pub fn read(path: &Path) -> io::Result<BTreeMap<String, String>> {
    match fs::read_to_string(path) {
        Ok(t) => parse(&t).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {e}", path.display()),
            )
        }),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(e) => Err(e),
    }
}

/// Serializes the read-change-write of the state file (speaker, mic and camera all write it).
static STATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Set one key of the daemon's state file (read, change, write; serialized, since the speaker and the mic both
/// write it).
pub fn set_state(path: &Path, key: &str, value: &str) -> io::Result<()> {
    let _g = STATE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut state = read(path).unwrap_or_default();
    state.insert(key.into(), value.into());
    write(path, "written by g14d", &state)
}

/// Remove one key of the daemon's state file (nothing when it is not there).
pub fn remove_state(path: &Path, key: &str) -> io::Result<()> {
    let _g = STATE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut state = read(path).unwrap_or_default();
    if state.remove(key).is_some() {
        write(path, "written by g14d", &state)?;
    }
    Ok(())
}

/// Write `key = value` lines atomically (temp file + rename).
pub fn write(path: &Path, header: &str, values: &BTreeMap<String, String>) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut text = format!("# {header}\n");
    for (k, v) in values {
        text.push_str(&format!("{k} = {v}\n"));
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, text)?;
    fs::rename(tmp, path)
}

/// Speaker settings from the config file.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerSettings {
    /// Start the filter-chain at all (`speaker.enabled`, default true).
    pub enabled: bool,
    /// Sink the processed audio goes to (`speaker.sink`, default the GA403WM speakers).
    pub sink: String,
    /// Prefix of the filter's node names (`speaker.node_prefix`, default `g14d.speaker`).
    pub node_prefix: String,
    /// Name of the virtual sink (`speaker.description`, default `G14 Speakers`).
    pub description: String,
    /// Directory holding `libg14d_dsp.so` (`speaker.ladspa_path`); default: the first of next to the g14d binary,
    /// `<prefix>/lib/ladspa` for a binary in `<prefix>/bin`, and `/usr/lib/ladspa` that has it.
    pub ladspa_path: PathBuf,
}

impl SpeakerSettings {
    pub fn from_map(m: &BTreeMap<String, String>) -> Result<Self, String> {
        let target = g14d_core::filter_chain::Target::ga403wm_speakers();
        let get = |k: &str| m.get(k).cloned();
        let enabled = match get("speaker.enabled").as_deref() {
            None | Some("true") => true,
            Some("false") => false,
            Some(v) => {
                return Err(format!(
                    "speaker.enabled: expected true or false, got `{v}`"
                ));
            }
        };
        Ok(Self {
            enabled,
            sink: get("speaker.sink").unwrap_or(target.sink),
            node_prefix: get("speaker.node_prefix").unwrap_or(target.node_prefix),
            description: get("speaker.description").unwrap_or(target.description),
            ladspa_path: get("speaker.ladspa_path")
                .map(PathBuf::from)
                .unwrap_or_else(default_ladspa_path),
        })
    }
}

fn default_ladspa_path() -> PathBuf {
    find_plugin(&format!("{}.so", g14d_core::filter_chain::dsp::PLUGIN))
}

/// The first [`ladspa_candidates`] directory holding `plugin`, else `/usr/lib/ladspa`.
fn find_plugin(plugin: &str) -> PathBuf {
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    ladspa_candidates(exe_dir.as_deref())
        .into_iter()
        .find(|d| d.join(plugin).exists())
        .unwrap_or_else(|| PathBuf::from("/usr/lib/ladspa"))
}

/// Where the plugin is looked for: next to the binary (a cargo build), `<prefix>/lib/ladspa` for a binary in
/// `<prefix>/bin` (`~/.local` installs), then the system directory.
fn ladspa_candidates(exe_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(dir) = exe_dir {
        out.push(dir.to_path_buf());
        if let Some(prefix) = dir.parent() {
            out.push(prefix.join("lib/ladspa"));
        }
    }
    out.push(PathBuf::from("/usr/lib/ladspa"));
    out
}

/// File name of the mic plugin (crate g14d-mic).
pub const MIC_PLUGIN: &str = "libg14d_mic.so";

/// Microphone settings from the config file.
#[derive(Debug, Clone, PartialEq)]
pub struct MicSettings {
    /// Run the "G14 Mic" filter-chain at all (`mic.enabled`, default true). Whether it suppresses noise is the
    /// `Enabled` D-Bus property, kept in the state file.
    pub run: bool,
    /// Name of the virtual source (`mic.node_name`, default `g14d.mic`); the capture stream is `<name>.capture`.
    pub node_name: String,
    /// Its description (`mic.description`, default `G14 Mic`).
    pub description: String,
    /// The plugin (`mic.plugin`); default `libg14d_mic.so` looked for like the speaker plugin.
    pub plugin: PathBuf,
    /// Where the monitor plays (`mic.monitor_target`, a sink's node name); empty: the default output.
    pub monitor_target: String,
}

impl MicSettings {
    pub fn from_map(m: &BTreeMap<String, String>) -> Result<Self, String> {
        let get = |k: &str| m.get(k).cloned();
        let run = match get("mic.enabled").as_deref() {
            None | Some("true") => true,
            Some("false") => false,
            Some(v) => return Err(format!("mic.enabled: expected true or false, got `{v}`")),
        };
        Ok(Self {
            run,
            node_name: get("mic.node_name").unwrap_or_else(|| "g14d.mic".into()),
            description: get("mic.description").unwrap_or_else(|| "G14 Mic".into()),
            plugin: get("mic.plugin")
                .map(PathBuf::from)
                .unwrap_or_else(|| find_plugin(MIC_PLUGIN).join(MIC_PLUGIN)),
            monitor_target: get("mic.monitor_target").unwrap_or_default(),
        })
    }
}

/// "G14 Camera" settings from the config file.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraSettings {
    /// Offer the virtual camera at all (`camera.enabled`, default true). Without the v4l2loopback device nothing runs.
    pub run: bool,
    /// Picture size (`camera.size`): `1280x720` (default) or `1920x1080`.
    pub size: String,
    /// The process (`camera.program`); default `g14d-camera` next to the g14d binary.
    pub program: PathBuf,
}

impl CameraSettings {
    pub fn from_map(m: &BTreeMap<String, String>) -> Result<Self, String> {
        let get = |k: &str| m.get(k).cloned();
        let run = match get("camera.enabled").as_deref() {
            None | Some("true") => true,
            Some("false") => false,
            Some(v) => {
                return Err(format!("camera.enabled: expected true or false, got `{v}`"));
            }
        };
        let size = get("camera.size").unwrap_or_else(|| "1280x720".into());
        if !["1280x720", "1920x1080"].contains(&size.as_str()) {
            return Err(format!(
                "camera.size: expected 1280x720 or 1920x1080, got `{size}`"
            ));
        }
        Ok(Self {
            run,
            size,
            program: get("camera.program").map_or_else(
                || {
                    env::current_exe()
                        .ok()
                        .and_then(|p| p.parent().map(|d| d.join("g14d-camera")))
                        .unwrap_or_else(|| "g14d-camera".into())
                },
                PathBuf::from,
            ),
        })
    }
}

/// Per-app display profile settings from the config file (the rules themselves are in the state file, set over D-Bus).
#[derive(Debug, Clone, PartialEq)]
pub struct DisplaySettings {
    /// Follow focus at all (`display.enabled`, default true). Off: g14d never talks to the compositor.
    pub run: bool,
    /// The compositor output the profiles apply to (`display.output`, default `eDP-1`, the GA403WM panel).
    pub output: String,
    /// How long an app must keep focus before its profile applies (`display.hold_ms`, default 1000): an HDR switch
    /// blanks the OLED for about 1.2 s, so a quick Alt-Tab must not cause one.
    pub hold: std::time::Duration,
    /// Folder of the factory `.icm` files (`display.icc_dir`); default the first of `$XDG_DATA_HOME/g14d/icc` and
    /// `$XDG_DATA_HOME/g14d/backup/linux-migration-backup/icc` that exists. They stay on this machine only.
    pub icc_dir: Option<PathBuf>,
}

impl DisplaySettings {
    pub fn from_map(m: &BTreeMap<String, String>) -> Result<Self, String> {
        let get = |k: &str| m.get(k).cloned();
        let run = match get("display.enabled").as_deref() {
            None | Some("true") => true,
            Some("false") => false,
            Some(v) => {
                return Err(format!(
                    "display.enabled: expected true or false, got `{v}`"
                ));
            }
        };
        let hold_ms = match get("display.hold_ms") {
            None => 1000,
            Some(v) => v
                .parse::<u64>()
                .ok()
                .filter(|ms| *ms <= 60_000)
                .ok_or_else(|| format!("display.hold_ms: expected 0 to 60000, got `{v}`"))?,
        };
        let icc_dir = get("display.icc_dir").map(PathBuf::from).or_else(|| {
            let data = env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(env::var_os("HOME").unwrap_or_default()).join(".local/share")
                });
            [
                data.join("g14d/icc"),
                data.join("g14d/backup/linux-migration-backup/icc"),
            ]
            .into_iter()
            .find(|d| d.is_dir())
        });
        Ok(Self {
            run,
            output: get("display.output").unwrap_or_else(|| "eDP-1".into()),
            hold: std::time::Duration::from_millis(hold_ms),
            icc_dir,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_keys_comments_and_reports_bad_lines() {
        let m = parse("# c\n speaker.sink = a.b \n\nspeaker.enabled=false\n").unwrap();
        assert_eq!(m["speaker.sink"], "a.b");
        assert_eq!(m["speaker.enabled"], "false");
        assert!(parse("oops\n").unwrap_err().contains("line 1"));
    }

    #[test]
    fn speaker_defaults_and_overrides() {
        let d = SpeakerSettings::from_map(&BTreeMap::new()).unwrap();
        assert!(d.enabled);
        assert_eq!(d.sink, "alsa_output.pci-0000_65_00.6.analog-stereo");
        let m = parse("speaker.sink = x\nspeaker.enabled = false").unwrap();
        let s = SpeakerSettings::from_map(&m).unwrap();
        assert_eq!((s.sink.as_str(), s.enabled), ("x", false));
        assert!(SpeakerSettings::from_map(&parse("speaker.enabled = yes").unwrap()).is_err());
    }

    #[test]
    fn ladspa_is_looked_for_beside_the_binary_then_under_the_prefix() {
        let c = ladspa_candidates(Some(Path::new("/home/u/.local/bin")));
        assert_eq!(
            c,
            [
                PathBuf::from("/home/u/.local/bin"),
                PathBuf::from("/home/u/.local/lib/ladspa"),
                PathBuf::from("/usr/lib/ladspa")
            ]
        );
    }

    #[test]
    fn mic_defaults_and_overrides() {
        let d = MicSettings::from_map(&BTreeMap::new()).unwrap();
        assert!(d.run);
        assert_eq!(
            (d.node_name.as_str(), d.description.as_str()),
            ("g14d.mic", "G14 Mic")
        );
        assert!(d.plugin.ends_with(MIC_PLUGIN));
        let m = parse("mic.enabled = false\nmic.plugin = /x/p.so").unwrap();
        let s = MicSettings::from_map(&m).unwrap();
        assert_eq!((s.run, s.plugin), (false, PathBuf::from("/x/p.so")));
    }

    #[test]
    fn camera_defaults_and_overrides() {
        let d = CameraSettings::from_map(&BTreeMap::new()).unwrap();
        assert!(d.run && d.program.ends_with("g14d-camera"));
        assert_eq!(d.size, "1280x720");
        assert!(CameraSettings::from_map(&parse("camera.size = 4k").unwrap()).is_err());
        assert!(CameraSettings::from_map(&parse("camera.enabled = 1").unwrap()).is_err());
    }

    #[test]
    fn display_defaults_and_overrides() {
        let d = DisplaySettings::from_map(&BTreeMap::new()).unwrap();
        assert!(d.run);
        assert_eq!((d.output.as_str(), d.hold.as_millis()), ("eDP-1", 1000));
        let m =
            parse("display.enabled = false\ndisplay.hold_ms = 250\ndisplay.icc_dir = /x").unwrap();
        let s = DisplaySettings::from_map(&m).unwrap();
        assert_eq!(
            (s.run, s.hold.as_millis(), s.icc_dir),
            (false, 250, Some(PathBuf::from("/x")))
        );
        assert!(DisplaySettings::from_map(&parse("display.hold_ms = soon").unwrap()).is_err());
    }

    #[test]
    fn write_then_read_round_trips() {
        let dir = env::temp_dir().join(format!("g14d-config-test-{}", std::process::id()));
        let path = dir.join("state");
        let mut m = BTreeMap::new();
        m.insert("speaker.preset".to_string(), "movie-detailed".to_string());
        write(&path, "test", &m).unwrap();
        assert_eq!(read(&path).unwrap(), m);
        fs::remove_dir_all(dir).unwrap();
    }
}
