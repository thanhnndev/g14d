//! The speaker filter-chain: a `pipewire -c filter-chain.conf` child process with a private config directory, the
//! same way PipeWire's own `filter-chain.service` runs, and preset switches sent to it with `pw-cli set-param`.
//!
//! Nothing outside `$XDG_RUNTIME_DIR/g14d` is written, and the default sink is not changed. The child is started with
//! `PR_SET_PDEATHSIG`, so it stops when the daemon dies, even on SIGKILL.

use crate::config::SpeakerSettings;
use g14d_core::SpeakerPreset;
use g14d_core::filter_chain::{Target, props_json, render, switch_steps};
use std::fs;
use std::io;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

/// Graph rate the runtime coefficients are computed for. This machine's PipeWire runs at 48 kHz only
/// (docs/baseline.md); reading the actual rate is tracked in ROADMAP.
pub const GRAPH_RATE: f64 = 48_000.0;
/// Stock config that loads `filter-chain.conf.d/*.conf`.
const STOCK_CONFIG: &str = "/usr/share/pipewire/filter-chain.conf";
const START_TIMEOUT: Duration = Duration::from_secs(5);
const STALE_TIMEOUT: Duration = Duration::from_secs(3);

unsafe extern "C" {
    fn prctl(option: i32, arg2: u64, arg3: u64, arg4: u64, arg5: u64) -> i32;
}
const PR_SET_PDEATHSIG: i32 = 1;
const SIGTERM: u64 = 15;

/// Node id of the node called `name`, from `pw-cli ls Node` output.
pub fn find_node_id(ls_output: &str, name: &str) -> Option<u32> {
    let wanted = format!("node.name = \"{name}\"");
    let mut id = None;
    for line in ls_output.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("id ") {
            id = rest.split(',').next().and_then(|n| n.trim().parse().ok());
        } else if t == wanted {
            return id;
        }
    }
    None
}

pub(crate) fn node_id(name: &str) -> io::Result<Option<u32>> {
    let out = Command::new("pw-cli").args(["ls", "Node"]).output()?;
    Ok(find_node_id(&String::from_utf8_lossy(&out.stdout), name))
}

pub struct FilterChain {
    child: Child,
    node_id: u32,
    dir: PathBuf,
}

impl FilterChain {
    /// Write the config for `preset`, start the filter-chain and wait for its sink node.
    pub fn start(
        settings: &SpeakerSettings,
        preset: SpeakerPreset,
        runtime_dir: &Path,
    ) -> io::Result<Self> {
        let target = Target {
            sink: settings.sink.clone(),
            node_prefix: settings.node_prefix.clone(),
            description: settings.description.clone(),
        };
        let input = format!("{}.input", target.node_prefix);
        // A filter-chain of a daemon that just stopped takes a moment to go away (restart); anything that stays is
        // another instance and must not be duplicated.
        wait_gone(&input)?;
        let pw_dir = runtime_dir.join("pw");
        let (child, id) = spawn(
            &pw_dir,
            "g14d.conf",
            &render(&preset.chain_or_flat(), &target),
            &[("LADSPA_PATH", settings.ladspa_path.as_os_str())],
            &runtime_dir.join("filter-chain.log"),
            &input,
        )?;
        Ok(Self {
            child,
            node_id: id,
            dir: runtime_dir.to_path_buf(),
        })
    }

    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn node_id(&self) -> u32 {
        self.node_id
    }

    /// Switch the running filter to `preset` with the click-free fade sequence. Blocks for about 120 ms.
    pub fn switch(&mut self, preset: SpeakerPreset) -> io::Result<()> {
        for step in switch_steps(&preset.chain_or_flat(), GRAPH_RATE) {
            set_props(self.node_id, &props_json(&step.controls))?;
            if step.wait_ms > 0 {
                sleep(Duration::from_millis(u64::from(step.wait_ms)));
            }
        }
        Ok(())
    }
}

/// Start `pipewire -c filter-chain.conf` with a private config dir `pw_dir` holding `conf` (as
/// `filter-chain.conf.d/<conf_name>`), its output in `log`, and wait for the node `wait_for`. The child gets
/// `PR_SET_PDEATHSIG`. Returns it and the node's id.
/// Stop `cmd`'s child when the daemon dies (also on SIGKILL).
pub(crate) fn die_with_parent(cmd: &mut Command) {
    // SAFETY: prctl is async-signal-safe and only affects the child about to exec.
    unsafe {
        cmd.pre_exec(|| {
            if prctl(PR_SET_PDEATHSIG, SIGTERM, 0, 0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

pub(crate) fn spawn(
    pw_dir: &Path,
    conf_name: &str,
    conf: &str,
    env: &[(&str, &std::ffi::OsStr)],
    log: &Path,
    wait_for: &str,
) -> io::Result<(Child, u32)> {
    fs::create_dir_all(pw_dir.join("filter-chain.conf.d"))?;
    fs::copy(STOCK_CONFIG, pw_dir.join("filter-chain.conf"))?;
    fs::write(pw_dir.join("filter-chain.conf.d").join(conf_name), conf)?;
    let log_file = fs::File::create(log)?;

    let mut cmd = Command::new("pipewire");
    cmd.args(["-c", "filter-chain.conf"])
        .env("PIPEWIRE_CONFIG_DIR", pw_dir)
        .envs(env.iter().copied())
        .stdin(Stdio::null())
        .stdout(log_file.try_clone()?)
        .stderr(log_file);
    die_with_parent(&mut cmd);
    let mut child = cmd.spawn()?;

    let deadline = Instant::now() + START_TIMEOUT;
    loop {
        if let Some(status) = child.try_wait()? {
            return Err(io::Error::other(format!(
                "filter-chain exited with {status}; see {}",
                log.display()
            )));
        }
        if let Some(id) = node_id(wait_for)? {
            return Ok((child, id));
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("node {wait_for} did not appear"),
            ));
        }
        sleep(Duration::from_millis(100));
    }
}

/// Wait up to a few seconds for a node called `name` left by a daemon that just stopped to go away; an error if it
/// stays (another instance is running).
pub(crate) fn wait_gone(name: &str) -> io::Result<()> {
    let gone_by = Instant::now() + STALE_TIMEOUT;
    while node_id(name)?.is_some() && Instant::now() < gone_by {
        sleep(Duration::from_millis(100));
    }
    if let Some(id) = node_id(name)? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "node {name} already exists (id {id}): another g14d or filter-chain is running"
            ),
        ));
    }
    Ok(())
}

/// `pw-cli set-param <id> Props <json>`.
pub(crate) fn set_props(id: u32, json: &str) -> io::Result<()> {
    let status = Command::new("pw-cli")
        .args(["set-param", &id.to_string(), "Props", json])
        .stdout(Stdio::null())
        .status()?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "pw-cli set-param failed: {status}"
        )));
    }
    Ok(())
}

impl Drop for FilterChain {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(self.dir.join("pw"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_node_ids_in_pw_cli_output() {
        let out = "\tid 31, type PipeWire:Interface:Node/3\n \t\tnode.name = \"a.b\"\n\
                   \tid 84, type PipeWire:Interface:Node/3\n \t\tfactory.id = \"19\"\n \t\tnode.name = \"g14d.speaker.input\"\n";
        assert_eq!(find_node_id(out, "g14d.speaker.input"), Some(84));
        assert_eq!(find_node_id(out, "a.b"), Some(31));
        assert_eq!(find_node_id(out, "g14d.speaker"), None);
    }
}
