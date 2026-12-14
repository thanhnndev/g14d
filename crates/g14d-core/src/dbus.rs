//! D-Bus names shared by the daemon (`g14d`) and its clients (`g14`, tray, GUI). Kept here so they cannot drift; the
//! interfaces themselves live in the daemon crate.

/// Well-known bus name on the session bus (reverse DNS of thanhnn.dev).
pub const NAME: &str = "dev.thanhnn.G14d";
/// Object path of the daemon.
pub const PATH: &str = "/dev/thanhnn/G14d";
/// Daemon-wide interface: version.
pub const DAEMON_INTERFACE: &str = "dev.thanhnn.G14d1";
/// Speaker interface: presets and the filter-chain state.
pub const SPEAKER_INTERFACE: &str = "dev.thanhnn.G14d1.Speaker";
/// Display interface: per-app ICC and HDR rules applied through the compositor.
pub const DISPLAY_INTERFACE: &str = "dev.thanhnn.G14d1.Display";
