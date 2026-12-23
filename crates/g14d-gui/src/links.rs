//! The author's credit and links (About), and opening a link in the user's browser: the XDG desktop portal
//! (`org.freedesktop.portal.OpenURI`), else `xdg-open`. The GUI runs as the user, never as root.

use std::collections::HashMap;
use std::path::PathBuf;
use zbus::Connection;
use zbus::Variant;

pub const AUTHOR: &str = "thanhnndev";
pub const PROFILE: &str = "https://github.com/thanhnndev";
pub const REPOSITORY: &str = "https://github.com/thanhnndev/g14d";
/// The sister app: text, links, colours and regions of the frozen screen.
pub const CLICK_TO_DO: &str = "https://github.com/thanhnndev/click-to-do-linux";
pub const SPONSORS: &str = "https://github.com/sponsors/thanhnndev";
pub const KO_FI: &str = "https://ko-fi.com/thanhnndev";
pub const LICENSE: &str = "MIT";

/// `https://github.com/x` → `github.com/x`, for showing.
pub fn shown(url: &str) -> &str {
    url.trim_start_matches("https://")
}

/// Open `url` (only `https://` links) in the user's browser. The error names the link, so it can be copied by hand.
pub async fn open(conn: Option<Connection>, url: &'static str) -> Result<(), String> {
    if !url.starts_with("https://") {
        return Err(format!("not a web link: {url}"));
    }
    let portal = match &conn {
        Some(c) => c
            .call_method(
                Some("org.freedesktop.portal.Desktop"),
                "/org/freedesktop/portal/desktop",
                Some("org.freedesktop.portal.OpenURI"),
                "OpenURI",
                &("", url, HashMap::<&str, Variant<'_>>::new()),
            )
            .await
            .map(drop)
            .map_err(|e| e.to_string()),
        None => Err("no session bus".into()),
    };
    if portal.is_ok() {
        return Ok(());
    }
    match std::process::Command::new("xdg-open")
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        // reaped by a thread so it never lingers as a zombie
        Ok(mut child) => {
            std::thread::spawn(move || child.wait());
            Ok(())
        }
        Err(e) => Err(format!(
            "cannot open {url} (portal: {}; xdg-open: {e})",
            portal.unwrap_err()
        )),
    }
}

/// Click to Do, if it is installed: on the `PATH`, or where `cargo install --root ~/.local` puts it (the session's `PATH`
/// may lack that).
pub fn click_to_do() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/bin"));
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path)
        .chain(home)
        .map(|d| d.join("click-to-do"))
        .find(|p| p.is_file())
}

/// Start it once this window is gone, so that the frozen screen shows what was behind.
pub fn start_click_to_do() -> Result<(), String> {
    let exe = click_to_do().ok_or("Click to Do is not installed")?;
    std::process::Command::new("sh")
        .args(["-c", "sleep 0.4; exec \"$0\" capture"])
        .arg(&exe)
        .stdin(std::process::Stdio::null())
        .spawn()
        .map(drop)
        .map_err(|e| format!("cannot start {}: {e}", exe.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_are_the_authors_and_open_only_https() {
        for u in [PROFILE, REPOSITORY, CLICK_TO_DO, SPONSORS, KO_FI] {
            assert!(u.starts_with("https://") && u.contains(AUTHOR), "{u}");
        }
        assert_eq!(shown(SPONSORS), "github.com/sponsors/thanhnndev");
        let r = zbus::block_on(open(None, "file:///etc/passwd"));
        assert!(r.is_err());
    }
}
