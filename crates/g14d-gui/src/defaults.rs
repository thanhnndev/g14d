//! "Default devices" (General page): G14 Mic and G14 Camera as what apps use by default. Served by the daemon as
//! `MakeDefault` of its Mic and Camera interfaces (crates/g14d/src/mic.rs, camera.rs); an older daemon without them
//! gives [`Unavailable::NotInstalled`].

use zbus::{Connection, proxy};

use crate::dbus::Unavailable;

#[proxy(
    interface = "dev.thanhnn.G14d1.Mic",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
trait MicDefault {
    #[zbus(property)]
    fn make_default(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_make_default(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn default_source(&self) -> zbus::Result<String>;
}

#[proxy(
    interface = "dev.thanhnn.G14d1.Camera",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
trait CameraDefault {
    #[zbus(property)]
    fn make_default(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_make_default(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn default_browsers(&self) -> zbus::Result<Vec<(String, String)>>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct DefaultsState {
    pub mic: bool,
    /// Node name of the default input now.
    pub source: String,
    pub camera: bool,
    /// (browser, `first` | `waiting` | `own`), and (`error`, text) when writing a profile failed.
    pub browsers: Vec<(String, String)>,
}

impl DefaultsState {
    /// One line on the default input now.
    pub fn mic_line(&self) -> String {
        match self.source.as_str() {
            "g14d.mic" => "Apps record from G14 Mic unless they are set to another input.".into(),
            "" => "No default input is set.".into(),
            s if self.mic => format!("The default input is {s}: G14 Mic is not running yet."),
            s => format!("The default input is {s}."),
        }
    }
}

/// What a browser does now, for the page.
pub fn browser_line(state: &str) -> &str {
    match state {
        "first" => "G14 Camera first",
        "waiting" => "open: G14 Camera first once it is fully closed",
        "own" => "its own camera order",
        other => other,
    }
}

pub async fn load(conn: Connection) -> Result<DefaultsState, Unavailable> {
    let f = Unavailable::from;
    let m = MicDefaultProxy::new(&conn).await.map_err(f)?;
    let c = CameraDefaultProxy::new(&conn).await.map_err(f)?;
    Ok(DefaultsState {
        mic: m.make_default().await.map_err(f)?,
        source: m.default_source().await.map_err(f)?,
        camera: c.make_default().await.map_err(f)?,
        browsers: c.default_browsers().await.map_err(f)?,
    })
}

#[derive(Debug, Clone)]
pub enum DefaultsWrite {
    Mic(bool),
    Camera(bool),
}

pub async fn apply(conn: Connection, w: DefaultsWrite) -> Result<(), String> {
    let e = |e: zbus::Error| format!("Default devices: {e}");
    match w {
        DefaultsWrite::Mic(v) => MicDefaultProxy::new(&conn)
            .await
            .map_err(e)?
            .set_make_default(v)
            .await
            .map_err(e),
        DefaultsWrite::Camera(v) => CameraDefaultProxy::new(&conn)
            .await
            .map_err(e)?
            .set_make_default(v)
            .await
            .map_err(e),
    }
}

/// Sample state for screenshots (`G14D_GUI_DEMO`).
pub fn demo() -> DefaultsState {
    DefaultsState {
        mic: true,
        source: "g14d.mic".into(),
        camera: true,
        browsers: vec![
            ("Google Chrome".into(), "first".into()),
            ("Microsoft Edge".into(), "waiting".into()),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines() {
        let mut s = demo();
        assert!(s.mic_line().starts_with("Apps record from G14 Mic"));
        s.source = "alsa_input.x".into();
        assert!(s.mic_line().contains("not running"));
        s.mic = false;
        assert_eq!(s.mic_line(), "The default input is alsa_input.x.");
        assert_eq!(
            browser_line("waiting"),
            "open: G14 Camera first once it is fully closed"
        );
    }
}
