//! `g14 defaults …`: make "G14 Mic" and "G14 Camera" what apps use by default (`MakeDefault` of the daemon's
//! `dev.thanhnn.G14d1.Mic` and `dev.thanhnn.G14d1.Camera`).

use zbus::proxy;

pub const USAGE: &str = "
  g14 defaults                   whether G14 Mic and G14 Camera are the defaults, and what each browser does
  g14 defaults mic on|off        G14 Mic as the default input (off: the input before is the default again)
  g14 defaults camera on|off     G14 Camera first in Edge, Chrome, Chromium, Brave, Vivaldi (off: their order before)";

#[proxy(
    interface = "dev.thanhnn.G14d1.Mic",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
trait Mic {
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
trait Camera {
    #[zbus(property)]
    fn make_default(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_make_default(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn default_browsers(&self) -> zbus::Result<Vec<(String, String)>>;
}

/// What a browser state from `DefaultBrowsers` means.
pub fn browser_state(s: &str) -> &str {
    match s {
        "first" => "G14 Camera first",
        "waiting" => "open: G14 Camera first once it is fully closed (also from the background)",
        "own" => "its own order",
        other => other,
    }
}

fn on_off(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

pub fn run(args: &[&str]) -> Result<(), String> {
    match args {
        [] | ["mic" | "camera", "on" | "off"] => {}
        _ => return Err(format!("usage:{USAGE}")),
    }
    zbus::block_on(async {
        let conn = zbus::Connection::session().await?;
        let mic = MicProxy::new(&conn).await?;
        let camera = CameraProxy::new(&conn).await?;
        match args {
            ["mic", v] => mic.set_make_default(*v == "on").await?,
            ["camera", v] => camera.set_make_default(*v == "on").await?,
            _ => {}
        }
        let source = mic.default_source().await?;
        println!(
            "mic     {} (default input now: {})",
            on_off(mic.make_default().await?),
            if source.is_empty() {
                "none set"
            } else {
                &source
            }
        );
        println!("camera  {}", on_off(camera.make_default().await?));
        for (browser, state) in camera.default_browsers().await? {
            println!("  {browser:<20} {}", browser_state(&state));
        }
        Ok(())
    })
    .map_err(|e: zbus::Error| match e {
        zbus::Error::MethodError(_, Some(msg), _) => msg,
        e if e.to_string().contains("UnknownProperty") => {
            "the running g14d is older than this g14 (no default-device settings): restart it"
                .into()
        }
        e => format!("g14d: {e}"),
    })
}
