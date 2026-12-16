//! `g14 camera …`: the virtual webcam "G14 Camera" in the g14d daemon, session bus `dev.thanhnn.G14d1.Camera`.

use std::collections::BTreeMap;
use zbus::proxy;

pub const USAGE: &str = "
  g14 camera status              G14 Camera: settings, whether the webcam is on, frame rate, NPU time
  g14 camera blur on|off|<0-100> background blur, or its strength in %
  g14 camera framing on|off      keep the head in the middle of the picture
  g14 camera light on|off|<0-100>  light on the person, or its strength in %
  g14 camera mirror on|off       swap left and right, as in a mirror (apps get it so too)
  g14 camera private on|off      without the NPU: blur everything (on) or show the plain picture (off)
  g14 camera inputs              the webcams that can be the input
  g14 camera input <device>      use /dev/videoN; `-` for the built-in colour camera";

#[proxy(
    interface = "dev.thanhnn.G14d1.Camera",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
trait Camera {
    fn input_devices(&self) -> zbus::Result<Vec<(String, String)>>;
    fn stats(&self) -> zbus::Result<BTreeMap<String, f64>>;
    #[zbus(property)]
    fn blur(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_blur(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn strength(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn set_strength(&self, v: f64) -> zbus::Result<()>;
    #[zbus(property)]
    fn framing(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_framing(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn light(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_light(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn light_strength(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn set_light_strength(&self, v: f64) -> zbus::Result<()>;
    #[zbus(property)]
    fn mirror(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_mirror(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn private(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_private(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn input_device(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn set_input_device(&self, v: &str) -> zbus::Result<()>;
    #[zbus(property)]
    fn state(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn active_engine(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn last_error(&self) -> zbus::Result<String>;
}

#[derive(Debug, PartialEq)]
enum Level {
    On(bool),
    Percent(f64),
}

fn level(v: &str) -> Option<Level> {
    match v {
        "on" => Some(Level::On(true)),
        "off" => Some(Level::On(false)),
        _ => {
            let p: f64 = v.trim_end_matches('%').parse().ok()?;
            (0.0..=100.0).contains(&p).then_some(Level::Percent(p))
        }
    }
}

fn on_off(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

pub fn run(args: &[&str]) -> Result<(), String> {
    let usage = || format!("usage:{USAGE}");
    // Parse before connecting, so a typo is a usage error even without the daemon.
    let mut value = None;
    match args {
        ["status"]
        | ["inputs"]
        | ["input", _]
        | ["private" | "framing" | "mirror", "on" | "off"] => {}
        ["blur" | "light", v] => value = Some(level(v).ok_or_else(usage)?),
        _ => return Err(usage()),
    }
    zbus::block_on(async {
        let conn = zbus::Connection::session().await?;
        let c = CameraProxy::new(&conn).await?;
        match args {
            ["status"] => {
                let state = c.state().await?;
                println!(
                    "camera   {}",
                    match state.as_str() {
                        "idle" => "off (no application reads G14 Camera)",
                        "off" => "G14 Camera is not running",
                        s => s,
                    }
                );
                println!(
                    "blur     {}, {:.0} %",
                    on_off(c.blur().await?),
                    c.strength().await? * 100.0
                );
                println!("framing  {}", on_off(c.framing().await?));
                println!(
                    "light    {}, {:.0} %",
                    on_off(c.light().await?),
                    c.light_strength().await? * 100.0
                );
                println!("mirror   {}", on_off(c.mirror().await?));
                println!("private  {}", on_off(c.private().await?));
                let input = c.input_device().await?;
                println!(
                    "input    {}",
                    if input.is_empty() {
                        "built-in colour camera"
                    } else {
                        &input
                    }
                );
                println!("engine   {}", c.active_engine().await?);
                for (k, v) in c.stats().await? {
                    println!("{k:<12} {v}");
                }
                let e = c.last_error().await?;
                if !e.is_empty() {
                    println!("error    {e}");
                }
            }
            ["inputs"] => {
                for (d, n) in c.input_devices().await? {
                    println!("{d}  {n}");
                }
            }
            ["input", d] => c.set_input_device(if *d == "-" { "" } else { d }).await?,
            ["framing", v] => c.set_framing(*v == "on").await?,
            ["mirror", v] => c.set_mirror(*v == "on").await?,
            ["private", v] => c.set_private(*v == "on").await?,
            ["light", _] => match value {
                Some(Level::On(v)) => c.set_light(v).await?,
                Some(Level::Percent(p)) => {
                    c.set_light_strength(p / 100.0).await?;
                    c.set_light(true).await?;
                }
                None => {}
            },
            _ => match value {
                Some(Level::On(v)) => c.set_blur(v).await?,
                Some(Level::Percent(p)) => {
                    c.set_strength(p / 100.0).await?;
                    c.set_blur(true).await?;
                }
                None => {}
            },
        }
        Ok(())
    })
    .map_err(|e: zbus::Error| match e {
        zbus::Error::MethodError(_, Some(msg), _) => msg,
        e => format!("g14d: {e}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels() {
        assert_eq!(level("on"), Some(Level::On(true)));
        assert_eq!(level("40%"), Some(Level::Percent(40.0)));
        assert_eq!((level("101"), level("nan"), level("x")), (None, None, None));
    }
}
