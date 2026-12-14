//! `g14 display …`: per-app colour profiles (factory ICC and HDR mode per focused app) in the g14d daemon, session
//! bus `dev.thanhnn.G14d1.Display`.

use g14d_core::display::{FactoryIcc, HdrMode, Rule};
use zbus::proxy;

pub const USAGE: &str = "
  g14 display status             per-app colour: on/off, compositor, focused app, what applies now
  g14 display rules              the rules in order (first match wins): app, ICC, HDR
  g14 display rule <app> <icc> <hdr>  add a rule, or change the one for <app>; `-` leaves that part as configured
                                 (icc: srgb dci-p3 display-p3 panel … see `g14 display icc`; hdr: off on auto fullscreen)
  g14 display unrule <app>       remove the rule for <app>
  g14 display icc                the factory ICC profiles and whether their file is present
  g14 display on|off             switch per-app colour on or off (off: the compositor config applies)";

#[proxy(
    interface = "dev.thanhnn.G14d1.Display",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
trait Display {
    fn icc_profiles(&self) -> zbus::Result<Vec<(String, String, bool)>>;
    #[zbus(property)]
    fn rules(&self) -> zbus::Result<Vec<(String, String, String)>>;
    #[zbus(property)]
    fn set_rules(&self, v: Vec<(String, String, String)>) -> zbus::Result<()>;
    #[zbus(property)]
    fn enabled(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_enabled(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn focused_app(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn active_rule(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn applied(&self) -> zbus::Result<(String, String)>;
    #[zbus(property)]
    fn connected(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn last_error(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn output(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn hold_ms(&self) -> zbus::Result<u32>;
    #[zbus(property)]
    fn icc_dir(&self) -> zbus::Result<String>;
}

type Parts = (String, String, String);

/// `rules` with the rule for `app` added at the end, or changed where it is. Checked like the daemon checks it.
fn with_rule(rules: &[Parts], app: &str, icc: &str, hdr: &str) -> Result<Vec<Parts>, String> {
    let new = Rule::from_parts(app, icc, hdr)?.parts();
    let mut out = rules.to_vec();
    match out.iter_mut().find(|r| r.0.eq_ignore_ascii_case(&new.0)) {
        Some(r) => *r = new,
        None => out.push(new),
    }
    Ok(out)
}

fn without_rule(rules: &[Parts], app: &str) -> Result<Vec<Parts>, String> {
    let out: Vec<Parts> = rules
        .iter()
        .filter(|r| !r.0.eq_ignore_ascii_case(app.trim()))
        .cloned()
        .collect();
    if out.len() == rules.len() {
        return Err(format!("no rule for `{app}` (see `g14 display rules`)"));
    }
    Ok(out)
}

/// "sRGB, HDR off"; "as configured" for a part left alone.
fn describe(icc: &str, hdr: &str) -> String {
    let icc = FactoryIcc::from_id(icc).map(FactoryIcc::name);
    let hdr = HdrMode::from_id(hdr).map(|h| format!("HDR {}", h.as_str()));
    match (icc, hdr) {
        (None, None) => "as configured".into(),
        (Some(i), None) => i.into(),
        (None, Some(h)) => h,
        (Some(i), Some(h)) => format!("{i}, {h}"),
    }
}

fn dash(s: &str) -> &str {
    if s.is_empty() { "-" } else { s }
}

pub fn run(args: &[&str]) -> Result<(), String> {
    // Parse before connecting, so a typo is a usage error even without the daemon.
    match args {
        ["status"] | ["rules"] | ["icc"] | ["on"] | ["off"] | ["unrule", _] => {}
        ["rule", app, icc, hdr] => {
            Rule::from_parts(app, icc, hdr)?;
        }
        _ => return Err(format!("usage:{USAGE}")),
    }
    zbus::block_on(async {
        let conn = zbus::Connection::session().await?;
        let d = DisplayProxy::new(&conn).await?;
        match args {
            ["status"] => {
                let on = d.enabled().await?;
                let (icc, hdr) = d.applied().await?;
                let rule = d.active_rule().await?;
                let focused = d.focused_app().await?;
                let dir = d.icc_dir().await?;
                let err = d.last_error().await?;
                println!("enabled    {}", if on { "yes" } else { "no" });
                println!(
                    "compositor {}",
                    if d.connected().await? {
                        "connected"
                    } else {
                        "not reachable"
                    }
                );
                println!("output     {}", d.output().await?);
                println!("focused    {}", dash(&focused));
                if rule.is_empty() {
                    println!("applied    the compositor config");
                } else {
                    println!("applied    {} (rule {rule})", describe(&icc, &hdr));
                }
                println!("hold       {} ms", d.hold_ms().await?);
                println!(
                    "icc dir    {}",
                    if dir.is_empty() { "none found" } else { &dir }
                );
                if !err.is_empty() {
                    println!("error      {err}");
                }
            }
            ["rules"] => {
                let rules = d.rules().await?;
                if rules.is_empty() {
                    println!("no rules (add one with `g14 display rule <app> <icc> <hdr>`)");
                }
                // Columns: app, ICC id, HDR mode (`-` = as configured), then the plain words.
                for (app, icc, hdr) in &rules {
                    println!(
                        "{app:<32} {:<18} {:<10} {}",
                        dash(icc),
                        dash(hdr),
                        describe(icc, hdr)
                    );
                }
            }
            ["icc"] => {
                for (id, name, present) in d.icc_profiles().await? {
                    let file = if present { "" } else { "  (file missing)" };
                    println!("{id:<20} {name}{file}");
                }
            }
            ["on"] => d.set_enabled(true).await?,
            ["off"] => d.set_enabled(false).await?,
            ["rule", app, icc, hdr] => {
                let rules =
                    with_rule(&d.rules().await?, app, icc, hdr).map_err(zbus::Error::Failure)?;
                d.set_rules(rules).await?;
            }
            ["unrule", app] => {
                let rules = without_rule(&d.rules().await?, app).map_err(zbus::Error::Failure)?;
                d.set_rules(rules).await?;
            }
            _ => unreachable!("checked above"),
        }
        Ok(())
    })
    .map_err(|e: zbus::Error| match e {
        zbus::Error::MethodError(name, Some(msg), _) => format!("{name}: {msg}"),
        zbus::Error::Failure(m) => m,
        e if matches!(e, zbus::Error::InterfaceNotFound) || e.to_string().contains("UnknownInterface") => {
            "this g14d has no per-app colour (too old: restart it after an upgrade, or display.enabled = false in its \
             config)"
                .into()
        }
        e => format!(
            "g14d is not reachable on the session bus ({}): {e}",
            g14d_core::dbus::NAME
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(a: &str, i: &str, h: &str) -> Parts {
        (a.into(), i.into(), h.into())
    }

    #[test]
    fn rule_adds_or_changes_in_place() {
        let r = vec![p("mpv", "dci-p3", "off"), p("kitty", "srgb", "")];
        let r2 = with_rule(&r, "MPV", "srgb", "-").unwrap();
        assert_eq!(r2, vec![p("mpv", "srgb", ""), p("kitty", "srgb", "")]);
        let r3 = with_rule(&r, "steam_app_*", "-", "on").unwrap();
        assert_eq!(r3.last(), Some(&p("steam_app_*", "", "on")));
        assert!(with_rule(&r, "x", "-", "-").is_err());
        assert!(with_rule(&r, "x", "adobe", "off").is_err());
    }

    #[test]
    fn unrule_removes_or_says_there_was_none() {
        let r = vec![p("mpv", "dci-p3", "off"), p("kitty", "srgb", "")];
        assert_eq!(
            without_rule(&r, "Kitty").unwrap(),
            vec![p("mpv", "dci-p3", "off")]
        );
        assert!(without_rule(&r, "firefox").is_err());
    }

    #[test]
    fn describes() {
        assert_eq!(describe("srgb", "off"), "sRGB, HDR off");
        assert_eq!(describe("", "on"), "HDR on");
        assert_eq!(describe("", ""), "as configured");
    }
}
