//! `g14 face …`: face unlock from the command line, through g14d-faced (system bus; `G14D_FACE_BUS=session` talks
//! to a `g14d-faced --user` test instance).

use futures_lite::StreamExt;
use std::collections::HashMap;
use std::io::Write;
use zbus::{Connection, MatchRule, MessageStream, OwnedObjectPath, OwnedVariant, message::Type};

const NAME: &str = "dev.thanhnn.G14d.Face";
const PATH: &str = "/dev/thanhnn/G14d/Face";
const IFACE: &str = "dev.thanhnn.G14d1.Face";

pub const USAGE: &str = "
  g14 face status                face unlock state: camera, NPU, faces, keyring
  g14 face list                  your enrolled faces: id, look, samples, added, name
  g14 face enroll [name]         add a face (10 s at the camera; polkit asks first)
  g14 face add-look <look> [name]  add a face of one look: glasses, no-glasses or other;
                                 enroll both glasses and no-glasses if you wear glasses only sometimes
  g14 face look <id> <look>      say which look an enrolled face has
  g14 face test [ms]             look for your face once and print the score
  g14 face rename <id> <name>    rename a face
  g14 face remove <id>           remove a face";

async fn conn() -> zbus::Result<Connection> {
    if std::env::var("G14D_FACE_BUS").is_ok_and(|v| v == "session") {
        Connection::session().await
    } else {
        Connection::system().await
    }
}

async fn call<B, R>(c: &Connection, method: &str, body: &B) -> zbus::Result<R>
where
    B: serde::Serialize + zbus::zvariant::Type,
    R: for<'d> serde::Deserialize<'d> + zbus::zvariant::Type,
{
    let m = c
        .call_method(Some(NAME), PATH, Some(IFACE), method, body)
        .await?;
    m.body().deserialize()
}

fn show(v: Option<&OwnedVariant>) -> String {
    match v {
        None => "-".into(),
        Some(v) => {
            if let Ok(b) = bool::try_from(v) {
                if b { "yes".into() } else { "no".into() }
            } else if let Ok(s) = <&str>::try_from(v) {
                s.to_string()
            } else if let Ok(n) = u32::try_from(v) {
                n.to_string()
            } else {
                format!("{v:?}")
            }
        }
    }
}

fn date(secs: u64) -> String {
    // days since 1970 → civil date (Howard Hinnant's algorithm)
    let z = (secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y}-{m:02}-{d:02}")
}

pub fn run(args: &[&str]) -> Result<(), String> {
    zbus::block_on(async {
        let c = conn().await?;
        match args {
            ["status"] => {
                let s: HashMap<String, OwnedVariant> = call(&c, "Status", &()).await?;
                for (k, label) in [
                    ("version", "service"),
                    ("camera", "IR camera"),
                    ("npu", "NPU"),
                    ("models_ok", "models"),
                    ("enrolled_count", "your faces"),
                    ("keyring", "keyring on face login"),
                ] {
                    println!("{label:22} {}", show(s.get(k)));
                }
                let set: HashMap<String, OwnedVariant> = call(&c, "GetSettings", &()).await?;
                for (k, label) in [
                    ("threshold", "threshold"),
                    ("timeout_ms", "timeout ms"),
                    ("lock_screen", "unlock lock screen"),
                ] {
                    let v = set.get(k);
                    let t = v
                        .and_then(|v| f64::try_from(v).ok())
                        .map_or_else(|| show(v), |f| format!("{f:.2}"));
                    println!("{label:22} {t}");
                }
            }
            ["list"] => {
                let m: Vec<(String, String, String, u64, u32)> =
                    call(&c, "ListFaces", &()).await?;
                if m.is_empty() {
                    println!("no faces enrolled: g14 face add-look glasses (or no-glasses)");
                }
                for (id, name, look, created, n) in &m {
                    println!("{id}  {look:<10}  {n:>2} samples  {}  {name}", date(*created));
                }
                if let Some(missing) = missing_look(m.iter().map(|f| f.2.as_str())) {
                    println!("tip: only one look is enrolled; to match well the other way too: g14 face add-look {missing}");
                }
            }
            ["look", id, look] => call::<_, ()>(&c, "SetLook", &(*id, *look)).await?,
            ["enroll" | "add-look", ..] => {
                let (look, name) = match args {
                    ["add-look", look, rest @ ..] => (*look, rest.join(" ")),
                    ["enroll", rest @ ..] => ("", rest.join(" ")),
                    _ => return Err(zbus::Error::Failure(format!("usage:{USAGE}"))),
                };
                let job: OwnedObjectPath = if look.is_empty() {
                    call(&c, "StartEnroll", &(name.as_str(),)).await?
                } else {
                    call(&c, "StartEnrollLook", &(name.as_str(), look)).await?
                };
                let rule = MatchRule::builder()
                    .msg_type(Type::Signal)
                    .path(job.as_str())
                    .build()?;
                let mut s = MessageStream::for_match_rule(rule, &c, None).await?;
                println!("Look at the camera and turn your head a little.");
                while let Some(Ok(m)) = s.next().await {
                    match m
                        .header()
                        .member()
                        .map(|m| m.as_str().to_owned())
                        .as_deref()
                    {
                        Some("Progress") => {
                            let (got, need, hint): (u32, u32, String) = m.body().deserialize()?;
                            print!("\r{got:>2}/{need}  {hint:<30}");
                            let _ = std::io::stdout().flush();
                        }
                        Some("Done") => {
                            let (ok, id, err): (bool, String, String) = m.body().deserialize()?;
                            println!();
                            if ok {
                                println!("added face {id}");
                                return Ok(());
                            }
                            return Err(zbus::Error::Failure(err));
                        }
                        _ => {}
                    }
                }
            }
            ["test", rest @ ..] => {
                let ms: u32 = rest.first().and_then(|v| v.parse().ok()).unwrap_or(2500);
                println!("Look at the camera…");
                let (ok, score, model, el): (bool, f64, String, u32) =
                    call(&c, "Test", &(ms,)).await?;
                if ok {
                    println!("match: {model}, score {score:.2}, {el} ms");
                } else {
                    println!("no match: best score {score:.2}, {el} ms");
                }
            }
            ["rename", id, name @ ..] if !name.is_empty() => {
                call::<_, ()>(&c, "RenameModel", &(*id, name.join(" ").as_str())).await?;
            }
            ["remove", id] => call::<_, ()>(&c, "RemoveModel", &(*id,)).await?,
            _ => return Err(zbus::Error::Failure(format!("usage:{USAGE}"))),
        }
        Ok(())
    })
    .map_err(|e: zbus::Error| match e {
        zbus::Error::MethodError(name, Some(msg), _) => format!("{name}: {msg}"),
        zbus::Error::Failure(m) => m,
        e => format!("g14d-faced is not reachable: {e}"),
    })
}

/// With exactly one of the two glasses looks enrolled, the other one.
fn missing_look<'a>(looks: impl Iterator<Item = &'a str>) -> Option<&'static str> {
    let (mut g, mut n) = (false, false);
    for l in looks {
        g |= l == "glasses";
        n |= l == "no-glasses";
    }
    match (g, n) {
        (true, false) => Some("no-glasses"),
        (false, true) => Some("glasses"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn missing_look() {
        use super::missing_look as m;
        assert_eq!(m(["glasses"].into_iter()), Some("no-glasses"));
        assert_eq!(m(["no-glasses", "other"].into_iter()), Some("glasses"));
        assert_eq!(m(["glasses", "no-glasses"].into_iter()), None);
        assert_eq!(m(["other"].into_iter()), None);
    }
}
