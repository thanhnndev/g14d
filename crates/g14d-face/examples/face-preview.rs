//! Check g14d-faced's camera stream: StartPreview (or StartEnroll with `--enroll <name>`), count the Frame signals
//! and print the hints. Saves no picture. `--session` talks to a `g14d-faced --user` test instance.
//!
//! cargo run --release -p g14d-face --example face-preview -- [--session] [--enroll NAME] [ms]

use futures_lite::StreamExt;
use std::time::Instant;
use zbus::{Connection, MatchRule, MessageStream, OwnedObjectPath, message::Type};

fn main() -> zbus::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let session = args.iter().any(|a| a == "--session");
    let enroll = args
        .iter()
        .position(|a| a == "--enroll")
        .and_then(|i| args.get(i + 1))
        .cloned();
    let ms: u32 = args
        .iter()
        .filter_map(|a| a.parse().ok())
        .next()
        .unwrap_or(5000);
    zbus::block_on(async {
        let conn = if session {
            Connection::session().await?
        } else {
            Connection::system().await?
        };
        let method = if enroll.is_some() {
            "StartEnroll"
        } else {
            "StartPreview"
        };
        let r = match &enroll {
            Some(n) => {
                conn.call_method(
                    Some("dev.thanhnn.G14d.Face"),
                    "/dev/thanhnn/G14d/Face",
                    Some("dev.thanhnn.G14d1.Face"),
                    method,
                    &(n.as_str(),),
                )
                .await?
            }
            None => {
                conn.call_method(
                    Some("dev.thanhnn.G14d.Face"),
                    "/dev/thanhnn/G14d/Face",
                    Some("dev.thanhnn.G14d1.Face"),
                    method,
                    &(ms,),
                )
                .await?
            }
        };
        let job: OwnedObjectPath = r.body().deserialize()?;
        let rule = MatchRule::builder()
            .msg_type(Type::Signal)
            .path(job.as_str())
            .build()?;
        let mut s = MessageStream::for_match_rule(rule, &conn, None).await?;
        let t0 = Instant::now();
        let (mut frames, mut faces, mut bytes) = (0u32, 0u32, 0usize);
        let mut best = -1.0f64;
        while let Some(Ok(m)) = s.next().await {
            let h = m.header();
            match h.member().map(|m| m.as_str()) {
                Some("Frame") => {
                    type FrameSignal = (u32, u32, Vec<u8>, (u32, u32, u32, u32), f64);
                    let (w, hgt, grey, b, score): FrameSignal = m.body().deserialize()?;
                    assert_eq!(grey.len(), (w * hgt) as usize);
                    frames += 1;
                    bytes += grey.len();
                    if b.2 > 0 {
                        faces += 1;
                    }
                    best = best.max(score);
                    if frames == 1 {
                        println!(
                            "first frame {w}×{hgt} after {} ms, box {b:?}",
                            t0.elapsed().as_millis()
                        );
                    }
                }
                Some("Progress") => {
                    let (c, n, hint): (u32, u32, String) = m.body().deserialize()?;
                    println!(
                        "{:>6} ms  progress {c}/{n} {hint}",
                        t0.elapsed().as_millis()
                    );
                }
                Some("Done") => {
                    let d: (bool, String, String) = m.body().deserialize()?;
                    let secs = t0.elapsed().as_secs_f64();
                    println!(
                        "done {d:?} after {secs:.1} s: {frames} frames ({:.1} fps, {} KB), face in {faces}, best score {best:.2}",
                        frames as f64 / secs,
                        bytes / 1024
                    );
                    break;
                }
                _ => {}
            }
        }
        Ok(())
    })
}
