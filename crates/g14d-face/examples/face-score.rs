//! Measure match scores at the camera through g14d-faced's StartPreview: every Frame signal carries the best cosine
//! of that frame against all the caller's enrolled faces (−1 when no usable face). Prints the spread and, from the
//! "Matches <name> <score>" hints, which face won. Saves nothing. `--session` talks to a `g14d-faced --user` instance.
//!
//! cargo run --release -p g14d-face --example face-score -- [--session] [--label TEXT] [ms]

use futures_lite::StreamExt;
use std::collections::BTreeMap;
use zbus::{Connection, MatchRule, MessageStream, OwnedObjectPath, message::Type};

fn main() -> zbus::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let session = args.iter().any(|a| a == "--session");
    let label = args
        .iter()
        .position(|a| a == "--label")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_default();
    let ms: u32 = args
        .iter()
        .filter_map(|a| a.parse().ok())
        .next()
        .unwrap_or(6000);
    zbus::block_on(async {
        let conn = if session {
            Connection::session().await?
        } else {
            Connection::system().await?
        };
        let r = conn
            .call_method(
                Some("dev.thanhnn.G14d.Face"),
                "/dev/thanhnn/G14d/Face",
                Some("dev.thanhnn.G14d1.Face"),
                "StartPreview",
                &(ms,),
            )
            .await?;
        let job: OwnedObjectPath = r.body().deserialize()?;
        let rule = MatchRule::builder()
            .msg_type(Type::Signal)
            .path(job.as_str())
            .build()?;
        let mut s = MessageStream::for_match_rule(rule, &conn, None).await?;
        let mut scores: Vec<f64> = Vec::new();
        let mut frames = 0u32;
        let mut winners: BTreeMap<String, u32> = BTreeMap::new();
        while let Some(Ok(m)) = s.next().await {
            match m
                .header()
                .member()
                .map(|m| m.as_str().to_owned())
                .as_deref()
            {
                Some("Frame") => {
                    type FrameSignal = (u32, u32, Vec<u8>, (u32, u32, u32, u32), f64);
                    let (.., score): FrameSignal = m.body().deserialize()?;
                    frames += 1;
                    if score >= 0.0 {
                        scores.push(score);
                    }
                }
                Some("Progress") => {
                    let (_, _, hint): (u32, u32, String) = m.body().deserialize()?;
                    if let Some(rest) = hint.strip_prefix("Matches ")
                        && let Some((name, _)) = rest.rsplit_once(' ')
                    {
                        *winners.entry(name.to_string()).or_default() += 1;
                    }
                }
                Some("Done") => {
                    let (_, _, err): (bool, String, String) = m.body().deserialize()?;
                    if !err.is_empty() {
                        return Err(zbus::Error::Failure(err));
                    }
                    break;
                }
                _ => {}
            }
        }
        scores.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = scores.len();
        if n == 0 {
            println!("{label}: {frames} frames, no scored face");
            return Ok(());
        }
        let q = |p: f64| scores[((n - 1) as f64 * p).round() as usize];
        let mean = scores.iter().sum::<f64>() / n as f64;
        println!(
            "{label}: {n}/{frames} frames scored  min {:.3}  p10 {:.3}  p50 {:.3}  mean {mean:.3}  max {:.3}  winners {winners:?}",
            q(0.0),
            q(0.1),
            q(0.5),
            q(1.0)
        );
        Ok(())
    })
}
