//! Against the running g14d-faced: `cargo test -p g14d-gui --test face_live -- --ignored --nocapture`.
//! Opens the IR camera for a few seconds (and may ask for your password or face through polkit).

use g14d_gui::face::{self, FaceCall, FaceReply, JobEvent};

#[test]
#[ignore = "needs g14d-faced, the IR camera and a person in front of it"]
fn preview_sends_frames() {
    zbus::block_on(async {
        let conn = zbus::Connection::system().await.unwrap();
        let Ok(FaceReply::Job(job)) = face::call(conn.clone(), FaceCall::Preview(4000)).await
        else {
            panic!("StartPreview failed");
        };
        let (mut frames, mut faces, mut scores, mut hints) = (0, 0, Vec::new(), Vec::new());
        let mut done = None;
        face::watch_job(conn, job, |e| match e {
            JobEvent::Frame(f) => {
                frames += 1;
                faces += usize::from(f.face.is_some());
                scores.extend(f.score);
                if frames == 1 {
                    println!("first frame {}×{}, face {:?}", f.width, f.height, f.face);
                }
            }
            JobEvent::Progress { hint, .. } => hints.push(hint),
            JobEvent::Done { ok, error, .. } => done = Some((ok, error)),
            JobEvent::Lost(why) => done = Some((false, why)),
        })
        .await;
        println!(
            "frames {frames}, with a face {faces}, scores {scores:?}, hints {hints:?}, done {done:?}"
        );
        assert!(frames > 0, "no Frame signals");
    });
}
