//! Measure the liveness cues (`g14d_face::liveness`) on the IR camera, attempt by attempt, as the user (video
//! group). Nothing is stored but numbers, embeddings of the reference capture, and with `--png` one lit frame per
//! attempt for a look at what an attack shows in IR.
//!
//! cargo run --release -p g14d-face --features npu --example face-liveness -- \
//!     --models ~/.local/share/g14d/face/models [--npu ~/.local/share/g14d/face/npu] \
//!     --ref REF.f32 (--enroll | --label genuine-light --attempts 10) [--secs 2.5] [--out x.csv] [--png DIR]
//!
//! `--store /var/lib/g14d/face --uid 1000` (as root) scores against the installed templates instead of REF.
//! `--enroll` captures the owner's embeddings for 5 s into REF (so attacks can be scored for a match without
//! reading the root-only templates). Otherwise every pair with a face gives one CSV row:
//! label,attempt,pair,t_ms,det,w,cos,diff,sdev,ring,grad,nose,glint,sat,live,us,det_d,w_d,cos_d
use g14d_face::camera::{self, H, W};
use g14d_face::liveness::Features;
use g14d_face::runtime::{self, Recognizer};
use g14d_face::sface;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter()
        .position(|x| x == k)
        .and_then(|i| a.get(i + 1))
        .cloned()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let models = PathBuf::from(arg(&a, "--models").expect("--models DIR"));
    let refp = PathBuf::from(arg(&a, "--ref").unwrap_or_default());
    let label = arg(&a, "--label").unwrap_or_else(|| "x".into());
    let attempts: u32 = arg(&a, "--attempts").map_or(1, |v| v.parse().unwrap());
    let secs: f64 = arg(&a, "--secs").map_or(2.5, |v| v.parse().unwrap());
    let png = arg(&a, "--png").map(PathBuf::from);
    let enroll = a.iter().any(|x| x == "--enroll");

    let mut rec: Box<dyn Recognizer> = match arg(&a, "--npu") {
        #[cfg(feature = "npu")]
        Some(d) => Box::new(runtime::Npu::load(std::path::Path::new(&d)).expect("npu")),
        _ => Box::new(runtime::Cpu::load(&models).expect("models")),
    };
    eprintln!("recognizer: {}", rec.name());
    let path = camera::find().expect("no IR camera");

    if enroll {
        let mut cam = camera::Camera::open(&path).expect("open");
        println!("ENROLL: look at the camera for 5 s");
        let mut embs: Vec<f32> = Vec::new();
        let mut n = 0;
        camera::pairs(&mut cam, Instant::now() + Duration::from_secs(5), |p| {
            n += 1;
            if n > 3
                && let Ok(Some(s)) = rec.analyse(&p.lit, 0.8)
                && s.face.w >= 80.0
            {
                embs.extend_from_slice(&s.embedding);
            }
            true
        })
        .unwrap();
        let bytes: Vec<u8> = embs.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&refp, bytes).unwrap();
        println!("ENROLL DONE: {} embeddings", embs.len() / 128);
        return;
    }

    // `--store DIR --uid N`: score against the installed templates (root: /var/lib/g14d/face is 0700).
    let installed = arg(&a, "--store").map(|d| {
        let uid: u32 = arg(&a, "--uid").expect("--uid N").parse().unwrap();
        g14d_face::store::Store::open(std::path::Path::new(&d))
            .and_then(|s| s.models(uid).map_err(std::io::Error::other))
            .expect("templates")
            .into_iter()
            .flat_map(|m| m.embeddings)
            .collect::<Vec<_>>()
    });
    let refs: Vec<Vec<f32>> = if let Some(r) = installed {
        r
    } else {
        std::fs::read(&refp)
            .expect("--ref FILE or --store DIR --uid N")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect::<Vec<_>>()
            .as_chunks::<128>()
            .0
            .iter()
            .map(|c| c.to_vec())
            .collect()
    };
    eprintln!("{} reference embeddings", refs.len());
    let out = arg(&a, "--out").unwrap_or_else(|| "liveness.csv".into());
    let new = !std::path::Path::new(&out).exists();
    let mut csv = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out)
        .unwrap();
    if new {
        writeln!(
            csv,
            "label,attempt,pair,t_ms,det,w,cos,diff,sdev,ring,grad,nose,glint,sat,live,us,det_d,w_d,cos_d"
        )
        .unwrap();
    }

    for at in 1..=attempts {
        for c in (1..=3).rev() {
            print!("\r[{label}] attempt {at}/{attempts}: get ready… {c} ");
            std::io::stdout().flush().unwrap();
            std::thread::sleep(Duration::from_millis(700));
        }
        println!("\r[{label}] attempt {at}/{attempts}: NOW                    ");
        let t0 = Instant::now();
        let mut cam = camera::Camera::open(&path).expect("open");
        let (mut pairs, mut faced, mut live, mut best) = (0, 0, 0, -1f32);
        let mut best_det = 0f32;
        let mut shot: Option<Vec<u8>> = None;
        camera::pairs(
            &mut cam,
            t0 + Duration::from_secs_f64(secs),
            |p| {
                pairs += 1;
                let Ok(Some(s)) = rec.analyse(&p.lit, 0.5) else {
                    return true;
                };
                faced += 1;
                let tm = Instant::now();
                let f = Features::measure(&p.lit, &p.dark, &s.face).unwrap_or_default();
                let us = tm.elapsed().as_secs_f64() * 1e6;
                // The same detector and embedding on the dark frame (ambient light only): in sunlight the lit face clips.
                let (det_d, w_d, cos_d) = match rec.analyse(&p.dark, 0.5) {
                    Ok(Some(d)) => (
                        d.face.score,
                        d.face.w,
                        refs.iter()
                            .map(|r| sface::cosine(r, &d.embedding))
                            .fold(-1f32, f32::max),
                    ),
                    _ => (0.0, 0.0, -1.0),
                };
                let lv = runtime::lit_by_emitter(&p.lit, &p.dark, &s.face);
                live += lv as u32;
                let cos = refs
                    .iter()
                    .map(|r| sface::cosine(r, &s.embedding))
                    .fold(-1f32, f32::max);
                best = best.max(cos);
                if s.face.score > best_det {
                    best_det = s.face.score;
                    shot = Some(p.lit.clone());
                }
                writeln!(
                    csv,
                    "{label},{at},{pairs},{:.0},{:.3},{:.0},{cos:.4},{:.2},{:.2},{:.2},{:.4},{:.4},{:.3},{:.4},{},{us:.0},{det_d:.3},{w_d:.0},{cos_d:.4}",
                    t0.elapsed().as_secs_f64() * 1e3,
                    s.face.score,
                    s.face.w,
                    f.diff,
                    f.sdev,
                    f.ring,
                    f.grad,
                    f.nose,
                    f.glint,
                    f.sat,
                    lv as u8
                )
                .unwrap();
                true
            },
        )
        .unwrap();
        drop(cam);
        println!(
            "[{label}] attempt {at}: {pairs} pairs, face in {faced}, old-live {live}, best cos {best:.3}"
        );
        if let (Some(dir), Some(img)) = (&png, shot) {
            let _ = std::fs::create_dir_all(dir);
            let _ = std::fs::write(
                dir.join(format!("{label}-{at}.png")),
                g14d_face::png::encode(W, H, 1, &img),
            );
        }
        std::thread::sleep(Duration::from_millis(800));
    }
    println!("DONE {label}");
}
