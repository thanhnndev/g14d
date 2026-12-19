//! Open the IR camera for N seconds (default 3) and print every raw frame (driver sequence, mean grey, share of
//! pixels ≥ 250) and the lit / dark pairs `camera::Pairer` forms from them. No images are kept.
//!
//! cargo run --release -p g14d-face --example cam-check -- [SECONDS] [--label TEXT]
use g14d_face::camera::{self, H, W};
use std::time::{Duration, Instant};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let secs: f64 = a.iter().find_map(|x| x.parse().ok()).unwrap_or(3.0);
    let label = a
        .iter()
        .position(|x| x == "--label")
        .and_then(|i| a.get(i + 1))
        .cloned()
        .unwrap_or_default();
    let path = camera::find().expect("no IR camera");
    let t = Instant::now();
    let mut cam = camera::Camera::open(&path).expect("open");
    println!(
        "{label} {} opened in {:.0} ms",
        path.display(),
        t.elapsed().as_secs_f64() * 1e3
    );
    let mut buf = vec![0u8; W * H];
    let mut pairer = camera::Pairer::default();
    let (mut frames, mut pairs) = (0, 0);
    let (mut lit_m, mut dark_m) = (Vec::new(), Vec::new());
    let end = t + Duration::from_secs_f64(secs);
    while let Some(left) = end.checked_duration_since(Instant::now()) {
        let Ok(seq) = cam.next(&mut buf, left) else {
            break;
        };
        frames += 1;
        let m = camera::mean_f(&buf);
        let sat = buf.iter().filter(|&&v| v >= 250).count() as f64 / buf.len() as f64 * 100.0;
        let pair = pairer.push(&buf, seq);
        let note = match &pair {
            Some(p) => {
                pairs += 1;
                let (l, d) = (camera::mean_f(&p.lit), camera::mean_f(&p.dark));
                if frames > 6 {
                    lit_m.push(l);
                    dark_m.push(d);
                }
                format!("pair: lit {l:.1} dark {d:.1}")
            }
            None => String::new(),
        };
        println!(
            "{label} seq {seq:5} at {:5.0} ms  mean {m:6.1}  sat {sat:5.2} %  {note}",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    let r = |v: &[f64]| {
        let lo = v.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        format!("{lo:.1}–{hi:.1}")
    };
    println!(
        "{label} SUMMARY {frames} frames, {pairs} pairs; after the first 6 frames lit {} dark {}",
        r(&lit_m),
        r(&dark_m)
    );
}
