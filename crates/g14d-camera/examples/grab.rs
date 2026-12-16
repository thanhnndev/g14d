//! `grab <dir> <seconds> <W> <H> [every]`: the webcam's JPEG frames into <dir> (for measurements; delete them
//! afterwards), and how the camera paces them.
use g14d_camera::jpeg::{Decoder, Yuv};
use g14d_camera::v4l2::{Capture, find, now};
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (secs, w, h): (u64, usize, usize) = (a[1].parse()?, a[2].parse()?, a[3].parse()?);
    let every: usize = a.get(4).map_or(Ok(1), |s| s.parse())?;
    std::fs::create_dir_all(&a[0])?;
    let dev = find(|n| n.contains("FHD webcam") && !n.contains("IR camera")).ok_or("no webcam")?;
    let t0 = now();
    let mut cam = Capture::open(&dev, w, h, 30)?;
    let (mut buf, mut n, mut last) = (Vec::new(), 0usize, None);
    let (mut gaps, mut age, mut bytes, mut lost) = (Vec::new(), Vec::new(), 0, 0);
    while now() - t0 < Duration::from_secs(secs) {
        let s = cam.next(&mut buf, Duration::from_secs(2))?;
        if n == 0 {
            println!("first frame {} ms after open", (now() - t0).as_millis());
        }
        age.push((now().saturating_sub(s.time)).as_secs_f64() * 1e3);
        if let Some((t, q)) = last {
            gaps.push((s.time - t).as_secs_f64() * 1e3);
            lost += s.sequence - q - 1;
        }
        last = Some((s.time, s.sequence));
        bytes += buf.len();
        if n % every == 0 {
            std::fs::write(format!("{}/{:05}.jpg", a[0], n), &buf)?;
        }
        n += 1;
    }
    drop(cam);
    let mut y = Yuv::default();
    Decoder::new()?.decode(&buf, &mut y)?;
    gaps.sort_by(f64::total_cmp);
    age.sort_by(f64::total_cmp);
    let p = |v: &[f64], q: f64| v[((v.len() - 1) as f64 * q) as usize];
    println!(
        "{n} frames, {lost} lost, interval p50 {:.1} p99 {:.1} ms, handed over {:.1} ms after the stamp, {} KB each, chroma {}x{}",
        p(&gaps, 0.5),
        p(&gaps, 0.99),
        p(&age, 0.5),
        bytes / n / 1024,
        y.cw,
        y.ch
    );
    Ok(())
}
