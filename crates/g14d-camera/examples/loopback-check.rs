//! The output side alone, with a test pattern and without the webcam: print when a reader comes and goes.
//! `loopback-check [seconds]`
use g14d_camera::v4l2::{Loopback, find, now};
use std::time::{Duration, Instant};

fn main() -> std::io::Result<()> {
    let secs = std::env::args().nth(1).map_or(60, |s| s.parse().unwrap());
    let (w, h) = (1280, 720);
    let dev = find(|n| n == "G14 Camera").expect("no v4l2loopback device named G14 Camera");
    let mut out = Loopback::open(&dev, w, h, 30)?;
    let end = Instant::now() + Duration::from_secs(secs);
    let (mut on, mut k) = (false, 0usize);
    while Instant::now() < end {
        let t = if on {
            Duration::from_millis(33)
        } else {
            end - Instant::now()
        };
        if let Some(r) = out.reader(Some(t))? {
            println!("{:?} reader {r} (frames sent {k})", now());
            if on && !r {
                out.blank()?;
            }
            on = r;
        }
        if on {
            k += 1;
            out.write(|b| {
                for (y, row) in b[..w * h].chunks_mut(w).enumerate() {
                    for (x, v) in row.iter_mut().enumerate() {
                        *v = ((x + y + k * 4) & 0xff) as u8;
                    }
                }
                b[w * h..].fill(110);
            })?;
        }
    }
    Ok(())
}
