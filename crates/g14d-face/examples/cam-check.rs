//! Open the IR camera, read lit/dark pairs for 3 s, print timing and brightness (no images kept).
use g14d_face::camera;
use std::time::{Duration, Instant};
fn main() {
    let path = camera::find().expect("no IR camera");
    let t = Instant::now();
    let mut cam = camera::Camera::open(&path).expect("open");
    println!(
        "{} opened in {:.0} ms",
        path.display(),
        t.elapsed().as_secs_f64() * 1e3
    );
    let mut n = 0;
    camera::pairs(&mut cam, Instant::now() + Duration::from_secs(3), |p| {
        n += 1;
        if n <= 3 || n % 5 == 0 {
            println!(
                "pair {n} at {:.0} ms: lit mean {} dark mean {}",
                t.elapsed().as_secs_f64() * 1e3,
                camera::mean(&p.lit),
                camera::mean(&p.dark)
            );
        }
        true
    })
    .expect("stream");
    println!("{n} pairs in 3 s");
}
