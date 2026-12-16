//! CPU time of the fp32 ends of the segmentation network.
use g14d_camera::ends::Ends;
use g14d_camera::segment::{Model, SIZE};
use std::time::Instant;
fn cpu() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) };
    t.tv_sec as f64 * 1e3 + t.tv_nsec as f64 / 1e6
}
fn main() {
    let home = std::env::var("HOME").unwrap();
    let path = home + "/.local/share/g14d/camera/models/longpipe/matting_landscape.onnx";
    let m = Model::load(&std::fs::read(path).unwrap()).unwrap();
    let noise = |n: usize, k: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7919 % 1009) as f32 / 1009.0 * k + (i % 384) as f32 / 384.0) * 0.5)
            .collect()
    };
    let rgb = noise(3 * 224 * 384, 1.0);
    let y = noise(8 * 96 * 56, 20.0);
    let half = noise(2 * 112 * 192, 8.0);
    let e = Ends::new(&m.graph, SIZE).unwrap();
    let worst = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    };
    let f = m.graph.run_to(m.first - 1, rgb.clone()).unwrap();
    println!(
        "front: largest difference {:e}",
        worst(f.floats(), &e.front(&rgb))
    );
    let b = m.graph.resume(m.last, half.clone(), rgb.clone()).unwrap();
    let a: Vec<f32> = e
        .back(&half, &rgb)
        .iter()
        .map(|v| *v as f32 / 255.0)
        .collect();
    println!(
        "back: largest difference {:e} (8-bit output)",
        worst(b.floats(), &a)
    );
    for (n, f) in [
        ("front", &(|| drop(m.front(&rgb).unwrap())) as &dyn Fn()),
        ("fast front", &|| drop(e.front(&rgb))),
        ("fast back", &|| drop(e.back(&half, &rgb))),
        ("back", &|| drop(m.back(&y, &rgb).unwrap())),
    ] {
        f();
        let (t, c) = (Instant::now(), cpu());
        (0..50).for_each(|_| f());
        println!(
            "{n}: {:.2} ms wall, {:.2} ms CPU",
            t.elapsed().as_secs_f64() * 20.0,
            (cpu() - c) / 50.0
        );
    }
}
