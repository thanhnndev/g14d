//! `framing-check <frames dir> [far]`: the head read from the person mask against a face detector (YuNet) on recorded
//! frames, and what framing and portrait light do with it.
use g14d_camera::framing::{self, Framer};
use g14d_camera::jpeg::{Decoder, Yuv};
use g14d_camera::light::Light;
use g14d_camera::npu::Segmenter;
use g14d_camera::segment::SIZE;
use g14d_camera::{image, mask::Smooth};
use std::path::Path;
use std::time::Instant;
/// The frame at half size at the bottom of the picture, `at` (0..1) from the left, its edges drawn out: a person
/// further away, walking.
fn far(f: &Yuv, at: f32) -> Yuv {
    let mut o = f.clone();
    for (p, q, w, h) in [
        (&f.y, &mut o.y, f.w, f.h),
        (&f.u, &mut o.u, f.cw, f.ch),
        (&f.v, &mut o.v, f.cw, f.ch),
    ] {
        let left = (at * w as f32 / 2.0) as usize;
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = (x.saturating_sub(left) * 2, y.saturating_sub(h / 2) * 2);
                q[y * w + x] = p[sy * w + sx.min(w - 1)];
            }
        }
    }
    o
}

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let walk = std::env::args().nth(2).is_some_and(|a| a == "far");
    let data = std::env::var("HOME").unwrap() + "/.local/share/g14d/";
    let yunet = data.clone() + "face/models/face_detection_yunet_2023mar.onnx";
    let g = g14d_face::onnx::load(&std::fs::read(&yunet).unwrap()).unwrap();
    let net = g14d_face::yunet::YuNet::from_onnx(&g).unwrap();
    let model = data + "camera/models/longpipe/matting_landscape.onnx";
    let mut s = Segmenter::open(Path::new(&model), &g14d_npu::ops::cache::root()).unwrap();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    let (mut d, mut smooth) = (Decoder::new().unwrap(), Smooth::default());
    let (mut framer, mut light) = (Framer::default(), Light::default());
    let (mut dx, mut dy, mut ratio) = (vec![], vec![], vec![]);
    let (mut px, mut py, mut ph, mut lit, mut dark) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut none, mut both, mut inside, mut whole, mut faces) = (0, 0, 0, 0, 0);
    let mut sizes = vec![];
    let (mut th, mut tf, mut tl, mut pan) = (0.0, 0.0, 0.0, 0.0f32);
    let mut last = framer.view;
    let mut cut = Yuv::default();
    for (i, p) in files.iter().enumerate() {
        let mut f = Yuv::default();
        d.decode(&std::fs::read(p).unwrap(), &mut f).unwrap();
        if walk {
            // Still for 5 s, then across the room in 5 s, and so on.
            let t = i as f32 / 150.0;
            let at = match t as usize % 4 {
                0 => 0.0,
                1 => t % 1.0,
                2 => 1.0,
                _ => 1.0 - t % 1.0,
            };
            f = far(&f, at);
        }
        let rgb = image::rgb(&f, SIZE.1, SIZE.0);
        smooth.add(&s.run(&rgb).unwrap(), &rgb);
        let t = Instant::now();
        let h = framing::head(smooth.get());
        th += t.elapsed().as_secs_f64();
        let v = framer.step(h, true, 1.0 / 30.0);
        pan = pan.max((v.x - last.x).abs().max((v.y - last.y).abs()));
        last = v;
        let t = Instant::now();
        framing::frame(&f, v, (1280, 720), &mut cut);
        tf += t.elapsed().as_secs_f64();
        let t = Instant::now();
        light.apply(&mut f.clone(), smooth.get(), h, 0.5, 1.0 / 30.0);
        tl += t.elapsed().as_secs_f64();
        dark.push(light.face);
        let mut g = f.clone();
        light.apply(&mut g, smooth.get(), h, 0.5, 0.0);
        if let Some(h) = h {
            let (x, y) = ((h.x * 1280.0) as usize, (h.y * 720.0) as usize);
            lit.push(
                g.y[y.min(719) * 1280 + x.min(1279)] as f32
                    - f.y[y.min(719) * 1280 + x.min(1279)] as f32,
            );
        }
        if i % 5 != 0 {
            continue;
        }
        let found = net.detect(&f.y, f.w, f.h, 4, 0.7);
        let Some(b) = found.first() else { continue };
        faces += 1;
        let Some(h) = h else {
            none += 1;
            continue;
        };
        both += 1;
        let (fx, fy) = ((b.x + b.w / 2.0) / 1280.0, (b.y + b.h / 2.0) / 720.0);
        dx.push((h.x - fx) * 1280.0 / b.w);
        dy.push((h.y - fy) * 720.0 / b.h);
        ratio.push(h.h * 720.0 / b.h);
        let q = |a: f32, c: f32| (a - c) / v.size + 0.5;
        px.push(q(fx, v.x));
        py.push(q(fy, v.y));
        ph.push(b.h / 720.0 / v.size);
        let e = |a: f32, r: f32, c: f32| q(a - r, c) >= 0.0 && q(a + r, c) <= 1.0;
        whole += (b.x >= 0.0 && b.y >= 0.0 && b.x + b.w <= 1280.0 && b.y + b.h <= 720.0) as usize;
        sizes.push(v.size);
        if std::env::var_os("TRACE").is_some() {
            println!(
                "{i:4} face {fx:.2} {fy:.2} h {:.2} | head {:.2} {:.2} h {:.2} | view {:.2} {:.2} size {:.2}",
                b.h / 720.0,
                h.x,
                h.y,
                h.h,
                v.x,
                v.y,
                v.size
            );
        }
        inside += (e(fx, b.w / 2560.0, v.x) && e(fy, b.h / 1440.0, v.y)) as usize;
    }
    let n = files.len() as f64;
    println!(
        "{faces} frames with a face: head found in {both}, missed in {none}; face fully in view {inside}, in the camera's picture {whole}"
    );
    let show = |name: &str, v: &mut Vec<f32>| {
        v.sort_by(f32::total_cmp);
        let q = |p: usize| v[v.len() * p / 100];
        println!(
            "{name:32} p5 {:7.3}  median {:7.3}  p95 {:7.3}",
            q(5),
            q(50),
            q(95)
        );
    };
    show("head − face x (face widths)", &mut dx);
    show("head − face y (face heights)", &mut dy);
    show("head height / face height", &mut ratio);
    show("view size", &mut sizes);
    show("face x in the view", &mut px);
    show("face y in the view", &mut py);
    show("face height in the view", &mut ph);
    show("face brightness before", &mut dark);
    show("light at the head centre", &mut lit);
    println!(
        "largest pan {pan:.4} per frame; head {:.3} ms, cut {:.2} ms, light {:.2} ms",
        th / n * 1e3,
        tf / n * 1e3,
        tl / n * 1e3
    );
}
