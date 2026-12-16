//! `compare <frames dir> <out dir> <every>`: the candidate segmentation models (fp32) on recorded frames, against MODNet.
use g14d_camera::graph::{Graph, bilinear};
use g14d_camera::jpeg::{Decoder, Yuv};
use g14d_camera::{image, onnx};
use std::path::Path;

const W: usize = 512;
const H: usize = 288;

fn model(p: &str, h: usize, w: usize) -> Graph {
    let dir = std::env::var("HOME").unwrap() + "/.local/share/g14d/camera/models/";
    let m = onnx::load(&std::fs::read(Path::new(&dir).join(p)).unwrap()).unwrap();
    Graph::new(m, &[1, 3, h, w]).unwrap()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let every: usize = a[2].parse().unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&a[0])
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    std::fs::create_dir_all(&a[1]).unwrap();
    let reference = model("modnet/modnet.onnx", H, W);
    let cands = [
        (
            "longpipe",
            model("longpipe/matting_landscape.onnx", 224, 384),
            224,
            384,
        ),
        (
            "longpipe base",
            model("longpipe/matting_base_landscape.onnx", 112, 192),
            112,
            192,
        ),
        (
            "mediapipe",
            model("mediapipe/selfie_landscape.onnx", 144, 256),
            144,
            256,
        ),
    ];
    let mut d = Decoder::new().unwrap();
    let mut f = Yuv::default();
    let mut stat = vec![Vec::new(); cands.len()];
    for p in files.iter().step_by(every) {
        d.decode(&std::fs::read(p).unwrap(), &mut f).unwrap();
        let x = image::rgb(&f, W, H);
        let r = reference
            .run(x.iter().map(|v| v * 2.0 - 1.0).collect())
            .unwrap();
        let r = r.floats().to_vec();
        let mut masks = vec![r.clone()];
        for (k, (_, g, h, w)) in cands.iter().enumerate() {
            let m = g.run(image::rgb(&f, *w, *h)).unwrap();
            let m = bilinear(m.floats(), *h, *w, H, W);
            let (mut i, mut u, mut s) = (0, 0, 0.0);
            for (a, b) in m.iter().zip(&r) {
                let (p, q) = (*a > 0.5, *b > 0.5);
                i += (p && q) as usize;
                u += (p || q) as usize;
                s += (a - b).abs();
            }
            stat[k].push((i as f32 / u.max(1) as f32, s / r.len() as f32, u));
            masks.push(m);
        }
        // A strip: the frame and each model's cut-out on green.
        let n = masks.len() + 1;
        let mut out = format!("P6\n{} {H}\n255\n", W * n).into_bytes();
        for y in 0..H {
            for t in 0..n {
                for px in 0..W {
                    let i = y * W + px;
                    let m = if t == 0 { 1.0 } else { masks[t - 1][i] };
                    for (c, bg) in [0.0, 0.7, 0.0].iter().enumerate() {
                        out.push(((x[c * W * H + i] * m + bg * (1.0 - m)) * 255.0) as u8);
                    }
                }
            }
        }
        let name = p.file_stem().unwrap().to_string_lossy();
        std::fs::write(format!("{}/{name}.ppm", a[1]), out).unwrap();
    }
    for (k, (name, ..)) in cands.iter().enumerate() {
        let mut v: Vec<f32> = stat[k].iter().filter(|s| s.2 > 2000).map(|s| s.0).collect();
        v.sort_by(f32::total_cmp);
        let mad = stat[k].iter().map(|s| s.1).sum::<f32>() / stat[k].len() as f32;
        println!(
            "{name:14} IoU vs MODNet: p10 {:.3} median {:.3}  MAD {mad:.4}  ({} of {} frames with a person)",
            v[v.len() / 10],
            v[v.len() / 2],
            v.len(),
            stat[k].len()
        );
    }
}
