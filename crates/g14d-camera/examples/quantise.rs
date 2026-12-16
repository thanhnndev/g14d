//! `quantise <frames dir> [scales file]`: Longpipe with its body in int8, against itself in fp32, on recorded frames
//! (calibrated on the even ones, measured on the odd ones). Writes the chosen scales to the file.
use g14d_camera::image;
use g14d_camera::jpeg::{Decoder, Yuv};
use g14d_camera::net::{Calibration, QNet, Ranges};
use g14d_camera::segment::{Model, SIZE};

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let home = std::env::var("HOME").unwrap();
    let path = home + "/.local/share/g14d/camera/models/longpipe/matting_landscape.onnx";
    let m = Model::load(&std::fs::read(path).unwrap()).unwrap();
    let net = &m.net;
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    let mut d = Decoder::new().unwrap();
    let mut data = Vec::new();
    for p in files.iter().step_by(12) {
        let mut f = Yuv::default();
        d.decode(&std::fs::read(p).unwrap(), &mut f).unwrap();
        let rgb = image::rgb(&f, SIZE.1, SIZE.0);
        let out = m.graph.run(rgb.clone()).unwrap().floats().to_vec();
        data.push((m.front(&rgb).unwrap(), rgb, out));
    }
    let mut max = vec![0.0f32; net.shapes.len()];
    let cal: Vec<Vec<Vec<f32>>> = data
        .iter()
        .step_by(2)
        .map(|x| net.forward(x.0.clone()))
        .collect();
    for t in &cal {
        for (m, x) in max.iter_mut().zip(t) {
            *m = x.iter().fold(*m, |a, v| a.max(v.abs()));
        }
    }
    let mut r = Ranges::new(net, max);
    cal.iter().for_each(|t| r.add(net, t));
    let score = |name: &str, f: &dyn Fn(&[f32]) -> Vec<f32>| {
        let (mut iou, mut mad, mut worst) = (Vec::new(), 0.0, 0.0f32);
        for (x, rgb, alpha) in data.iter().skip(1).step_by(2) {
            let a = m.back(&f(x), rgb).unwrap();
            let (mut i, mut u, mut s) = (0, 0, 0.0);
            for (p, q) in a.iter().zip(alpha) {
                i += (*p > 0.5 && *q > 0.5) as usize;
                u += (*p > 0.5 || *q > 0.5) as usize;
                s += (p - q).abs();
            }
            if u > 500 {
                iou.push(i as f32 / u as f32);
            }
            let m = s / a.len() as f32;
            mad += m;
            worst = worst.max(m);
        }
        iou.sort_by(f32::total_cmp);
        println!(
            "{name:34} IoU min {:.4} p10 {:.4} median {:.4}  MAD mean {:.5} worst {worst:.5}",
            iou[0],
            iou[iou.len() / 10],
            iou[iou.len() / 2],
            mad / (data.len() / 2) as f32
        );
    };
    let int8 = |q: &QNet, x: &[f32]| q.output(q.forward(q.input(x)).last().unwrap());
    score("fp32, last upsample fused", &|x| {
        net.forward(x.to_vec()).pop().unwrap()
    });
    for per_channel in [false, true] {
        for clip in [0.0, 1e-5, 1e-4, 1e-3] {
            let q = QNet::new(net, &r, Calibration { clip, per_channel });
            score(
                &format!("int8 clip {clip:e} per-channel {per_channel}"),
                &|x| int8(&q, x),
            );
        }
    }
    if let Some(to) = std::env::args().nth(2) {
        let c = Calibration {
            clip: 1e-4,
            per_channel: false,
        };
        let q = QNet::new(net, &r, c);
        let text: String = q.scales.iter().map(|s| format!("{}\n", s[0])).collect();
        std::fs::write(to, text).unwrap();
    } else {
        let q = m.quantised().unwrap();
        score("int8, committed scales", &|x| int8(&q, x));
    }
}
