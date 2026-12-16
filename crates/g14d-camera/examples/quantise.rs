//! `quantise <frames dir>`: Longpipe with its body in int8, against itself in fp32, on recorded frames (calibrated on
//! the even ones, measured on the odd ones).
use g14d_camera::graph::Graph;
use g14d_camera::jpeg::{Decoder, Yuv};
use g14d_camera::net::{Calibration, Net, QNet, Ranges, pixels, transpose};
use g14d_camera::{image, onnx};

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let home = std::env::var("HOME").unwrap();
    let path = home + "/.local/share/g14d/camera/models/longpipe/matting_landscape.onnx";
    let g = Graph::new(
        onnx::load(&std::fs::read(path).unwrap()).unwrap(),
        &[1, 3, 224, 384],
    )
    .unwrap();
    let find = |op: &str, dims: &[usize]| {
        g.steps
            .iter()
            .position(|s| s.node.op == op && s.dims[1..] == *dims)
            .unwrap()
    };
    let (first, last) = (6, find("Relu", &[2, 112, 192]));
    let mut net = Net::lower(&g, first, last, true).unwrap();
    net.fuse_last_upsample().unwrap();
    for (k, s) in net.steps.iter().enumerate() {
        let what = match &s.op {
            g14d_camera::net::Op::Conv(c) => format!(
                "{}x{} s{} {} {:?} {:?}",
                c.k,
                c.k,
                c.stride,
                if c.depthwise { "dw" } else { "full" },
                c.act,
                c.pad
            ),
            _ => "up2".into(),
        };
        println!(
            "{k:2} {what:40} {:?} -> {:?}",
            s.inputs.iter().map(|&t| net.shapes[t]).collect::<Vec<_>>(),
            net.shapes[k + 1]
        );
    }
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
        let mut keep = Vec::new();
        let rgb = image::rgb(&f, 384, 224);
        let out = g
            .run_with(rgb.clone(), |s, t| {
                if std::ptr::eq(s, &g.steps[first - 1]) {
                    keep.push(t.floats().to_vec());
                }
            })
            .unwrap();
        data.push((
            transpose(&keep[0], (32, 56, 96)),
            rgb,
            out.floats().to_vec(),
        ));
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
    let mut r = Ranges::new(&net, max);
    cal.iter().for_each(|t| r.add(&net, t));
    let score = |name: &str, f: &dyn Fn(&[f32]) -> Vec<f32>| {
        let (mut iou, mut mad, mut worst) = (Vec::new(), 0.0, 0.0f32);
        for (x, rgb, alpha) in data.iter().skip(1).step_by(2) {
            let y = pixels(&f(x), *net.shapes.last().unwrap());
            let y = transpose(&y, (2, 192, 112));
            let a = g.resume(last, y, rgb.clone()).unwrap();
            let a = a.floats();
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
    score("fp32, last upsample fused", &|x| {
        net.forward(x.to_vec()).pop().unwrap()
    });
    for per_channel in [false, true] {
        for clip in [0.0, 1e-5, 1e-4, 1e-3] {
            let q = QNet::new(&net, &r, Calibration { clip, per_channel });
            score(
                &format!("int8 clip {clip:e} per-channel {per_channel}"),
                &|x| q.output(q.forward(q.input(x)).last().unwrap()),
            );
        }
    }
}
