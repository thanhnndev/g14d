//! `segment-check <frames dir>`: masks of the NPU segmenter against the fp32 network on recorded frames, with times.
use g14d_camera::image;
use g14d_camera::jpeg::{Decoder, Yuv};
use g14d_camera::npu::{Prepared, Segmenter};
use g14d_camera::segment::{Model, SIZE};
use std::path::Path;
use std::time::Instant;
fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let home = std::env::var("HOME").unwrap();
    let path = home + "/.local/share/g14d/camera/models/longpipe/matting_landscape.onnx";
    let path = Path::new(&path);
    let root = g14d_npu::ops::cache::root();
    let tc = g14d_npu::toolchain::Toolchain::discover().unwrap();
    Prepared::new(path)
        .unwrap()
        .design(&root, Some(&tc))
        .unwrap();
    let t = Instant::now();
    let mut s = Segmenter::open(path, &root).unwrap();
    println!("open {:.0} ms", t.elapsed().as_secs_f32() * 1e3);
    let m = Model::load(&std::fs::read(path).unwrap()).unwrap();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    let (mut iou, mut mad, mut ms, mut npu) = (vec![], vec![], vec![], vec![]);
    let mut d = Decoder::new().unwrap();
    for p in files.iter().skip(6).step_by(12) {
        let mut f = Yuv::default();
        d.decode(&std::fs::read(p).unwrap(), &mut f).unwrap();
        let rgb = image::rgb(&f, SIZE.1, SIZE.0);
        let want = m.graph.run(rgb.clone()).unwrap();
        let t = Instant::now();
        let got = s.run(&rgb).unwrap();
        ms.push(t.elapsed().as_secs_f32() * 1e3);
        npu.push(s.npu.as_secs_f32() * 1e3);
        let (mut i, mut u, mut a) = (0, 0, 0.0);
        for (g, w) in got.iter().zip(want.floats()) {
            i += (*g > 127 && *w > 0.5) as usize;
            u += (*g > 127 || *w > 0.5) as usize;
            a += (*g as f32 / 255.0 - w).abs();
        }
        if u > 500 {
            iou.push(i as f32 / u as f32);
        }
        mad.push(a / got.len() as f32);
    }
    for v in [&mut iou, &mut mad, &mut ms, &mut npu] {
        v.sort_by(f32::total_cmp);
    }
    let q = |v: &[f32], p: usize| v[(v.len() * p / 100).min(v.len() - 1)];
    println!(
        "{} frames: IoU p10 {:.4} median {:.4}, MAD median {:.5} max {:.5}",
        mad.len(),
        q(&iou, 10),
        q(&iou, 50),
        q(&mad, 50),
        q(&mad, 100)
    );
    println!(
        "run p50 {:.2} max {:.2} ms, of that NPU p50 {:.2} max {:.2} ms",
        q(&ms, 50),
        q(&ms, 100),
        q(&npu, 50),
        q(&npu, 100)
    );
}
