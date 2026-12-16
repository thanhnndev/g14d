//! `replay-load <folder of JPEG files> <seconds>`: the camera's work for every frame (decode, person mask on the NPU,
//! blur) at 30 fps and at its realtime priority, without the webcam or the loopback device: a load to measure others by.
use g14d_camera::jpeg::{Decoder, Yuv};
use g14d_camera::npu::Segmenter;
use g14d_camera::segment::SIZE;
use g14d_camera::source::Source;
use g14d_camera::{blur, image, mask::Smooth, v4l2};
use std::path::Path;
use std::time::{Duration, Instant};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let home = std::env::var("HOME").unwrap();
    let model = home + "/.local/share/g14d/camera/models/longpipe/matting_landscape.onnx";
    let mut net = Segmenter::open(Path::new(&model), &g14d_npu::ops::cache::root()).unwrap();
    let mut src = Source::open(Path::new(&a[1]), (1280, 720), 30).unwrap();
    let secs: f32 = a[2].parse().unwrap();
    if a.get(3).is_none() {
        g14d_camera::sched::realtime(true);
    }
    let (mut dec, mut f, mut jpeg) = (Decoder::new().unwrap(), Yuv::default(), vec![]);
    let (mut smooth, mut out) = (Smooth::default(), vec![]);
    let (mut added, mut npu, mut last, mut lost) = (vec![], vec![], None, 0);
    let start = Instant::now();
    while start.elapsed().as_secs_f32() < secs {
        let s = src.next(&mut jpeg, Duration::from_secs(2)).unwrap();
        lost += last.map_or(0, |l| s.sequence.wrapping_sub(l) - 1);
        last = Some(s.sequence);
        dec.decode(&jpeg, &mut f).unwrap();
        let rgb = image::rgb(&f, SIZE.1, SIZE.0);
        let m = net.run(&rgb).unwrap();
        npu.push(net.npu.as_secs_f32() * 1e3);
        smooth.add(&m, &rgb);
        out.resize(f.w * f.h * 3 / 2, 0);
        blur::blur(&f, Some(smooth.get()), 0.5, &mut out);
        added.push((v4l2::now() - s.time).as_secs_f32() * 1e3);
    }
    let fps = added.len() as f32 / start.elapsed().as_secs_f32();
    added.sort_by(f32::total_cmp);
    npu.sort_by(f32::total_cmp);
    let q = |v: &[f32], p: usize| v[(v.len() - 1) * p / 100];
    println!(
        "camera: {fps:.1} fps, {lost} lost, added p50 {:.1} p99 {:.1} ms, NPU p50 {:.2} p99 {:.2} ms",
        q(&added, 50),
        q(&added, 99),
        q(&npu, 50),
        q(&npu, 99)
    );
}
