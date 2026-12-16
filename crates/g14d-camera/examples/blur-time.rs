//! `blur-time <jpeg> [out dir]`: time of each CPU step of background blur on one frame, with a mask from the fp32 network.
use g14d_camera::jpeg::{Decoder, Yuv};
use g14d_camera::segment::{Model, SIZE};
use g14d_camera::{blur, image};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let jpeg = std::fs::read(&a[1]).unwrap();
    let home = std::env::var("HOME").unwrap();
    let path = home + "/.local/share/g14d/camera/models/longpipe/matting_landscape.onnx";
    let m = Model::load(&std::fs::read(path).unwrap()).unwrap();
    let mut d = Decoder::new().unwrap();
    let mut f = Yuv::default();
    d.decode(&jpeg, &mut f).unwrap();
    let t = m.graph.run(image::rgb(&f, SIZE.1, SIZE.0)).unwrap();
    let mask: Vec<u8> = t.floats().iter().map(|v| (v * 255.0) as u8).collect();
    let mut out = vec![0; f.w * f.h * 3 / 2];
    let time = |n: &str, f: &mut dyn FnMut()| {
        let t = Instant::now();
        (0..100).for_each(|_| f());
        println!("{n:8} {:.2} ms", t.elapsed().as_secs_f64() * 10.0);
    };
    let mut g = Yuv::default();
    time("decode", &mut || d.decode(&jpeg, &mut g).unwrap());
    time("rgb", &mut || drop(image::rgb(&f, SIZE.1, SIZE.0)));
    let mut s = g14d_camera::mask::Smooth::default();
    let small = image::rgb(&f, SIZE.1, SIZE.0);
    time("smooth", &mut || {
        s.add(&mask, &small);
    });
    time("plain", &mut || blur::plain(&f, &mut out));
    time("blur", &mut || blur::blur(&f, Some(&mask), 0.5, &mut out));
    if let Some(dir) = a.get(2) {
        std::fs::write(format!("{dir}/out.yuv"), &out).unwrap();
    }
}
