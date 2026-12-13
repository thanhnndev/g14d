//! Is the int8 reference (g14d_npu::ops::chain, via quant / qyunet) usable as the CPU fallback? Times the int8 integer
//! forward of SFace and YuNet against the fp32 CPU path on synthetic frames (no camera, no face data; calibration on
//! the same synthetic frames, which is fine for timing).
//! Usage: cpu-int8-vs-f32 <models_dir> [runs=10]
use g14d_face::camera::{H, W};
use g14d_face::qyunet::{NGraph, QYuNet, im2col};
use g14d_face::runtime::{SCALE, load_models};
use g14d_face::{quant, sface, yunet};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let runs: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let (net, sf) = load_models(std::path::Path::new(&a[1])).unwrap();
    let mut s = 1u32;
    let mut rnd = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 24) as u8
            })
            .collect()
    };
    let frames: Vec<Vec<u8>> = (0..4).map(|_| rnd(W * H)).collect();
    let crops: Vec<Vec<u8>> = (0..4).map(|_| rnd(sface::INPUT * sface::INPUT)).collect();
    let g = NGraph::from_yunet(&net);
    let taps: Vec<Vec<yunet::T>> = frames
        .iter()
        .map(|f| {
            let (i, h, w) = yunet::prepare(f, W, H, SCALE);
            g.forward(&i, h, w)
        })
        .collect();
    let qy = QYuNet::calibrate(&g, &taps, 1e-4);
    let staps: Vec<Vec<Vec<f32>>> = crops
        .iter()
        .map(|c| {
            let mut t = vec![];
            sf.forward(c, Some(&mut t));
            t
        })
        .collect();
    let qs = quant::QSFace::calibrate(
        &sf,
        &staps,
        quant::Options {
            per_channel_weights: true,
            clip_fraction: 1e-4,
        },
    );
    let time = |name: &str, f: &mut dyn FnMut()| {
        f();
        let mut v: Vec<f64> = (0..runs)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{name:22} p50 {:7.1} ms  max {:7.1} ms",
            v[v.len() / 2],
            v[v.len() - 1]
        );
    };
    let (img, h, w) = yunet::prepare(&frames[0], W, H, SCALE);
    time("YuNet fp32", &mut || {
        std::hint::black_box(net.forward(&img, h, w));
    });
    let x0 = im2col(&img, h, w);
    time("YuNet int8 reference", &mut || {
        std::hint::black_box(qy.forward(&x0));
    });
    time("SFace fp32", &mut || {
        std::hint::black_box(sf.forward(&crops[0], None));
    });
    time("SFace int8 reference", &mut || {
        std::hint::black_box(qs.forward(&crops[0]));
    });
}
