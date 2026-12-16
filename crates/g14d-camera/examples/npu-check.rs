//! `npu-check [steps per stage] [first..end stage] [dispatches]`: build the segmentation body for the NPU, compare it bit for bit with
//! the integer reference on noise, and time it.
use g14d_camera::net::QNet;
use g14d_camera::segment::Model;
use g14d_npu::host::Design;
use g14d_npu::ops::{cache, cnn};
use std::time::Instant;

fn main() {
    let arg = |i: usize| std::env::args().nth(i);
    let most: usize = arg(1).map_or(4, |v| v.parse().unwrap());
    let home = std::env::var("HOME").unwrap();
    let path = home + "/.local/share/g14d/camera/models/longpipe/matting_landscape.onnx";
    let m = Model::load(&std::fs::read(path).unwrap()).unwrap();
    let q: QNet = m.quantised().unwrap();
    let p = cnn::plan(&q.shapes, &q.steps, most).unwrap();
    print!("{}", p.describe());
    println!("{} stages, buffers {:?}", p.stages(), p.sizes);
    let defs: Vec<String> = std::env::var("CNN_DEFS")
        .map(|v| v.split(' ').map(String::from).collect())
        .unwrap_or_default();
    let tc = g14d_npu::toolchain::Toolchain::discover().unwrap();
    let t = Instant::now();
    let part: Vec<usize> = arg(2)
        .map(|v| v.split("..").map(|n| n.parse().unwrap()).collect())
        .unwrap_or(vec![0, p.stages()]);
    let elf = p
        .build(part[0]..part[1], &defs, &cache::root(), Some(&tc))
        .unwrap();
    println!("{} ({:.1} s)", elf.display(), t.elapsed().as_secs_f32());

    let (c, h, w) = q.shapes[0];
    let mut s = 1u32;
    let x: Vec<i8> = (0..c * h * w)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            // Blobs and noise: large values, small ones and zeros.
            ((s % 128) as usize * (i / 64 % 5) / 4) as i8
        })
        .collect();
    let t = Instant::now();
    let want = q.forward(x.clone());
    println!("reference {:.1} ms", t.elapsed().as_secs_f32() * 1e3);
    let mut d = Design::full_elf(&elf, "main:run").unwrap();
    for n in p.sizes {
        d.add_buffer(n).unwrap();
    }
    let bytes = |v: &[i8]| v.iter().map(|b| *b as u8).collect::<Vec<u8>>();
    let mut inp = vec![0i8; p.sizes[0]];
    cnn::to_layout(&x, q.shapes[0], &mut inp);
    d.buffer_mut(cnn::IN).copy_from_slice(&bytes(&inp));
    d.buffer_mut(cnn::PRM)[..p.params.len()].copy_from_slice(&p.params);
    d.dispatch(0b1111, 0b1100, 2000).unwrap();
    for (t, b, read) in p.tensors(&q.shapes) {
        let buf: Vec<i8> = d.buffer(b).iter().map(|b| *b as i8).collect();
        let got = read(&buf);
        let bad = got.iter().zip(&want[t]).filter(|(a, b)| a != b).count();
        println!(
            "tensor {t:2} {:?}: {bad} of {} differ",
            q.shapes[t],
            got.len()
        );
    }
    let runs: usize = arg(3).map_or(500, |v| v.parse().unwrap());
    let first: Vec<u8> = d.buffer(cnn::OUT).to_vec();
    let mut ms: Vec<f32> = (0..runs)
        .map(|i| {
            let t = Instant::now();
            d.dispatch(1, 4, 2000)
                .unwrap_or_else(|e| panic!("dispatch {i}: {e}"));
            t.elapsed().as_secs_f32() * 1e3
        })
        .collect();
    if d.buffer(cnn::OUT) != first {
        println!("OUTPUT CHANGED");
    }
    ms.sort_by(f32::total_cmp);
    println!(
        "dispatch p50 {:.3} ms, p99 {:.3} ms",
        ms[runs / 2],
        ms[runs * 99 / 100]
    );
}
