//! `mask-check <frames dir> [strips dir]`: ways to steady and sharpen the NPU's mask, measured on recorded frames.
//! Flicker: mean change per frame where the picture itself does not change. Edge error: mean difference to MODNet
//! within a few pixels of its edge. Leak: background shown sharp (mask over 0.5 where MODNet says under 0.05).
use g14d_camera::graph::{Graph, bilinear};
use g14d_camera::jpeg::{Decoder, Yuv};
use g14d_camera::mask::Smooth;
use g14d_camera::npu::Segmenter;
use g14d_camera::segment::SIZE;
use g14d_camera::{image, onnx};
use std::path::Path;

/// Input of the medium tier.
const MH: usize = 320;
const MW: usize = 512;
const N: usize = SIZE.0 * SIZE.1;
const W: usize = SIZE.1;
const H: usize = SIZE.0;

fn boxed(x: &[f32], r: usize) -> Vec<f32> {
    let pass = |x: &[f32], w: usize, h: usize| {
        let mut o = vec![0.0; w * h];
        for y in 0..h {
            let row = &x[y * w..][..w];
            let mut s: f32 = row[..r.min(w)].iter().sum();
            let mut n = r.min(w) as f32;
            for i in 0..w {
                if i + r < w {
                    s += row[i + r];
                    n += 1.0;
                }
                if i > r {
                    s -= row[i - r - 1];
                    n -= 1.0;
                }
                o[i * h + y] = s / n;
            }
        }
        o
    };
    pass(&pass(x, W, H), H, W)
}

fn old(p: &[f32], m: &[f32], _: &[f32]) -> Vec<f32> {
    p.iter()
        .zip(m)
        .map(|(p, m)| p + (m - p) * ((m - p).abs() * 4.0 + 0.375).min(1.0))
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::env::var("HOME").unwrap() + "/.local/share/g14d/camera/models/";
    let reference = Graph::new(
        onnx::load(&std::fs::read(dir.clone() + "modnet/modnet.onnx").unwrap()).unwrap(),
        &[1, 3, 288, 512],
    )
    .unwrap();
    let mut s = Segmenter::open(
        &Path::new(&dir).join("longpipe/matting_landscape.onnx"),
        &g14d_npu::ops::cache::root(),
    )
    .unwrap();
    // The next larger tier of the same network, if it is there.
    let medium = std::fs::read(dir.clone() + "longpipe-medium/matting_landscape.onnx")
        .ok()
        .map(|b| Graph::new(onnx::load(&b).unwrap(), &[1, 3, MH, MW]).unwrap());
    let (mut smooth, mut smooth2) = (Smooth::default(), Smooth::default());
    let mut files: Vec<_> = std::fs::read_dir(&a[0])
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    let curve = |m: &f32| ((m - 0.06) * 1.133).clamp(0.0, 1.0);
    let names = [
        "network",
        "per pixel",
        "mask::Smooth",
        "medium network",
        "medium, mask::Smooth",
    ];
    let mut state: Vec<Vec<f32>> = vec![vec![]; names.len()];
    let mut shown: Vec<Vec<f32>> = vec![vec![]; names.len()];
    let (mut flick, mut edge, mut leak, mut lose) = (
        vec![0.0f64; names.len()],
        vec![0.0f64; names.len()],
        vec![0usize; names.len()],
        vec![0usize; names.len()],
    );
    let (mut still, mut en, mut bg, mut fg) = (0usize, 0usize, 0usize, 0usize);
    let mut last: Vec<f32> = vec![];
    let mut d = Decoder::new().unwrap();
    for (k, p) in files.iter().enumerate() {
        let mut f = Yuv::default();
        d.decode(&std::fs::read(p).unwrap(), &mut f).unwrap();
        let rgb = image::rgb(&f, W, H);
        let luma: Vec<f32> = (0..N)
            .map(|i| 0.3 * rgb[i] + 0.59 * rgb[N + i] + 0.11 * rgb[2 * N + i])
            .collect();
        let raw: Vec<f32> = s
            .run(&rgb)
            .unwrap()
            .iter()
            .map(|v| *v as f32 / 255.0)
            .collect();
        let motion = if last.is_empty() {
            vec![1.0; N]
        } else {
            boxed(
                &luma
                    .iter()
                    .zip(&last)
                    .map(|(a, b)| (a - b).abs())
                    .collect::<Vec<_>>(),
                3,
            )
        };
        if state[0].is_empty() {
            state.fill(raw.clone());
        }
        smooth.add(&s.run(&rgb).unwrap(), &rgb);
        let big = medium.as_ref().map_or(vec![0.0; N], |g| {
            let m = g.run(image::rgb(&f, MW, MH)).unwrap();
            bilinear(m.floats(), MH, MW, H, W)
        });
        let b: Vec<u8> = big.iter().map(|v| (v * 255.0) as u8).collect();
        smooth2.add(&b, &rgb);
        let now = vec![
            raw.clone(),
            old(&state[1], &raw, &motion),
            smooth.get().iter().map(|v| *v as f32 / 255.0).collect(),
            big,
            smooth2.get().iter().map(|v| *v as f32 / 255.0).collect(),
        ];
        let mut still_px = vec![];
        if !last.is_empty() {
            still_px = (0..N).filter(|i| motion[*i] < 0.008).collect();
            still += still_px.len();
        }
        for (v, n) in now.iter().enumerate() {
            let out: Vec<f32> = n.iter().map(curve).collect();
            if !shown[v].is_empty() {
                flick[v] += still_px
                    .iter()
                    .map(|&i| (out[i] - shown[v][i]).abs() as f64)
                    .sum::<f64>();
            }
            shown[v] = out;
        }
        state = now;
        last = luma;
        if k % 16 == 8 {
            let x = image::rgb(&f, 512, 288);
            let r = reference
                .run(x.iter().map(|v| v * 2.0 - 1.0).collect())
                .unwrap();
            let r = bilinear(r.floats(), 288, 512, H, W);
            let hard: Vec<f32> = r.iter().map(|v| (*v > 0.5) as u8 as f32).collect();
            let near: Vec<usize> = boxed(&hard, 4)
                .iter()
                .enumerate()
                .filter(|(_, v)| **v > 0.02 && **v < 0.98)
                .map(|(i, _)| i)
                .collect();
            en += near.len();
            bg += r.iter().filter(|v| **v < 0.05).count();
            fg += r.iter().filter(|v| **v > 0.95).count();
            for (v, o) in shown.iter().enumerate() {
                edge[v] += near
                    .iter()
                    .map(|&i| (o[i] - r[i]).abs() as f64)
                    .sum::<f64>();
                leak[v] += (0..N).filter(|&i| r[i] < 0.05 && o[i] > 0.5).count();
                lose[v] += (0..N).filter(|&i| r[i] > 0.95 && o[i] < 0.5).count();
            }
            if let Some(dir) = a.get(1) {
                let pick: Vec<&[f32]> = vec![&shown[2], &shown[4], &r];
                let mut out = format!("P6\n{} {H}\n255\n", W * 4).into_bytes();
                for y in 0..H {
                    for t in 0..4 {
                        for px in 0..W {
                            let i = y * W + px;
                            let m = if t == 0 { 1.0 } else { pick[t - 1][i] };
                            for (c, b) in [0.0, 0.7, 0.0].iter().enumerate() {
                                out.push(((rgb[c * N + i] * m + b * (1.0 - m)) * 255.0) as u8);
                            }
                        }
                    }
                }
                std::fs::write(format!("{dir}/m{k:04}.ppm"), out).unwrap();
            }
        }
    }
    println!("{:30} flicker  edge error  leak %   lost %", "");
    for v in 0..names.len() {
        println!(
            "{:30} {:.5}  {:.4}      {:.3}    {:.3}",
            names[v],
            flick[v] / still as f64,
            edge[v] / en as f64,
            leak[v] as f64 * 100.0 / bg as f64,
            lose[v] as f64 * 100.0 / fg as f64
        );
    }
}
