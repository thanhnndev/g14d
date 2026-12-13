//! Research bench: YuNet fp32 on IR frames, plus the 5-point alignment SFace expects.
//! Usage: face-detect <face_detection_yunet_2026may.onnx> <frames.raw> <outdir> [scale=1] [min_score=0.6]
//! Frames are GREY 640×400 (`v4l2-ctl --stream-to`); dark (emitter-off) frames are skipped. Writes into <outdir>
//! (keep it private: it holds face images): det_<k>.png (frame, box, landmarks) for a few frames,
//! aligned.png (all aligned 112×112 crops in a grid), aligned.raw (the crops, for SFace), detect.txt.
// Whole frames are cut out of a capture: plain slices read better than W*H-sized arrays.
#![allow(clippy::chunks_exact_to_as_chunks)]
use g14d_face::{onnx, png, yunet};
use std::fmt::Write as _;
use std::time::Instant;

const W: usize = 640;
const H: usize = 400;

fn draw(frame: &[u8], faces: &[yunet::Face]) -> Vec<u8> {
    let mut rgb: Vec<u8> = frame.iter().flat_map(|&v| [v, v, v]).collect();
    let mut put = |x: i32, y: i32, c: [u8; 3]| {
        if x >= 0 && y >= 0 && (x as usize) < W && (y as usize) < H {
            let i = (y as usize * W + x as usize) * 3;
            rgb[i..i + 3].copy_from_slice(&c);
        }
    };
    let cols = [
        [255, 60, 60],
        [60, 160, 255],
        [60, 255, 60],
        [255, 200, 0],
        [255, 0, 255],
    ];
    for f in faces {
        let (x0, y0, x1, y1) = (
            f.x as i32,
            f.y as i32,
            (f.x + f.w) as i32,
            (f.y + f.h) as i32,
        );
        for t in 0..2 {
            for x in x0..=x1 {
                put(x, y0 + t, [0, 255, 0]);
                put(x, y1 - t, [0, 255, 0]);
            }
            for y in y0..=y1 {
                put(x0 + t, y, [0, 255, 0]);
                put(x1 - t, y, [0, 255, 0]);
            }
        }
        for (k, p) in f.kps.iter().enumerate() {
            for dy in -2..=2 {
                for dx in -2..=2 {
                    put(p.0 as i32 + dx, p.1 as i32 + dy, cols[k]);
                }
            }
        }
    }
    rgb
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = onnx::load(&std::fs::read(&a[1]).expect("model")).expect("parse");
    let net = yunet::YuNet::from_onnx(&g).expect("yunet");
    let out = std::path::PathBuf::from(&a[3]);
    std::fs::create_dir_all(&out).unwrap();
    let scale: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(1);
    let min_score: f32 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(0.6);
    let (_, ph, pw) = yunet::prepare(&vec![0; W * H], W, H, scale);
    println!(
        "steps {}  input {pw}×{ph}  {:.1} MMAC",
        net.steps.len(),
        net.macs(ph, pw) as f64 / 1e6
    );

    let raw = std::fs::read(&a[2]).expect("frames");
    let lit: Vec<&[u8]> = raw
        .chunks_exact(W * H)
        .filter(|f| f.iter().map(|&v| v as u64).sum::<u64>() / (W * H) as u64 > 20)
        .collect();
    let mut log = String::new();
    let mut crops: Vec<u8> = Vec::new();
    let (mut n0, mut n1, mut n2) = (0, 0, 0);
    let mut ms = Vec::new();
    for (k, f) in lit.iter().enumerate() {
        let t = Instant::now();
        let faces = net.detect(f, W, H, scale, min_score);
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        match faces.len() {
            0 => n0 += 1,
            1 => n1 += 1,
            _ => n2 += 1,
        }
        let _ = write!(log, "frame {k}: {} face(s)", faces.len());
        for fc in &faces {
            let _ = write!(
                log,
                "  [score {:.3} box {:.0},{:.0} {:.0}×{:.0}]",
                fc.score, fc.x, fc.y, fc.w, fc.h
            );
        }
        log.push('\n');
        if let Some(best) = faces.first() {
            crops.extend(yunet::align(f, W, H, best));
        }
        if k % (lit.len() / 4).max(1) == 0 || (faces.len() == 1 && crops.len() == 112 * 112) {
            std::fs::write(
                out.join(format!("det_{k}.png")),
                png::encode(W, H, 3, &draw(f, &faces)),
            )
            .unwrap();
        }
    }
    std::fs::write(out.join("detect.txt"), &log).unwrap();
    std::fs::write(out.join("aligned.raw"), &crops).unwrap();
    // grid of crops, 8 per row
    let n = 112;
    let cnt = crops.len() / (n * n);
    if cnt > 0 {
        let cols = cnt.min(8);
        let rows = cnt.div_ceil(cols);
        let mut grid = vec![40u8; cols * n * rows * n];
        for i in 0..cnt {
            let (gx, gy) = (i % cols, i / cols);
            for y in 0..n {
                let dst = (gy * n + y) * cols * n + gx * n;
                grid[dst..dst + n]
                    .copy_from_slice(&crops[i * n * n + y * n..i * n * n + (y + 1) * n]);
            }
        }
        std::fs::write(
            out.join("aligned.png"),
            png::encode(cols * n, rows * n, 1, &grid),
        )
        .unwrap();
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{} lit frames: {n1} with one face, {n0} with none, {n2} with several; CPU fp32 p50 {:.1} ms p99 {:.1} ms",
        lit.len(),
        ms[ms.len() / 2],
        ms[(ms.len() - 1) * 99 / 100]
    );
    print!("{}", log.lines().take(6).collect::<Vec<_>>().join("\n"));
    println!();
}
