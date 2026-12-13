//! Research bench: YuNet int8 (the NPU arithmetic, `qyunet`) against fp32, on IR frames.
//! Usage: face-yunet-quant <face_detection_yunet_2026may.onnx> <sface.onnx> <frames.raw> [scale=2] [clip=1e-4]
//! Lit frames: the first half calibrates, the second half is the test set. Per test frame: does int8 find the same
//! face as fp32 (score ≥ 0.6), box IoU, worst landmark error in frame pixels, and the SFace cosine between the crop
//! aligned with fp32 landmarks and the crop aligned with int8 landmarks (1.0 = alignment unchanged).
// Whole frames are cut out of a capture: plain slices read better than W*H-sized arrays.
#![allow(clippy::chunks_exact_to_as_chunks)]
use g14d_face::qyunet::{NGraph, QYuNet, im2col};
use g14d_face::{onnx, sface, yunet};

const W: usize = 640;
const H: usize = 400;

fn scale_faces(f: &mut [yunet::Face], s: f32) {
    for x in f {
        x.x *= s;
        x.y *= s;
        x.w *= s;
        x.h *= s;
        for p in &mut x.kps {
            p.0 *= s;
            p.1 *= s;
        }
    }
}

fn pct(v: &mut [f32], p: f64) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let net =
        yunet::YuNet::from_onnx(&onnx::load(&std::fs::read(&a[1]).unwrap()).unwrap()).unwrap();
    let sf = sface::SFace::from_onnx(&onnx::load(&std::fs::read(&a[2]).unwrap()).unwrap()).unwrap();
    let raw = std::fs::read(&a[3]).unwrap();
    let scale: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(2);
    let clip: f64 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(1e-4);
    let g = NGraph::from_yunet(&net);
    let lit: Vec<&[u8]> = raw
        .chunks_exact(W * H)
        .filter(|f| f.iter().map(|&v| v as u64).sum::<u64>() / (W * H) as u64 > 20)
        .collect();
    let (cal, test) = lit.split_at(lit.len() / 2);
    let cal: Vec<&[u8]> = cal
        .iter()
        .step_by((cal.len() / 40).max(1))
        .cloned()
        .collect();

    let taps: Vec<Vec<yunet::T>> = cal
        .iter()
        .map(|f| {
            let (img, h, w) = yunet::prepare(f, W, H, scale);
            g.forward(&img, h, w)
        })
        .collect();
    let q = QYuNet::calibrate(&g, &taps, clip);
    drop(taps);
    println!(
        "{} steps, {} calibration frames, {} test frames, clip {clip}",
        q.steps.len(),
        cal.len(),
        test.len()
    );
    for (i, s) in q.steps.iter().enumerate() {
        if i < 3 || matches!(s.op, g14d_face::qyunet::NOp::UpAdd) {
            println!(
                "  step {i}: {:?} shift {}",
                std::mem::discriminant(&s.op),
                s.shift
            );
        }
    }

    let (mut same, mut lost, mut extra, mut graph_diff) = (0, 0, 0, 0usize);
    let (mut ious, mut kerr, mut sdiff, mut cos) = (vec![], vec![], vec![], vec![]);
    for f in test {
        let (img, h, w) = yunet::prepare(f, W, H, scale);
        let ref_f = net.detect(f, W, H, scale, 0.6);
        // the rewritten fp32 graph must give the same faces
        let ts = g.forward(&img, h, w);
        let mut gf = NGraph::decode(&g.heads.map(|t| ts[t].clone()), 0.6);
        scale_faces(&mut gf, scale as f32);
        if gf.len() != ref_f.len()
            || gf
                .iter()
                .zip(&ref_f)
                .any(|(x, y)| (x.score - y.score).abs() > 1e-4)
        {
            graph_diff += 1;
        }
        let qt = q.forward(&im2col(&img, h, w));
        let mut qf = NGraph::decode(&q.dequant_heads(&qt), 0.6);
        scale_faces(&mut qf, scale as f32);
        match (ref_f.first(), qf.first()) {
            (Some(r), Some(x)) => {
                same += 1;
                let (x0, y0) = (r.x.max(x.x), r.y.max(x.y));
                let (x1, y1) = ((r.x + r.w).min(x.x + x.w), (r.y + r.h).min(x.y + x.h));
                let i = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
                ious.push(i / (r.w * r.h + x.w * x.h - i));
                kerr.push(
                    r.kps
                        .iter()
                        .zip(&x.kps)
                        .map(|(p, k)| ((p.0 - k.0).powi(2) + (p.1 - k.1).powi(2)).sqrt())
                        .fold(0f32, f32::max),
                );
                sdiff.push((r.score - x.score).abs());
                let (e1, e2) = (
                    sf.forward(&yunet::align(f, W, H, r), None),
                    sf.forward(&yunet::align(f, W, H, x), None),
                );
                cos.push(sface::cosine(&e1, &e2));
            }
            (Some(_), None) => lost += 1,
            (None, Some(_)) => extra += 1,
            (None, None) => {}
        }
    }
    println!("rewritten fp32 graph differs from ONNX graph on {graph_diff} frames");
    println!("int8 vs fp32: {same} same face, {lost} lost, {extra} extra");
    if same > 0 {
        println!(
            "  box IoU      min {:.3} median {:.3}",
            pct(&mut ious, 0.0),
            pct(&mut ious, 0.5)
        );
        println!(
            "  landmark err max {:.2} px p90 {:.2} median {:.2}",
            pct(&mut kerr, 1.0),
            pct(&mut kerr, 0.9),
            pct(&mut kerr, 0.5)
        );
        println!(
            "  score diff   max {:.3} median {:.3}",
            pct(&mut sdiff, 1.0),
            pct(&mut sdiff, 0.5)
        );
        println!(
            "  SFace cos(crop fp32 lm, crop int8 lm) min {:.4} median {:.4}",
            pct(&mut cos, 0.0),
            pct(&mut cos, 0.5)
        );
    }
}
