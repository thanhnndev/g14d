//! Research check: SFace fp32 embeddings of aligned 112×112 crops (aligned.raw from face-detect): cosine between
//! every pair of frames of the same person, and against noise images.
//! Usage: face-embed-check <sface.onnx> <aligned.raw>
// Whole frames are cut out of a capture: plain slices read better than W*H-sized arrays.
#![allow(clippy::chunks_exact_to_as_chunks)]
use g14d_face::{onnx, sface};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = sface::SFace::from_onnx(&onnx::load(&std::fs::read(&a[1]).unwrap()).unwrap()).unwrap();
    let raw = std::fs::read(&a[2]).unwrap();
    let n = sface::INPUT * sface::INPUT;
    let imgs: Vec<&[u8]> = raw.chunks_exact(n).collect();
    let emb: Vec<Vec<f32>> = std::thread::scope(|s| {
        let hs: Vec<_> = imgs
            .iter()
            .map(|im| s.spawn(|| m.forward(im, None)))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut same = Vec::new();
    for i in 0..emb.len() {
        for j in i + 1..emb.len() {
            same.push(sface::cosine(&emb[i], &emb[j]));
        }
    }
    let mut seed = 1u32;
    let noise: Vec<f32> = (0..20)
        .map(|_| {
            let img: Vec<u8> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                })
                .collect();
            let e = m.forward(&img, None);
            emb.iter()
                .map(|x| sface::cosine(x, &e))
                .fold(f32::MIN, f32::max)
        })
        .collect();
    same.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| same[((same.len() - 1) as f64 * q) as usize];
    println!(
        "{} crops, {} same-person pairs: min {:.3} p1 {:.3} p10 {:.3} median {:.3}",
        emb.len(),
        same.len(),
        same[0],
        p(0.01),
        p(0.1),
        p(0.5)
    );
    println!(
        "noise vs face, highest of {} noise images: {:.3}",
        noise.len(),
        noise.iter().cloned().fold(f32::MIN, f32::max)
    );
}
