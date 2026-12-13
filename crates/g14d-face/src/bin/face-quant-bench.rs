//! Research bench: fp32 SFace vs the int8 NPU arithmetic, on IR frames.
//! Usage: face-quant-bench <sface.onnx> <frames.raw> (GREY 640×400 frames, as `v4l2-ctl --stream-to` writes them)
//! Lit frames are center-cropped (a crude stand-in for a detector) and resized to 112×112; the first half
//! calibrates, the second half is the test set. Prints cosine(fp32, int8) per quantisation option.
// Whole frames are cut out of a capture: plain slices read better than W*H-sized arrays.
#![allow(clippy::chunks_exact_to_as_chunks)]

use g14d_face::{onnx, quant, sface};
use std::time::Instant;

const W: usize = 640;
const H: usize = 400;

fn crop_resize(f: &[u8], cx: usize, cy: usize, side: usize) -> Vec<u8> {
    let n = sface::INPUT;
    let mut out = vec![0u8; n * n];
    let x0 = cx - side / 2;
    let y0 = cy - side / 2;
    let step = side as f32 / n as f32;
    for y in 0..n {
        for x in 0..n {
            // area average over the source cell
            let (sx0, sy0) = ((x as f32 * step) as usize, (y as f32 * step) as usize);
            let (sx1, sy1) = (
                (((x + 1) as f32 * step) as usize).max(sx0 + 1),
                (((y + 1) as f32 * step) as usize).max(sy0 + 1),
            );
            let mut s = 0u32;
            for yy in sy0..sy1 {
                for xx in sx0..sx1 {
                    s += f[(y0 + yy) * W + x0 + xx] as u32;
                }
            }
            out[y * n + x] = (s / ((sx1 - sx0) * (sy1 - sy0)) as u32) as u8;
        }
    }
    out
}

fn par<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let chunk = items.len().div_ceil(n).max(1);
    std::thread::scope(|s| {
        let hs: Vec<_> = items
            .chunks(chunk)
            .map(|c| s.spawn(|| c.iter().map(&f).collect::<Vec<R>>()))
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

fn stats(v: &mut [f32]) -> String {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = v.iter().sum::<f32>() / v.len() as f32;
    format!(
        "min {:.4} p10 {:.4} median {:.4} mean {:.4}",
        v[0],
        v[v.len() / 10],
        v[v.len() / 2],
        mean
    )
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = onnx::load(&std::fs::read(&a[1]).expect("model")).expect("parse");
    let m = sface::SFace::from_onnx(&g).expect("sface");
    println!(
        "layers: {}  total conv MMAC {:.1}",
        m.convs.len(),
        m.convs.iter().map(|c| c.macs()).sum::<usize>() as f64 / 1e6
    );

    let raw = std::fs::read(&a[2]).expect("frames");
    let frames: Vec<&[u8]> = raw.chunks_exact(W * H).collect();
    let lit: Vec<&[u8]> = frames
        .into_iter()
        .filter(|f| f.iter().map(|&v| v as u64).sum::<u64>() / (W * H) as u64 > 20)
        .collect();
    let mut imgs = Vec::new();
    for (i, f) in lit.iter().enumerate() {
        // vary the crop a little so calibration and test do not see identical crops
        let side = [300, 320, 280][i % 3];
        let cx = W / 2 + [0, 12, 24][(i / 3) % 3] - 12;
        imgs.push(crop_resize(f, cx, H / 2, side));
    }
    let n = imgs.len();
    println!("lit frames: {n} (cal {} / test {})", n / 2, n - n / 2);
    let (cal, test) = imgs.split_at(n / 2);

    let t = Instant::now();
    let taps: Vec<Vec<Vec<f32>>> = par(cal, |img| {
        let mut tp = Vec::new();
        m.forward(img, Some(&mut tp));
        tp
    });
    println!(
        "fp32 forward: {:.0} ms/image wall, all threads (naive Rust, reference only)",
        t.elapsed().as_secs_f64() * 1e3 / cal.len() as f64
    );
    let ref_test: Vec<Vec<f32>> = par(test, |img| m.forward(img, None));

    // sanity: same person across frames vs a noise image
    let mut same = Vec::new();
    for i in 0..ref_test.len() {
        for j in i + 1..ref_test.len() {
            same.push(sface::cosine(&ref_test[i], &ref_test[j]));
        }
    }
    let noise: Vec<u8> = (0..sface::INPUT * sface::INPUT)
        .map(|i| ((i as u64 * 2654435761) >> 7) as u8)
        .collect();
    let rn = m.forward(&noise, None);
    let mut vs_noise: Vec<f32> = ref_test.iter().map(|r| sface::cosine(r, &rn)).collect();
    println!(
        "fp32 sanity: frame-vs-frame cosine {}\n             frame-vs-noise cosine {}",
        stats(&mut same),
        stats(&mut vs_noise)
    );

    for (pc, clip) in [
        (false, 1e-4),
        (true, 0.0),
        (true, 1e-5),
        (true, 1e-4),
        (true, 1e-3),
    ] {
        let opt = quant::Options {
            per_channel_weights: pc,
            clip_fraction: clip,
        };
        let q = quant::QSFace::calibrate(&m, &taps, opt);
        let t = Instant::now();
        let qe = par(test, |img| q.forward(img).0);
        let mut cs: Vec<f32> = qe
            .iter()
            .zip(&ref_test)
            .map(|(e, r)| sface::cosine(e, r))
            .collect();
        let ms = t.elapsed().as_secs_f64() * 1e3 / test.len() as f64;
        println!(
            "int8 per_channel_w={pc:<5} clip={clip:<6}: cos(int8, fp32) {}  ({ms:.0} ms/img wall sim)",
            stats(&mut cs)
        );
        if pc && clip == 1e-4 {
            // the CPU tail after the NPU: dequantise + Gemm 50176 -> 128 (fp32, one thread)
            let last = q.forward(&test[0]).1.pop().unwrap();
            let mut ts: Vec<f64> = (0..200)
                .map(|_| {
                    let t = Instant::now();
                    std::hint::black_box(q.embed(&last));
                    t.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "  CPU tail (dequantise + Gemm 50176x128, fp32, 1 thread): p50 {:.0} us  p99 {:.0} us",
                ts[100], ts[198]
            );
        }
        if std::env::var("VERBOSE").is_ok() {
            for (l, ql) in q.layers.iter().enumerate() {
                let c = &ql.conv;
                println!(
                    "  L{l:2} k{} s{} g{:4} {:4}->{:4} @{:3}  S {:2} mp {:6}..{:6} mn {:6}..{:6}",
                    c.k,
                    c.stride,
                    c.groups,
                    c.cin,
                    c.cout,
                    c.hw_in,
                    ql.shift,
                    ql.mp.iter().min().unwrap(),
                    ql.mp.iter().max().unwrap(),
                    ql.mn.iter().min().unwrap(),
                    ql.mn.iter().max().unwrap()
                );
            }
        }
    }
}
