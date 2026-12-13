//! Builds the NPU design of the int8 SFace into <outdir>: design.mlir, the layer kernels and design.elf (Peano +
//! aiecc via g14d_npu::toolchain, no Python), params.bin, and test vectors (input_<k>.bin im2col, expect_<k>.bin
//! last-layer output in NPU layout, embed_<k>.f32). Run it with `face-npu-run <outdir>`.
//! Usage: face-npu-design <sface.onnx> <frames.raw> <outdir> [end] [first]   (layers first..end, default all)
//! <frames> is raw GREY 640×400 (centre crops, as face-quant-bench) or `aligned.raw` from face-detect (aligned crops). Test vectors contain face data: keep <outdir> private.
// Whole frames are cut out of a capture: plain slices read better than W*H-sized arrays.
#![allow(clippy::chunks_exact_to_as_chunks)]

use g14d_face::{npu, onnx, quant, sface};

const W: usize = 640;
const H: usize = 400;

fn crop(f: &[u8], side: usize, dx: isize) -> Vec<u8> {
    let n = sface::INPUT;
    let (x0, y0) = (
        (W as isize / 2 - side as isize / 2 + dx) as usize,
        H / 2 - side / 2,
    );
    let step = side as f32 / n as f32;
    let mut out = vec![0u8; n * n];
    for y in 0..n {
        for x in 0..n {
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = std::path::PathBuf::from(&a[3]);
    std::fs::create_dir_all(&out).unwrap();
    let m = sface::SFace::from_onnx(&onnx::load(&std::fs::read(&a[1]).unwrap()).unwrap()).unwrap();
    let raw = std::fs::read(&a[2]).unwrap();
    let lit: Vec<&[u8]> = raw
        .chunks_exact(W * H)
        .filter(|f| f.iter().map(|&v| v as u64).sum::<u64>() / (W * H) as u64 > 20)
        .collect();
    // `*aligned.raw`: 112×112 crops aligned with YuNet landmarks (face-detect); otherwise raw frames, centre-cropped
    let imgs: Vec<Vec<u8>> = if a[2].ends_with("aligned.raw") {
        raw.chunks_exact(sface::INPUT * sface::INPUT)
            .map(|c| c.to_vec())
            .collect()
    } else {
        lit.iter()
            .enumerate()
            .map(|(i, f)| crop(f, [300, 320, 280][i % 3], [0, 12, -12][(i / 3) % 3]))
            .collect()
    };
    let (cal, test) = imgs.split_at(imgs.len() / 2);
    let taps: Vec<Vec<Vec<f32>>> = cal
        .iter()
        .map(|img| {
            let mut t = Vec::new();
            m.forward(img, Some(&mut t));
            t
        })
        .collect();
    let q = quant::QSFace::calibrate(
        &m,
        &taps,
        quant::Options {
            per_channel_weights: true,
            clip_fraction: 1e-4,
        },
    );
    let n_layers = a
        .get(4)
        .map(|s| s.parse().unwrap())
        .unwrap_or(q.layers.len());
    let first: usize = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(0);
    let p = npu::plan(&q, first, n_layers).unwrap();
    std::fs::write(out.join("params.bin"), &p.params).unwrap();
    for (i, l) in p.layers.iter().enumerate() {
        eprintln!(
            "L{:2} {:?} {}x{} -> {}x{}  blocks {} shift {} prm {} B",
            i + first,
            l.kind,
            l.h,
            l.w,
            l.ho(),
            l.wo(),
            l.blocks(),
            l.shift,
            l.prm_len
        );
    }
    let tc = g14d_npu::toolchain::Toolchain::discover().expect("NPU toolchain");
    let t = std::time::Instant::now();
    let elf = npu::build_grouped(
        &p,
        &out,
        &tc,
        std::env::var("G14D_NPU_GROUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1),
    )
    .unwrap_or_else(|e| panic!("build: {e} (see {}/aiecc.log)", out.display()));
    eprintln!(
        "built {} in {:.1} s",
        elf.display(),
        t.elapsed().as_secs_f64()
    );
    let last = p.layers.last().unwrap();
    let sz = p.sizes();
    let mut meta = format!("{} {} {} {}\n", sz.input, sz.params, sz.out, sz.scratch);
    // compare real columns only
    let mask: Vec<u8> = (0..p.out_bytes)
        .map(|i| ((i / 8) % npu::wp(last.wo()) < last.wo()) as u8)
        .collect();
    std::fs::write(out.join("mask.bin"), mask).unwrap();
    for (j, img) in test.iter().take(8).enumerate() {
        let (e, outs) = q.forward(img);
        let x: Vec<u8> = if first == 0 {
            npu::im2col(img).iter().map(|&v| v as u8).collect()
        } else {
            let l = &p.layers[0];
            npu::to_layout(&outs[first - 1], l.cin(), l.h, l.w)
                .iter()
                .map(|&v| v as u8)
                .collect()
        };
        std::fs::write(out.join(format!("input_{j}.bin")), &x).unwrap();
        // expected last-layer output, in NPU layout
        let o = &outs[n_layers - 1];
        let (c, h, w) = (last.cout(), last.ho(), last.wo());
        let pw = npu::wp(w);
        let mut y = vec![0u8; h * c * pw];
        for ch in 0..c {
            for r in 0..h {
                for col in 0..w {
                    y[((r * (c / 8) + ch / 8) * pw + col) * 8 + ch % 8] =
                        o[(ch * h + r) * w + col] as u8;
                }
            }
        }
        std::fs::write(out.join(format!("expect_{j}.bin")), &y).unwrap();
        let eb: Vec<u8> = e.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("embed_{j}.f32")), eb).unwrap();
        meta += &format!("{j}\n");
    }
    std::fs::write(out.join("meta.txt"), meta).unwrap();
    println!("wrote {} layers to {}", n_layers, out.display());
}
