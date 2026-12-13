//! Builds the NPU design of the int8 YuNet into <outdir>: design.mlir, the layer kernels and design.elf (Peano +
//! aiecc via g14d_npu::toolchain, no Python), params.bin, meta.txt, mask.bin, and test vectors (input_<k>.bin
//! im2col in NPU layout, expect_<k>.bin the three head tensors as the NPU writes them). Run it with
//! `face-npu-run <outdir>`. Calibration is face-yunet-quant's (first half of the lit frames, clip 1e-4).
//! Usage: face-yunet-npu-design <yunet_2023mar.onnx> <frames.raw> <outdir> [scale=2] [layers]
//! Test vectors contain face data: keep <outdir> private.
use g14d_face::qyunet::{NGraph, QYuNet, im2col};
use g14d_face::{npu, onnx, yunet};

const W: usize = 640;
const H: usize = 400;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let net = yunet::YuNet::from_onnx(&onnx::load(&std::fs::read(&a[1]).unwrap()).unwrap()).unwrap();
    let raw = std::fs::read(&a[2]).unwrap();
    let out = std::path::PathBuf::from(&a[3]);
    std::fs::create_dir_all(&out).unwrap();
    let scale: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(2);
    let g = NGraph::from_yunet(&net);
    let lit: Vec<&[u8]> =
        raw.chunks_exact(W * H).filter(|f| f.iter().map(|&v| v as u64).sum::<u64>() / (W * H) as u64 > 20).collect();
    let (cal, test) = lit.split_at(lit.len() / 2);
    let cal: Vec<&[u8]> = cal.iter().step_by((cal.len() / 40).max(1)).cloned().collect();
    let taps: Vec<Vec<yunet::T>> = cal
        .iter()
        .map(|f| {
            let (img, h, w) = yunet::prepare(f, W, H, scale);
            g.forward(&img, h, w)
        })
        .collect();
    let mut q = QYuNet::calibrate(&g, &taps, 1e-4);
    drop(taps);
    // optional prefix (debugging): the last kept step's output becomes the only "head"
    if let Some(n) = a.get(5).map(|s| s.parse::<usize>().unwrap()) {
        q.steps.truncate(n);
        q.heads = [n; 3];
    }
    let (_, h, w) = yunet::prepare(lit[0], W, H, scale);
    let yp = npu::plan_yunet(&q, h, w).unwrap();
    let p = &yp.plan;
    for (i, l) in p.layers.iter().enumerate() {
        eprintln!("L{i:2} {:?} {}x{} -> {}x{} blocks {} shift {} src {:?} dst {:?}", l.kind, l.h, l.w, l.ho(), l.wo(), l.blocks(), l.shift, l.src, l.dst);
    }
    std::fs::write(out.join("params.bin"), &p.params).unwrap();
    let tc = g14d_npu::toolchain::Toolchain::discover().expect("NPU toolchain");
    let t = std::time::Instant::now();
    let elf = npu::build(p, &out, &tc).unwrap_or_else(|e| panic!("build: {e} (see {}/aiecc.log)", out.display()));
    eprintln!("built {} in {:.1} s", elf.display(), t.elapsed().as_secs_f64());

    let sz = p.sizes();
    let mut meta = format!("{} {} {} {}\n", sz.input, sz.params, sz.out, sz.scratch);
    let mut heads: Vec<usize> = q.heads.to_vec();
    heads.dedup();
    let mut mask = vec![0u8; p.out_bytes];
    for &t in &heads {
        let (c, hh, ww) = yp.shapes[t];
        let off = yp.locs[t].off;
        for i in 0..hh * c * npu::wp(ww) {
            mask[off + i] = ((i / 8) % npu::wp(ww) < ww) as u8;
        }
    }
    std::fs::write(out.join("mask.bin"), &mask).unwrap();
    for (j, f) in test.iter().step_by((test.len() / 8).max(1)).take(8).enumerate() {
        let (img, hh, ww) = yunet::prepare(f, W, H, scale);
        let x0 = im2col(&img, hh, ww);
        let ts = q.forward(&x0);
        let xin: Vec<u8> = npu::to_layout(&x0.d, x0.c, x0.h, x0.w).iter().map(|&v| v as u8).collect();
        std::fs::write(out.join(format!("input_{j}.bin")), &xin).unwrap();
        let mut y = vec![0u8; p.out_bytes];
        for &t in &heads {
            let o = &ts[t];
            let l = npu::to_layout(&o.d, o.c, o.h, o.w);
            let off = yp.locs[t].off;
            for (k, v) in l.iter().enumerate() {
                y[off + k] = *v as u8;
            }
        }
        std::fs::write(out.join(format!("expect_{j}.bin")), &y).unwrap();
        meta += &format!("{j}\n");
    }
    std::fs::write(out.join("meta.txt"), meta).unwrap();
    println!("wrote {} layers to {}", p.layers.len(), out.display());
}
