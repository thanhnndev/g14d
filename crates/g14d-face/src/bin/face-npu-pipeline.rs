//! End to end on the NPU: IR frame → YuNet int8 (NPU) → decode + 5-point alignment (CPU) → SFace int8 (NPU) →
//! Gemm (CPU) → embedding, against the same pipeline in fp32 on the CPU.
//! Usage: face-npu-pipeline <yunet.onnx> <sface.onnx> <frames.raw> <yunet_dir> <sface_dir> <aligned.raw> <outdir>
//! <yunet_dir> and <sface_dir> are designs built by face-yunet-npu-design (scale 2) and face-npu-design (on
//! <aligned.raw>); the quantisation is recomputed here from the same frames and checked against their params.bin.
//! Writes into <outdir> (private: face images): npu_det_<k>.png and npu_aligned.png.
// Whole frames are cut out of a capture: plain slices read better than W*H-sized arrays.
#![allow(clippy::chunks_exact_to_as_chunks)]
use g14d_face::qyunet::{NGraph, QYuNet, im2col};
use g14d_face::{npu, onnx, png, quant, sface, yunet};
use g14d_npu::host::Design;
use std::path::Path;
use std::time::Instant;

const W: usize = 640;
const H: usize = 400;
const SCALE: usize = 2;

fn open(dir: &Path) -> Design {
    let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
    let v: Vec<usize> = meta
        .lines()
        .next()
        .unwrap()
        .split(' ')
        .map(|s| s.parse().unwrap())
        .collect();
    let mut d = Design::full_elf(&dir.join("design.elf"), "main:run").expect("open design");
    for &n in &v[..4] {
        d.add_buffer(n).unwrap();
    }
    let prm = std::fs::read(dir.join("params.bin")).unwrap();
    d.buffer_mut(1)[..prm.len()].copy_from_slice(&prm);
    d
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let net =
        yunet::YuNet::from_onnx(&onnx::load(&std::fs::read(&a[1]).unwrap()).unwrap()).unwrap();
    let sf = sface::SFace::from_onnx(&onnx::load(&std::fs::read(&a[2]).unwrap()).unwrap()).unwrap();
    let raw = std::fs::read(&a[3]).unwrap();
    let (ydir, sdir, out) = (Path::new(&a[4]), Path::new(&a[5]), Path::new(&a[7]));
    std::fs::create_dir_all(out).unwrap();
    let lit: Vec<&[u8]> = raw
        .chunks_exact(W * H)
        .filter(|f| f.iter().map(|&v| v as u64).sum::<u64>() / (W * H) as u64 > 20)
        .collect();

    // YuNet quantisation, as face-yunet-npu-design
    let g = NGraph::from_yunet(&net);
    let (cal, test) = lit.split_at(lit.len() / 2);
    let cal: Vec<&[u8]> = cal
        .iter()
        .step_by((cal.len() / 40).max(1))
        .cloned()
        .collect();
    let taps: Vec<Vec<yunet::T>> = cal
        .iter()
        .map(|f| {
            let (img, h, w) = yunet::prepare(f, W, H, SCALE);
            g.forward(&img, h, w)
        })
        .collect();
    let qy = QYuNet::calibrate(&g, &taps, 1e-4);
    drop(taps);
    let (_, ph, pw) = yunet::prepare(lit[0], W, H, SCALE);
    let yp = npu::plan_yunet(&qy, ph, pw).unwrap();
    assert_eq!(
        yp.plan.params,
        std::fs::read(ydir.join("params.bin")).unwrap(),
        "YuNet design was built with other params"
    );

    // SFace quantisation, as face-npu-design on aligned crops
    let crops = std::fs::read(&a[6]).unwrap();
    let n112 = sface::INPUT * sface::INPUT;
    let imgs: Vec<&[u8]> = crops.chunks_exact(n112).collect();
    let staps: Vec<Vec<Vec<f32>>> = imgs[..imgs.len() / 2]
        .iter()
        .map(|img| {
            let mut t = Vec::new();
            sf.forward(img, Some(&mut t));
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
    let sp = npu::plan(&qs, 0, qs.layers.len()).unwrap();
    assert_eq!(
        sp.params,
        std::fs::read(sdir.join("params.bin")).unwrap(),
        "SFace design was built with other params"
    );
    let last = sp.layers.last().unwrap();

    let t = Instant::now();
    let mut ynpu = open(ydir);
    let mut snpu = open(sdir);
    println!(
        "open both designs: {:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    let (mut t_y, mut t_dec, mut t_s, mut t_fc, mut t_all) =
        (vec![], vec![], vec![], vec![], vec![]);
    let (mut both, mut lost, mut extra) = (0, 0, 0);
    let (mut cos_e, mut kerr) = (vec![], vec![]);
    let mut grid: Vec<u8> = Vec::new();
    let mut first = true;
    for (k, f) in test.iter().enumerate() {
        let t0 = Instant::now();
        let (img, h, w) = yunet::prepare(f, W, H, SCALE);
        let x0 = im2col(&img, h, w);
        let xin = npu::to_layout(&x0.d, x0.c, x0.h, x0.w);
        for (d, s) in ynpu.buffer_mut(0).iter_mut().zip(&xin) {
            *d = *s as u8;
        }
        let ty = Instant::now();
        ynpu.dispatch(if first { 3 } else { 1 }, 4, 5000).unwrap();
        t_y.push(ty.elapsed().as_secs_f64() * 1e3);
        let td = Instant::now();
        let heads = qy.heads.map(|t| {
            let (c, hh, ww) = yp.shapes[t];
            let off = yp.locs[t].off;
            let bytes: Vec<i8> = ynpu.buffer(2)[off..off + hh * c * npu::wp(ww)]
                .iter()
                .map(|&v| v as i8)
                .collect();
            let chw = npu::from_layout(&bytes, c, hh, ww);
            let n = hh * ww;
            yunet::T {
                c,
                h: hh,
                w: ww,
                d: chw
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| v as f32 * qy.scales[t][j / n])
                    .collect(),
            }
        });
        let mut faces = NGraph::decode(&heads, 0.6);
        for fc in &mut faces {
            let s = SCALE as f32;
            (fc.x, fc.y, fc.w, fc.h) = (fc.x * s, fc.y * s, fc.w * s, fc.h * s);
            for p in &mut fc.kps {
                (p.0, p.1) = (p.0 * s, p.1 * s);
            }
        }
        let crop = faces.first().map(|fc| yunet::align(f, W, H, fc));
        t_dec.push(td.elapsed().as_secs_f64() * 1e3);
        let emb = crop.as_ref().map(|c| {
            let xs = npu::im2col(c);
            for (d, s) in snpu.buffer_mut(0).iter_mut().zip(&xs) {
                *d = *s as u8;
            }
            let ts = Instant::now();
            snpu.dispatch(if first { 3 } else { 1 }, 4, 5000).unwrap();
            t_s.push(ts.elapsed().as_secs_f64() * 1e3);
            let tf = Instant::now();
            let lastb: Vec<i8> = snpu.buffer(2)[..last.out_bytes()]
                .iter()
                .map(|&v| v as i8)
                .collect();
            let e = qs.embed(&npu::from_layout(&lastb, last.cout(), last.ho(), last.wo()));
            t_fc.push(tf.elapsed().as_secs_f64() * 1e3);
            e
        });
        first = false;
        t_all.push(t0.elapsed().as_secs_f64() * 1e3);

        // reference: fp32 YuNet + fp32 SFace on the CPU
        let rf = net.detect(f, W, H, SCALE, 0.6);
        match (rf.first(), faces.first(), &emb) {
            (Some(r), Some(x), Some(e)) => {
                both += 1;
                kerr.push(
                    r.kps
                        .iter()
                        .zip(&x.kps)
                        .map(|(p, q)| (((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)) as f64).sqrt())
                        .fold(0f64, f64::max),
                );
                cos_e.push(sface::cosine(&sf.forward(&yunet::align(f, W, H, r), None), e) as f64);
            }
            (Some(_), None, _) => lost += 1,
            (None, Some(_), _) => extra += 1,
            _ => {}
        }
        if let Some(c) = &crop {
            grid.extend(c);
        }
        if k % 15 == 0 {
            let mut rgb: Vec<u8> = f.iter().flat_map(|&v| [v, v, v]).collect();
            for fc in &faces {
                let mut put = |x: i32, y: i32, c: [u8; 3]| {
                    if x >= 0 && y >= 0 && (x as usize) < W && (y as usize) < H {
                        let i = (y as usize * W + x as usize) * 3;
                        rgb[i..i + 3].copy_from_slice(&c);
                    }
                };
                let (x0, y0, x1, y1) = (
                    fc.x as i32,
                    fc.y as i32,
                    (fc.x + fc.w) as i32,
                    (fc.y + fc.h) as i32,
                );
                for t in 0..2 {
                    for x in x0..=x1 {
                        put(x, y0 + t, [255, 140, 0]);
                        put(x, y1 - t, [255, 140, 0]);
                    }
                    for y in y0..=y1 {
                        put(x0 + t, y, [255, 140, 0]);
                        put(x1 - t, y, [255, 140, 0]);
                    }
                }
                for p in &fc.kps {
                    for dy in -2..=2 {
                        for dx in -2..=2 {
                            put(p.0 as i32 + dx, p.1 as i32 + dy, [0, 255, 255]);
                        }
                    }
                }
            }
            std::fs::write(
                out.join(format!("npu_det_{k}.png")),
                png::encode(W, H, 3, &rgb),
            )
            .unwrap();
        }
    }
    let cnt = grid.len() / n112;
    if cnt > 0 {
        let cols = cnt.min(10);
        let rows = cnt.div_ceil(cols);
        let mut img = vec![40u8; cols * 112 * rows * 112];
        for i in 0..cnt {
            for y in 0..112 {
                let d = ((i / cols) * 112 + y) * cols * 112 + (i % cols) * 112;
                img[d..d + 112]
                    .copy_from_slice(&grid[i * n112 + y * 112..i * n112 + (y + 1) * 112]);
            }
        }
        std::fs::write(
            out.join("npu_aligned.png"),
            png::encode(cols * 112, rows * 112, 1, &img),
        )
        .unwrap();
    }
    println!(
        "{} test frames: NPU and fp32 CPU both find the face on {both}, NPU misses {lost}, NPU extra {extra}",
        test.len()
    );
    println!(
        "  landmarks NPU vs fp32: median {:.2} px, max {:.2} px; embedding cosine NPU pipeline vs fp32 pipeline: min {:.4} median {:.4}",
        pct(&mut kerr, 0.5),
        pct(&mut kerr, 1.0),
        pct(&mut cos_e, 0.0),
        pct(&mut cos_e, 0.5)
    );
    for (name, v) in [
        ("YuNet NPU (sync+dispatch)", &mut t_y),
        ("decode+align CPU", &mut t_dec),
        ("SFace NPU (sync+dispatch)", &mut t_s),
        ("Gemm CPU", &mut t_fc),
        ("whole frame", &mut t_all),
    ] {
        println!(
            "  {name:28} p50 {:.2} ms  p99 {:.2} ms",
            pct(v, 0.5),
            pct(v, 0.99)
        );
    }
}
