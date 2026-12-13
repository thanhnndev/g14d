//! Check `g14d_npu::ops` kernels on the NPU against their Rust references.
//!
//!   ops-check gru <in> <h> <torch|onnx> [steps]   streamed GRU cell; random weights; state kept on the core
//!                                                 (reset flag on step 0 only); prints max |NPU − reference| per
//!                                                 step and dispatch times.
use g14d_npu::ops::gru::{GateOrder, GruStream};
use g14d_npu::ops::{Rng, kernel_dir, single::Streamed};
use g14d_npu::{toolchain::Toolchain, xrt::Design};
use std::time::Instant;

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn gru(args: &[String]) -> R<()> {
    let n_in: usize = args[0].parse()?;
    let h: usize = args[1].parse()?;
    let order = if args[2] == "onnx" { GateOrder::Onnx } else { GateOrder::Torch };
    let steps: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(30);
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let sc = 1.0 / (n_in.max(h) as f32).sqrt();
    let op = GruStream {
        n_in,
        h,
        order,
        wi: rng.vec(3 * h * n_in, 2.0 * sc),
        wh: rng.vec(3 * h * h, 2.0 * sc),
        bi: rng.vec(3 * h, 0.5),
        bh: rng.vec(3 * h, 0.5),
    };
    let ch = 2048;
    let tc = Toolchain::discover()?;
    let dir = std::env::temp_dir().join(format!("g14d-ops-gru-{n_in}-{h}-{}", args[2]));
    std::fs::create_dir_all(&dir)?;
    let (src, defs) = op.kernel("g14d_gru", ch);
    tc.compile_kernel(&kernel_dir().join(src), &dir.join("gru.o"), &defs)?;
    let stream = op.stream(ch);
    let data = 4 * (h + 3 * h + 3 * h + 6 * h) + 2 * (n_in + h) + 1024;
    let d = Streamed { sym: "g14d_gru", obj: "gru.o", n_in: op.in_len(), n_out: op.out_len(), ch, n_chunks: stream.len() / ch, data };
    std::fs::write(dir.join("aie.mlir"), d.mlir())?;
    let (xclbin, insts) = tc.build_xclbin(&dir, "aie.mlir")?;
    let mut des = Design::xclbin_insts(&xclbin, &insts, "MLIR_AIE")?;
    let (bi, bw, bo) = (des.add_buffer(4 * op.in_len())?, des.add_buffer(2 * stream.len())?, des.add_buffer(4 * op.out_len())?);
    for (i, v) in stream.iter().enumerate() {
        des.buffer_mut(bw)[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
    }
    let mut href = vec![0f32; h];
    let mut worst = 0f32;
    let mut worst1 = 0f32;
    let mut hnpu = vec![0f32; h];
    let mut times = Vec::new();
    println!("GRU in {n_in} h {h} {:?}: {} weight chunks ({} KB per step)", order, stream.len() / ch, stream.len() * 2 / 1024);
    for t in 0..steps {
        let x = rng.vec(n_in, 1.5);
        let mut inb = vec![0f32; op.in_len()];
        inb[0] = f32::from_bits(u32::from(t == 0));
        inb[16..].copy_from_slice(&x);
        for (i, v) in inb.iter().enumerate() {
            des.buffer_mut(bi)[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mask = if t == 0 { 1 << bi | 1 << bw } else { 1 << bi };
        let t0 = Instant::now();
        des.dispatch(mask, 1 << bo, 1000)?;
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        op.reference(&x, &mut href);
        let got: Vec<f32> = des.buffer(bo).chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut h1 = hnpu.clone();
        op.reference(&x, &mut h1);
        let e1 = got.iter().zip(&h1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        worst1 = worst1.max(e1);
        hnpu.copy_from_slice(&got);
        let e = got.iter().zip(&href).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        worst = worst.max(e);
        if t < 3 || t + 1 == steps {
            println!("step {t:3}: max |npu - ref| {e:.2e}  (h[0] npu {:.6} ref {:.6})", got[0], href[0]);
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("one-step error (ref from the NPU's previous h): worst {worst1:.2e}");
    println!("trajectory worst {worst:.2e} over {steps} steps; dispatch p50 {:.0} µs, max {:.0} µs", times[times.len() / 2], times[times.len() - 1]);
    Ok(())
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("gru") => gru(&a[1..]),
        _ => Err("usage: ops-check gru <in> <h> <torch|onnx> [steps]".into()),
    }
}
