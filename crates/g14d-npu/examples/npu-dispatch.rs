//! Exercise the shared NPU layer on the real NPU and time dispatches.
//!
//!   npu-dispatch nop <dir> [n] [pace_us]   AMD's validate.xclbin + nop.elf (from the user-local xrt_smi_strx.a,
//!                                         extracted into <dir>); XRT recipe flow. pace_us > 0 sleeps between runs
//!                                         like an audio hop.
//!   npu-dispatch conv1x1 [n]               build examples/designs/conv1x1 with the shared toolchain (Peano + aiecc,
//!                                         no Python) and check it against a Rust reference; mlir-aie xclbin flow.
use g14d_npu::{toolchain::Toolchain, xrt::Design};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn stats(name: &str, mut v: Vec<f64>) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| v[((v.len() as f64 - 1.0) * q).round() as usize];
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    println!(
        "| {name} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
        v.len(),
        v[0],
        p(0.5),
        p(0.99),
        p(0.999),
        v[v.len() - 1],
        mean
    );
}
fn header() {
    println!(
        "| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |\n|---|---|---|---|---|---|---|---|"
    );
}

fn nop(dir: &Path, n: usize, pace_us: u64) -> R<()> {
    let t = Instant::now();
    let mut d = Design::xclbin_elf(&dir.join("validate.xclbin"), &dir.join("nop.elf"), "DPU")?;
    for _ in 0..5 {
        d.add_buffer(20)?;
    }
    println!(
        "open + 5 buffers: {:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    for _ in 0..20 {
        d.dispatch(0, 0, 1000)?;
    }
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        if pace_us > 0 {
            std::thread::sleep(Duration::from_micros(pace_us));
        }
        let t = Instant::now();
        d.dispatch(0, 0, 1000)?;
        v.push(t.elapsed().as_secs_f64() * 1e6);
    }
    header();
    stats(
        &if pace_us > 0 {
            format!("nop every {pace_us} µs")
        } else {
            "nop back-to-back".into()
        },
        v,
    );
    Ok(())
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn range(&mut self, lo: i32, hi: i32) -> i8 {
        (lo + (self.next() % (hi - lo) as u64) as i32) as i8
    }
}

fn conv1x1(n: usize) -> R<()> {
    let tc = Toolchain::discover()?;
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/designs/conv1x1");
    let out = std::env::temp_dir().join(format!("g14d-npu-{}/conv1x1", std::process::id()));
    std::fs::create_dir_all(&out)?;
    std::fs::copy(src.join("aie.mlir"), out.join("aie.mlir"))?;
    let (w, h, ic, oc, scale) = (32usize, 32usize, 64usize, 64usize, 10i32);
    let t = Instant::now();
    tc.compile_kernel(
        &tc.mlir_aie.join("include/aie_kernels/conv/conv2dk1_i8.cc"),
        &out.join("conv2dk1_i8_ba46dc7c.o"),
        &[
            "-DINT8_ACT",
            "-DCONV2DK1_I8_SYMBOL=ba46dc7c_conv2dk1_i8",
            "-DCONV_INPUT_WIDTH=32",
            "-DCONV_INPUT_CHANNELS=64",
            "-DCONV_OUTPUT_CHANNELS=64",
        ]
        .map(String::from),
    )?;
    let (xclbin, insts) = tc.build_xclbin(&out, "aie.mlir")?;
    println!("build (Peano + aiecc): {:.1} s", t.elapsed().as_secs_f64());

    // Reference of the kernel math: activations [H][C/8][W][8], weights [OC/8][IC/8][8 ic][8 oc],
    // out = sat_i8((sum + 2^(scale-1)) >> scale), i.e. round half up (checked: half-to-even differs in 28 of 65 536).
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let act: Vec<i8> = (0..w * h * ic).map(|_| rng.range(1, 20)).collect();
    let wts: Vec<i8> = (0..ic * oc).map(|_| rng.range(50, 80)).collect();
    let mut want = vec![0i8; w * h * oc];
    for y in 0..h {
        for o in 0..oc / 8 {
            for x in 0..w {
                for o8 in 0..8 {
                    let mut sum: i64 = 0;
                    for i in 0..ic / 8 {
                        for i8 in 0..8 {
                            sum += act[y * ic * w + i * w * 8 + x * 8 + i8] as i64
                                * wts[o * (ic / 8) * 64 + i * 64 + i8 * 8 + o8] as i64;
                        }
                    }
                    let r = (sum + (1 << (scale - 1))) >> scale;
                    want[y * oc * w + o * w * 8 + x * 8 + o8] = r.clamp(-128, 127) as i8;
                }
            }
        }
    }

    let t = Instant::now();
    let mut d = Design::xclbin_insts(&xclbin, &insts, "MLIR_AIE")?;
    let (ba, bw, bo) = (
        d.add_buffer(act.len())?,
        d.add_buffer(wts.len())?,
        d.add_buffer(want.len())?,
    );
    d.buffer_mut(ba).copy_from_slice(bytes(&act));
    d.buffer_mut(bw).copy_from_slice(bytes(&wts));
    println!("open + buffers: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let all = 1 << ba | 1 << bw;
    d.dispatch(all, 1 << bo, 1000)?;
    let bad = |d: &Design| {
        d.buffer(bo)
            .iter()
            .zip(bytes(&want))
            .filter(|(a, b)| a != b)
            .count()
    };
    println!(
        "first run: {} of {} values differ from the reference",
        bad(&d),
        want.len()
    );
    let mut v = Vec::with_capacity(n);
    let mut worst = 0;
    for _ in 0..n {
        let t = Instant::now();
        d.dispatch(1 << ba, 1 << bo, 1000)?;
        v.push(t.elapsed().as_secs_f64() * 1e6);
        worst = worst.max(bad(&d));
    }
    println!("after {n} runs: worst run had {worst} differing values");
    header();
    stats("conv1x1 int8 (act in + out back synced)", v);
    if worst != 0 {
        return Err("NPU output differs from the reference".into());
    }
    Ok(())
}

fn bytes(v: &[i8]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) }
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("nop") => nop(
            Path::new(a.get(2).ok_or("usage: nop <dir> [n] [pace_us]")?),
            a.get(3).map_or(Ok(10_000), |s| s.parse())?,
            a.get(4).map_or(Ok(0), |s| s.parse())?,
        ),
        Some("conv1x1") => conv1x1(a.get(2).map_or(Ok(1000), |s| s.parse())?),
        _ => Err("usage: npu-dispatch nop <dir> [n] [pace_us] | conv1x1 [n]".into()),
    }
}
