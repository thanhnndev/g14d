//! Dispatch latency, CPU and memory of one host on one design, in its own process.
//!
//! cargo run --release -p g14d-npu --features xdna --example xdna-bench -- xdna <design dir> [n] [pace_us]
//! cargo run --release -p g14d-npu --features xdna,xrt --example xdna-bench -- xrt <design dir> [n] [pace_us]
//!
//! Build without `xrt` for the xdna numbers: then the binary does not link libxrt at all, as a consumer of
//! g14d-xdna would. `pace_us` > 0 sleeps between dispatches (8000 = one DPDFNet2 hop interval of the mic).
//! Each dispatch syncs the input buffers (all but the last) to the device and the last buffer back, as the mic does.
use std::path::Path;
use std::time::{Duration, Instant};

mod xdna_common;
use common::*;
use xdna_common as common;

type R<T> = Result<T, Box<dyn std::error::Error>>;

trait Host {
    fn add(&mut self, len: usize) -> R<usize>;
    fn buf(&mut self, i: usize) -> &mut [u8];
    fn run(&mut self, to: u64, from: u64) -> R<()>;
}

struct Xdna(g14d_xdna::Design);
impl Host for Xdna {
    fn add(&mut self, len: usize) -> R<usize> {
        Ok(self.0.add_buffer(len)?)
    }
    fn buf(&mut self, i: usize) -> &mut [u8] {
        self.0.buffer_mut(i)
    }
    fn run(&mut self, to: u64, from: u64) -> R<()> {
        Ok(self.0.dispatch(to, from, 2000)?)
    }
}

#[cfg(feature = "xrt")]
struct Xrt(g14d_npu::xrt::Design);
#[cfg(feature = "xrt")]
impl Host for Xrt {
    fn add(&mut self, len: usize) -> R<usize> {
        Ok(self.0.add_buffer(len)?)
    }
    fn buf(&mut self, i: usize) -> &mut [u8] {
        self.0.buffer_mut(i)
    }
    fn run(&mut self, to: u64, from: u64) -> R<()> {
        Ok(self.0.dispatch(to, from, 2000)?)
    }
}

fn open(host: &str, dir: &Dir) -> R<Box<dyn Host>> {
    let (x, i) = files(&dir.path);
    let e = dir.path.join("design.elf");
    match host {
        "xdna" if dir.elf => Ok(Box::new(Xdna(g14d_xdna::Design::full_elf(&e, dir.kernel)?))),
        "xdna" => Ok(Box::new(Xdna(g14d_xdna::Design::xclbin_insts(
            &x, &i, "MLIR_AIE",
        )?))),
        #[cfg(feature = "xrt")]
        "xrt" if dir.elf => Ok(Box::new(Xrt(g14d_npu::xrt::Design::full_elf(
            &e, dir.kernel,
        )?))),
        #[cfg(feature = "xrt")]
        "xrt" => Ok(Box::new(Xrt(g14d_npu::xrt::Design::xclbin_insts(
            &x, &i, "MLIR_AIE",
        )?))),
        h => Err(format!("host {h}: xdna, or xrt (built with --features xrt)").into()),
    }
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    let host = a
        .get(1)
        .ok_or("usage: bench <xdna|xrt> <design dir> [n] [pace_us]")?
        .clone();
    let dir = common::dir(Path::new(a.get(2).ok_or("design dir")?))?;
    let n: usize = a.get(3).map_or(Ok(2000), |s| s.parse())?;
    let pace: u64 = a.get(4).map_or(Ok(0), |s| s.parse())?;
    let sizes = dir.sizes.clone();

    println!(
        "host {host}, design {}, buffers {sizes:?}",
        dir.path.display()
    );
    println!("before open:   {}", mem());
    let t = Instant::now();
    let mut d = open(&host, &dir)?;
    for (b, &s) in sizes.iter().enumerate() {
        d.add(s)?;
        dir.fill(b, d.buf(b), b as u64 + 1);
    }
    let all = (1u64 << sizes.len()) - 1;
    d.run(all, all)?;
    println!(
        "open + buffers + first dispatch: {:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    println!("after open:    {}", mem());

    let last = sizes.len() - 1;
    let (to, from) = (all & !(1 << last), 1u64 << last);
    for _ in 0..50 {
        d.run(to, from)?;
    }
    let mut lat = Vec::with_capacity(n);
    let (cpu0, (v0, i0), t0) = (cpu_us(), ctx_switches(), Instant::now());
    for _ in 0..n {
        let t = Instant::now();
        d.run(to, from)?;
        lat.push(t.elapsed().as_secs_f64() * 1e6);
        if pace > 0 {
            std::thread::sleep(Duration::from_micros(pace));
        }
    }
    let wall = t0.elapsed().as_secs_f64() * 1e6;
    let cpu = cpu_us() - cpu0;
    let (v1, i1) = ctx_switches();
    let mean = lat.iter().sum::<f64>() / n as f64;
    let (p50, p99, max) = (pct(&mut lat, 0.5), pct(&mut lat, 0.99), pct(&mut lat, 1.0));
    println!(
        "{n} dispatches{}: p50 {p50:.0} µs, p99 {p99:.0} µs, max {max:.0} µs, mean {mean:.0} µs",
        if pace > 0 {
            format!(" paced {pace} µs")
        } else {
            String::new()
        }
    );
    println!(
        "CPU {:.1} µs per dispatch ({:.1} % of wall), context switches {:.2} voluntary + {:.2} involuntary per dispatch",
        cpu / n as f64,
        100.0 * cpu / wall,
        (v1 - v0) as f64 / n as f64,
        (i1 - i0) as f64 / n as f64
    );
    println!("after runs:    {}", mem());
    drop(d);
    println!("after drop:    {}", mem());
    Ok(())
}
