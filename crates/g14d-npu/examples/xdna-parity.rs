//! Bit-exact parity of g14d-xdna against the XRT host (`g14d_npu::xrt`) on built mlir-aie designs.
//!
//! cargo run --release -p g14d-npu --features xdna,xrt --example xdna-parity -- <design dir>... [--runs N]
//!
//! A design dir holds `aie.mlir`, `final.xclbin` and `insts.bin` (as `~/.local/share/g14d/npu/designs/*`).
//! Every buffer gets the same deterministic bytes in both hosts; after each dispatch every buffer is read back and
//! compared byte for byte. The hosts run one after the other (each design wants most of the array's columns).
use std::path::PathBuf;

mod xdna_common;
use common::*;
use xdna_common as common;

type R<T> = Result<T, Box<dyn std::error::Error>>;

/// Run `runs` dispatches; after each, the fnv hash of every buffer. Input buffers are refilled each run with a
/// run-dependent seed so the runs differ.
fn run_xrt(dir: &Dir, runs: usize) -> R<Vec<Vec<u8>>> {
    let sizes = &dir.sizes;
    let mut d = if dir.elf {
        g14d_npu::xrt::Design::full_elf(&dir.path.join("design.elf"), dir.kernel)?
    } else {
        let (x, i) = files(&dir.path);
        g14d_npu::xrt::Design::xclbin_insts(&x, &i, "MLIR_AIE")?
    };
    for &s in sizes {
        d.add_buffer(s)?;
    }
    let all = (1u64 << sizes.len()) - 1;
    let mut out = Vec::new();
    for r in 0..runs {
        for b in 0..sizes.len() {
            dir.fill(b, d.buffer_mut(b), seed(r, b));
        }
        d.dispatch(all, all, 2000)?;
        for b in 0..sizes.len() {
            out.push(d.buffer(b).to_vec());
        }
    }
    Ok(out)
}

fn run_xdna(dir: &Dir, runs: usize) -> R<Vec<Vec<u8>>> {
    let sizes = &dir.sizes;
    let mut d = if dir.elf {
        g14d_xdna::Design::full_elf(&dir.path.join("design.elf"), dir.kernel)?
    } else {
        let (x, i) = files(&dir.path);
        g14d_xdna::Design::xclbin_insts(&x, &i, "MLIR_AIE")?
    };
    for &s in sizes {
        d.add_buffer(s)?;
    }
    let all = (1u64 << sizes.len()) - 1;
    let mut out = Vec::new();
    for r in 0..runs {
        for b in 0..sizes.len() {
            dir.fill(b, d.buffer_mut(b), seed(r, b));
        }
        d.dispatch(all, all, 2000)?;
        for b in 0..sizes.len() {
            out.push(d.buffer(b).to_vec());
        }
    }
    Ok(out)
}

fn seed(run: usize, buf: usize) -> u64 {
    0x9E37_79B9_7F4A_7C15 ^ ((run as u64) << 32) ^ buf as u64
}

fn main() -> R<()> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut runs = 5;
    let mut a = std::env::args().skip(1);
    while let Some(s) = a.next() {
        if s == "--runs" {
            runs = a.next().ok_or("--runs N")?.parse()?;
        } else {
            dirs.push(s.into());
        }
    }
    if dirs.is_empty() {
        return Err("usage: parity <design dir>... [--runs N]".into());
    }
    let mut failed = 0;
    for path in &dirs {
        let dir = common::dir(path)?;
        let sizes = dir.sizes.clone();
        let xrt = run_xrt(&dir, runs)?;
        let xdna = run_xdna(&dir, runs)?;
        if std::env::var_os("PARITY_SELF").is_some() {
            let xrt2 = run_xrt(&dir, runs)?;
            let xdna2 = run_xdna(&dir, runs)?;
            let d = |a: &[Vec<u8>], b: &[Vec<u8>]| -> Vec<usize> {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count())
                    .collect()
            };
            println!("  per buffer xrt vs xdna  {:?}", d(&xrt, &xdna));
            println!("  per buffer xrt vs xrt   {:?}", d(&xrt, &xrt2));
            println!("  per buffer xdna vs xdna {:?}", d(&xdna, &xdna2));
            let n = sizes.len();
            let mut pre = vec![0u8; sizes[n - 1]];
            fill_small(&mut pre, seed(0, n - 1));
            let same = |o: &[u8]| o.iter().zip(&pre).filter(|(a, b)| a == b).count();
            println!(
                "  run 0 output bytes equal to the prefill: xrt {} xdna {} of {}; first 16 xrt {:?} xdna {:?}",
                same(&xrt[n - 1]),
                same(&xdna[n - 1]),
                pre.len(),
                &xrt[n - 1][..16],
                &xdna[n - 1][..16]
            );
        }
        let total: usize = xrt.iter().map(Vec::len).sum();
        let diff: usize = xrt
            .iter()
            .zip(&xdna)
            .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count())
            .sum();
        // The output is the last buffer; show its hash so a reader can see it is not all zeros / unchanged input.
        let n = sizes.len();
        let last_out = &xrt[(runs - 1) * n + n - 1];
        let nonzero = last_out.iter().filter(|&&b| b != 0).count();
        println!(
            "{}{}: buffers {:?} × {runs} runs: {diff} of {total} bytes differ; output fnv xrt {:016x} xdna {:016x} ({} of {} output bytes non-zero)",
            dir.name(),
            if dir.elf { " (full ELF)" } else { "" },
            sizes,
            fnv(last_out),
            fnv(&xdna[(runs - 1) * n + n - 1]),
            nonzero,
            last_out.len()
        );
        if diff != 0 {
            failed += 1;
        }
    }
    if failed > 0 {
        return Err(format!("{failed} design(s) differ").into());
    }
    println!("parity: bit-exact on {} design(s)", dirs.len());
    Ok(())
}
