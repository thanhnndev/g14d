//! A worker design (mic DPDFNet2) as full ELF against the same design as xclbin + instruction stream, both on
//! g14d-xdna: every buffer read back after every dispatch and compared byte for byte.
//!
//! cargo run --release -p g14d-npu --features xdna --example mic-elf-parity -- <xclbin dir> <elf dir> [--runs N]
//!
//! `<xclbin dir>` holds `final.xclbin`, `insts.bin` and `aie.mlir` (a design cache before full ELFs); `<elf dir>` holds
//! `design.elf` and `aie.mlir` of the same build key (built now by `g14d-mic-setup`). The two `aie.mlir` must match.
use g14d_npu::host::Design;
use g14d_npu::ops::worker::ELF_KERNEL;
use std::path::PathBuf;

mod xdna_common;
use common::*;
use xdna_common as common;

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn run(mut d: Design, dir: &Dir, runs: usize) -> R<Vec<Vec<u8>>> {
    for &s in &dir.sizes {
        d.add_buffer(s)?;
    }
    let all = (1u64 << dir.sizes.len()) - 1;
    let mut out = Vec::new();
    for r in 0..runs {
        for b in 0..dir.sizes.len() {
            fill_small(d.buffer_mut(b), seed(r, b));
        }
        d.dispatch(all, all, 2000)?;
        for b in 0..dir.sizes.len() {
            out.push(d.buffer(b).to_vec());
        }
    }
    Ok(out)
}

fn seed(run: usize, buf: usize) -> u64 {
    (run as u64 + 1) * 1000 + buf as u64 + 1
}

fn main() -> R<()> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let mut runs = 20;
    if let Some(i) = a.iter().position(|s| s == "--runs") {
        runs = a.get(i + 1).ok_or("--runs N")?.parse()?;
        a.drain(i..i + 2);
    }
    let [x, e] = &a[..] else {
        return Err("usage: mic-elf-parity <xclbin dir> <elf dir> [--runs N]".into());
    };
    let (xp, ep) = (PathBuf::from(x), PathBuf::from(e));
    let (xm, em) = (
        std::fs::read_to_string(xp.join("aie.mlir"))?,
        std::fs::read_to_string(ep.join("aie.mlir"))?,
    );
    if xm != em {
        return Err("the two aie.mlir differ: not the same design".into());
    }
    let xd = dir(&xp)?;
    let ed = dir(&ep)?;
    if xd.elf || !ed.elf {
        return Err("want an xclbin dir, then an ELF dir".into());
    }
    let (xc, xi) = files(&xp);
    let xo = run(Design::xclbin_insts(&xc, &xi, "MLIR_AIE")?, &xd, runs)?;
    let eo = run(
        Design::full_elf(&ep.join("design.elf"), ELF_KERNEL)?,
        &ed,
        runs,
    )?;
    let (mut diff, mut total) = (0usize, 0usize);
    for (p, q) in xo.iter().zip(&eo) {
        total += p.len();
        diff += p.iter().zip(q).filter(|(a, b)| a != b).count();
    }
    let last = &eo[eo.len() - 1];
    println!(
        "{}: buffers {:?} × {runs} runs: {diff} of {total} bytes differ; output fnv xclbin {:016x} elf {:016x} ({} of {} output bytes non-zero)",
        xd.name(),
        xd.sizes,
        fnv(&xo[xo.len() - 1]),
        fnv(last),
        last.iter().filter(|&&b| b != 0).count(),
        last.len(),
    );
    if diff != 0 {
        return Err("not bit-exact".into());
    }
    Ok(())
}
