//! Shared bits of the examples: design directories (aie.mlir + final.xclbin + insts.bin), deterministic data,
//! /proc readings, percentiles.
#![allow(dead_code)]
use std::path::{Path, PathBuf};

/// A built design directory: `final.xclbin` + `insts.bin` (+ `aie.mlir` for sizes), or `design.elf` (+ `sizes.txt`
/// or `design.mlir`, and optionally `params.bin` for buffer 1, as the face designs).
pub struct Dir {
    pub path: PathBuf,
    pub elf: bool,
    /// Kernel of a full ELF (`main:run` for every g14d design).
    pub kernel: &'static str,
    pub sizes: Vec<usize>,
    pub params: Option<Vec<u8>>,
}

fn memref_sizes(line: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in line.split("memref<").skip(1) {
        let ty = &part[..part.find('>').ok_or("bad memref")?];
        let dims: Vec<&str> = ty.split('x').collect();
        let (elem, shape) = dims.split_last().ok_or("bad memref")?;
        let n: usize = shape
            .iter()
            .map(|d| d.parse::<usize>().unwrap_or(1))
            .product();
        let bytes = match *elem {
            "i8" | "ui8" => 1,
            "i16" | "bf16" | "f16" => 2,
            "i32" | "f32" => 4,
            "i64" | "f64" => 8,
            e => return Err(format!("element type {e}")),
        };
        out.push(n * bytes);
    }
    Ok(out)
}

pub fn dir(path: &Path) -> Result<Dir, String> {
    let rd = |n: &str| {
        std::fs::read_to_string(path.join(n)).map_err(|e| format!("{}/{n}: {e}", path.display()))
    };
    let elf = path.join("design.elf").is_file();
    // A worker design (mic) keeps its aie.mlir (the sizes) next to design.elf.
    let worker = path.join("aie.mlir").is_file();
    let kernel = "main:run";
    let sizes = if !elf || worker {
        let mlir = rd("aie.mlir")?;
        let line = mlir
            .lines()
            .find(|l| l.contains("aie.runtime_sequence("))
            .ok_or("no aie.runtime_sequence")?;
        memref_sizes(line)?
    } else if path.join("sizes.txt").is_file() {
        rd("sizes.txt")?
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect()
    } else {
        let mlir = rd("design.mlir")?;
        let line = mlir
            .lines()
            .find(|l| l.contains("aie.runtime_sequence @run("))
            .ok_or("no @run sequence")?;
        memref_sizes(line)?
    };
    let params = std::fs::read(path.join("params.bin")).ok();
    if let Some(p) = &params
        && sizes.get(1) != Some(&p.len())
    {
        return Err(format!(
            "{}: params.bin does not match buffer 1",
            path.display()
        ));
    }
    Ok(Dir {
        path: path.to_path_buf(),
        elf,
        kernel,
        sizes,
        params,
    })
}

impl Dir {
    pub fn name(&self) -> String {
        let p = &self.path;
        let last = p.file_name().unwrap_or_default().to_string_lossy();
        if last.len() <= 2 {
            // face/npu/sface/0 → sface/0
            format!(
                "{}/{last}",
                p.parent()
                    .and_then(|q| q.file_name())
                    .unwrap_or_default()
                    .to_string_lossy()
            )
        } else {
            last.into_owned()
        }
    }
    /// Fill buffer `b` for run `seed`: params.bin for buffer 1 when present, else small deterministic values.
    pub fn fill(&self, b: usize, buf: &mut [u8], seed: u64) {
        match (&self.params, b) {
            (Some(p), 1) => buf.copy_from_slice(p),
            _ => fill_small(buf, seed),
        }
    }
}

pub fn files(dir: &Path) -> (PathBuf, PathBuf) {
    (dir.join("final.xclbin"), dir.join("insts.bin"))
}

/// xorshift64*: the same bytes on every run and in both hosts.
pub fn fill(buf: &mut [u8], seed: u64) {
    let mut s = seed | 1;
    for b in buf.iter_mut() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        *b = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8;
    }
}

/// Small bf16-safe values for weight/activation buffers: bytes in [-8, 8) keep i8 math and bf16 exponents sane.
pub fn fill_small(buf: &mut [u8], seed: u64) {
    fill(buf, seed);
    for b in buf.iter_mut() {
        *b = ((*b as i8) >> 4) as u8;
    }
}

pub fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
        (h ^ x as u64).wrapping_mul(0x100_0000_01b3)
    })
}

/// kB fields of /proc/self/status.
pub fn status_kb(key: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

pub fn mem() -> String {
    format!(
        "RSS {} kB (anon {}, file {}, shmem {}), VmLck {} kB, threads {}",
        status_kb("VmRSS:"),
        status_kb("RssAnon:"),
        status_kb("RssFile:"),
        status_kb("RssShmem:"),
        status_kb("VmLck:"),
        status_kb("Threads:")
    )
}

/// User + system CPU time of this process, µs.
pub fn cpu_us() -> f64 {
    let mut r: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut r) };
    (r.ru_utime.tv_sec as f64 + r.ru_stime.tv_sec as f64) * 1e6
        + r.ru_utime.tv_usec as f64
        + r.ru_stime.tv_usec as f64
}

/// Voluntary + involuntary context switches of this process.
pub fn ctx_switches() -> (i64, i64) {
    let mut r: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut r) };
    (r.ru_nvcsw, r.ru_nivcsw)
}

pub fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}
