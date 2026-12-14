//! Shared bits of the examples: design directories (aie.mlir + final.xclbin + insts.bin), deterministic data,
//! /proc readings, percentiles.
#![allow(dead_code)]
use std::path::{Path, PathBuf};

/// Byte sizes of the runtime-sequence arguments of `dir/aie.mlir` (`memref<NxT>` in `aie.runtime_sequence(…)`).
pub fn arg_sizes(dir: &Path) -> Result<Vec<usize>, String> {
    let mlir = std::fs::read_to_string(dir.join("aie.mlir"))
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    let line = mlir
        .lines()
        .find(|l| l.contains("aie.runtime_sequence("))
        .ok_or("no aie.runtime_sequence in aie.mlir")?;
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
