//! On the NPU itself (ignored by default): `cargo test -p g14d-xdna -- --ignored`.
//!
//! Loads every built design under `$G14D_NPU_DESIGNS` (default `~/.local/share/g14d/npu/designs`): xclbin +
//! insts (`aie.mlir` for the sizes), worker full ELF (`design.elf` + `aie.mlir` for the sizes, the mic) and
//! chain full ELF (`design.mlir`, the `ops::chain` layout in, params, out, scratch).
//! Runs each on two fresh loads with the same input and checks: the dispatch completes, the output buffer (the last
//! one; `out` for a chain) was written, and both loads give the same bytes. Bit-exact parity against XRT is the `xdna-parity` example of g14d-npu (needs libxrt).
use std::path::PathBuf;

fn designs() -> Vec<PathBuf> {
    let root = std::env::var_os("G14D_NPU_DESIGNS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap()).join(".local/share/g14d/npu/designs")
        });
    let mut v: Vec<PathBuf> = std::fs::read_dir(&root)
        .map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.retain(|d| {
        (d.join("final.xclbin").exists()
            && d.join("insts.bin").exists()
            && d.join("aie.mlir").exists())
            || (d.join("design.elf").exists()
                && (d.join("design.mlir").exists() || d.join("aie.mlir").exists()))
    });
    v.sort();
    v
}

fn is_elf(dir: &std::path::Path) -> bool {
    dir.join("design.elf").exists()
}

/// A worker design (mic): one unnamed device and sequence, `aie.mlir` next to the ELF or the xclbin.
fn is_worker(dir: &std::path::Path) -> bool {
    dir.join("aie.mlir").exists()
}

fn sizes(dir: &std::path::Path) -> Vec<usize> {
    let (file, seq) = if is_elf(dir) && !is_worker(dir) {
        ("design.mlir", "aie.runtime_sequence @run(")
    } else {
        ("aie.mlir", "aie.runtime_sequence(")
    };
    let mlir = std::fs::read_to_string(dir.join(file)).unwrap();
    let line = mlir.lines().find(|l| l.contains(seq)).unwrap();
    line.split("memref<")
        .skip(1)
        .map(|p| {
            let t = &p[..p.find('>').unwrap()];
            let d: Vec<&str> = t.split('x').collect();
            let n: usize = d[..d.len() - 1]
                .iter()
                .map(|s| s.parse::<usize>().unwrap())
                .product();
            n * match d[d.len() - 1] {
                "i8" | "ui8" => 1,
                "i16" | "bf16" => 2,
                _ => 4,
            }
        })
        .collect()
}

#[test]
#[ignore = "needs the NPU and built designs"]
fn designs_run_and_are_deterministic() {
    let ds = designs();
    assert!(!ds.is_empty(), "no built designs found");
    for dir in ds {
        let sz = sizes(&dir);
        let n = sz.len();
        let all = (1u64 << n) - 1;
        let out = if is_elf(&dir) && !is_worker(&dir) {
            2
        } else {
            n - 1
        };
        // Some designs keep state (GRU) between dispatches, so compare the first run of two fresh loads.
        let mut outs = Vec::new();
        for _ in 0..2 {
            let d = if is_elf(&dir) {
                g14d_xdna::Design::full_elf(&dir.join("design.elf"), "main:run")
            } else {
                g14d_xdna::Design::xclbin_insts(
                    &dir.join("final.xclbin"),
                    &dir.join("insts.bin"),
                    "MLIR_AIE",
                )
            };
            let mut d = d.unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            for &s in &sz {
                d.add_buffer(s).unwrap();
            }
            for b in 0..n {
                for (i, x) in d.buffer_mut(b).iter_mut().enumerate() {
                    *x = ((i * 7 + b * 13) % 11) as u8; // small values, never 0xAA
                }
            }
            d.buffer_mut(out).fill(0xAA);
            d.dispatch(all, all, 2000)
                .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            assert_eq!(d.last_state(), g14d_xdna::ert::COMPLETED);
            outs.push(d.buffer(out).to_vec());
        }
        let untouched = outs[0].iter().filter(|&&b| b == 0xAA).count();
        assert!(
            untouched < outs[0].len() / 2,
            "{}: output not written ({untouched} bytes still 0xAA)",
            dir.display()
        );
        assert_eq!(outs[0], outs[1], "{}: two runs differ", dir.display());
    }
}
