//! On the NPU itself (ignored by default): `cargo test -p g14d-xdna -- --ignored`.
//!
//! Loads every built xclbin design under `$G14D_NPU_DESIGNS` (default `~/.local/share/g14d/npu/designs`), runs
//! it on two fresh loads with the same input and checks: the dispatch completes, the output buffer (the last one) was written,
//! and both loads give the same bytes. Bit-exact parity against XRT is `examples/parity` (needs libxrt).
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
        d.join("final.xclbin").exists()
            && d.join("insts.bin").exists()
            && d.join("aie.mlir").exists()
    });
    v.sort();
    v
}

fn sizes(dir: &std::path::Path) -> Vec<usize> {
    let mlir = std::fs::read_to_string(dir.join("aie.mlir")).unwrap();
    let line = mlir
        .lines()
        .find(|l| l.contains("aie.runtime_sequence("))
        .unwrap();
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
        // Some designs keep state (GRU) between dispatches, so compare the first run of two fresh loads.
        let mut outs = Vec::new();
        for _ in 0..2 {
            let mut d = g14d_xdna::Design::xclbin_insts(
                &dir.join("final.xclbin"),
                &dir.join("insts.bin"),
                "MLIR_AIE",
            )
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            for &s in &sz {
                d.add_buffer(s).unwrap();
            }
            for b in 0..n {
                for (i, x) in d.buffer_mut(b).iter_mut().enumerate() {
                    *x = ((i * 7 + b * 13) % 11) as u8; // small values, never 0xAA
                }
            }
            d.buffer_mut(n - 1).fill(0xAA);
            d.dispatch(all, all, 2000)
                .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            assert_eq!(d.last_state(), g14d_xdna::ert::COMPLETED);
            outs.push(d.buffer(n - 1).to_vec());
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
