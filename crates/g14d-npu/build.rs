//! With the `xrt` feature: compile the C ABI shim over the XRT C++ API and link libxrt_coreutil. No build crates.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=shim/xrt_shim.cpp");
    if env::var_os("CARGO_FEATURE_XRT").is_none() {
        return;
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("xrt_shim.o");
    let lib = out.join("libg14d_xrt_shim.a");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let ok = Command::new(cxx)
        .args([
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-Wall",
            "-c",
            "shim/xrt_shim.cpp",
            "-o",
        ])
        .arg(&obj)
        .status()
        .expect("running the C++ compiler");
    assert!(
        ok.success(),
        "compiling the XRT shim failed (is `xrt` installed?)"
    );
    let _ = std::fs::remove_file(&lib);
    let ok = Command::new("ar")
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("running ar");
    assert!(ok.success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=g14d_xrt_shim");
    println!("cargo:rustc-link-lib=xrt_coreutil");
    println!("cargo:rustc-link-lib=stdc++");
}
