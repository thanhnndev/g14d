//! Builds the C ABI shim over the XRT C++ API and links libxrt_coreutil. No build crates.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("xrt_shim.o");
    let lib = out.join("libg14xrtshim.a");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let ok = Command::new(cxx)
        .args([
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-c",
            "shim/xrt_shim.cpp",
            "-o",
        ])
        .arg(&obj)
        .status()
        .unwrap()
        .success();
    assert!(ok, "compiling the XRT shim failed (is `xrt` installed?)");
    let _ = std::fs::remove_file(&lib);
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(&lib)
            .arg(&obj)
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=g14xrtshim");
    println!("cargo:rustc-link-lib=xrt_coreutil");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rerun-if-changed=shim/xrt_shim.cpp");
}
