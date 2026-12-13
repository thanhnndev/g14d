//! Builds the C ABI shim over WebRTC AudioProcessing and links the system libraries.
//! No build-dependency crates: pkg-config and the C++ compiler are called directly.
use std::{env, path::PathBuf, process::Command};

fn pkg(args: &[&str]) -> Vec<String> {
    let out = Command::new("pkg-config")
        .args(args)
        .output()
        .expect("pkg-config");
    assert!(
        out.status.success(),
        "pkg-config {args:?} failed: is the -dev package installed?"
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("webrtc_shim.o");
    let lib = out.join("libg14webrtcshim.a");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let mut c = Command::new(cxx);
    c.args([
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-c",
        "shim/webrtc_shim.cpp",
        "-o",
    ])
    .arg(&obj);
    c.args(pkg(&["--cflags", "webrtc-audio-processing-1"]));
    assert!(c.status().unwrap().success(), "compiling shim failed");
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
    println!("cargo:rustc-link-lib=static=g14webrtcshim");
    for f in pkg(&["--libs", "webrtc-audio-processing-1", "rnnoise"]) {
        if let Some(l) = f.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={l}");
        } else if let Some(p) = f.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={p}");
        }
    }
    // XRT shim from bench/npu, for the `dtln-npu` engine.
    let xobj = out.join("xrt_shim.o");
    let xlib = out.join("libg14xrtshim.a");
    assert!(
        Command::new(env::var("CXX").unwrap_or_else(|_| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-c",
                "../npu/shim/xrt_shim.cpp",
                "-o"
            ])
            .arg(&xobj)
            .status()
            .unwrap()
            .success(),
        "compiling the XRT shim failed (is `xrt` installed?)"
    );
    let _ = std::fs::remove_file(&xlib);
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(&xlib)
            .arg(&xobj)
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-lib=static=g14xrtshim");
    println!("cargo:rustc-link-lib=xrt_coreutil");
    println!("cargo:rerun-if-changed=../npu/shim/xrt_shim.cpp");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rerun-if-changed=shim/webrtc_shim.cpp");
    println!("cargo:rerun-if-changed=build.rs");
}
