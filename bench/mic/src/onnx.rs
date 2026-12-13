//! ONNX Runtime plumbing (CPU EP), shared by the ONNX engines and DNSMOS.
use ort::session::{Session, builder::GraphOptimizationLevel};
use std::sync::Once;

// Set ORT_DYLIB_PATH to a full ONNX Runtime (>= 1.20). Edge's private copy does NOT work: it is a
// reduced build without Pow/LSTM/Sqrt/ReduceMax kernels.
pub const DEFAULT_ORT: &str = "libonnxruntime.so";

pub fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let p = std::env::var("ORT_DYLIB_PATH").unwrap_or_else(|_| DEFAULT_ORT.into());
        ort::init_from(p)
            .with_name("g14d-bench-mic")
            .commit()
            .expect("ONNX Runtime init");
    });
}

pub fn models_dir() -> std::path::PathBuf {
    std::env::var("G14D_MODELS")
        .map(Into::into)
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/data/models").into())
}

/// Single-threaded session: a real-time audio node gets one core, so measure on one.
pub fn session(rel: &str) -> Session {
    init();
    let path = models_dir().join(rel);
    Session::builder()
        .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
        .and_then(|b| b.with_intra_threads(1))
        .and_then(|b| b.with_inter_threads(1))
        .and_then(|b| b.commit_from_file(&path))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

pub fn probe(rel: &str) {
    let s = session(rel);
    println!("{rel}");
    for i in &s.inputs {
        println!("  in  {:<24} {:?}", i.name, i.input_type);
    }
    for o in &s.outputs {
        println!("  out {:<24} {:?}", o.name, o.output_type);
    }
}
