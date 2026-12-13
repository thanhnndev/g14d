//! A hop on the CPU (the runtime fallback) allocates nothing. Needs the model file; skipped without it.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

struct Counting;
static N: AtomicU64 = AtomicU64::new(0);
static B: AtomicU64 = AtomicU64::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        N.fetch_add(1, Ordering::Relaxed);
        B.fetch_add(l.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Counting = Counting;

#[test]
fn cpu_hop_allocates_nothing() {
    let path = std::env::var_os("G14D_MIC_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench/mic/data/models/dpdfnet/dpdfnet2_48khz_hr.onnx")
        });
    if !path.is_file() {
        eprintln!("skipped: no model at {}", path.display());
        return;
    }
    let mut m = g14d_denoise::dpdf::Dpdfnet::load(&path).expect("model");
    let (x, mut y) = ([0.01f32; 480], [0f32; 480]);
    for _ in 0..10 {
        m.hop(&x, &mut y).unwrap();
    }
    let (n0, b0) = (N.load(Ordering::Relaxed), B.load(Ordering::Relaxed));
    let t = std::time::Instant::now();
    // only this thread hops; the count is global, so this test is alone in its binary
    for _ in 0..1000 {
        m.hop(&x, &mut y).unwrap();
    }
    let dt = t.elapsed();
    let (n, b) = (
        N.load(Ordering::Relaxed) - n0,
        B.load(Ordering::Relaxed) - b0,
    );
    eprintln!(
        "1000 hops: {n} allocations, {b} bytes, {:.3} ms per hop",
        dt.as_secs_f64()
    );
    assert_eq!(n, 0, "{b} bytes");
}
