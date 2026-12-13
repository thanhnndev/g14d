use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::time::Instant;
#[link(name = "npushim")]
extern "C" {
    fn npu_open(x: *const c_char, e: *const c_char, k: *const c_char) -> *mut c_void;
    fn npu_run(n: *mut c_void) -> c_int;
    fn npu_close(n: *mut c_void);
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (x, e, k) = (CString::new(a[1].clone()).unwrap(), CString::new(a[2].clone()).unwrap(), CString::new(a[3].clone()).unwrap());
    let iters: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(10000);
    let t0 = Instant::now();
    let n = unsafe { npu_open(x.as_ptr(), e.as_ptr(), k.as_ptr()) };
    if n.is_null() { eprintln!("open failed"); std::process::exit(1); }
    let open_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut first = Vec::new();
    for _ in 0..3 { let t = Instant::now(); assert_eq!(unsafe { npu_run(n) }, 0); first.push(t.elapsed().as_secs_f64() * 1e6); }
    let mut v = Vec::with_capacity(iters);
    for _ in 0..iters { let t = Instant::now(); assert_eq!(unsafe { npu_run(n) }, 0); v.push(t.elapsed().as_secs_f64() * 1e6); }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| v[((v.len() as f64 - 1.0) * q) as usize];
    println!("open+ctx+kernel: {:.1} ms; first 3 runs: {:.0?} us", open_ms, first);
    println!("{} runs: p50 {:.1} us  p99 {:.1} us  max {:.1} us  min {:.1} us", iters, p(0.5), p(0.99), v[v.len()-1], v[0]);
    unsafe { npu_close(n) };
}
