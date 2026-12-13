// Run mlir-aie's ml/conv2d design (1x1 int8 conv, conv2dk1_i8) on the NPU from Rust and check it against a
// Rust reference of the kernel's math. Layouts (from the kernel source): activations [H][C/8][W][8],
// weights [OC/8][IC/8][8 ic][8 oc], out = sat_i8(round(sum >> scale)).
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::time::Instant;

#[link(name = "aiert")]
extern "C" {
    fn aie_open(x: *const c_char, i: *const c_char, k: *const c_char) -> *mut c_void;
    fn aie_buffer(a: *mut c_void, i: c_int, size: usize) -> *mut c_void;
    fn aie_run(a: *mut c_void, to_dev: c_uint, from_dev: c_uint) -> c_int;
    fn aie_close(a: *mut c_void);
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn range(&mut self, lo: i32, hi: i32) -> i8 { (lo + (self.next() % (hi - lo) as u64) as i32) as i8 }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (xclbin, insts) = (&a[1], &a[2]);
    let (w, h, ic, oc, scale) = (32usize, 32usize, 64usize, 64usize, 10i32);
    let iters: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(1000);

    let mut rng = Rng(0x9E3779B97F4A7C15);
    let act: Vec<i8> = (0..w * h * ic).map(|_| rng.range(1, 20)).collect();
    let wts: Vec<i8> = (0..ic * oc).map(|_| rng.range(50, 80)).collect();

    // Reference, two rounding modes: half-up (scalar kernel) and half-to-even (AIE conv_even).
    let mut ref_up = vec![0i8; w * h * oc];
    let mut ref_even = vec![0i8; w * h * oc];
    for y in 0..h {
        for o in 0..oc / 8 {
            for x in 0..w {
                for o8 in 0..8 {
                    let mut sum: i64 = 0;
                    for i in 0..ic / 8 {
                        for i8 in 0..8 {
                            let v = act[y * ic * w + i * w * 8 + x * 8 + i8] as i64;
                            let k = wts[o * (ic / 8) * 64 + i * 64 + i8 * 8 + o8] as i64;
                            sum += v * k;
                        }
                    }
                    let up = (sum + (1 << (scale - 1))) >> scale;
                    let q = sum >> scale;
                    let rem = sum - (q << scale);
                    let half = 1i64 << (scale - 1);
                    let even = if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q };
                    let idx = y * oc * w + o * w * 8 + x * 8 + o8;
                    ref_up[idx] = up.clamp(-128, 127) as i8;
                    ref_even[idx] = even.clamp(-128, 127) as i8;
                }
            }
        }
    }

    let (cx, ci, ck) = (CString::new(xclbin.as_str()).unwrap(), CString::new(insts.as_str()).unwrap(), CString::new("MLIR_AIE").unwrap());
    let t0 = Instant::now();
    let dev = unsafe { aie_open(cx.as_ptr(), ci.as_ptr(), ck.as_ptr()) };
    assert!(!dev.is_null(), "open failed");
    let b_act = unsafe { aie_buffer(dev, 0, act.len()) } as *mut i8;
    let b_wts = unsafe { aie_buffer(dev, 1, wts.len()) } as *mut i8;
    let b_out = unsafe { aie_buffer(dev, 2, w * h * oc) } as *mut i8;
    assert!(!b_act.is_null() && !b_wts.is_null() && !b_out.is_null());
    unsafe {
        std::ptr::copy_nonoverlapping(act.as_ptr(), b_act, act.len());
        std::ptr::copy_nonoverlapping(wts.as_ptr(), b_wts, wts.len());
    }
    let open_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    assert_eq!(unsafe { aie_run(dev, 0b011, 0b100) }, 0);
    let first_us = t1.elapsed().as_secs_f64() * 1e6;
    let out = unsafe { std::slice::from_raw_parts(b_out, w * h * oc) }.to_vec();
    if std::env::var("DEBUG").is_ok() { println!("out[0..16] {:?}\nup [0..16] {:?}\nnonzero out {}", &out[..16], &ref_up[..16], out.iter().filter(|v| **v != 0).count()); }
    let diff = |r: &[i8]| out.iter().zip(r).filter(|(a, b)| a != b).count();
    let maxd = |r: &[i8]| out.iter().zip(r).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
    println!("conv1x1 {}x{} {}->{} int8, scale {}: open {:.1} ms, first run {:.0} us", w, h, ic, oc, scale, open_ms, first_us);
    println!("mismatch vs half-up: {} (max |d| {}), vs half-even: {} (max |d| {}) of {}",
        diff(&ref_up), maxd(&ref_up), diff(&ref_even), maxd(&ref_even), out.len());

    for k in 2..=5 {
        assert_eq!(unsafe { aie_run(dev, if std::env::var("RESYNC_W").is_ok() { 0b011 } else { 0b001 }, 0b100) }, 0);
        let o = unsafe { std::slice::from_raw_parts(b_out, w * h * oc) };
        println!("run {}: mismatch vs half-up {}", k, o.iter().zip(&ref_up).filter(|(a, b)| a != b).count());
    }
    let mut v = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        assert_eq!(unsafe { aie_run(dev, 0b001, 0b100) }, 0);
        v.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let out2 = unsafe { std::slice::from_raw_parts(b_out, w * h * oc) }.to_vec();
    println!("after {} runs: mismatch vs half-up {}, vs half-even {}", iters,
        out2.iter().zip(&ref_up).filter(|(a, b)| a != b).count(), out2.iter().zip(&ref_even).filter(|(a, b)| a != b).count());
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| v[((v.len() as f64 - 1.0) * q) as usize];
    let macs = (w * h * ic * oc) as f64;
    println!("{} runs (act in + out back synced each run): p50 {:.1} us p99 {:.1} us min {:.1} max {:.1}; {:.2} GMAC/s at p50",
        iters, p(0.5), p(0.99), v[0], v[v.len() - 1], macs / p(0.5) / 1e3);
    unsafe { aie_close(dev) };
}
