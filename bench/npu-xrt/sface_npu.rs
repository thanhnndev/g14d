//! Runs the SFace NPU design written by `face-npu-design` and built by `build-sface.sh`: one dispatch of the full ELF
//! per image, compares the last layer's int8 output with the Rust integer reference (expect_<k>.bin), times it.
//! Usage: sface_npu <dir> [runs]
use std::time::Instant;

#[repr(C)]
struct Aie {
    _p: [u8; 0],
}
#[link(name = "aiert")]
unsafe extern "C" {
    fn aie_open_elf(elf: *const i8, kname: *const i8) -> *mut Aie;
    fn aie_buffer(a: *mut Aie, i: i32, size: usize) -> *mut u8;
    fn aie_run(a: *mut Aie, to_dev: u32, from_dev: u32) -> i32;
    fn aie_close(a: *mut Aie);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let d = std::path::PathBuf::from(&args[1]);
    let runs: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(200);
    let meta = std::fs::read_to_string(d.join("meta.txt")).unwrap();
    let mut lines = meta.lines();
    let v: Vec<usize> = lines.next().unwrap().split(' ').map(|s| s.parse().unwrap()).collect();
    let (inb, prmb, outb, scr, h) = (v[0], v[1], v[2], v[3], v[5]);
    // output layout [H][C/8][WP][8] with W = H; columns >= W are padding the kernels leave unspecified
    let wp = h.div_ceil(8) * 8;
    let real = |i: usize| (i / 8) % wp < h;
    let tests: Vec<usize> = lines.map(|l| l.parse().unwrap()).collect();
    let elf = std::ffi::CString::new(d.join("sface.elf").to_str().unwrap()).unwrap();
    let kname = std::ffi::CString::new("main:run").unwrap();
    let t = Instant::now();
    let a = unsafe { aie_open_elf(elf.as_ptr(), kname.as_ptr()) };
    assert!(!a.is_null());
    let sizes = [inb, prmb, outb, scr, scr];
    let bufs: Vec<&mut [u8]> = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| unsafe {
            let p = aie_buffer(a, i as i32, n);
            assert!(!p.is_null());
            std::slice::from_raw_parts_mut(p, n)
        })
        .collect();
    let [inp, prm, out, _, _]: [&mut [u8]; 5] = bufs.try_into().ok().unwrap();
    prm.copy_from_slice(&std::fs::read(d.join("params.bin")).unwrap());
    println!("open + buffers: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    // params once; per image: input to device, output back
    let mut first = true;
    let mut bad_total = 0;
    for &k in &tests {
        inp.copy_from_slice(&std::fs::read(d.join(format!("input_{k}.bin"))).unwrap());
        let t = Instant::now();
        let r = unsafe { aie_run(a, if first { 0b11 } else { 0b01 }, 0b100) };
        let us = t.elapsed().as_secs_f64() * 1e6;
        first = false;
        assert_eq!(r, 0, "run failed");
        let exp = std::fs::read(d.join(format!("expect_{k}.bin"))).unwrap();
        let cmp: Vec<(usize, i8, i8)> = (0..exp.len()).filter(|&i| real(i)).map(|i| (i, out[i] as i8, exp[i] as i8)).collect();
        let bad = cmp.iter().filter(|(_, a, b)| a != b).count();
        let maxd = cmp.iter().map(|(_, a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
        bad_total += bad;
        println!("image {k}: {bad} / {} values differ (max |diff| {maxd}), run {us:.0} us", cmp.len());
        if bad > 0 && std::env::var("DEBUG").is_ok() {
            let i = cmp.iter().find(|(_, a, b)| a != b).unwrap().0;
            println!("  first diff at {i}: npu {:?} expect {:?}", &out[i..i + 16].iter().map(|v| *v as i8).collect::<Vec<_>>(), &exp[i..i + 16].iter().map(|v| *v as i8).collect::<Vec<_>>());
        }
    }
    let mut ts = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        let r = unsafe { aie_run(a, 0b01, 0b100) };
        ts.push(t.elapsed().as_secs_f64() * 1e6);
        assert_eq!(r, 0);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| ts[((ts.len() as f64 - 1.0) * p) as usize];
    println!("{runs} runs (input sync + dispatch + output sync): p50 {:.0} us  p99 {:.0} us  min {:.0}  max {:.0}", pct(0.5), pct(0.99), ts[0], ts[ts.len() - 1]);
    println!("{}", if bad_total == 0 { "bit-exact on all test images" } else { "MISMATCH" });
    unsafe { aie_close(a) };
}
