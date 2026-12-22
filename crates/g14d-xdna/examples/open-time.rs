//! Where the time of opening a design goes. open-time <design.elf> <kernel>
use g14d_xdna::{Bo, BoKind, Device, HwCtx, elf::FullElf};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut t = Instant::now();
    let mut lap = |s: &str| {
        println!("{s:24} {:7.2} ms", t.elapsed().as_secs_f64() * 1e3);
        t = Instant::now();
    };
    let e = FullElf::read(a[0].as_ref(), &a[1]).unwrap();
    lap("read and parse");
    let dev = Device::shared().unwrap();
    lap("device and heap");
    let c = HwCtx::partition(&dev, e.partition_columns, 0).unwrap();
    lap("context");
    let mut v = Vec::new();
    for (_, p) in &e.pdis {
        let mut b = Bo::new(&dev, p.len(), BoKind::Dev).unwrap();
        b.as_mut_slice().copy_from_slice(p);
        b.sync_to_device().unwrap();
        v.push(b);
    }
    lap(&format!("{} PDIs", v.len()));
    let d = Bo::new(&dev, 36 << 20, BoKind::Data).unwrap();
    lap("36 MB buffer");
    drop((c, v, d));
    lap("context and buffers gone");
    drop(dev);
    lap("device gone");
}
