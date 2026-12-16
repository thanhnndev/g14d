use g14d_xdna::*;
use std::time::Instant;
fn p(mut v: Vec<f64>) -> String {
    v.sort_by(f64::total_cmp);
    format!(
        "p50 {:7.1} p99 {:7.1}",
        v[v.len() / 2],
        v[v.len() * 99 / 100]
    )
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let root = std::path::PathBuf::from(std::env::var("HOME").unwrap())
        .join(".local/share/g14d/npu/designs");
    let sets: [(&str, [usize; 3]); 3] = [
        ("5a4af8332f9ebce0", [21952, 352256, 121792]),
        ("0ea98af106f48002", [11392, 1900800, 11392]),
        ("4dd3f2d1b4eb3feb", [180224, 5112000, 12352]),
    ];
    let open = |i: usize| {
        let mut d = Design::full_elf(&root.join(sets[i].0).join("design.elf"), "main:run").unwrap();
        for s in sets[i].1 {
            d.add_buffer(s).unwrap();
        }
        d
    };
    let n = 300;
    // sync cost by size
    let dev = Device::shared().unwrap();
    for len in [12352usize, 121792, 180224, 5112000] {
        let b = Bo::new(&dev, len, BoKind::Data).unwrap();
        let t: Vec<f64> = (0..n)
            .map(|_| {
                let t = Instant::now();
                b.sync_from_device().unwrap();
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        println!("sync {len:8} B: {} us", p(t));
    }
    let pace =
        std::time::Duration::from_micros(a.first().and_then(|s| s.parse().ok()).unwrap_or(4000));
    let mut ds: Vec<Design> = (0..3).map(open).collect();
    let mut run = |order: &[usize], label: &str| {
        let mut t = vec![vec![]; 3];
        for _ in 0..n {
            for &i in order {
                let s = Instant::now();
                ds[i].dispatch(0, 0, 2000).unwrap();
                t[i].push(s.elapsed().as_secs_f64() * 1e6);
            }
            std::thread::sleep(pace);
        }
        for &i in order {
            println!("{label} design {i}, no sync: {} us", p(t[i].clone()));
        }
    };
    run(&[0], "alone  ");
    run(&[1], "alone  ");
    run(&[2], "alone  ");
    run(&[0, 1, 2], "in turn");
}
