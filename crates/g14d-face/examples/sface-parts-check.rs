//! Runs SFace as several layer-range designs (each built by `face-npu-design … <end> <first>`), chained through host
//! memory as `runtime::Npu` does, against the test vectors of a whole-network build (same frames, same calibration):
//! bit-exact check and timing per part and per frame.
//! Usage: sface-parts-check <whole_dir> <part_dir>… [runs=300]
use g14d_npu::host::Design;
use std::path::PathBuf;
use std::time::Instant;

fn open(d: &std::path::Path) -> Design {
    let v: Vec<usize> = std::fs::read_to_string(d.join("meta.txt"))
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .split(' ')
        .map(|s| s.parse().unwrap())
        .collect();
    let mut n = Design::full_elf(&d.join("design.elf"), "main:run").expect("open");
    for &b in &v[..4] {
        n.add_buffer(b).unwrap();
    }
    let p = std::fs::read(d.join("params.bin")).unwrap();
    n.buffer_mut(1)[..p.len()].copy_from_slice(&p);
    n
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let runs: usize = a.last().unwrap().parse().unwrap_or(0);
    let dirs: Vec<PathBuf> = a
        .iter()
        .filter(|s| s.parse::<usize>().is_err())
        .map(PathBuf::from)
        .collect();
    let (whole, parts) = (&dirs[0], &dirs[1..]);
    let mut ds: Vec<Design> = parts.iter().map(|d| open(d)).collect();
    let mask = std::fs::read(whole.join("mask.bin")).unwrap();
    let tests: Vec<usize> = std::fs::read_to_string(whole.join("meta.txt"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| l.parse().unwrap())
        .collect();
    let mut first = true;
    let mut per = vec![vec![]; ds.len()];
    let mut tot = vec![];
    let mut bad_all = 0;
    let run = |ds: &mut Vec<Design>, x: &[u8], first: bool, per: &mut Vec<Vec<f64>>| -> f64 {
        let t0 = Instant::now();
        ds[0].buffer_mut(0)[..x.len()].copy_from_slice(x);
        for k in 0..ds.len() {
            if k > 0 {
                let (p, q) = ds.split_at_mut(k);
                let n = q[0].buffer(0).len();
                q[0].buffer_mut(0).copy_from_slice(&p[k - 1].buffer(2)[..n]);
            }
            let t = Instant::now();
            ds[k]
                .dispatch(if first { 3 } else { 1 }, 4, 5000)
                .expect("dispatch");
            per[k].push(t.elapsed().as_secs_f64() * 1e3);
        }
        t0.elapsed().as_secs_f64() * 1e3
    };
    for &k in &tests {
        let x = std::fs::read(whole.join(format!("input_{k}.bin"))).unwrap();
        run(&mut ds, &x, first, &mut per);
        first = false;
        let exp = std::fs::read(whole.join(format!("expect_{k}.bin"))).unwrap();
        let out = ds.last().unwrap().buffer(2);
        let bad = (0..exp.len())
            .filter(|&i| mask[i] != 0 && out[i] != exp[i])
            .count();
        bad_all += bad;
        println!("image {k}: {bad} values differ");
    }
    per.iter_mut().for_each(|v| v.clear());
    let x = std::fs::read(whole.join("input_0.bin")).unwrap();
    for _ in 0..runs {
        tot.push(run(&mut ds, &x, false, &mut per));
    }
    let p = |v: &mut Vec<f64>, q: f64| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f64 * q) as usize]
    };
    for (k, v) in per.iter_mut().enumerate() {
        println!(
            "part {k} dispatch: p50 {:.2} ms p99 {:.2} ms",
            p(v, 0.5),
            p(v, 0.99)
        );
    }
    println!(
        "frame (copy-ins + {} dispatches): p50 {:.2} ms p99 {:.2} ms",
        ds.len(),
        p(&mut tot, 0.5),
        p(&mut tot, 0.99)
    );
    println!(
        "{}",
        if bad_all == 0 {
            "bit-exact"
        } else {
            "MISMATCH"
        }
    );
}
