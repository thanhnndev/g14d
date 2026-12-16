//! Does DPDFNet2 on the NPU keep up while the machine is loaded? Every case feeds `rt::Threaded` like PipeWire does
//! (1024 samples every 21.3 ms from a SCHED_FIFO 83 thread) and counts the late hops, and runs the model alone, hop by
//! hop, for the time of one hop.
//!
//!   G14D_NPU_CACHE=… cargo run --release -p g14d-denoise --features npu --example mic-load -- \
//!       [--secs 10] [--rounds 2] [--hop-rr 10] [--only threaded|hop] [idle|cpu|mem|both]…
//!
//! Loads: `cpu` = 20 × `openssl speed` (ChaCha20, no memory traffic), `mem` = 24 × `dd` of /dev/zero in 64 MiB
//! blocks (memory bandwidth and every thread), `both` = the two together. They are stopped after each case.
use g14d_denoise::dpdf::{Builds, Dpdfnet};
use g14d_denoise::rt::{Active, Config, Engine, Threaded};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const BLOCK: usize = 1024;

struct Load(Vec<Child>);
impl Load {
    fn start(kind: &str) -> Load {
        use std::os::unix::process::CommandExt;
        let spawn = |cmd: &str, args: &[&str]| {
            let mut c = Command::new(cmd);
            c.args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            // SAFETY: one system call: the load stops with this program, also when it is killed.
            unsafe {
                c.pre_exec(|| {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                    Ok(())
                })
            };
            c.spawn().unwrap_or_else(|e| panic!("{cmd}: {e}"))
        };
        let mut v = vec![];
        if matches!(kind, "cpu" | "both") {
            for _ in 0..20 {
                v.push(spawn(
                    "openssl",
                    &["speed", "-seconds", "600", "-evp", "chacha20"],
                ));
            }
        }
        if matches!(kind, "mem" | "both") {
            for _ in 0..24 {
                v.push(spawn("dd", &["if=/dev/zero", "of=/dev/null", "bs=64M"]));
            }
        }
        std::thread::sleep(Duration::from_secs(2));
        Load(v)
    }
}
impl Drop for Load {
    fn drop(&mut self) {
        for c in &mut self.0 {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn realtime(policy: i32, priority: i32) -> bool {
    let p = libc::sched_param {
        sched_priority: priority,
    };
    // SAFETY: the calling thread and a valid parameter.
    unsafe { libc::sched_setscheduler(0, policy | libc::SCHED_RESET_ON_FORK, &p) == 0 }
}

/// Every block on time, or as soon as it can be after that.
fn paced(secs: f64, mut f: impl FnMut()) {
    let start = Instant::now();
    let mut n = 0u64;
    while start.elapsed().as_secs_f64() < secs {
        f();
        n += 1;
        let due = start + Duration::from_secs_f64(n as f64 * BLOCK as f64 / 48_000.0);
        if let Some(d) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }
    }
}

/// Late hops and hops, through `rt::Threaded`.
fn threaded(secs: f64) -> (u64, u64) {
    std::thread::spawn(move || {
        if !realtime(libc::SCHED_FIFO, 83) {
            eprintln!(
                "no realtime priority for the audio thread: the count includes its own delays"
            );
        }
        let (model, npu_cache) = Config::default_paths();
        let mut t = Threaded::new(Config {
            model,
            npu_cache,
            engine: Engine::Npu,
            enabled: true,
            strength: 1.0,
        });
        let (x, mut y) = ([0.01f32; BLOCK], [0f32; BLOCK]);
        let t0 = Instant::now();
        while t.status().active() != Active::Npu {
            assert!(t0.elapsed().as_secs() < 20, "{}", t.status().error());
            t.run(&x, &mut y);
            std::thread::sleep(Duration::from_millis(20));
        }
        paced(1.0, || t.run(&x, &mut y)); // opening the NPU makes a few hops late: not counted
        let (l0, mut blocks) = (t.status().late_hops(), 0u64);
        paced(secs, || {
            t.run(&x, &mut y);
            blocks += 1;
        });
        assert_eq!(t.status().active(), Active::Npu, "{}", t.status().error());
        (t.status().late_hops() - l0, blocks * BLOCK as u64 / 480)
    })
    .join()
    .unwrap()
}

/// Sorted times of the hops, ms.
fn hops(secs: f64, rr: i32) -> Vec<f64> {
    std::thread::spawn(move || {
        let (model, cache) = Config::default_paths();
        let mut m = Dpdfnet::load(&model).expect("model");
        m.open_npu(&Builds {
            cache: &cache,
            tc: None,
        })
        .expect("NPU");
        if rr > 0 && !realtime(libc::SCHED_RR, rr) {
            eprintln!("no realtime priority for the hops");
        }
        let (x, mut y) = ([0.01f32; 480], [0f32; 480]);
        let (mut v, mut fed, mut pos) = (vec![], 0, 0);
        paced(secs, || {
            pos += BLOCK;
            while (fed + 1) * 480 <= pos {
                let t = Instant::now();
                m.hop(&x, &mut y).expect("hop");
                v.push(t.elapsed().as_secs_f64() * 1e3);
                fed += 1;
            }
        });
        v.sort_by(f64::total_cmp);
        v
    })
    .join()
    .unwrap()
}

fn main() {
    let (mut secs, mut rounds, mut rr, mut only, mut cases) = (10.0, 1, 10, String::new(), vec![]);
    let mut a = std::env::args().skip(1);
    while let Some(s) = a.next() {
        let mut v = || a.next().expect("a value");
        match s.as_str() {
            "--secs" => secs = v().parse().unwrap(),
            "--rounds" => rounds = v().parse().unwrap(),
            "--hop-rr" => rr = v().parse().unwrap(),
            "--only" => only = v(),
            "idle" | "cpu" | "mem" | "both" => cases.push(s),
            _ => panic!("unknown argument {s}"),
        }
    }
    if cases.is_empty() {
        cases = ["idle", "cpu", "mem", "both"].map(String::from).to_vec();
    }
    println!("load   late hops       hop ms: p50    p99  p99.9    max   over 10 ms");
    for _ in 0..rounds {
        for c in &cases {
            let _load = Load::start(c);
            print!("{c:<5}");
            if only != "hop" {
                let (late, n) = threaded(secs);
                print!("  {late:>4} of {n:<5}");
            }
            if only != "threaded" {
                let t = hops(secs, rr);
                let q = |p: f64| t[((t.len() - 1) as f64 * p) as usize];
                let over = t.iter().filter(|&&v| v > 10.0).count();
                print!(
                    "      {:>12.2} {:>6.2} {:>6.2} {:>6.2}   {over} of {}",
                    q(0.5),
                    q(0.99),
                    q(0.999),
                    q(1.0),
                    t.len()
                );
            }
            println!();
        }
    }
}
