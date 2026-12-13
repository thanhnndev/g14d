//! g14d-face-setup: one-time NPU setup for face unlock. Captures ~10 s of IR frames (look at the camera),
//! calibrates YuNet and SFace int8 on them, builds both NPU designs with the native toolchain, and checks them
//! against the fp32 CPU path. The frames stay in memory and are dropped; only the designs are written.
//! Usage: g14d-face-setup [<out_dir>]   (default ~/.local/share/g14d/face/npu; the service reads
//! /var/lib/g14d/face/npu, so copy it there as root to install)
use g14d_face::{camera, runtime};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn main() {
    let arg = std::env::args().nth(1);
    if arg.as_deref().is_some_and(|a| a.starts_with('-')) {
        println!(
            "Usage: g14d-face-setup [<out_dir>]\n\nLook at the camera for 10 s; builds the face NPU designs into out_dir \
             (default ~/.local/share/g14d/face/npu).\nInstall them for the service: \
             sudo cp -r <out_dir> /var/lib/g14d/face/npu (replacing the old folder), then restart g14d-faced."
        );
        return;
    }
    let out = arg
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                .join(".local/share/g14d/face/npu")
        });
    let models =
        runtime::models_dir().expect("YuNet / SFace ONNX models not found (G14D_FACE_MODELS)");
    let tc = g14d_npu::toolchain::Toolchain::discover()
        .expect("NPU toolchain (aiecc + Peano) not found");
    let path = camera::find().expect("no IR camera");
    let mut cam = camera::Camera::open(&path).expect("open the IR camera");
    eprintln!("Look at the camera for 10 seconds, moving your head a little...");
    let mut lit = Vec::new();
    let mut n = 0;
    camera::pairs(&mut cam, Instant::now() + Duration::from_secs(10), |p| {
        n += 1;
        if n > 4 {
            lit.push(p.lit.clone()); // after auto exposure settles
        }
        true
    })
    .expect("camera");
    drop(cam);
    let t = Instant::now();
    runtime::setup(&models, &lit, &out, &tc, &mut |m| eprintln!("{m}")).unwrap_or_else(|e| {
        eprintln!("setup failed: {e}");
        std::process::exit(1)
    });
    eprintln!(
        "built {} in {:.0} s",
        out.display(),
        t.elapsed().as_secs_f64()
    );
    check(&models, &out, &lit);
}

#[cfg(feature = "xrt")]
fn check(models: &std::path::Path, out: &std::path::Path, lit: &[Vec<u8>]) {
    use runtime::Recognizer;
    let mut cpu = runtime::Cpu::load(models).unwrap();
    let mut npu = runtime::Npu::load(out).expect("load the NPU designs");
    let (mut cos, mut both, mut only) = (Vec::new(), 0, 0);
    let mut ms = Vec::new();
    for f in lit {
        let t = Instant::now();
        let a = npu.analyse(f, runtime::MIN_SCORE).expect("NPU");
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        match (a, cpu.analyse(f, runtime::MIN_SCORE).unwrap()) {
            (Some(x), Some(y)) => {
                both += 1;
                cos.push(g14d_face::sface::cosine(&x.embedding, &y.embedding));
            }
            (None, None) => {}
            _ => only += 1,
        }
    }
    cos.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "check: NPU vs fp32 CPU on {} frames: both found the face on {both}, one only on {only}; embedding cosine min {:.3} median {:.3}; NPU frame p50 {:.1} ms",
        lit.len(),
        cos.first().unwrap_or(&0.0),
        cos.get(cos.len() / 2).unwrap_or(&0.0),
        ms[ms.len() / 2]
    );
    if cos.get(cos.len() / 2).is_none_or(|&c| c < 0.9) {
        eprintln!("the NPU designs disagree with the CPU; not using them");
        std::process::exit(1);
    }
}

#[cfg(not(feature = "xrt"))]
fn check(_: &std::path::Path, _: &std::path::Path, _: &[Vec<u8>]) {
    eprintln!("built without the xrt feature: NPU check skipped");
}
