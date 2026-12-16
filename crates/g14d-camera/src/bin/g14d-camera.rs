//! `g14d-camera [--setup] [--output DEV] [--size WxH] [--status FILE] [--preview SOCKET] [key=value ...]`
//!
//! The G14 Camera process, started by g14d. `--setup` builds the NPU design once (needs the toolchain) and quits.
use g14d_camera::npu::Prepared;
use g14d_camera::service::{self, Paths, Settings};
use g14d_camera::v4l2;
use std::path::PathBuf;

fn data() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_default()
        .join("g14d")
}

fn main() {
    if let Err(e) = start() {
        eprintln!("g14d-camera: {e}");
        std::process::exit(1);
    }
}

fn start() -> Result<(), String> {
    let model = std::env::var_os("G14D_CAMERA_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| data().join("camera/models/longpipe/matting_landscape.onnx"));
    let mut p = Paths {
        output: PathBuf::new(),
        model,
        designs: g14d_npu::ops::cache::root(),
        status: None,
        preview: None,
        size: (1280, 720),
    };
    let mut s = Settings::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a}: value missing"));
        match a.as_str() {
            "--setup" => {
                let tc = g14d_npu::toolchain::Toolchain::discover()?;
                let d = Prepared::new(&p.model)?.design(&p.designs, Some(&tc))?;
                println!("NPU design ready: {}", d.display());
                return Ok(());
            }
            "--output" => p.output = value()?.into(),
            "--status" => p.status = Some(value()?.into()),
            "--preview" => p.preview = Some(value()?.into()),
            "--size" => {
                p.size = match value()?.as_str() {
                    "1280x720" => (1280, 720),
                    "1920x1080" => (1920, 1080),
                    v => return Err(format!("--size {v}: 1280x720 or 1920x1080")),
                }
            }
            _ => s.set(&a)?,
        }
    }
    if p.output.as_os_str().is_empty() {
        p.output = v4l2::find(|n| n == "G14 Camera")
            .ok_or("no G14 Camera device: the v4l2loopback module is not loaded")?;
    }
    service::run(&p, s)
}
