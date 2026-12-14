//! What the face service runs: detection + embedding of one IR frame, on the NPU (int8 designs built once by
//! [`setup`]) or on the CPU (fp32 reference, the fallback). Also the artifact files that [`setup`] writes.
//!
//! Artifact directory (`/var/lib/g14d/face/npu`, or `~/.local/share/g14d/face/npu` for a user-level test):
//! - `yunet/`, `sface/0` … `sface/2`: `design.elf`, `params.bin`, `sizes.txt` (in params out scratch byte sizes).
//!   SFace runs as [`SFACE_PARTS`] layer ranges, one short dispatch each, so it never holds the NPU for long while the
//!   mic denoiser shares it (an older install with one `sface/design.elf` still loads).
//! - `runtime.bin`: what the host side needs to read the NPU outputs (head scales, SFace last scale + Gemm)
//!
//! The int8 scales come from calibration on IR frames of this camera, taken during setup and not stored.

use crate::camera::{H, W};
#[cfg(feature = "npu")]
use crate::qyunet::im2col as y_im2col;
use crate::qyunet::{NGraph, QYuNet};
use crate::yunet::{self, Face, YuNet};
use crate::{npu, npu_flow, onnx, quant, sface};
use std::path::{Path, PathBuf};

/// YuNet runs on the frame halved (320×200, padded to 320×224).
pub const SCALE: usize = 2;
pub const MIN_SCORE: f32 = 0.6;
pub const YUNET_ONNX: &str = "face_detection_yunet_2026may.onnx";
pub const SFACE_ONNX: &str = "face_recognition_sface_2021dec.onnx";
const MAGIC: &[u8; 12] = b"G14FACEART1\n";

/// SFace layer ranges, one dispatch each: 1.1, 1.7 and 1.9 ms p50 (one dispatch of all 27 layers: 4.7 ms), measured
/// 2026-12-13, bit-exact (docs/face-unlock.md).
pub const SFACE_PARTS: [usize; 4] = [0, 4, 14, 27];

pub struct Head {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub off: usize,
    pub scales: Vec<f32>,
}

/// Host-side numbers of the two NPU designs.
pub struct Meta {
    pub yunet_in: (usize, usize),
    pub heads: Vec<Head>,
    /// SFace last NPU layer (c, h, w) and its output scale.
    pub last: (usize, usize, usize),
    pub last_sy: f32,
    pub fc_w: Vec<f32>,
    pub fc_b: Vec<f32>,
}

struct Wr(Vec<u8>);
impl Wr {
    fn u(&mut self, v: usize) {
        self.0.extend((v as u64).to_le_bytes());
    }
    fn fs(&mut self, v: &[f32]) {
        self.u(v.len());
        for x in v {
            self.0.extend(x.to_le_bytes());
        }
    }
}
struct Rd<'a>(&'a [u8]);
impl Rd<'_> {
    fn u(&mut self) -> Result<usize, String> {
        let (a, b) = self.0.split_at_checked(8).ok_or("runtime.bin is short")?;
        self.0 = b;
        Ok(u64::from_le_bytes(a.try_into().unwrap()) as usize)
    }
    fn fs(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u()?;
        let (a, b) = self
            .0
            .split_at_checked(n * 4)
            .ok_or("runtime.bin is short")?;
        self.0 = b;
        Ok(a.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

impl Meta {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Wr(MAGIC.to_vec());
        w.u(self.yunet_in.0);
        w.u(self.yunet_in.1);
        w.u(self.heads.len());
        for h in &self.heads {
            for v in [h.c, h.h, h.w, h.off] {
                w.u(v);
            }
            w.fs(&h.scales);
        }
        for v in [self.last.0, self.last.1, self.last.2] {
            w.u(v);
        }
        w.fs(&[self.last_sy]);
        w.fs(&self.fc_w);
        w.fs(&self.fc_b);
        w.0
    }
    pub fn from_bytes(b: &[u8]) -> Result<Meta, String> {
        let b = b
            .strip_prefix(MAGIC.as_slice())
            .ok_or("runtime.bin: not a g14d face artifact")?;
        let mut r = Rd(b);
        let yunet_in = (r.u()?, r.u()?);
        let n = r.u()?;
        let mut heads = Vec::new();
        for _ in 0..n {
            heads.push(Head {
                c: r.u()?,
                h: r.u()?,
                w: r.u()?,
                off: r.u()?,
                scales: r.fs()?,
            });
        }
        let last = (r.u()?, r.u()?, r.u()?);
        let last_sy = *r.fs()?.first().ok_or("runtime.bin: no scale")?;
        Ok(Meta {
            yunet_in,
            heads,
            last,
            last_sy,
            fc_w: r.fs()?,
            fc_b: r.fs()?,
        })
    }
}

/// Where the fp32 ONNX models are: `$G14D_FACE_MODELS`, `/usr/share/g14d/face/models`, then the user's data dir.
pub fn models_dir() -> Option<PathBuf> {
    let mut c: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("G14D_FACE_MODELS") {
        c.push(p.into());
    }
    c.push("/usr/share/g14d/face/models".into());
    if let Some(h) = std::env::var_os("HOME") {
        c.push(Path::new(&h).join(".local/share/g14d/face/models"));
    }
    c.into_iter()
        .find(|d| d.join(YUNET_ONNX).is_file() && d.join(SFACE_ONNX).is_file())
}

pub fn load_models(dir: &Path) -> Result<(YuNet, sface::SFace), String> {
    let rd =
        |n: &str| std::fs::read(dir.join(n)).map_err(|e| format!("{}: {e}", dir.join(n).display()));
    let y = YuNet::from_onnx(&onnx::load(&rd(YUNET_ONNX)?)?)?;
    let s = sface::SFace::from_onnx(&onnx::load(&rd(SFACE_ONNX)?)?)?;
    Ok((y, s))
}

/// The largest face, if any.
pub fn largest(mut v: Vec<Face>) -> Option<Face> {
    v.sort_by(|a, b| (b.w * b.h).partial_cmp(&(a.w * a.h)).unwrap());
    v.into_iter().next()
}

/// Calibrate both int8 models on `lit` frames (lit IR frames with the user's face in view), build the two NPU
/// designs into `out` with the native toolchain, and write `runtime.bin`. Returns a short report.
pub fn setup(
    models: &Path,
    lit: &[Vec<u8>],
    out: &Path,
    tc: &g14d_npu::toolchain::Toolchain,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let (net, sf) = load_models(models)?;
    // YuNet: calibrate on (up to 40 of) the frames
    let g = NGraph::from_yunet(&net);
    let cal: Vec<&Vec<u8>> = lit.iter().step_by((lit.len() / 40).max(1)).collect();
    let taps: Vec<Vec<yunet::T>> = cal
        .iter()
        .map(|f| {
            let (img, h, w) = yunet::prepare(f, W, H, SCALE);
            g.forward(&img, h, w)
        })
        .collect();
    let qy = QYuNet::calibrate(&g, &taps, 1e-4);
    drop(taps);
    let (_, ph, pw) = yunet::prepare(&lit[0], W, H, SCALE);
    let yp = npu::plan_yunet(&qy, ph, pw)?;
    // SFace: calibrate on aligned crops of the faces fp32 YuNet finds
    let crops: Vec<Vec<u8>> = lit
        .iter()
        .filter_map(|f| {
            largest(net.detect(f, W, H, SCALE, 0.8)).map(|fc| yunet::align(f, W, H, &fc))
        })
        .collect();
    log(&format!(
        "{} frames, face found on {}",
        lit.len(),
        crops.len()
    ));
    if crops.len() < 10 {
        return Err(format!(
            "only {} frames with a face; keep your face in front of the camera",
            crops.len()
        ));
    }
    let staps: Vec<Vec<Vec<f32>>> = crops
        .iter()
        .step_by((crops.len() / 40).max(1))
        .map(|c| {
            let mut t = Vec::new();
            sf.forward(c, Some(&mut t));
            t
        })
        .collect();
    let qs = quant::QSFace::calibrate(
        &sf,
        &staps,
        quant::Options {
            per_channel_weights: true,
            clip_fraction: 1e-4,
        },
    );
    assert_eq!(SFACE_PARTS[3], qs.layers.len());
    let parts: Vec<npu::Plan> = SFACE_PARTS
        .windows(2)
        .map(|r| npu::plan(&qs, r[0], r[1]))
        .collect::<Result<_, _>>()?;

    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let (yd, sd) = (out.join("yunet"), out.join("sface"));
    log("building the YuNet design (about 30 s)");
    let opt = npu_flow::FlowOptions {
        skip_depth: [(17, 24), (22, 12)].into_iter().collect(),
        split: false,
        target: "npu2_5col".into(),
    };
    std::fs::create_dir_all(&yd).map_err(|e| e.to_string())?;
    npu_flow::build(&qy, &yp, &opt, &yd, tc)?;
    write_design(&yd, &yp.plan)?;
    log("building the SFace designs (about 40 s)");
    let _ = std::fs::remove_dir_all(&sd);
    std::thread::scope(|s| {
        let jobs: Vec<_> = parts
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let d = sd.join(k.to_string());
                s.spawn(move || {
                    npu::build(p, &d, tc)?;
                    write_design(&d, p)
                })
            })
            .collect();
        jobs.into_iter().try_for_each(|j| j.join().unwrap())
    })?;

    let last = parts.last().unwrap().layers.last().unwrap();
    let meta = Meta {
        yunet_in: (ph, pw),
        heads: qy
            .heads
            .iter()
            .map(|&t| {
                let (c, h, w) = yp.shapes[t];
                Head {
                    c,
                    h,
                    w,
                    off: yp.locs[t].off,
                    scales: qy.scales[t].clone(),
                }
            })
            .collect(),
        last: (last.cout(), last.ho(), last.wo()),
        last_sy: qs.layers.last().unwrap().sy,
        fc_w: qs.fc_w.clone(),
        fc_b: qs.fc_b.clone(),
    };
    std::fs::write(out.join("runtime.bin"), meta.to_bytes()).map_err(|e| e.to_string())?;
    // intermediate build files: keep only what the service loads
    let sparts: Vec<PathBuf> = (0..parts.len()).map(|k| sd.join(k.to_string())).collect();
    for d in std::iter::once(&yd).chain(&sparts) {
        for e in std::fs::read_dir(d).map_err(|e| e.to_string())?.flatten() {
            let n = e.file_name();
            if !["design.elf", "params.bin", "sizes.txt"].contains(&n.to_string_lossy().as_ref()) {
                let p = e.path();
                let _ = if p.is_dir() {
                    std::fs::remove_dir_all(&p)
                } else {
                    std::fs::remove_file(&p)
                };
            }
        }
    }
    Ok(())
}

fn write_design(dir: &Path, p: &npu::Plan) -> Result<(), String> {
    let sz = p.sizes();
    std::fs::write(dir.join("params.bin"), &p.params).map_err(|e| e.to_string())?;
    std::fs::write(
        dir.join("sizes.txt"),
        format!("{} {} {} {}\n", sz.input, sz.params, sz.out, sz.scratch),
    )
    .map_err(|e| e.to_string())
}

/// One frame's result.
pub struct Seen {
    pub face: Face,
    /// 128-d embedding (not normalised; compare with [`sface::cosine`]).
    pub embedding: Vec<f32>,
}

/// Detection + embedding, wherever it runs.
pub trait Recognizer: Send {
    fn name(&self) -> &'static str;
    /// The largest face with score ≥ `min_score` and its embedding.
    fn analyse(&mut self, lit: &[u8], min_score: f32) -> Result<Option<Seen>, String>;
}

/// fp32 on the CPU (about 25 ms per frame).
pub struct Cpu {
    net: YuNet,
    sf: sface::SFace,
}

impl Cpu {
    pub fn load(models: &Path) -> Result<Cpu, String> {
        let (net, sf) = load_models(models)?;
        Ok(Cpu { net, sf })
    }
}

impl Recognizer for Cpu {
    fn name(&self) -> &'static str {
        "cpu"
    }
    fn analyse(&mut self, lit: &[u8], min_score: f32) -> Result<Option<Seen>, String> {
        Ok(
            largest(self.net.detect(lit, W, H, SCALE, min_score)).map(|face| {
                let crop = yunet::align(lit, W, H, &face);
                Seen {
                    embedding: self.sf.forward(&crop, None),
                    face,
                }
            }),
        )
    }
}

#[cfg(feature = "npu")]
pub use npu_engine::Npu;

#[cfg(feature = "npu")]
mod npu_engine {
    use super::*;
    use g14d_npu::host::Design;

    fn open(dir: &Path) -> Result<Design, String> {
        let sizes = std::fs::read_to_string(dir.join("sizes.txt"))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let v: Vec<usize> = sizes
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect();
        if v.len() != 4 {
            return Err(format!("{}/sizes.txt is malformed", dir.display()));
        }
        let mut d = Design::full_elf(&dir.join("design.elf"), "main:run")
            .map_err(|e| format!("{}: {e:?}", dir.display()))?;
        for &n in &v {
            d.add_buffer(n).map_err(|e| format!("{e:?}"))?;
        }
        let prm = std::fs::read(dir.join("params.bin")).map_err(|e| e.to_string())?;
        if prm.len() != v[1] {
            return Err(format!("{}/params.bin has the wrong size", dir.display()));
        }
        d.buffer_mut(1).copy_from_slice(&prm);
        Ok(d)
    }

    fn open_sface(dir: &Path) -> Result<Vec<Design>, String> {
        if dir.join("design.elf").is_file() {
            return Ok(vec![open(dir)?]);
        }
        let mut v = Vec::new();
        while dir.join(v.len().to_string()).join("design.elf").is_file() {
            v.push(open(&dir.join(v.len().to_string()))?);
        }
        if v.is_empty() {
            return Err(format!("{}: no SFace design", dir.display()));
        }
        Ok(v)
    }

    /// Both int8 designs on the NPU (about 6 ms per frame), Gemm and alignment on the CPU.
    pub struct Npu {
        y: Design,
        /// SFace parts, run one after another; the output of one is the input of the next.
        s: Vec<Design>,
        meta: Meta,
        first_y: bool,
        first_s: bool,
    }

    // The XRT handles are used from one thread at a time (the service keeps the engine behind a Mutex).
    unsafe impl Send for Npu {}

    impl Npu {
        pub fn load(dir: &Path) -> Result<Npu, String> {
            let meta = Meta::from_bytes(
                &std::fs::read(dir.join("runtime.bin"))
                    .map_err(|e| format!("{}: {e}", dir.display()))?,
            )?;
            Ok(Npu {
                y: open(&dir.join("yunet"))?,
                s: open_sface(&dir.join("sface"))?,
                meta,
                first_y: true,
                first_s: true,
            })
        }
    }

    const IN: u64 = 1;
    const PRM: u64 = 2;
    const OUT: u64 = 4;

    impl Recognizer for Npu {
        fn name(&self) -> &'static str {
            "npu"
        }
        fn analyse(&mut self, lit: &[u8], min_score: f32) -> Result<Option<Seen>, String> {
            let (img, h, w) = yunet::prepare(lit, W, H, SCALE);
            if (h, w) != self.meta.yunet_in {
                return Err("YuNet design was built for another input size".into());
            }
            let x0 = y_im2col(&img, h, w);
            let xin = npu::to_layout(&x0.d, x0.c, x0.h, x0.w);
            for (d, s) in self.y.buffer_mut(0).iter_mut().zip(&xin) {
                *d = *s as u8;
            }
            self.y
                .dispatch(if self.first_y { IN | PRM } else { IN }, OUT, 2000)
                .map_err(|e| format!("YuNet dispatch: {e:?}"))?;
            self.first_y = false;
            let out = self.y.buffer(2);
            let heads: Vec<yunet::T> = self
                .meta
                .heads
                .iter()
                .map(|hd| {
                    let bytes: Vec<i8> = out[hd.off..hd.off + hd.h * hd.c * npu::wp(hd.w)]
                        .iter()
                        .map(|&v| v as i8)
                        .collect();
                    let chw = npu::from_layout(&bytes, hd.c, hd.h, hd.w);
                    let n = hd.h * hd.w;
                    yunet::T {
                        c: hd.c,
                        h: hd.h,
                        w: hd.w,
                        d: chw
                            .iter()
                            .enumerate()
                            .map(|(j, &v)| v as f32 * hd.scales[j / n])
                            .collect(),
                    }
                })
                .collect();
            let heads: [yunet::T; 3] = heads
                .try_into()
                .map_err(|_| "runtime.bin: expected 3 heads".to_string())?;
            let mut faces = NGraph::decode(&heads, min_score);
            let s = SCALE as f32;
            for fc in &mut faces {
                (fc.x, fc.y, fc.w, fc.h) = (fc.x * s, fc.y * s, fc.w * s, fc.h * s);
                for p in &mut fc.kps {
                    (p.0, p.1) = (p.0 * s, p.1 * s);
                }
            }
            let Some(face) = largest(faces) else {
                return Ok(None);
            };
            let crop = yunet::align(lit, W, H, &face);
            let xs = npu::im2col(&crop);
            for (d, s) in self.s[0].buffer_mut(0).iter_mut().zip(&xs) {
                *d = *s as u8;
            }
            let sync = if self.first_s { IN | PRM } else { IN };
            for k in 0..self.s.len() {
                if k > 0 {
                    let (a, b) = self.s.split_at_mut(k);
                    let n = b[0].buffer(0).len();
                    b[0].buffer_mut(0).copy_from_slice(&a[k - 1].buffer(2)[..n]);
                }
                self.s[k]
                    .dispatch(sync, OUT, 2000)
                    .map_err(|e| format!("SFace dispatch {k}: {e:?}"))?;
            }
            self.first_s = false;
            let (c, h, w) = self.meta.last;
            let lastb: Vec<i8> = self.s.last().unwrap().buffer(2)[..h * c * npu::wp(w)]
                .iter()
                .map(|&v| v as i8)
                .collect();
            let xf: Vec<f32> = npu::from_layout(&lastb, c, h, w)
                .iter()
                .map(|&v| v as f32 * self.meta.last_sy)
                .collect();
            Ok(Some(Seen {
                face,
                embedding: sface::fc_f32(&self.meta.fc_w, &self.meta.fc_b, &xf),
            }))
        }
    }
}

/// A weak liveness cue (docs/face-unlock.md §1): the face must be lit by the emitter, i.e. clearly brighter in the
/// lit frame than in the dark one, and not flat. Phones and monitors do not show in IR at all.
pub fn lit_by_emitter(lit: &[u8], dark: &[u8], f: &Face) -> bool {
    let (x0, y0) = (f.x.max(0.0) as usize, f.y.max(0.0) as usize);
    let (x1, y1) = (((f.x + f.w) as usize).min(W), ((f.y + f.h) as usize).min(H));
    if x1 <= x0 + 8 || y1 <= y0 + 8 {
        return false;
    }
    let (mut sl, mut sd, mut sl2, mut n) = (0f64, 0f64, 0f64, 0f64);
    for y in y0..y1 {
        for x in x0..x1 {
            let (l, d) = (lit[y * W + x] as f64, dark[y * W + x] as f64);
            sl += l;
            sd += d;
            sl2 += l * l;
            n += 1.0;
        }
    }
    let (ml, md) = (sl / n, sd / n);
    let sdev = (sl2 / n - ml * ml).max(0.0).sqrt();
    ml - md >= 12.0 && sdev >= 6.0
}
