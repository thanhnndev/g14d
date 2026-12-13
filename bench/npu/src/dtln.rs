//! DTLN (Westhausen & Meyer 2020, 16 kHz, block 512 / hop 128) in Rust, three ways from the same ONNX weights:
//! - `Weights::load`: the weights of `model_1.onnx` + `model_2.onnx`, LSTM gates reordered to i, f, g, o;
//! - `Cpu`: a plain f32 reference of the whole network (no ONNX Runtime);
//! - `Npu`: the whole hop (both stages, 4 LSTMs, the inverse DFT) on one AIE core of the XDNA2 NPU, one dispatch
//!   per hop, built without Python by `build` (Peano clang for `aie/dtln.cc`, aiecc for `aie/dtln.mlir`).
use crate::onnx_pb::{Tensor, float_tensors};
use crate::xrt::{self, COMPLETED, Npu as Dev};
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const H: usize = 128;
const NB: usize = 257;

/// Matrix stored row major, one row per output.
#[derive(Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub d: Vec<f32>,
}
impl Mat {
    fn row(&self, r: usize) -> &[f32] {
        &self.d[r * self.cols..(r + 1) * self.cols]
    }
    fn mv(&self, x: &[f32], y: &mut [f32]) {
        for (r, v) in y.iter_mut().enumerate().take(self.rows) {
            *v = self.row(r).iter().zip(x).map(|(a, b)| a * b).sum();
        }
    }
    /// From an ONNX tensor laid out [rows][cols] (leading 1-dims ignored).
    fn rows_of(t: &Tensor, rows: usize, cols: usize) -> Mat {
        assert_eq!(t.data.len(), rows * cols);
        Mat {
            rows,
            cols,
            d: t.data.clone(),
        }
    }
    /// From a TF kernel laid out [in][out]: transposed to one row per output.
    fn cols_of(t: &Tensor, inp: usize, out: usize) -> Mat {
        assert_eq!(t.data.len(), inp * out);
        let mut d = vec![0.0; inp * out];
        for i in 0..inp {
            for o in 0..out {
                d[o * inp + i] = t.data[i * out + o];
            }
        }
        Mat {
            rows: out,
            cols: inp,
            d,
        }
    }
    /// Reorder 4 gate blocks of `H` rows: new block b = old block `from[b]`.
    fn gates(&self, from: [usize; 4]) -> Mat {
        let mut d = Vec::with_capacity(self.d.len());
        for b in from {
            d.extend_from_slice(&self.d[b * H * self.cols..(b + 1) * H * self.cols]);
        }
        Mat {
            rows: self.rows,
            cols: self.cols,
            d,
        }
    }
}

pub struct Lstm {
    pub w: Mat, // 4H x in
    pub r: Mat, // 4H x H
    pub b: Vec<f32>,
}

pub struct Weights {
    pub l1: Lstm,
    pub l2: Lstm,
    pub d1: Mat, // 257 x 128
    pub d1b: Vec<f32>,
    pub c1: Mat, // 256 x 512
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub eps: f32,
    pub l3: Lstm,
    pub l4: Lstm,
    pub d2: Mat, // 256 x 128
    pub d2b: Vec<f32>,
    pub c2: Mat, // 512 x 256
}

fn get<'a>(t: &'a std::collections::HashMap<String, Tensor>, n: &str) -> &'a Tensor {
    t.get(n)
        .unwrap_or_else(|| panic!("DTLN tensor {n} missing"))
}

impl Weights {
    /// Same weights rounded to bf16 (what the NPU multiplies with), for sensitivity checks.
    pub fn rounded_bf16(&self) -> Weights {
        let r = |v: &[f32]| {
            v.iter()
                .map(|x| f32::from_bits((bf16(*x) as u32) << 16))
                .collect::<Vec<_>>()
        };
        let m = |a: &Mat| Mat {
            rows: a.rows,
            cols: a.cols,
            d: r(&a.d),
        };
        let l = |a: &Lstm| Lstm {
            w: m(&a.w),
            r: m(&a.r),
            b: r(&a.b),
        };
        Weights {
            l1: l(&self.l1),
            l2: l(&self.l2),
            d1: m(&self.d1),
            d1b: r(&self.d1b),
            c1: m(&self.c1),
            gamma: r(&self.gamma),
            beta: r(&self.beta),
            eps: self.eps,
            l3: l(&self.l3),
            l4: l(&self.l4),
            d2: m(&self.d2),
            d2b: r(&self.d2b),
            c2: m(&self.c2),
        }
    }
    pub fn load(dir: &Path) -> Result<Weights, String> {
        let rd = |f: &str| {
            std::fs::read(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display()))
        };
        let m1 = float_tensors(&rd("model_1.onnx")?);
        let m2 = float_tensors(&rd("model_2.onnx")?);
        // ONNX LSTM gate blocks are i, o, f, c; TF's split is i, f, c, o. Both become i, f, g, o.
        const ONNX: [usize; 4] = [0, 2, 3, 1];
        const TF: [usize; 4] = [0, 1, 2, 3];
        let onnx_lstm = |p: &str, inp: usize| {
            let b = &get(&m1, &format!("{p}_B")).data;
            let bs: Vec<f32> = (0..4 * H).map(|i| b[i] + b[4 * H + i]).collect();
            let bm = Mat {
                rows: 4 * H,
                cols: 1,
                d: bs,
            }
            .gates(ONNX)
            .d;
            Lstm {
                w: Mat::rows_of(get(&m1, &format!("{p}_W")), 4 * H, inp).gates(ONNX),
                r: Mat::rows_of(get(&m1, &format!("{p}_R")), 4 * H, H).gates(ONNX),
                b: bm,
            }
        };
        let tf_lstm = |p: &str, inp: usize| Lstm {
            w: Mat::cols_of(
                get(
                    &m2,
                    &format!("model_2/{p}/MatMul/ReadVariableOp/resource:0"),
                ),
                inp,
                4 * H,
            )
            .gates(TF),
            r: Mat::cols_of(
                get(
                    &m2,
                    &format!("model_2/{p}/MatMul_1/ReadVariableOp/resource:0"),
                ),
                H,
                4 * H,
            )
            .gates(TF),
            b: get(
                &m2,
                &format!("model_2/{p}/BiasAdd/ReadVariableOp/resource:0"),
            )
            .data
            .clone(),
        };
        let ln = "model_2/instant_layer_normalization_1";
        Ok(Weights {
            l1: onnx_lstm("lstm_4", NB),
            l2: onnx_lstm("lstm_5", H),
            d1: Mat::cols_of(get(&m1, "dense_2/kernel:0"), H, NB),
            d1b: get(&m1, "dense_2/bias:0").data.clone(),
            c1: Mat::rows_of(get(&m2, "conv1d_2/kernel:0"), 256, 512),
            gamma: get(&m2, &format!("{ln}/mul/ReadVariableOp/resource:0"))
                .data
                .clone(),
            beta: get(&m2, &format!("{ln}/add_1/ReadVariableOp/resource:0"))
                .data
                .clone(),
            eps: get(&m2, &format!("{ln}/add/y:0")).data[0],
            l3: tf_lstm("lstm_6", 256),
            l4: tf_lstm("lstm_7", H),
            d2: Mat::cols_of(get(&m2, "model_2/dense_3/Tensordot/Reshape_1:0"), H, 256),
            d2b: get(&m2, "model_2/dense_3/BiasAdd/ReadVariableOp/resource:0")
                .data
                .clone(),
            c2: Mat::rows_of(get(&m2, "conv1d_3/kernel:0"), 512, 256),
        })
    }
}

fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn lstm_step(l: &Lstm, x: &[f32], h: &mut [f32], c: &mut [f32]) {
    let mut g = [0f32; 4 * H];
    for (r, gv) in g.iter_mut().enumerate() {
        let a: f32 = l.w.row(r).iter().zip(x).map(|(a, b)| a * b).sum();
        let b: f32 = l.r.row(r).iter().zip(h.iter()).map(|(a, b)| a * b).sum();
        *gv = a + b + l.b[r];
    }
    for j in 0..H {
        let (i, f, gg, o) = (
            sig(g[j]),
            sig(g[H + j]),
            g[2 * H + j].tanh(),
            sig(g[3 * H + j]),
        );
        c[j] = f * c[j] + i * gg;
        h[j] = o * c[j].tanh();
    }
}

/// Real DFT of 512 points (bins 0..=256 of `re`/`im`, which must hold 512): iterative radix-2 FFT in f64.
pub fn rdft(x: &[f32], re: &mut [f64], im: &mut [f64]) {
    const N: usize = 512;
    for (i, v) in x.iter().enumerate().take(N) {
        let j = i.reverse_bits() >> (usize::BITS - 9);
        re[j] = *v as f64;
        im[j] = 0.0;
    }
    let mut len = 2;
    while len <= N {
        let (ws, wc) = (-2.0 * PI / len as f64).sin_cos();
        for s in (0..N).step_by(len) {
            let (mut cr, mut ci) = (1.0f64, 0.0f64);
            for k in 0..len / 2 {
                let (a, b) = (s + k, s + k + len / 2);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
        }
        len <<= 1;
    }
}

/// Weight of bin k in the inverse real DFT: 1/N at DC and Nyquist, 2/N elsewhere.
fn ck(k: usize) -> f64 {
    if k == 0 || k == 256 {
        1.0 / 512.0
    } else {
        2.0 / 512.0
    }
}

/// Overlap-add state shared by both implementations: 512-sample input buffer and output accumulator.
struct Ola {
    buf: Vec<f32>,
    obuf: Vec<f32>,
}
impl Ola {
    fn new() -> Ola {
        Ola {
            buf: vec![0.0; 512],
            obuf: vec![0.0; 512],
        }
    }
    fn push(&mut self, inp: &[f32]) {
        self.buf.copy_within(128.., 0);
        self.buf[384..].copy_from_slice(inp);
    }
    fn pop(&mut self, frame: &[f32], out: &mut [f32]) {
        self.obuf.copy_within(128.., 0);
        self.obuf[384..].fill(0.0);
        for (a, b) in self.obuf.iter_mut().zip(frame) {
            *a += b;
        }
        out.copy_from_slice(&self.obuf[..128]);
    }
}

/// f32 reference of the whole network, straight from the weights.
pub struct Cpu {
    w: Weights,
    st: Vec<f32>, // h1 c1 h2 c2 h3 c3 h4 c4
    ola: Ola,
}
impl Cpu {
    pub fn new(w: Weights) -> Cpu {
        Cpu {
            w,
            st: vec![0.0; 8 * H],
            ola: Ola::new(),
        }
    }
    pub fn reset(&mut self) {
        self.st.fill(0.0);
        self.ola = Ola::new();
    }
    pub fn hop(&mut self, inp: &[f32], out: &mut [f32]) {
        let w = &self.w;
        self.ola.push(inp);
        let (mut re, mut im) = (vec![0f64; 512], vec![0f64; 512]);
        rdft(&self.ola.buf, &mut re, &mut im);
        let mag: Vec<f32> = (0..NB).map(|k| re[k].hypot(im[k]) as f32).collect();
        let (s1, rest) = self.st.split_at_mut(2 * H);
        let (s2, rest) = rest.split_at_mut(2 * H);
        let (s3, s4) = rest.split_at_mut(2 * H);
        let (h1, c1) = s1.split_at_mut(H);
        lstm_step(&w.l1, &mag, h1, c1);
        let (h2, c2) = s2.split_at_mut(H);
        lstm_step(&w.l2, h1, h2, c2);
        let mut m = vec![0f32; NB];
        w.d1.mv(h2, &mut m);
        // masked spectrum -> time block (inverse real DFT)
        let mut blk = vec![0f32; 512];
        for (t, b) in blk.iter_mut().enumerate() {
            let mut a = 0.0f64;
            for k in 0..NB {
                let mk = sig(m[k] + w.d1b[k]) as f64;
                let th = 2.0 * PI * ((k * t) % 512) as f64 / 512.0;
                a += ck(k)
                    * mk
                    * (re[k] * th.cos()
                        - if k == 0 || k == 256 {
                            0.0
                        } else {
                            im[k] * th.sin()
                        });
            }
            *b = a as f32;
        }
        let mut enc = vec![0f32; 256];
        w.c1.mv(&blk, &mut enc);
        let mean = enc.iter().sum::<f32>() / 256.0;
        let var = enc.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 256.0;
        let inv = 1.0 / (var + w.eps).sqrt();
        let ln: Vec<f32> = (0..256)
            .map(|j| (enc[j] - mean) * inv * w.gamma[j] + w.beta[j])
            .collect();
        let (h3, c3) = s3.split_at_mut(H);
        lstm_step(&w.l3, &ln, h3, c3);
        let (h4, c4) = s4.split_at_mut(H);
        lstm_step(&w.l4, h3, h4, c4);
        let mut m2 = vec![0f32; 256];
        w.d2.mv(h4, &mut m2);
        let v: Vec<f32> = (0..256).map(|j| enc[j] * sig(m2[j] + w.d2b[j])).collect();
        let mut frame = vec![0f32; 512];
        w.c2.mv(&v, &mut frame);
        self.ola.pop(&frame, out);
    }
}

// ---------------------------------------------------------------- NPU ----

/// Chunk of the weight stream (bf16 elements), per-layer (K, padded rows), in `aie/dtln.cc` order.
pub const CH: usize = 2048;
pub const LAYERS: [(usize, usize); 8] = [
    (448, 512),
    (320, 512),
    (192, 288),
    (576, 256),
    (448, 512),
    (320, 512),
    (192, 256),
    (256, 512),
];
pub const NIN: usize = 816 + 8 * H;
pub const NOUT: usize = 512 + 8 * H;

pub fn n_weights() -> usize {
    LAYERS.iter().map(|(k, m)| k * m).sum()
}

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

/// The weight stream as f32 (before bf16 rounding): each layer M_pad x K row major, with the input-vector
/// layout of `aie/dtln.cc` (`setup`/`post`): biases as a column against a constant 1, LN gamma/beta folded
/// into LSTM 3, and the inverse real DFT folded into conv1 (its input is [mask*Re X | mask*Im X]).
pub fn pack(w: &Weights) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_weights());
    let mut layer = |k: usize, m: usize, f: &dyn Fn(usize, &mut [f32])| {
        let mut row = vec![0f32; k];
        for r in 0..m {
            row.fill(0.0);
            f(r, &mut row);
            out.extend_from_slice(&row);
        }
    };
    fn lstm(l: &Lstm, xo: usize, ho: usize, one: usize) -> impl Fn(usize, &mut [f32]) + '_ {
        move |r: usize, z: &mut [f32]| {
            z[xo..xo + l.w.cols].copy_from_slice(l.w.row(r));
            z[ho..ho + H].copy_from_slice(l.r.row(r));
            z[one] = l.b[r];
        }
    }
    layer(448, 512, &lstm(&w.l1, 0, 272, 400));
    layer(320, 512, &lstm(&w.l2, 0, 128, 256));
    layer(192, 288, &|r, z| {
        if r < NB {
            z[..H].copy_from_slice(w.d1.row(r));
            z[H] = w.d1b[r];
        }
    });
    // conv1 . irDFT: enc[o] = sum_t C1[o,t] sum_k ck (mRe_k cos - mIm_k sin)(2 pi k t / 512)
    let (cs, sn): (Vec<f64>, Vec<f64>) = (0..512)
        .map(|q| (2.0 * PI * q as f64 / 512.0).sin_cos())
        .map(|(s, c)| (c, s))
        .unzip();
    layer(576, 256, &|o, z| {
        let c1 = w.c1.row(o);
        for k in 0..NB {
            let (mut a, mut b) = (0.0f64, 0.0f64);
            for (t, cv) in c1.iter().enumerate() {
                let q = (k * t) % 512;
                a += *cv as f64 * cs[q];
                b += *cv as f64 * sn[q];
            }
            z[k] = (ck(k) * a) as f32;
            z[272 + k] = if k == 0 || k == 256 {
                0.0
            } else {
                (-ck(k) * b) as f32
            };
        }
    });
    layer(448, 512, &|r, z| {
        let wr = w.l3.w.row(r);
        let mut bias = w.l3.b[r];
        for j in 0..256 {
            z[j] = wr[j] * w.gamma[j];
            bias += wr[j] * w.beta[j];
        }
        z[256..384].copy_from_slice(w.l3.r.row(r));
        z[384] = bias;
    });
    layer(320, 512, &lstm(&w.l4, 0, 128, 256));
    layer(192, 256, &|r, z| {
        z[..H].copy_from_slice(w.d2.row(r));
        z[H] = w.d2b[r];
    });
    layer(256, 512, &|r, z| z.copy_from_slice(w.c2.row(r)));
    assert_eq!(out.len(), n_weights());
    out
}

/// Tool locations: `G14D_AIE` (default: the user-local mlir-aie + llvm-aie wheels, unpacked; only their native
/// binaries and headers are used: `mlir_aie/bin/aiecc`, `mlir_aie/include`, `llvm-aie/bin/clang++`).
fn aie_root() -> PathBuf {
    std::env::var_os("G14D_AIE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap())
                .join(".local/share/g14d/iron/venv/lib/python3.14/site-packages")
        })
}

fn run(cmd: &mut Command) -> Result<(), String> {
    let o = cmd.output().map_err(|e| format!("{cmd:?}: {e}"))?;
    if !o.status.success() {
        let txt = String::from_utf8_lossy(&o.stderr).replace('\r', "\n");
        let tail: Vec<_> = txt
            .lines()
            .filter(|l| l.contains("error") || l.contains("aiecc:"))
            .take(20)
            .collect();
        return Err(format!(
            "{:?} failed:\n{}",
            cmd.get_program(),
            tail.join("\n")
        ));
    }
    Ok(())
}

/// Build `out/dtln.xclbin`, `out/dtln_insts.bin` and `out/dtln_w.bf16` from the ONNX models. No Python.
pub fn build(models: &Path, out: &Path) -> Result<(), String> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("aie");
    let root = aie_root();
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let w = Weights::load(models)?;
    let blob: Vec<u8> = pack(&w)
        .iter()
        .flat_map(|v| bf16(*v).to_le_bytes())
        .collect();
    std::fs::write(out.join("dtln_w.bf16"), &blob).map_err(|e| e.to_string())?;
    let work = out.join("dtln.prj");
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    run(Command::new(root.join("llvm-aie/bin/clang++"))
        .arg("-c")
        .arg(src.join("dtln.cc"))
        .arg("-o")
        .arg(work.join("dtln.o"))
        .arg(format!("-I{}", root.join("mlir_aie/include").display()))
        .args([
            "-std=c++20",
            "-O2",
            "-DNDEBUG",
            "-D__AIE_API_AIE_ADF_HPP__",
            "--target=aie2p-none-unknown-elf",
        ])
        .args([
            "-ffunction-sections",
            "-fdata-sections",
            "-fstack-size-section",
            "-Wno-attributes",
        ]))?;
    let nch = n_weights() / CH;
    let mlir = std::fs::read_to_string(src.join("dtln.mlir"))
        .map_err(|e| e.to_string())?
        .replace("@NCH@", &nch.to_string())
        .replace("@NW@", &n_weights().to_string());
    std::fs::write(work.join("dtln.mlir"), mlir).map_err(|e| e.to_string())?;
    run(Command::new(root.join("mlir_aie/bin/aiecc"))
        .current_dir(&work)
        .arg(format!("--peano={}", root.join("llvm-aie").display()))
        .args([
            "--get-xclbin",
            "--get-npu-insts",
            "--xclbin-kernel-name=MLIR_AIE",
        ])
        .arg(format!(
            "--xclbin-name={}",
            out.join("dtln.xclbin").display()
        ))
        .arg(format!(
            "--npu-insts-name={}",
            out.join("dtln_insts.bin").display()
        ))
        .arg("dtln.mlir"))?;
    println!(
        "built {}: {} weights ({} KiB bf16) in {nch} chunks of {CH}",
        out.display(),
        n_weights(),
        blob.len() / 1024
    );
    Ok(())
}

/// The whole DTLN hop on the NPU: one dispatch per 128-sample hop. FFT (for |X|, Re, Im) and the overlap-add
/// stay on the CPU; the 8 state vectors travel with each call so `reset` is host-side.
pub struct Npu {
    // Drop order matters: the run and buffers go before the device.
    run: xrt::Run,
    _instr: xrt::Bo,
    bin: xrt::Bo,
    _bw: xrt::Bo,
    bout: xrt::Bo,
    _dev: Dev,
    st: Vec<f32>,
    ola: Ola,
    pub last_exec_us: f64,
}

impl Npu {
    pub fn open(dir: &Path) -> Result<Npu, String> {
        let dev = Dev::open_xclbin(&dir.join("dtln.xclbin"), "MLIR_AIE")?;
        let words = std::fs::read(dir.join("dtln_insts.bin")).map_err(|e| e.to_string())?;
        let mut instr = dev.bo_group(words.len(), 1, true)?;
        instr.as_mut_slice().copy_from_slice(&words);
        instr.sync_to_device()?;
        let wts = std::fs::read(dir.join("dtln_w.bf16")).map_err(|e| e.to_string())?;
        if wts.len() != 2 * n_weights() {
            return Err("dtln_w.bf16 does not match this build; rerun build-dtln".into());
        }
        let bin = dev.bo_group(4 * NIN, 3, false)?;
        let mut bw = dev.bo_group(wts.len(), 4, false)?;
        bw.as_mut_slice().copy_from_slice(&wts);
        bw.sync_to_device()?;
        let bout = dev.bo_group(4 * NOUT, 5, false)?;
        let run = dev.run()?;
        run.set_u32(0, 3)?;
        run.set_bo(1, &instr)?;
        run.set_u32(2, (words.len() / 4) as u32)?;
        run.set_bo(3, &bin)?;
        run.set_bo(4, &bw)?;
        run.set_bo(5, &bout)?;
        Ok(Npu {
            run,
            _instr: instr,
            bin,
            _bw: bw,
            bout,
            _dev: dev,
            st: vec![0.0; 8 * H],
            ola: Ola::new(),
            last_exec_us: 0.0,
        })
    }
    pub fn reset(&mut self) {
        self.st.fill(0.0);
        self.ola = Ola::new();
    }
    /// `re`/`im` are the 257-bin DFT of the current 512-sample buffer (after `push`).
    fn exec(&mut self, re: &[f64], im: &[f64], frame: &mut [f32]) -> Result<(), String> {
        let mut io = [0f32; NIN];
        for k in 0..NB {
            io[k] = re[k].hypot(im[k]) as f32;
            io[272 + k] = re[k] as f32;
            io[544 + k] = im[k] as f32;
        }
        io[816..].copy_from_slice(&self.st);
        for (d, v) in self.bin.as_mut_slice().chunks_exact_mut(4).zip(io) {
            d.copy_from_slice(&v.to_le_bytes());
        }
        self.bin.sync_to_device()?;
        let t = std::time::Instant::now();
        let s = self.run.exec(1000)?; // XRT's wait blocks (measured: ~60 µs CPU per hop in total)
        self.last_exec_us = t.elapsed().as_secs_f64() * 1e6;
        if s != COMPLETED {
            return Err(format!("NPU DTLN run state {s}"));
        }
        self.bout.sync_from_device()?;
        let o: Vec<f32> = self
            .bout
            .as_mut_slice()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        frame.copy_from_slice(&o[..512]);
        self.st.copy_from_slice(&o[512..]);
        Ok(())
    }
    pub fn hop(&mut self, inp: &[f32], out: &mut [f32]) -> Result<(), String> {
        self.ola.push(inp);
        let (mut re, mut im) = (vec![0f64; 512], vec![0f64; 512]);
        rdft(&self.ola.buf, &mut re, &mut im);
        let mut frame = [0f32; 512];
        self.exec(&re, &im, &mut frame)?;
        self.ola.pop(&frame, out);
        Ok(())
    }
}

/// CPU emulation of `aie/dtln.cc` on the packed weights: the same bf16 rounding of weights and of every input
/// vector z, exact f32 math elsewhere (exact tanh). Separates bf16 effects from the NPU's activation functions.
pub struct Emu {
    w: Vec<f32>,
    st: Vec<f32>,
    ola: Ola,
    pub round_z: bool,
}
impl Emu {
    pub fn new(w: &Weights) -> Emu {
        let w = pack(w)
            .iter()
            .map(|v| f32::from_bits((bf16(*v) as u32) << 16))
            .collect();
        Emu {
            w,
            st: vec![0.0; 8 * H],
            ola: Ola::new(),
            round_z: true,
        }
    }
    pub fn hop(&mut self, inp: &[f32], out: &mut [f32]) {
        self.ola.push(inp);
        let (mut re, mut im) = (vec![0f64; 512], vec![0f64; 512]);
        rdft(&self.ola.buf, &mut re, &mut im);
        let mut xin = [0f32; 816];
        for k in 0..NB {
            xin[k] = re[k].hypot(im[k]) as f32;
            xin[272 + k] = re[k] as f32;
            xin[544 + k] = im[k] as f32;
        }
        let rz = self.round_z;
        let q = |v: f32| {
            if rz {
                f32::from_bits((bf16(v) as u32) << 16)
            } else {
                v
            }
        };
        let st = &mut self.st;
        let mut off = 0;
        let mut enc = [0f32; 256];
        let mut ln = [0f32; 256];
        let mut frame = [0f32; 512];
        let mut z = [0f32; 576];
        for (l, &(k, m)) in LAYERS.iter().enumerate() {
            let put = |z: &mut [f32], at: usize, src: &[f32]| {
                for (i, v) in src.iter().enumerate() {
                    z[at + i] = q(*v);
                }
            };
            match l {
                0 => {
                    z.fill(0.0);
                    put(&mut z, 0, &xin[..NB]);
                    put(&mut z, 272, &st[0..128]);
                    z[400] = 1.0;
                }
                1 => {
                    z.fill(0.0);
                    put(&mut z, 0, &st[0..128]);
                    put(&mut z, 128, &st[256..384]);
                    z[256] = 1.0;
                }
                2 => {
                    z.fill(0.0);
                    put(&mut z, 0, &st[256..384]);
                    z[128] = 1.0;
                }
                4 => {
                    z.fill(0.0);
                    put(&mut z, 0, &ln);
                    put(&mut z, 256, &st[512..640]);
                    z[384] = 1.0;
                }
                5 => {
                    z.fill(0.0);
                    put(&mut z, 0, &st[512..640]);
                    put(&mut z, 128, &st[768..896]);
                    z[256] = 1.0;
                }
                6 => {
                    z.fill(0.0);
                    put(&mut z, 0, &st[768..896]);
                    z[128] = 1.0;
                }
                _ => {}
            }
            let mut g = vec![0f32; m];
            for (r, gv) in g.iter_mut().enumerate() {
                *gv = self.w[off + r * k..off + (r + 1) * k]
                    .iter()
                    .zip(&z[..k])
                    .map(|(a, b)| a * b)
                    .sum();
            }
            off += k * m;
            let cell = |st: &mut [f32], hi: usize, g: &[f32]| {
                for j in 0..H {
                    let (i, f, gg, o) = (
                        sig(g[j]),
                        sig(g[H + j]),
                        g[2 * H + j].tanh(),
                        sig(g[3 * H + j]),
                    );
                    st[hi + H + j] = f * st[hi + H + j] + i * gg;
                    st[hi + j] = o * st[hi + H + j].tanh();
                }
            };
            match l {
                0 => cell(st, 0, &g),
                1 => cell(st, 256, &g),
                2 => {
                    z.fill(0.0);
                    for j in 0..NB {
                        let mk = sig(g[j]);
                        z[j] = q(mk * xin[272 + j]);
                        z[272 + j] = q(mk * xin[544 + j]);
                    }
                }
                3 => {
                    enc.copy_from_slice(&g[..256]);
                    let mean = enc.iter().sum::<f32>() / 256.0;
                    let var =
                        enc.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 256.0 + 1e-7;
                    for j in 0..256 {
                        ln[j] = (enc[j] - mean) / var.sqrt();
                    }
                }
                4 => cell(st, 512, &g),
                5 => cell(st, 768, &g),
                6 => {
                    z.fill(0.0);
                    for j in 0..256 {
                        z[j] = q(sig(g[j]) * enc[j]);
                    }
                }
                _ => frame.copy_from_slice(&g),
            }
        }
        self.ola.pop(&frame, out);
    }
}
