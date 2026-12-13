//! NPU (AIE2P, mlir-aie) side of the int8 face networks (SFace, YuNet): activation layout, parameter blobs, and the
//! MLIR of a whole network as one full ELF — one `aie.device` per layer, chained by an entry sequence
//! (`aiex.configure` + `aiex.run`), so a single dispatch runs every layer. Every stage sees the same four buffers
//! `(in, params, out, scratch)`; a layer reads and writes tensors at offsets in them. The MLIR is compiled by the native `aiecc` and the kernels by Peano clang++:
//! no Python anywhere.
//!
//! Activation layout in DDR and on the cores: [H][C/8][WP][8] int8, WP = W rounded up to 8. Columns ≥ W hold
//! unspecified values; the depthwise kernel never reads them. Layer 0 (3×3, one input channel) runs as a pointwise
//! conv over an im2col input with 16 channels (9 taps + 7 zero).

use crate::quant::{QConv, QSFace};
use crate::qyunet::{NOp, QYuNet};
use g14d_npu::mlir::{Chain, bd, contiguous, memref};
use g14d_npu::toolchain::Toolchain;
use std::fmt::Write;
use std::path::{Path, PathBuf};

/// Bytes of core data memory a layer's buffers may use (of 64 KiB; the rest is stack and kernel statics).
const CORE_BUDGET: usize = 52 * 1024;
const IM2COL_C: usize = 16;

pub fn wp(w: usize) -> usize {
    w.div_ceil(8) * 8
}

#[derive(Debug, Clone)]
pub enum Kind {
    /// 1×1 conv; OC in blocks of `ob`.
    Pw { ic: usize, oc: usize, ob: usize },
    /// 3×3 depthwise, pad 1; channels in blocks of `cb`.
    Dw { c: usize, cb: usize, stride: usize },
    /// 2×2 max-pool, stride 2.
    MaxPool { c: usize, cb: usize },
    /// y = sat8((up2(low)·ma + high·mb + 2^(S−1)) >> S); `h`, `w` are the high-resolution sizes. src[0] = low.
    UpAdd {
        c: usize,
        cb: usize,
        ma: i16,
        mb: i16,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Buf {
    In,
    Out,
    Scr,
}

/// Where a tensor lives: buffer and byte offset.
#[derive(Debug, Clone, Copy)]
pub struct Loc {
    pub buf: Buf,
    pub off: usize,
}

#[derive(Debug, Clone)]
pub struct Layer {
    pub kind: Kind,
    pub h: usize,
    pub w: usize,
    pub shift: i32,
    pub prm_off: usize,
    pub prm_len: usize,
    /// Inputs (UpAdd: [low, high]) and output.
    pub src: Vec<Loc>,
    pub dst: Loc,
}

impl Layer {
    pub fn ho(&self) -> usize {
        match self.kind {
            Kind::Pw { .. } => self.h,
            Kind::Dw { stride, .. } => (self.h - 1) / stride + 1,
            Kind::MaxPool { .. } => self.h / 2,
            Kind::UpAdd { .. } => self.h,
        }
    }
    pub fn wo(&self) -> usize {
        match self.kind {
            Kind::Pw { .. } => self.w,
            Kind::Dw { stride, .. } => (self.w - 1) / stride + 1,
            Kind::MaxPool { .. } => self.w / 2,
            Kind::UpAdd { .. } => self.w,
        }
    }
    pub fn cin(&self) -> usize {
        match self.kind {
            Kind::Pw { ic, .. } => ic,
            Kind::Dw { c, .. } | Kind::MaxPool { c, .. } | Kind::UpAdd { c, .. } => c,
        }
    }
    pub fn cout(&self) -> usize {
        match self.kind {
            Kind::Pw { oc, .. } => oc,
            Kind::Dw { c, .. } | Kind::MaxPool { c, .. } | Kind::UpAdd { c, .. } => c,
        }
    }
    pub fn in_bytes(&self) -> usize {
        self.h * self.cin() * wp(self.w)
    }
    pub fn out_bytes(&self) -> usize {
        self.ho() * self.cout() * wp(self.wo())
    }
    pub fn blocks(&self) -> usize {
        match self.kind {
            Kind::Pw { oc, ob, .. } => oc / ob,
            Kind::Dw { c, cb, .. } | Kind::MaxPool { c, cb } | Kind::UpAdd { c, cb, .. } => c / cb,
        }
    }
    fn block_prm(&self) -> usize {
        match self.kind {
            Kind::Pw { ic, ob, .. } => ic * ob + ob / 8 * 512,
            Kind::Dw { cb, .. } => cb * 36 + cb / 8 * 256,
            Kind::MaxPool { .. } | Kind::UpAdd { .. } => 0,
        }
    }
    pub fn symbol(&self, i: usize) -> String {
        match self.kind {
            Kind::Pw { .. } => format!("g14d_pw_l{i}"),
            Kind::Dw { .. } => format!("g14d_dw_l{i}"),
            Kind::MaxPool { .. } => format!("g14d_mp_l{i}"),
            Kind::UpAdd { .. } => format!("g14d_ua_l{i}"),
        }
    }
    /// (source file, -D defines) to compile this layer's kernel.
    pub fn kernel(&self, i: usize) -> (&'static str, String) {
        let sym = self.symbol(i);
        match self.kind {
            Kind::Pw { ic, ob, .. } => (
                "pw_i8_prelu.cc",
                format!(
                    "-DPW_SYMBOL={sym} -DPW_WP={} -DPW_IC={ic} -DPW_OB={ob}",
                    wp(self.w)
                ),
            ),
            Kind::Dw { cb, stride, .. } => (
                "dw3x3_i8_prelu.cc",
                format!(
                    "-DDW_SYMBOL={sym} -DDW_W={} -DDW_WP={} -DDW_WPO={} -DDW_CB={cb} -DDW_S={stride}",
                    self.w,
                    wp(self.w),
                    wp(self.wo())
                ),
            ),
            Kind::MaxPool { cb, .. } => (
                "maxpool2_i8.cc",
                format!(
                    "-DMP_SYMBOL={sym} -DMP_WPI={} -DMP_WPO={} -DMP_CB={cb}",
                    wp(self.w),
                    wp(self.wo())
                ),
            ),
            Kind::UpAdd { cb, .. } => (
                "upadd_i8.cc",
                format!(
                    "-DUA_SYMBOL={sym} -DUA_WPL={} -DUA_WP={} -DUA_CB={cb}",
                    wp(self.w / 2),
                    wp(self.w)
                ),
            ),
        }
    }
}

fn largest_block(total: usize, fits: impl Fn(usize) -> bool) -> Result<usize, String> {
    (1..=total / 8)
        .rev()
        .map(|k| k * 8)
        .find(|b| total % b == 0 && fits(*b))
        .ok_or_else(|| format!("no block of {total} fits"))
}

/// Layer 0 as a pointwise conv over the im2col input.
fn conv0_as_pw(q: &QConv) -> QConv {
    let mut p = q.clone();
    let oc = q.conv.cout;
    let mut w = vec![0i8; oc * IM2COL_C];
    for o in 0..oc {
        w[o * IM2COL_C..o * IM2COL_C + 9].copy_from_slice(&q.w[o * 9..o * 9 + 9]);
    }
    p.w = w;
    p.conv.cin = IM2COL_C;
    p.conv.k = 1;
    p.conv.pad = 0;
    p
}

pub struct Plan {
    pub layers: Vec<Layer>,
    pub params: Vec<u8>,
    pub in_bytes: usize,
    pub out_bytes: usize,
    pub scratch_bytes: usize,
}

pub fn plan(q: &QSFace, first: usize, n_layers: usize) -> Result<Plan, String> {
    let mut layers = Vec::new();
    let mut params = Vec::new();
    for (i, ql) in q.layers.iter().enumerate().take(n_layers).skip(first) {
        let c = &ql.conv;
        let (h, w) = (c.hw_in, c.hw_in);
        let ql = if i == 0 { conv0_as_pw(ql) } else { ql.clone() };
        let i = i - first;
        let c = &ql.conv;
        let kind = if c.k == 1 {
            let (ic, oc) = (c.cin, c.cout);
            let ob = largest_block(oc, |ob| {
                2 * ic * wp(w) + ic * ob + ob * 64 + 2 * ob * wp(w) <= CORE_BUDGET && oc / ob <= 64
            })?;
            Kind::Pw { ic, oc, ob }
        } else if c.k == 3 && c.is_depthwise() && c.pad == 1 {
            let wo = (w - 1) / c.stride + 1;
            let cb = largest_block(c.cin, |cb| {
                3 * cb * wp(w) + cb * 68 + 2 * cb * wp(wo) + 1024 <= CORE_BUDGET && c.cin / cb <= 64
            })?;
            Kind::Dw {
                c: c.cin,
                cb,
                stride: c.stride,
            }
        } else {
            return Err(format!(
                "layer {i}: unsupported conv k{} g{}",
                c.k, c.groups
            ));
        };
        let mut l = Layer {
            kind,
            h,
            w,
            shift: ql.shift,
            prm_off: params.len(),
            prm_len: 0,
            src: vec![],
            dst: Loc {
                buf: Buf::Out,
                off: 0,
            },
        };
        layer_params(&l, &ql.w, &ql.b, &ql.mp, &ql.mn, &mut params);
        l.prm_len = params.len() - l.prm_off;
        while params.len() % 64 != 0 {
            params.push(0);
        }
        layers.push(l);
    }
    let in_bytes = layers[0].in_bytes();
    let out_bytes = layers.last().unwrap().out_bytes();
    // ping-pong between two halves of the scratch buffer
    let half = layers[..layers.len() - 1]
        .iter()
        .map(|l| l.out_bytes())
        .max()
        .unwrap_or(64)
        .div_ceil(64)
        * 64;
    let n = layers.len();
    for (i, l) in layers.iter_mut().enumerate() {
        let at = |k: usize| Loc {
            buf: Buf::Scr,
            off: (k % 2) * half,
        };
        l.src = vec![if i == 0 {
            Loc {
                buf: Buf::In,
                off: 0,
            }
        } else {
            at(i - 1)
        }];
        l.dst = if i == n - 1 {
            Loc {
                buf: Buf::Out,
                off: 0,
            }
        } else {
            at(i)
        };
    }
    Ok(Plan {
        layers,
        params,
        in_bytes,
        out_bytes,
        scratch_bytes: 2 * half,
    })
}

struct Q<'a> {
    w: &'a [i8],
    b: &'a [i32],
    mp: &'a [i16],
    mn: &'a [i16],
}

fn layer_params(l: &Layer, w: &[i8], b: &[i32], mp: &[i16], mn: &[i16], out: &mut Vec<u8>) {
    let q = Q { w, b, mp, mn };
    match l.kind {
        Kind::Pw { ic, oc, ob } => {
            for b in 0..oc / ob {
                for og in 0..ob / 8 {
                    for ig in 0..ic / 8 {
                        for i in 0..8 {
                            for o in 0..8 {
                                out.push(q.w[(b * ob + og * 8 + o) * ic + ig * 8 + i] as u8);
                            }
                        }
                    }
                }
                // per group of 8 channels: bias i32[64], mp i16[64], mn i16[64], the 8 values repeated 8 times
                for og in 0..ob / 8 {
                    let ch = |k: usize| b * ob + og * 8 + k % 8;
                    for k in 0..64 {
                        out.extend_from_slice(&q.b[ch(k)].to_le_bytes());
                    }
                    for k in 0..64 {
                        out.extend_from_slice(&q.mp[ch(k)].to_le_bytes());
                    }
                    for k in 0..64 {
                        out.extend_from_slice(&q.mn[ch(k)].to_le_bytes());
                    }
                }
            }
        }
        Kind::Dw { c, cb, .. } => {
            for b in 0..c / cb {
                for g in 0..cb / 8 {
                    for t in 0..9 {
                        for _copy in 0..4 {
                            for ch in 0..8 {
                                out.push(q.w[(b * cb + g * 8 + ch) * 9 + t] as u8);
                            }
                        }
                    }
                }
                // per group of 8 channels: bias i32[32], mp i16[32], mn i16[32], the 8 values repeated 4 times
                for g in 0..cb / 8 {
                    let ch = |k: usize| b * cb + g * 8 + k % 8;
                    for k in 0..32 {
                        out.extend_from_slice(&q.b[ch(k)].to_le_bytes());
                    }
                    for k in 0..32 {
                        out.extend_from_slice(&q.mp[ch(k)].to_le_bytes());
                    }
                    for k in 0..32 {
                        out.extend_from_slice(&q.mn[ch(k)].to_le_bytes());
                    }
                }
            }
        }
        Kind::MaxPool { .. } | Kind::UpAdd { .. } => {}
    }
}

/// Host-side input: a 112×112 grey image → im2col int8 [112][2][112][8] (tap t = ky·3 + kx in channel t, 0 pad).
pub fn im2col(grey: &[u8]) -> Vec<i8> {
    let n = crate::sface::INPUT;
    let x = QSFace::input(grey);
    let mut out = vec![0i8; n * IM2COL_C * n];
    for y in 0..n {
        for xx in 0..n {
            for t in 0..9 {
                let (iy, ix) = (
                    y as isize + (t / 3) as isize - 1,
                    xx as isize + (t % 3) as isize - 1,
                );
                if iy < 0 || ix < 0 || iy >= n as isize || ix >= n as isize {
                    continue;
                }
                out[((y * 2 + t / 8) * n + xx) * 8 + t % 8] = x[iy as usize * n + ix as usize];
            }
        }
    }
    out
}

/// CHW → [H][C/8][WP][8], padding columns zero.
pub fn to_layout(x: &[i8], c: usize, h: usize, w: usize) -> Vec<i8> {
    let p = wp(w);
    let mut y = vec![0i8; h * c * p];
    for ch in 0..c {
        for r in 0..h {
            for col in 0..w {
                y[((r * (c / 8) + ch / 8) * p + col) * 8 + ch % 8] = x[(ch * h + r) * w + col];
            }
        }
    }
    y
}

/// [H][C/8][WP][8] → CHW (real columns only).
pub fn from_layout(y: &[i8], c: usize, h: usize, w: usize) -> Vec<i8> {
    let p = wp(w);
    let mut x = vec![0i8; c * h * w];
    for ch in 0..c {
        for r in 0..h {
            for col in 0..w {
                x[(ch * h + r) * w + col] = y[((r * (c / 8) + ch / 8) * p + col) * 8 + ch % 8];
            }
        }
    }
    x
}

/// Byte sizes of the four buffers every stage sees.
#[derive(Debug, Clone, Copy)]
pub struct Sizes {
    pub input: usize,
    pub params: usize,
    pub out: usize,
    pub scratch: usize,
}

impl Sizes {
    fn arg(&self, b: Buf) -> (&'static str, usize) {
        match b {
            Buf::In => ("%in", self.input),
            Buf::Out => ("%out", self.out),
            Buf::Scr => ("%scr", self.scratch),
        }
    }
}

type Dims = ([usize; 4], [usize; 4]);

/// `rows` rows of `c` channels (layout [rows][C/8][wp][8]), moved in `nb` blocks of `cb` channels.
fn blocked(nb: usize, rows: usize, c: usize, cb: usize, wp: usize) -> Dims {
    if nb == 1 {
        contiguous(rows * c * wp, 1)
    } else {
        ([nb, rows, cb / 8, wp * 8], [cb * wp, c * wp, wp * 8, 1])
    }
}

/// One layer: (tiles, FIFOs, kernel declaration and core, for inside an `aie.device`; its runtime-sequence ops).
/// `col`: column constraint for its tiles (several layers in one device), or None (placer's choice).
fn layer_parts(i: usize, l: &Layer, sz: &Sizes, col: Option<usize>) -> (String, String) {
    let sym = l.symbol(i);
    let (wpi, wpo) = (wp(l.w), wp(l.wo()));
    let nb = l.blocks();
    let blk = l.block_prm();
    let mut s = String::new();
    let c = col.map(|c| c.to_string()).unwrap_or("?".into());
    let _ = writeln!(s, "    %core{i} = aie.logical_tile<CoreTile>({c}, ?)");
    for t in ["i", "p", "o"] {
        let _ = writeln!(
            s,
            "    %shim_{t}{i} = aie.logical_tile<ShimNOCTile>({c}, ?)"
        );
    }
    // act: main input rows; side: params (conv) or the low-resolution input (UpAdd)
    let (a_el, o_el, a_depth) = match l.kind {
        Kind::Pw { ic, ob, .. } => (ic * wpi, ob * wpo, 2),
        Kind::Dw { cb, .. } => (cb * wpi, cb * wpo, 3),
        Kind::MaxPool { cb, .. } => (cb * wpi, cb * wpo, 4),
        Kind::UpAdd { cb, .. } => (cb * wpi, cb * wpo, 2),
    };
    let side = match l.kind {
        Kind::Pw { .. } | Kind::Dw { .. } => Some((format!("prm{i}"), blk, 1)),
        Kind::UpAdd { cb, .. } => Some((format!("low{i}"), cb * wp(l.w / 2), 2)),
        Kind::MaxPool { .. } => None,
    };
    let _ = writeln!(
        s,
        "    aie.objectfifo @act{i}(%shim_i{i}, {{%core{i}}}, {a_depth} : i32) : !aie.objectfifo<memref<{a_el}xi8>>"
    );
    if let Some((name, n, depth)) = &side {
        let _ = writeln!(
            s,
            "    aie.objectfifo @{name}(%shim_p{i}, {{%core{i}}}, {depth} : i32) : !aie.objectfifo<memref<{n}xi8>>"
        );
    }
    let _ = writeln!(
        s,
        "    aie.objectfifo @out{i}(%core{i}, {{%shim_o{i}}}, 2 : i32) : !aie.objectfifo<memref<{o_el}xi8>>"
    );
    let a_t = format!("memref<{a_el}xi8>");
    let o_t = format!("memref<{o_el}xi8>");
    let p_t = side
        .as_ref()
        .map(|(_, n, _)| format!("memref<{n}xi8>"))
        .unwrap_or_default();
    let sig = match l.kind {
        Kind::Pw { .. } => format!("{a_t}, {p_t}, {o_t}, i32"),
        Kind::Dw { .. } => format!("{a_t}, {a_t}, {a_t}, {p_t}, {o_t}, i32, i32"),
        Kind::MaxPool { .. } => format!("{a_t}, {a_t}, {o_t}"),
        Kind::UpAdd { .. } => format!("{p_t}, {a_t}, {o_t}, i32, i32, i32"),
    };
    let _ = writeln!(
        s,
        "    func.func private @{sym}({sig}) attributes {{link_with = \"{sym}.o\"}}"
    );
    let _ = write!(s, "    %cp{i} = aie.core(%core{i}) {{\n");
    s += "      %c0 = arith.constant 0 : index\n      %c1 = arith.constant 1 : index\n";
    let _ = writeln!(
        s,
        "      %nb = arith.constant {nb} : index\n      %sh = arith.constant {} : i32",
        l.shift
    );
    s += "      scf.while : () -> () {\n        %true = arith.constant true\n        scf.condition(%true)\n      } do {\n";
    s += "        scf.for %b = %c0 to %nb step %c1 {\n";
    if matches!(l.kind, Kind::Pw { .. } | Kind::Dw { .. }) {
        let _ = writeln!(
            s,
            "          %p = aie.objectfifo.acquire @prm{i}(Consume, 1) : {p_t}"
        );
    }
    match l.kind {
        Kind::Pw { .. } => {
            let _ = writeln!(s, "          %h = arith.constant {} : index", l.h);
            s += "          scf.for %r = %c0 to %h step %c1 {\n";
            let _ = writeln!(
                s,
                "            %a = aie.objectfifo.acquire @act{i}(Consume, 1) : {a_t}"
            );
            let _ = writeln!(
                s,
                "            %o = aie.objectfifo.acquire @out{i}(Produce, 1) : {o_t}"
            );
            let _ = writeln!(
                s,
                "            func.call @{sym}(%a, %p, %o, %sh) : ({sig}) -> ()"
            );
            let _ = writeln!(
                s,
                "            aie.objectfifo.release @act{i}(Consume, 1)\n            aie.objectfifo.release @out{i}(Produce, 1)"
            );
            s += "          }\n";
        }
        Kind::MaxPool { .. } => {
            let _ = writeln!(s, "          %h = arith.constant {} : index", l.ho());
            s += "          scf.for %r = %c0 to %h step %c1 {\n";
            let _ = writeln!(
                s,
                "            %x0, %x1 = aie.objectfifo.acquire @act{i}(Consume, 2) : {a_t}, {a_t}"
            );
            let _ = writeln!(
                s,
                "            %o = aie.objectfifo.acquire @out{i}(Produce, 1) : {o_t}"
            );
            let _ = writeln!(
                s,
                "            func.call @{sym}(%x0, %x1, %o) : ({sig}) -> ()"
            );
            let _ = writeln!(
                s,
                "            aie.objectfifo.release @act{i}(Consume, 2)\n            aie.objectfifo.release @out{i}(Produce, 1)"
            );
            s += "          }\n";
        }
        Kind::UpAdd { ma, mb, .. } => {
            let _ = writeln!(s, "          %h = arith.constant {} : index", l.h / 2);
            let _ = writeln!(
                s,
                "          %ma = arith.constant {ma} : i32\n          %mb = arith.constant {mb} : i32"
            );
            s += "          scf.for %r = %c0 to %h step %c1 {\n";
            let _ = writeln!(
                s,
                "            %lo = aie.objectfifo.acquire @low{i}(Consume, 1) : {p_t}"
            );
            for k in 0..2 {
                let _ = writeln!(
                    s,
                    "            %a{k} = aie.objectfifo.acquire @act{i}(Consume, 1) : {a_t}"
                );
                let _ = writeln!(
                    s,
                    "            %o{k} = aie.objectfifo.acquire @out{i}(Produce, 1) : {o_t}"
                );
                let _ = writeln!(
                    s,
                    "            func.call @{sym}(%lo, %a{k}, %o{k}, %ma, %mb, %sh) : ({sig}) -> ()"
                );
                let _ = writeln!(
                    s,
                    "            aie.objectfifo.release @act{i}(Consume, 1)\n            aie.objectfifo.release @out{i}(Produce, 1)"
                );
            }
            let _ = writeln!(s, "            aie.objectfifo.release @low{i}(Consume, 1)");
            s += "          }\n";
        }
        Kind::Dw { stride, .. } => {
            let (h, ho) = (l.h, l.ho());
            let call = |s: &mut String,
                        rows: &str,
                        n: usize,
                        top: &str,
                        mid: &str,
                        bot: &str,
                        flags: u32| {
                let _ = writeln!(
                    s,
                    "{rows} = aie.objectfifo.acquire @act{i}(Consume, {n}) : {}",
                    vec![a_t.as_str(); n].join(", ")
                );
                let _ = writeln!(
                    s,
                    "            %o = aie.objectfifo.acquire @out{i}(Produce, 1) : {o_t}"
                );
                let _ = writeln!(s, "            %f = arith.constant {flags} : i32");
                let _ = writeln!(
                    s,
                    "            func.call @{sym}({top}, {mid}, {bot}, %p, %o, %sh, %f) : ({sig}) -> ()"
                );
                let _ = writeln!(s, "            aie.objectfifo.release @out{i}(Produce, 1)");
            };
            // first output row: rows 0, 1 (top is padding)
            s += "          scf.execute_region {\n";
            call(&mut s, "            %x0, %x1", 2, "%x0", "%x0", "%x1", 1);
            if stride == 2 {
                let _ = writeln!(s, "            aie.objectfifo.release @act{i}(Consume, 1)");
            }
            s += "            scf.yield\n          }\n";
            // middle rows
            let last_full = if stride == 1 { ho - 1 } else { ho };
            if last_full > 1 {
                let _ = writeln!(
                    s,
                    "          %rows = arith.constant {} : index",
                    last_full - 1
                );
                s += "          scf.for %r = %c0 to %rows step %c1 {\n";
                call(
                    &mut s,
                    "            %y0, %y1, %y2",
                    3,
                    "%y0",
                    "%y1",
                    "%y2",
                    0,
                );
                let _ = writeln!(
                    s,
                    "            aie.objectfifo.release @act{i}(Consume, {stride})"
                );
                s += "          }\n";
            }
            if stride == 1 {
                // last output row: rows h-2, h-1 (bottom is padding)
                s += "          scf.execute_region {\n";
                call(&mut s, "            %z0, %z1", 2, "%z0", "%z1", "%z1", 2);
                let _ = writeln!(
                    s,
                    "            aie.objectfifo.release @act{i}(Consume, 2)\n            scf.yield\n          }}"
                );
            } else {
                assert!(h % 2 == 0, "stride-2 rows assume an even height");
                let _ = writeln!(s, "          aie.objectfifo.release @act{i}(Consume, 1)");
            }
        }
    }
    if matches!(l.kind, Kind::Pw { .. } | Kind::Dw { .. }) {
        let _ = writeln!(s, "          aie.objectfifo.release @prm{i}(Consume, 1)");
    }
    s += "        }\n        scf.yield\n      }\n      aie.end\n    } ";
    s += &g14d_npu::mlir::core_attrs(&[("stack_size", 4096)]);
    s += "\n";
    let dev = s;
    let mut s = String::new();
    let (c, cout) = (l.cin(), l.cout());
    let (in_bd, out_bd): (Dims, Dims) = match l.kind {
        Kind::Pw { oc, ob, .. } => {
            let out = if nb == 1 {
                contiguous(l.out_bytes(), 1)
            } else {
                (
                    [nb, l.ho(), ob / 8, wpo * 8],
                    [ob * wpo, oc * wpo, wpo * 8, 1],
                )
            };
            (contiguous(l.in_bytes(), nb), out)
        }
        Kind::Dw { cb, .. } | Kind::MaxPool { cb, .. } | Kind::UpAdd { cb, .. } => (
            blocked(nb, l.h, c, cb, wpi),
            blocked(nb, l.ho(), cout, cb, wpo),
        ),
    };
    let attrs = |sz: &Dims, token: bool| {
        let mut a = Vec::new();
        if token {
            a.push("issue_token = true".to_string());
        }
        if sz.0[0] > 1 {
            a.push(format!("repeat_count = {} : i32", sz.0[0] - 1));
        }
        if a.is_empty() {
            String::new()
        } else {
            format!(" {{{}}}", a.join(", "))
        }
    };
    let main_src = *l.src.last().unwrap();
    let (arg, total) = sz.arg(main_src.buf);
    let _ = writeln!(
        s,
        "      %t{i}_1 = aiex.dma_configure_task_for @act{i} {{\n        {}\n        aie.end\n      }}{}\n      aiex.dma_start_task(%t{i}_1)",
        bd(arg, total, main_src.off, in_bd),
        attrs(&in_bd, false)
    );
    match l.kind {
        Kind::Pw { .. } | Kind::Dw { .. } => {
            let _ = writeln!(
                s,
                "      %t{i}_2 = aiex.dma_configure_task_for @prm{i} {{\n        {}\n        aie.end\n      }}\n      aiex.dma_start_task(%t{i}_2)",
                bd("%prm", sz.params, l.prm_off, contiguous(l.prm_len, 1))
            );
        }
        Kind::UpAdd { cb, .. } => {
            let low = l.src[0];
            let (arg, total) = sz.arg(low.buf);
            let d = blocked(nb, l.h / 2, c, cb, wp(l.w / 2));
            let _ = writeln!(
                s,
                "      %t{i}_2 = aiex.dma_configure_task_for @low{i} {{\n        {}\n        aie.end\n      }}{}\n      aiex.dma_start_task(%t{i}_2)",
                bd(arg, total, low.off, d),
                attrs(&d, false)
            );
        }
        Kind::MaxPool { .. } => {}
    }
    let (arg, total) = sz.arg(l.dst.buf);
    let _ = writeln!(
        s,
        "      %t{i}_3 = aiex.dma_configure_task_for @out{i} {{\n        {}\n        aie.end\n      }}{}\n      aiex.dma_start_task(%t{i}_3)",
        bd(arg, total, l.dst.off, out_bd),
        attrs(&out_bd, true)
    );
    let _ = writeln!(
        s,
        "      aiex.dma_await_task(%t{i}_3)\n      aiex.dma_free_task(%t{i}_1)"
    );
    if side.is_some() {
        let _ = writeln!(s, "      aiex.dma_free_task(%t{i}_2)");
    }
    let _ = writeln!(s, "      aiex.dma_free_task(%t{i}_3)");
    (dev, s)
}

/// A pw or dw layer split by output rows over `k` cores, one per column (`npu2_<k>col`): each core runs every block
/// on its rows, so DMA and compute both spread over `k` shims and cores. The params stream once, broadcast to all
/// cores. Other kinds, and layers with fewer rows than `k`, use fewer cores.
/// Open bug: stride-1 dw layers with several channel blocks (SFace L9, L13) hang with the real kernel (not with
/// `KERNEL_NOP`); all other SFace layers are bit-exact split over 4 columns. Research only (`G14D_NPU_SPLIT=k`).
fn layer_parts_split(i: usize, l: &Layer, sz: &Sizes, k: usize) -> (String, String) {
    let sym = l.symbol(i);
    let (wpi, wpo) = (wp(l.w), wp(l.wo()));
    let nb = l.blocks();
    let blk = l.block_prm();
    let (h, ho) = (l.h, l.ho());
    let k = k.min(ho);
    let parts: Vec<(usize, usize)> = (0..k).map(|j| (ho * j / k, ho * (j + 1) / k)).collect();
    let (c_in, c_out) = (l.cin(), l.cout());
    let (a_el, o_el, a_depth) = match l.kind {
        Kind::Pw { ic, ob, .. } => (ic * wpi, ob * wpo, 2),
        Kind::Dw { cb, .. } => (cb * wpi, cb * wpo, 3),
        _ => unreachable!(),
    };
    let a_t = format!("memref<{a_el}xi8>");
    let o_t = format!("memref<{o_el}xi8>");
    let p_t = format!("memref<{blk}xi8>");
    let sig = match l.kind {
        Kind::Pw { .. } => format!("{a_t}, {p_t}, {o_t}, i32"),
        _ => format!("{a_t}, {a_t}, {a_t}, {p_t}, {o_t}, i32, i32"),
    };
    let mut s = String::new();
    let _ = writeln!(s, "    %shim_p{i} = aie.logical_tile<ShimNOCTile>(0, ?)");
    for j in 0..k {
        let _ = writeln!(s, "    %core{i}_{j} = aie.logical_tile<CoreTile>({j}, ?)");
        let _ = writeln!(
            s,
            "    %shim_i{i}_{j} = aie.logical_tile<ShimNOCTile>({j}, ?)"
        );
        let _ = writeln!(
            s,
            "    %shim_o{i}_{j} = aie.logical_tile<ShimNOCTile>({j}, ?)"
        );
        let _ = writeln!(
            s,
            "    aie.objectfifo @act{i}_{j}(%shim_i{i}_{j}, {{%core{i}_{j}}}, {a_depth} : i32) : !aie.objectfifo<{a_t}>"
        );
        let _ = writeln!(
            s,
            "    aie.objectfifo @out{i}_{j}(%core{i}_{j}, {{%shim_o{i}_{j}}}, 2 : i32) : !aie.objectfifo<{o_t}>"
        );
    }
    let each = false; // one params stream per core instead of a broadcast (tried while chasing the dw hang)
    if each {
        for j in 0..k {
            let _ = writeln!(
                s,
                "    aie.objectfifo @prm{i}_{j}(%shim_i{i}_{j}, {{%core{i}_{j}}}, 1 : i32) : !aie.objectfifo<{p_t}>"
            );
        }
    } else {
        let cores: Vec<String> = (0..k).map(|j| format!("%core{i}_{j}")).collect();
        let _ = writeln!(
            s,
            "    aie.objectfifo @prm{i}(%shim_p{i}, {{{}}}, 1 : i32) : !aie.objectfifo<{p_t}>",
            cores.join(", ")
        );
    }
    let prm = |j: usize| {
        if each {
            format!("prm{i}_{j}")
        } else {
            format!("prm{i}")
        }
    };
    let _ = writeln!(
        s,
        "    func.func private @{sym}({sig}) attributes {{link_with = \"{sym}.o\"}}"
    );
    for (j, &(a, b)) in parts.iter().enumerate() {
        let n = b - a;
        let act = format!("act{i}_{j}");
        let out = format!("out{i}_{j}");
        let _ = write!(s, "    %cp{i}_{j} = aie.core(%core{i}_{j}) {{\n");
        s += "      %c0 = arith.constant 0 : index\n      %c1 = arith.constant 1 : index\n";
        let _ = writeln!(
            s,
            "      %nb = arith.constant {nb} : index\n      %sh = arith.constant {} : i32",
            l.shift
        );
        s += "      scf.while : () -> () {\n        %true = arith.constant true\n        scf.condition(%true)\n      } do {\n";
        s += "        scf.for %b = %c0 to %nb step %c1 {\n";
        let _ = writeln!(
            s,
            "          %p = aie.objectfifo.acquire @{}(Consume, 1) : {p_t}",
            prm(j)
        );
        match l.kind {
            Kind::Pw { .. } => {
                let _ = writeln!(s, "          %h = arith.constant {n} : index");
                s += "          scf.for %r = %c0 to %h step %c1 {\n";
                let _ = writeln!(
                    s,
                    "            %a = aie.objectfifo.acquire @{act}(Consume, 1) : {a_t}"
                );
                let _ = writeln!(
                    s,
                    "            %o = aie.objectfifo.acquire @{out}(Produce, 1) : {o_t}"
                );
                let _ = writeln!(
                    s,
                    "            func.call @{sym}(%a, %p, %o, %sh) : ({sig}) -> ()"
                );
                let _ = writeln!(
                    s,
                    "            aie.objectfifo.release @{act}(Consume, 1)\n            aie.objectfifo.release @{out}(Produce, 1)"
                );
                s += "          }\n";
            }
            Kind::Dw { stride, .. } => {
                let (top, bottom) = (a == 0, stride == 1 && b == ho);
                let mut q = 0;
                let mut call = |s: &mut String, n_rows: usize, flags: u32, release: usize| {
                    let names: Vec<String> = (0..n_rows).map(|r| format!("%x{q}_{r}")).collect();
                    let (t, m, bo) = match (n_rows, flags) {
                        (2, 1) => (&names[0], &names[0], &names[1]),
                        (2, _) => (&names[0], &names[1], &names[1]),
                        _ => (&names[0], &names[1], &names[2]),
                    };
                    let _ = writeln!(
                        s,
                        "            {} = aie.objectfifo.acquire @{act}(Consume, {n_rows}) : {}",
                        names.join(", "),
                        vec![a_t.as_str(); n_rows].join(", ")
                    );
                    let _ = writeln!(
                        s,
                        "            %o{q} = aie.objectfifo.acquire @{out}(Produce, 1) : {o_t}"
                    );
                    let _ = writeln!(s, "            %f{q} = arith.constant {flags} : i32");
                    let _ = writeln!(
                        s,
                        "            func.call @{sym}({t}, {m}, {bo}, %p, %o{q}, %sh, %f{q}) : ({sig}) -> ()"
                    );
                    let _ = writeln!(s, "            aie.objectfifo.release @{out}(Produce, 1)");
                    if release > 0 {
                        let _ = writeln!(
                            s,
                            "            aie.objectfifo.release @{act}(Consume, {release})"
                        );
                    }
                    q += 1;
                };
                let mut left = n;
                if top {
                    s += "          scf.execute_region {\n";
                    call(&mut s, 2, 1, if stride == 2 { 1 } else { 0 });
                    s += "            scf.yield\n          }\n";
                    left -= 1;
                }
                let mid = left - if bottom { 1 } else { 0 };
                if mid > 0 {
                    let _ = writeln!(s, "          %rows = arith.constant {mid} : index");
                    s += "          scf.for %r = %c0 to %rows step %c1 {\n";
                    call(&mut s, 3, 0, stride);
                    s += "          }\n";
                }
                s += "          scf.execute_region {\n";
                if bottom {
                    call(&mut s, 2, 2, 2);
                } else {
                    // rows still held: 2 (stride 1) or 1 (stride 2)
                    let _ = writeln!(
                        s,
                        "            aie.objectfifo.release @{act}(Consume, {})",
                        3 - stride
                    );
                }
                s += "            scf.yield\n          }\n";
            }
            _ => unreachable!(),
        }
        let _ = writeln!(
            s,
            "          aie.objectfifo.release @{}(Consume, 1)",
            prm(j)
        );
        s += "        }\n        scf.yield\n      }\n      aie.end\n    } ";
        s += &g14d_npu::mlir::core_attrs(&[("stack_size", 4096)]);
        s += "\n";
    }
    let dev = s;
    let mut s = String::new();
    let attrs = |d: &Dims, token: bool| {
        let mut v = Vec::new();
        if token {
            v.push("issue_token = true".to_string());
        }
        if d.0[0] > 1 {
            v.push(format!("repeat_count = {} : i32", d.0[0] - 1));
        }
        if v.is_empty() {
            String::new()
        } else {
            format!(" {{{}}}", v.join(", "))
        }
    };
    let pnames: Vec<String> = if each {
        (0..k).map(|j| format!("prm{i}_{j}")).collect()
    } else {
        vec![format!("prm{i}")]
    };
    for (q, name) in pnames.iter().enumerate() {
        let _ = writeln!(
            s,
            "      %t{i}_p{q} = aiex.dma_configure_task_for @{name} {{\n        {}\n        aie.end\n      }}\n      aiex.dma_start_task(%t{i}_p{q})",
            bd("%prm", sz.params, l.prm_off, contiguous(l.prm_len, 1))
        );
    }
    let src = *l.src.last().unwrap();
    let (iarg, itotal) = sz.arg(src.buf);
    let (oarg, ototal) = sz.arg(l.dst.buf);
    for (j, &(a, b)) in parts.iter().enumerate() {
        let n = b - a;
        // input rows of this part
        let (ia, ib) = match l.kind {
            Kind::Pw { .. } => (a, b),
            Kind::Dw { stride: 1, .. } => (a.saturating_sub(1), (b + 1).min(h)),
            _ => (if a == 0 { 0 } else { 2 * a - 1 }, 2 * b),
        };
        let (in_bd, out_bd): (Dims, Dims) = match l.kind {
            Kind::Pw { oc, ob, .. } => {
                let out = if nb == 1 {
                    contiguous(n * oc * wpo, 1)
                } else {
                    ([nb, n, ob / 8, wpo * 8], [ob * wpo, oc * wpo, wpo * 8, 1])
                };
                (contiguous((ib - ia) * c_in * wpi, nb), out)
            }
            Kind::Dw { cb, .. } => (
                blocked(nb, ib - ia, c_in, cb, wpi),
                blocked(nb, n, c_out, cb, wpo),
            ),
            _ => unreachable!(),
        };
        let _ = writeln!(
            s,
            "      %t{i}_a{j} = aiex.dma_configure_task_for @act{i}_{j} {{\n        {}\n        aie.end\n      }}{}\n      aiex.dma_start_task(%t{i}_a{j})",
            bd(iarg, itotal, src.off + ia * c_in * wpi, in_bd),
            attrs(&in_bd, false)
        );
        let _ = writeln!(
            s,
            "      %t{i}_o{j} = aiex.dma_configure_task_for @out{i}_{j} {{\n        {}\n        aie.end\n      }}{}\n      aiex.dma_start_task(%t{i}_o{j})",
            bd(oarg, ototal, l.dst.off + a * c_out * wpo, out_bd),
            attrs(&out_bd, true)
        );
    }
    for j in 0..k {
        let _ = writeln!(s, "      aiex.dma_await_task(%t{i}_o{j})");
    }
    for j in 0..k {
        let _ = writeln!(
            s,
            "      aiex.dma_free_task(%t{i}_a{j})\n      aiex.dma_free_task(%t{i}_o{j})"
        );
    }
    for q in 0..pnames.len() {
        let _ = writeln!(s, "      aiex.dma_free_task(%t{i}_p{q})");
    }
    (dev, s)
}

/// Every layer on its own device of `k` columns ([`layer_parts_split`]), chained.
pub fn mlir_split(p: &Plan, k: usize) -> String {
    let sz = p.sizes();
    let target = if k == 8 {
        "npu2".to_string()
    } else {
        format!("npu2_{k}col")
    };
    let types = [
        memref(sz.input, "i8"),
        memref(sz.params, "i8"),
        memref(sz.out, "i8"),
        memref(sz.scratch, "i8"),
    ];
    let mut chain = Chain::new();
    for (i, l) in p.layers.iter().enumerate() {
        let (dev, seq) = match l.kind {
            Kind::Pw { .. } | Kind::Dw { .. } if k > 1 => layer_parts_split(i, l, &sz, k),
            _ => layer_parts(i, l, &sz, None),
        };
        let device = format!(
            "  aie.device({target}) @g{i} {{\n{dev}    aie.runtime_sequence @s{i}(%in: {}, %prm: {}, %out: {}, %scr: {}) {{\n{seq}    }}\n  }}\n",
            types[0], types[1], types[2], types[3]
        );
        chain.stage(
            &format!("g{i}"),
            &format!("s{i}"),
            &device,
            &["%in", "%prm", "%out", "%scr"],
            &types,
        );
    }
    let names = ["%in", "%prm", "%out", "%scr"];
    let params: Vec<(&str, String)> = names.iter().zip(types).map(|(n, t)| (*n, t)).collect();
    chain.module("main", &target, &params)
}

impl Plan {
    pub fn sizes(&self) -> Sizes {
        Sizes {
            input: self.in_bytes,
            params: self.params.len(),
            out: self.out_bytes,
            scratch: self.scratch_bytes.max(64),
        }
    }
}

/// The whole network as one module: entry `main:run(input, params, output, scratch)`. Layers are put `group` to a
/// device (one column each, `npu2_<group>col`; group 1 = `npu2_1col`); the devices are chained by `aiex.configure`,
/// and inside a device the layers run one after another from its runtime sequence (no reconfiguration).
pub fn mlir_grouped(p: &Plan, group: usize) -> String {
    let sz = p.sizes();
    let target = if group == 8 {
        "npu2".to_string()
    } else {
        format!("npu2_{group}col")
    };
    let types = [
        memref(sz.input, "i8"),
        memref(sz.params, "i8"),
        memref(sz.out, "i8"),
        memref(sz.scratch, "i8"),
    ];
    let mut chain = Chain::new();
    for (g, chunk) in p.layers.chunks(group).enumerate() {
        let (mut dev, mut seq) = (String::new(), String::new());
        for (k, l) in chunk.iter().enumerate() {
            let i = g * group + k;
            let (d, s) = layer_parts(i, l, &sz, if group == 1 { None } else { Some(k) });
            dev += &d;
            seq += &s;
        }
        let device = format!(
            "  aie.device({target}) @g{g} {{\n{dev}    aie.runtime_sequence @s{g}(%in: {}, %prm: {}, %out: {}, %scr: {}) {{\n{seq}    }}\n  }}\n",
            types[0], types[1], types[2], types[3]
        );
        chain.stage(
            &format!("g{g}"),
            &format!("s{g}"),
            &device,
            &["%in", "%prm", "%out", "%scr"],
            &types,
        );
    }
    let names = ["%in", "%prm", "%out", "%scr"];
    let params: Vec<(&str, String)> = names.iter().zip(types).map(|(n, t)| (*n, t)).collect();
    let mut m = chain.module("main", &target, &params);
    // research hook: G14D_NPU_REPEAT=cfg:k repeats the first stage's configure block k times; run:k repeats its run
    // k times inside one configure
    if let Ok(r) = std::env::var("G14D_NPU_REPEAT") {
        let (mode, k) = r.split_once(':').unwrap();
        let k: usize = k.parse().unwrap();
        let start = m.find("      aiex.configure @g0 {").unwrap();
        let end = start + m[start..].find("\n      }\n").unwrap() + "\n      }\n".len();
        let block = m[start..end].to_string();
        let new = if mode == "cfg" {
            block.repeat(k)
        } else {
            let run_start = block.find("        aiex.run").unwrap();
            let run_end = run_start + block[run_start..].find('\n').unwrap() + 1;
            let run = &block[run_start..run_end];
            format!(
                "{}{}{}",
                &block[..run_start],
                run.repeat(k),
                &block[run_end..]
            )
        };
        m.replace_range(start..end, &new);
    }
    m
}

/// aiecc flags for chained designs: each stage switch becomes explicit writes plus a teardown of the previous stage,
/// instead of a firmware PDI load and reset (SFace 6.96 → 4.67 ms, bit-exact; docs/face-unlock.md).
pub const RECONFIG_FLAGS: &[&str] = &["--expand-load-pdis", "--reconfig-teardown"];

/// One layer per stage (`npu2_1col`).
pub fn mlir(p: &Plan) -> String {
    mlir_grouped(p, 1)
}

/// The int8 kernel sources, written from the copies embedded in `g14d_npu::ops::int8` into `<dir>/src` (an
/// installed setup binary must not depend on the source tree it was built from).
pub fn kernel_dir(dir: &Path) -> Result<PathBuf, String> {
    let src = dir.join("src");
    g14d_npu::ops::int8::write_kernel_sources(&src).map_err(|e| format!("{}: {e}", src.display()))?;
    Ok(src)
}

/// Write the design into `dir`, compile each layer's kernel with Peano and the module with `aiecc` → `dir/design.elf`.
pub fn build(p: &Plan, dir: &Path, tc: &Toolchain) -> Result<PathBuf, String> {
    build_grouped(p, dir, tc, 1)
}

/// [`build`] with `group` layers per device ([`mlir_grouped`]).
pub fn build_grouped(
    p: &Plan,
    dir: &Path,
    tc: &Toolchain,
    group: usize,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let text = match std::env::var("G14D_NPU_SPLIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(k) => mlir_split(p, k),
        None => mlir_grouped(p, group),
    };
    std::fs::write(dir.join("design.mlir"), text).map_err(|e| e.to_string())?;
    let kdir = kernel_dir(dir)?;
    let kdir = &kdir;
    std::thread::scope(|s| {
        let jobs: Vec<_> = p
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                s.spawn(move || {
                    let (src, defs) = l.kernel(i);
                    let mut extra: Vec<String> = defs.split(' ').map(String::from).collect();
                    // research hook, e.g. G14D_NPU_KERNEL_DEFS=-DKERNEL_NOP to time data movement alone
                    if let Ok(more) = std::env::var("G14D_NPU_KERNEL_DEFS") {
                        extra.extend(more.split_whitespace().map(String::from));
                    }
                    tc.compile_kernel(
                        &kdir.join(src),
                        &dir.join(format!("{}.o", l.symbol(i))),
                        &extra,
                    )
                })
            })
            .collect();
        jobs.into_iter().try_for_each(|j| j.join().unwrap())
    })?;
    tc.build_full_elf_with(dir, "design.mlir", "design.elf", RECONFIG_FLAGS)
}

/// YuNet plan. Tensor 0 (the im2col input) is `in`; the three head tensors are packed into `out` (at
/// `head_offsets`); everything else gets its own region of `scratch`.
pub struct YuPlan {
    pub plan: Plan,
    /// (c, h, w) of every tensor.
    pub shapes: Vec<(usize, usize, usize)>,
    pub locs: Vec<Loc>,
}

pub fn plan_yunet(q: &QYuNet, h_in: usize, w_in: usize) -> Result<YuPlan, String> {
    let mut shapes = vec![(crate::qyunet::IM2COL_C, h_in / 2, w_in / 2)];
    for s in &q.steps {
        let (c, h, w) = shapes[s.inputs[0]];
        shapes.push(match &s.op {
            NOp::Conv(k) => (k.cout, h, w),
            NOp::MaxPool2 => (c, h / 2, w / 2),
            NOp::UpAdd => shapes[s.inputs[1]],
        });
    }
    let bytes = |(c, h, w): (usize, usize, usize)| (h * c * wp(w)).div_ceil(64) * 64;
    let (mut scr, mut out) = (0, 0);
    let mut locs = vec![Loc {
        buf: Buf::In,
        off: 0,
    }];
    for t in 1..shapes.len() {
        let (buf, at) = if q.heads.contains(&t) {
            (Buf::Out, &mut out)
        } else {
            (Buf::Scr, &mut scr)
        };
        locs.push(Loc { buf, off: *at });
        *at += bytes(shapes[t]);
    }
    let mut layers = Vec::new();
    let mut params = Vec::new();
    for (i, s) in q.steps.iter().enumerate() {
        let (c, h, w) = shapes[*s.inputs.last().unwrap()];
        let kind = match &s.op {
            NOp::Conv(k) if k.k == 1 || s.inputs[0] == 0 => {
                let (ic, oc) = (c, k.cout);
                let ob = largest_block(oc, |ob| {
                    2 * ic * wp(w) + ic * ob + ob * 64 + 2 * ob * wp(w) <= CORE_BUDGET
                        && oc / ob <= 64
                })?;
                Kind::Pw { ic, oc, ob }
            }
            NOp::Conv(k) => {
                assert!(k.k == 3 && k.groups == k.cin && k.stride == 1 && k.pad == 1);
                let cb = largest_block(c, |cb| {
                    3 * cb * wp(w) + cb * 68 + 2 * cb * wp(w) + 1024 <= CORE_BUDGET && c / cb <= 64
                })?;
                Kind::Dw { c, cb, stride: 1 }
            }
            NOp::MaxPool2 => {
                let cb = largest_block(c, |cb| {
                    4 * cb * wp(w) + 2 * cb * wp(w / 2) <= CORE_BUDGET && c / cb <= 64
                })?;
                Kind::MaxPool { c, cb }
            }
            NOp::UpAdd => {
                assert!(
                    s.mp.iter().all(|v| *v == s.mp[0]) && s.mn.iter().all(|v| *v == s.mn[0]),
                    "UpAdd scales per tensor"
                );
                let cb = largest_block(c, |cb| {
                    2 * cb * wp(w / 2) + 4 * cb * wp(w) <= CORE_BUDGET && c / cb <= 64
                })?;
                Kind::UpAdd {
                    c,
                    cb,
                    ma: s.mp[0],
                    mb: s.mn[0],
                }
            }
        };
        let src = s.inputs.iter().map(|&t| locs[t]).collect();
        let mut l = Layer {
            kind,
            h,
            w,
            shift: s.shift,
            prm_off: params.len(),
            prm_len: 0,
            src,
            dst: locs[i + 1],
        };
        layer_params(&l, &s.w, &s.b, &s.mp, &s.mn, &mut params);
        l.prm_len = params.len() - l.prm_off;
        while params.len() % 64 != 0 {
            params.push(0);
        }
        layers.push(l);
    }
    if params.is_empty() {
        params.resize(64, 0);
    }
    let in_bytes = bytes(shapes[0]);
    Ok(YuPlan {
        plan: Plan {
            layers,
            params,
            in_bytes,
            out_bytes: out,
            scratch_bytes: scr,
        },
        shapes,
        locs,
    })
}
