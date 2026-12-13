//! NPU (AIE2P, mlir-aie) side of the int8 SFace: activation layout, parameter blobs, and the MLIR of the whole network
//! as one full ELF — one `aie.device` per layer, chained by an entry sequence (`aiex.configure` + `aiex.run`), so a
//! single dispatch runs all 27 layers. The MLIR is compiled by the native `aiecc` and the kernels by Peano clang++:
//! no Python anywhere.
//!
//! Activation layout in DDR and on the cores: [H][C/8][WP][8] int8, WP = W rounded up to 8. Columns ≥ W hold
//! unspecified values; the depthwise kernel never reads them. Layer 0 (3×3, one input channel) runs as a pointwise
//! conv over an im2col input with 16 channels (9 taps + 7 zero).

use crate::quant::{QConv, QSFace};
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
}

#[derive(Debug, Clone)]
pub struct Layer {
    pub kind: Kind,
    pub h: usize,
    pub w: usize,
    pub shift: i32,
    pub prm_off: usize,
    pub prm_len: usize,
}

impl Layer {
    pub fn ho(&self) -> usize {
        match self.kind {
            Kind::Pw { .. } => self.h,
            Kind::Dw { stride, .. } => (self.h - 1) / stride + 1,
        }
    }
    pub fn wo(&self) -> usize {
        match self.kind {
            Kind::Pw { .. } => self.w,
            Kind::Dw { stride, .. } => (self.w - 1) / stride + 1,
        }
    }
    pub fn cin(&self) -> usize {
        match self.kind {
            Kind::Pw { ic, .. } => ic,
            Kind::Dw { c, .. } => c,
        }
    }
    pub fn cout(&self) -> usize {
        match self.kind {
            Kind::Pw { oc, .. } => oc,
            Kind::Dw { c, .. } => c,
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
            Kind::Dw { c, cb, .. } => c / cb,
        }
    }
    fn block_prm(&self) -> usize {
        match self.kind {
            Kind::Pw { ic, ob, .. } => ic * ob + ob / 8 * 512,
            Kind::Dw { cb, .. } => cb * 36 + cb / 8 * 256,
        }
    }
    pub fn symbol(&self, i: usize) -> String {
        match self.kind {
            Kind::Pw { .. } => format!("g14d_pw_l{i}"),
            Kind::Dw { .. } => format!("g14d_dw_l{i}"),
        }
    }
    /// (source file, -D defines) to compile this layer's kernel.
    pub fn kernel(&self, i: usize) -> (&'static str, String) {
        let sym = self.symbol(i);
        match self.kind {
            Kind::Pw { ic, ob, .. } => ("pw_i8_prelu.cc", format!("-DPW_SYMBOL={sym} -DPW_WP={} -DPW_IC={ic} -DPW_OB={ob}", wp(self.w))),
            Kind::Dw { cb, stride, .. } => (
                "dw3x3_i8_prelu.cc",
                format!("-DDW_SYMBOL={sym} -DDW_W={} -DDW_WP={} -DDW_WPO={} -DDW_CB={cb} -DDW_S={stride}", self.w, wp(self.w), wp(self.wo())),
            ),
        }
    }
}

fn largest_block(total: usize, fits: impl Fn(usize) -> bool) -> Result<usize, String> {
    (1..=total / 8).rev().map(|k| k * 8).find(|b| total % b == 0 && fits(*b)).ok_or_else(|| format!("no block of {total} fits"))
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
            let ob = largest_block(oc, |ob| 2 * ic * wp(w) + ic * ob + ob * 64 + 2 * ob * wp(w) <= CORE_BUDGET && oc / ob <= 64)?;
            Kind::Pw { ic, oc, ob }
        } else if c.k == 3 && c.is_depthwise() && c.pad == 1 {
            let wo = (w - 1) / c.stride + 1;
            let cb = largest_block(c.cin, |cb| 3 * cb * wp(w) + cb * 68 + 2 * cb * wp(wo) + 1024 <= CORE_BUDGET && c.cin / cb <= 64)?;
            Kind::Dw { c: c.cin, cb, stride: c.stride }
        } else {
            return Err(format!("layer {i}: unsupported conv k{} g{}", c.k, c.groups));
        };
        let mut l = Layer { kind, h, w, shift: ql.shift, prm_off: params.len(), prm_len: 0 };
        layer_params(&l, &ql, &mut params);
        l.prm_len = params.len() - l.prm_off;
        while params.len() % 64 != 0 {
            params.push(0);
        }
        layers.push(l);
    }
    let in_bytes = layers[0].in_bytes();
    let out_bytes = layers.last().unwrap().out_bytes();
    let scratch_bytes = layers[..layers.len() - 1].iter().map(|l| l.out_bytes()).max().unwrap_or(64);
    Ok(Plan { layers, params, in_bytes, out_bytes, scratch_bytes })
}

fn layer_params(l: &Layer, q: &QConv, out: &mut Vec<u8>) {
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
                let (iy, ix) = (y as isize + (t / 3) as isize - 1, xx as isize + (t % 3) as isize - 1);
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

fn layer_device(i: usize, l: &Layer, src: usize, dst: usize, prm: usize) -> String {
    let sym = l.symbol(i);
    let (cin, cout) = (l.cin(), l.cout());
    let (wpi, wpo) = (wp(l.w), wp(l.wo()));
    let nb = l.blocks();
    let blk = l.block_prm();
    let mut s = String::new();
    let _ = writeln!(s, "  aie.device(npu2_1col) @l{i} {{");
    s += "    %core = aie.logical_tile<CoreTile>(?, ?)\n    %shim_i = aie.logical_tile<ShimNOCTile>(?, ?)\n    %shim_p = aie.logical_tile<ShimNOCTile>(?, ?)\n    %shim_o = aie.logical_tile<ShimNOCTile>(?, ?)\n";
    let (a_el, o_el, a_depth) = match l.kind {
        Kind::Pw { ic, ob, .. } => (ic * wpi, ob * wpo, 2),
        Kind::Dw { cb, .. } => (cb * wpi, cb * wpo, 3),
    };
    let _ = writeln!(s, "    aie.objectfifo @act{i}(%shim_i, {{%core}}, {a_depth} : i32) : !aie.objectfifo<memref<{a_el}xi8>>");
    let _ = writeln!(s, "    aie.objectfifo @prm{i}(%shim_p, {{%core}}, 1 : i32) : !aie.objectfifo<memref<{blk}xi8>>");
    let _ = writeln!(s, "    aie.objectfifo @out{i}(%core, {{%shim_o}}, 2 : i32) : !aie.objectfifo<memref<{o_el}xi8>>");
    let a_t = format!("memref<{a_el}xi8>");
    let o_t = format!("memref<{o_el}xi8>");
    let p_t = format!("memref<{blk}xi8>");
    match l.kind {
        Kind::Pw { .. } => {
            let _ = writeln!(s, "    func.func private @{sym}({a_t}, {p_t}, {o_t}, i32) attributes {{link_with = \"{sym}.o\"}}");
        }
        Kind::Dw { .. } => {
            let _ = writeln!(s, "    func.func private @{sym}({a_t}, {a_t}, {a_t}, {p_t}, {o_t}, i32, i32) attributes {{link_with = \"{sym}.o\"}}");
        }
    }
    s += "    %0 = aie.core(%core) {\n      %c0 = arith.constant 0 : index\n      %c1 = arith.constant 1 : index\n";
    let _ = writeln!(s, "      %nb = arith.constant {nb} : index\n      %sh = arith.constant {} : i32", l.shift);
    s += "      scf.while : () -> () {\n        %true = arith.constant true\n        scf.condition(%true)\n      } do {\n";
    s += "        scf.for %b = %c0 to %nb step %c1 {\n";
    let _ = writeln!(s, "          %p = aie.objectfifo.acquire @prm{i}(Consume, 1) : {p_t}");
    match l.kind {
        Kind::Pw { .. } => {
            let _ = writeln!(s, "          %h = arith.constant {} : index", l.h);
            s += "          scf.for %r = %c0 to %h step %c1 {\n";
            let _ = writeln!(s, "            %a = aie.objectfifo.acquire @act{i}(Consume, 1) : {a_t}");
            let _ = writeln!(s, "            %o = aie.objectfifo.acquire @out{i}(Produce, 1) : {o_t}");
            let _ = writeln!(s, "            func.call @{sym}(%a, %p, %o, %sh) : ({a_t}, {p_t}, {o_t}, i32) -> ()");
            let _ = writeln!(s, "            aie.objectfifo.release @act{i}(Consume, 1)\n            aie.objectfifo.release @out{i}(Produce, 1)");
            s += "          }\n";
        }
        Kind::Dw { stride, .. } => {
            let (h, ho) = (l.h, l.ho());
            let call = |s: &mut String, rows: &str, n: usize, top: &str, mid: &str, bot: &str, flags: u32| {
                let _ = writeln!(s, "{rows} = aie.objectfifo.acquire @act{i}(Consume, {n}) : {}", vec![a_t.as_str(); n].join(", "));
                let _ = writeln!(s, "            %o = aie.objectfifo.acquire @out{i}(Produce, 1) : {o_t}");
                let _ = writeln!(s, "            %f = arith.constant {flags} : i32");
                let _ = writeln!(s, "            func.call @{sym}({top}, {mid}, {bot}, %p, %o, %sh, %f) : ({a_t}, {a_t}, {a_t}, {p_t}, {o_t}, i32, i32) -> ()");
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
                let _ = writeln!(s, "          %rows = arith.constant {} : index", last_full - 1);
                s += "          scf.for %r = %c0 to %rows step %c1 {\n";
                call(&mut s, "            %y0, %y1, %y2", 3, "%y0", "%y1", "%y2", 0);
                let _ = writeln!(s, "            aie.objectfifo.release @act{i}(Consume, {stride})");
                s += "          }\n";
            }
            if stride == 1 {
                // last output row: rows h-2, h-1 (bottom is padding)
                s += "          scf.execute_region {\n";
                call(&mut s, "            %z0, %z1", 2, "%z0", "%z1", "%z1", 2);
                let _ = writeln!(s, "            aie.objectfifo.release @act{i}(Consume, 2)\n            scf.yield\n          }}");
            } else {
                assert!(h % 2 == 0, "stride-2 rows assume an even height");
                let _ = writeln!(s, "          aie.objectfifo.release @act{i}(Consume, 1)");
            }
        }
    }
    let _ = writeln!(s, "          aie.objectfifo.release @prm{i}(Consume, 1)");
    s += "        }\n        scf.yield\n      }\n      aie.end\n    } ";
    s += &g14d_npu::mlir::core_attrs(&[("stack_size", 4096)]);
    s += "\n";

    // runtime sequence
    let _ = writeln!(s, "    aie.runtime_sequence @s{i}(%src: memref<{src}xi8>, %prm: memref<{prm}xi8>, %dst: memref<{dst}xi8>) {{");
    let (in_bd, out_bd) = match l.kind {
        Kind::Pw { oc, ob, .. } => {
            let inp = contiguous(l.in_bytes(), nb);
            let out = if nb == 1 {
                contiguous(l.out_bytes(), 1)
            } else {
                ([nb, l.ho(), ob / 8, wpo * 8], [ob * wpo, oc * wpo, wpo * 8, 1])
            };
            (inp, out)
        }
        Kind::Dw { c, cb, .. } => {
            if nb == 1 {
                (contiguous(l.in_bytes(), 1), contiguous(l.out_bytes(), 1))
            } else {
                (([nb, l.h, cb / 8, wpi * 8], [cb * wpi, c * wpi, wpi * 8, 1]), ([nb, l.ho(), cb / 8, wpo * 8], [cb * wpo, c * wpo, wpo * 8, 1]))
            }
        }
    };
    let _ = (cin, cout);
    let attrs = |sz: &([usize; 4], [usize; 4]), token: bool| {
        let mut a = Vec::new();
        if token {
            a.push("issue_token = true".to_string());
        }
        if sz.0[0] > 1 {
            a.push(format!("repeat_count = {} : i32", sz.0[0] - 1));
        }
        if a.is_empty() { String::new() } else { format!(" {{{}}}", a.join(", ")) }
    };
    let _ = writeln!(s, "      %1 = aiex.dma_configure_task_for @act{i} {{\n        {}\n        aie.end\n      }}{}\n      aiex.dma_start_task(%1)", bd("%src", src, 0, in_bd), attrs(&in_bd, false));
    let _ = writeln!(
        s,
        "      %2 = aiex.dma_configure_task_for @prm{i} {{\n        {}\n        aie.end\n      }}\n      aiex.dma_start_task(%2)",
        bd("%prm", prm, l.prm_off, contiguous(l.prm_len, 1))
    );
    let _ = writeln!(s, "      %3 = aiex.dma_configure_task_for @out{i} {{\n        {}\n        aie.end\n      }}{}\n      aiex.dma_start_task(%3)", bd("%dst", dst, 0, out_bd), attrs(&out_bd, true));
    s += "      aiex.dma_await_task(%3)\n      aiex.dma_free_task(%1)\n      aiex.dma_free_task(%2)\n      aiex.dma_free_task(%3)\n    }\n  }\n";
    s
}

/// The whole network as one module: entry `main:run(input, params, output, scratch_a, scratch_b)`.
pub fn mlir(p: &Plan) -> String {
    let n = p.layers.len();
    let (inb, outb, scr, prm) = (p.in_bytes, p.out_bytes, p.scratch_bytes, p.params.len());
    let mut chain = Chain::new();
    for (i, l) in p.layers.iter().enumerate() {
        let (src, src_n) = if i == 0 { ("%in", inb) } else if i % 2 == 1 { ("%sa", scr) } else { ("%sb", scr) };
        let (dst, dst_n) = if i == n - 1 { ("%out", outb) } else if i % 2 == 0 { ("%sa", scr) } else { ("%sb", scr) };
        let dev = layer_device(i, l, src_n, dst_n, prm);
        chain.stage(&format!("l{i}"), &format!("s{i}"), &dev, &[src, "%prm", dst], &[memref(src_n, "i8"), memref(prm, "i8"), memref(dst_n, "i8")]);
    }
    chain.module(
        "main",
        "npu2_1col",
        &[("%in", memref(inb, "i8")), ("%prm", memref(prm, "i8")), ("%out", memref(outb, "i8")), ("%sa", memref(scr, "i8")), ("%sb", memref(scr, "i8"))],
    )
}

/// Shared kernel sources (`crates/g14d-npu/kernels`).
pub fn kernel_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../g14d-npu/kernels")
}

/// Write the design into `dir`, compile each layer's kernel with Peano and the module with `aiecc` → `dir/sface.elf`.
pub fn build(p: &Plan, dir: &Path, tc: &Toolchain) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("design.mlir"), mlir(p)).map_err(|e| e.to_string())?;
    std::thread::scope(|s| {
        let jobs: Vec<_> = p
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                s.spawn(move || {
                    let (src, defs) = l.kernel(i);
                    let extra: Vec<String> = defs.split(' ').map(String::from).collect();
                    tc.compile_kernel(&kernel_dir().join(src), &dir.join(format!("{}.o", l.symbol(i))), &extra)
                })
            })
            .collect();
        jobs.into_iter().try_for_each(|j| j.join().unwrap())
    })?;
    tc.build_full_elf(dir, "design.mlir", "sface.elf")
}
