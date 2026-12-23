//! Chain execution mode: tensors in DDR, one device per layer chained by `mlir::Chain` (`aiex.configure` + `aiex.run`,
//! one full ELF, one dispatch per range of layers), each layer streaming row tiles past its weights held on the core.
//! For networks whose activations do not fit core memory (face: up to 112×112×64), unlike the core-resident
//! [`super::worker`] mode. Kernels are compile-time shaped (`-DPW_WP=…`), one object per layer.
//!
//! Ops so far, int8 (SFace, YuNet): pointwise conv + PReLU, depthwise 3×3 + PReLU (stride 1 or 2), 2×2 max-pool,
//! upsample-2 + add. The layer planning and MLIR of each network live with it (g14d-face `npu`, `npu_flow`); the build
//! ([`cached_build`]), kernel sources and references live here.
//!
//! The functions here are the integer references the kernels must match bit for bit, in CHW layout. Requantisation:
//! `acc = bias + Σ x·w`; `m = acc ≥ 0 ? mp : mn`; `y = sat8((acc·m + 2^(S−1)) >> S)`.

/// Kernel sources of these ops, embedded: an installed binary writes them out to build, never reading the source
/// tree. Kept apart from [`super::KERNEL_SOURCES`], so they do not change the bf16 designs' build keys.
pub const KERNEL_SOURCES: &[(&str, &str)] = &[
    (
        "pw_i8_prelu.cc",
        include_str!("../../kernels/pw_i8_prelu.cc"),
    ),
    (
        "dw3x3_i8_prelu.cc",
        include_str!("../../kernels/dw3x3_i8_prelu.cc"),
    ),
    (
        "maxpool2_i8.cc",
        include_str!("../../kernels/maxpool2_i8.cc"),
    ),
    ("upadd_i8.cc", include_str!("../../kernels/upadd_i8.cc")),
];

/// Kernel sources of [`super::cnn`], apart for the same reason.
pub const CNN_KERNEL_SOURCES: &[(&str, &str)] = &[
    ("cnn_common.h", include_str!("../../kernels/cnn_common.h")),
    ("cnn_pw.cc", include_str!("../../kernels/cnn_pw.cc")),
    ("cnn_conv3.cc", include_str!("../../kernels/cnn_conv3.cc")),
    ("cnn_dw.cc", include_str!("../../kernels/cnn_dw.cc")),
    ("cnn_up2.cc", include_str!("../../kernels/cnn_up2.cc")),
];

/// The same with HardSwish and nearest ×2: the kernels are those files, compiled against another `cnn_common.h`.
pub const CNN_SWISH_KERNEL_SOURCES: &[(&str, &str)] = &[
    (
        "cnn_common.h",
        include_str!("../../kernels/cnn_common_swish.h"),
    ),
    ("cnn_pw.cc", include_str!("../../kernels/cnn_pw.cc")),
    ("cnn_conv3.cc", include_str!("../../kernels/cnn_conv3.cc")),
    ("cnn_dw.cc", include_str!("../../kernels/cnn_dw_left2.cc")),
    ("cnn_up2.cc", include_str!("../../kernels/cnn_up2.cc")),
    ("cnn_near2.cc", include_str!("../../kernels/cnn_near2.cc")),
];

/// aiecc flags for chained designs: each stage switch becomes explicit writes plus a teardown of the previous stage,
/// instead of a firmware PDI load and reset (SFace 6.96 → 4.67 ms, bit-exact; docs/face-unlock.md).
pub const RECONFIG_FLAGS: &[&str] = &["--expand-load-pdis", "--reconfig-teardown"];

/// Compile `objects` (in parallel) and `mlir` into `dir/design.elf` (entry `main:run`).
pub fn build(
    mlir: &str,
    objects: &[super::cache::Object],
    flags: &[&str],
    dir: &std::path::Path,
    tc: &crate::toolchain::Toolchain,
) -> Result<std::path::PathBuf, String> {
    build_with(mlir, objects, KERNEL_SOURCES, flags, dir, tc)
}

fn build_with(
    mlir: &str,
    objects: &[super::cache::Object],
    sources: &[(&str, &str)],
    flags: &[&str],
    dir: &std::path::Path,
    tc: &crate::toolchain::Toolchain,
) -> Result<std::path::PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("design.mlir"), mlir).map_err(|e| e.to_string())?;
    let src = dir.join("src");
    write_sources(sources, &src).map_err(|e| format!("{}: {e}", src.display()))?;
    let src = &src;
    std::thread::scope(|s| {
        let jobs: Vec<_> = objects
            .iter()
            .map(|o| {
                s.spawn(move || tc.compile_kernel(&src.join(&o.src), &dir.join(&o.obj), &o.defs))
            })
            .collect();
        jobs.into_iter().try_for_each(|j| j.join().unwrap())
    })?;
    tc.build_full_elf_with(dir, "design.mlir", "design.elf", flags)
}

/// [`build`] through the shared cache ([`super::cache`]): `<root>/<key>/design.elf`, built only when missing (`tc`:
/// `None` at run time, load only).
pub fn cached_build(
    mlir: &str,
    objects: &[super::cache::Object],
    flags: &[&str],
    root: &std::path::Path,
    tc: Option<&crate::toolchain::Toolchain>,
) -> Result<std::path::PathBuf, String> {
    cached_build_with(mlir, objects, KERNEL_SOURCES, flags, root, tc)
}

/// [`cached_build`] from other kernel `sources`.
pub fn cached_build_with(
    mlir: &str,
    objects: &[super::cache::Object],
    sources: &[(&str, &str)],
    flags: &[&str],
    root: &std::path::Path,
    tc: Option<&crate::toolchain::Toolchain>,
) -> Result<std::path::PathBuf, String> {
    let key = super::cache::key(mlir, objects, sources, flags);
    let b = tc.map(|tc| {
        move |d: &std::path::Path| build_with(mlir, objects, sources, flags, d, tc).map(|_| ())
    });
    let dir = super::cache::get(
        root,
        &key,
        &["design.elf", "design.mlir"],
        b.as_ref()
            .map(|f| f as &dyn Fn(&std::path::Path) -> Result<(), String>),
    )?;
    Ok(dir.join("design.elf"))
}

/// Write [`KERNEL_SOURCES`] into `dir`.
pub fn write_kernel_sources(dir: &std::path::Path) -> std::io::Result<()> {
    write_sources(KERNEL_SOURCES, dir)
}

fn write_sources(sources: &[(&str, &str)], dir: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    for (name, text) in sources {
        std::fs::write(dir.join(name), text)?;
    }
    Ok(())
}

/// Round-half-up arithmetic shift right by `sh` (a left shift when `sh` < 0).
pub fn rshift_round(v: i64, sh: i32) -> i64 {
    if sh > 0 {
        (v + (1i64 << (sh - 1))) >> sh
    } else {
        v << (-sh)
    }
}

/// Requantise one accumulator with the PReLU multipliers.
#[inline]
pub fn requant(acc: i32, mp: i16, mn: i16, shift: i32) -> i8 {
    let m = if acc >= 0 { mp } else { mn } as i64;
    rshift_round(acc as i64 * m, shift).clamp(-128, 127) as i8
}

/// Per-output-channel requantisation of a conv.
#[derive(Debug, Clone)]
pub struct Requant {
    pub b: Vec<i32>,
    pub mp: Vec<i16>,
    pub mn: Vec<i16>,
    pub shift: i32,
}

/// Pointwise conv (`pw_i8_prelu.cc`): x [cin][n], w [cout][cin] → y [cout][n].
pub fn pw(x: &[i8], cin: usize, n: usize, w: &[i8], r: &Requant) -> Vec<i8> {
    let cout = w.len() / cin;
    let mut y = vec![0i8; cout * n];
    let mut acc = vec![0i32; n];
    for o in 0..cout {
        acc.fill(r.b[o]);
        for i in 0..cin {
            let wv = w[o * cin + i] as i32;
            if wv != 0 {
                for (a, b) in acc.iter_mut().zip(&x[i * n..(i + 1) * n]) {
                    *a += wv * *b as i32;
                }
            }
        }
        for (d, &a) in y[o * n..(o + 1) * n].iter_mut().zip(&acc) {
            *d = requant(a, r.mp[o], r.mn[o], r.shift);
        }
    }
    y
}

/// Depthwise 3×3, pad 1 (`dw3x3_i8_prelu.cc`): x [c][h][w], w [c][9] → y [c][ho][wo], ho = (h−1)/stride + 1.
pub fn dw3x3(
    x: &[i8],
    c: usize,
    h: usize,
    w: usize,
    stride: usize,
    wt: &[i8],
    r: &Requant,
) -> Vec<i8> {
    let (ho, wo) = ((h - 1) / stride + 1, (w - 1) / stride + 1);
    let mut y = vec![0i8; c * ho * wo];
    for o in 0..c {
        let xc = &x[o * h * w..(o + 1) * h * w];
        for oy in 0..ho {
            for ox in 0..wo {
                let mut acc = r.b[o];
                for t in 0..9 {
                    let (iy, ix) = (
                        (oy * stride + t / 3) as isize - 1,
                        (ox * stride + t % 3) as isize - 1,
                    );
                    if iy >= 0 && ix >= 0 && iy < h as isize && ix < w as isize {
                        acc += wt[o * 9 + t] as i32 * xc[iy as usize * w + ix as usize] as i32;
                    }
                }
                y[(o * ho + oy) * wo + ox] = requant(acc, r.mp[o], r.mn[o], r.shift);
            }
        }
    }
    y
}

/// 2×2 max-pool, stride 2 (`maxpool2_i8.cc`): x [c][h][w] → y [c][h/2][w/2].
pub fn maxpool2(x: &[i8], c: usize, h: usize, w: usize) -> Vec<i8> {
    let (ho, wo) = (h / 2, w / 2);
    let mut y = vec![0i8; c * ho * wo];
    for ch in 0..c {
        for oy in 0..ho {
            for ox in 0..wo {
                let p = |dy: usize, dx: usize| x[(ch * h + 2 * oy + dy) * w + 2 * ox + dx];
                y[(ch * ho + oy) * wo + ox] = p(0, 0).max(p(0, 1)).max(p(1, 0)).max(p(1, 1));
            }
        }
    }
    y
}

/// Nearest upsample ×2 of `low` [c][h/2][w/2] plus `high` [c][h][w] (`upadd_i8.cc`):
/// `y = sat8((up2(low)·ma + high·mb + 2^(S−1)) >> S)` per channel.
#[allow(clippy::too_many_arguments)]
pub fn upadd(
    low: &[i8],
    high: &[i8],
    c: usize,
    h: usize,
    w: usize,
    ma: &[i16],
    mb: &[i16],
    shift: i32,
) -> Vec<i8> {
    let (hl, wl) = (h / 2, w / 2);
    let mut y = vec![0i8; c * h * w];
    for ch in 0..c {
        for yy in 0..h {
            for x in 0..w {
                let a = low[(ch * hl + yy / 2) * wl + x / 2] as i64;
                let b = high[(ch * h + yy) * w + x] as i64;
                y[(ch * h + yy) * w + x] =
                    rshift_round(a * ma[ch] as i64 + b * mb[ch] as i64, shift).clamp(-128, 127)
                        as i8;
            }
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn requant_rounds_and_saturates() {
        assert_eq!(requant(3, 1, 1, 1), 2); // 1.5 → 2
        assert_eq!(requant(-3, 1, 1, 1), -1); // −1.5 → −1 (half up)
        assert_eq!(requant(-4, 1, 1, 1), -2);
        assert_eq!(requant(1000, 1, 1, 0), 127);
        assert_eq!(requant(-1000, 1, 2, 0), -128);
        assert_eq!(requant(-8, 3, 1, 2), -2); // negative side uses mn
    }
    #[test]
    fn dw_stride2_matches_dense_stride1_subsampled() {
        let (c, h, w) = (2, 6, 5);
        let x: Vec<i8> = (0..c * h * w).map(|i| ((i * 37) % 23) as i8 - 11).collect();
        let wt: Vec<i8> = (0..c * 9).map(|i| ((i * 5) % 7) as i8 - 3).collect();
        let r = Requant {
            b: vec![3, -2],
            mp: vec![1, 1],
            mn: vec![1, 1],
            shift: 0,
        };
        let (s1, s2) = (
            dw3x3(&x, c, h, w, 1, &wt, &r),
            dw3x3(&x, c, h, w, 2, &wt, &r),
        );
        let (ho, wo) = (3, 3);
        for ch in 0..c {
            for oy in 0..ho {
                for ox in 0..wo {
                    assert_eq!(
                        s2[(ch * ho + oy) * wo + ox],
                        s1[(ch * h + 2 * oy) * w + 2 * ox]
                    );
                }
            }
        }
    }
    #[test]
    fn maxpool_and_upadd_shapes() {
        let x: Vec<i8> = (0..2 * 4 * 4).map(|i| i as i8).collect();
        let p = maxpool2(&x, 2, 4, 4);
        assert_eq!(p, vec![5, 7, 13, 15, 21, 23, 29, 31]);
        let y = upadd(&p, &x, 2, 4, 4, &[1, 1], &[1, 1], 0);
        assert_eq!(y[0], 5);
        assert_eq!(y[5], 10);
    }
}
