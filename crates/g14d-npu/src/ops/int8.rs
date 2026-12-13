//! int8 ops of the face networks (SFace, YuNet): pointwise conv + PReLU, depthwise 3×3 + PReLU (stride 1 or 2),
//! 2×2 max-pool, and upsample-2 + add. The kernels (`kernels/*_i8*.cc`) are compile-time shaped (`-DPW_WP=…`), one
//! object per layer, and run in a chain of per-layer devices with activations in DDR (g14d-face `npu`, `npu_flow`):
//! face activations (up to 112×112×64) do not fit the core-resident [`super::worker`] model.
//!
//! The functions here are the integer references the kernels must match bit for bit, in CHW layout. Requantisation:
//! `acc = bias + Σ x·w`; `m = acc ≥ 0 ? mp : mn`; `y = sat8((acc·m + 2^(S−1)) >> S)`.

/// Kernel sources of these ops, embedded: an installed binary writes them out to build, never reading the source
/// tree. Kept apart from [`super::KERNEL_SOURCES`], so they do not change the bf16 designs' build keys.
pub const KERNEL_SOURCES: &[(&str, &str)] = &[
    ("pw_i8_prelu.cc", include_str!("../../kernels/pw_i8_prelu.cc")),
    ("dw3x3_i8_prelu.cc", include_str!("../../kernels/dw3x3_i8_prelu.cc")),
    ("maxpool2_i8.cc", include_str!("../../kernels/maxpool2_i8.cc")),
    ("upadd_i8.cc", include_str!("../../kernels/upadd_i8.cc")),
];

/// Write [`KERNEL_SOURCES`] into `dir`.
pub fn write_kernel_sources(dir: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    for (name, text) in KERNEL_SOURCES {
        std::fs::write(dir.join(name), text)?;
    }
    Ok(())
}

/// Round-half-up arithmetic shift right by `sh` (a left shift when `sh` < 0).
pub fn rshift_round(v: i64, sh: i32) -> i64 {
    if sh > 0 { (v + (1i64 << (sh - 1))) >> sh } else { v << (-sh) }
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
pub fn dw3x3(x: &[i8], c: usize, h: usize, w: usize, stride: usize, wt: &[i8], r: &Requant) -> Vec<i8> {
    let (ho, wo) = ((h - 1) / stride + 1, (w - 1) / stride + 1);
    let mut y = vec![0i8; c * ho * wo];
    for o in 0..c {
        let xc = &x[o * h * w..(o + 1) * h * w];
        for oy in 0..ho {
            for ox in 0..wo {
                let mut acc = r.b[o];
                for t in 0..9 {
                    let (iy, ix) = ((oy * stride + t / 3) as isize - 1, (ox * stride + t % 3) as isize - 1);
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
pub fn upadd(low: &[i8], high: &[i8], c: usize, h: usize, w: usize, ma: &[i16], mb: &[i16], shift: i32) -> Vec<i8> {
    let (hl, wl) = (h / 2, w / 2);
    let mut y = vec![0i8; c * h * w];
    for ch in 0..c {
        for yy in 0..h {
            for x in 0..w {
                let a = low[(ch * hl + yy / 2) * wl + x / 2] as i64;
                let b = high[(ch * h + yy) * w + x] as i64;
                y[(ch * h + yy) * w + x] = rshift_round(a * ma[ch] as i64 + b * mb[ch] as i64, shift).clamp(-128, 127) as i8;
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
        let r = Requant { b: vec![3, -2], mp: vec![1, 1], mn: vec![1, 1], shift: 0 };
        let (s1, s2) = (dw3x3(&x, c, h, w, 1, &wt, &r), dw3x3(&x, c, h, w, 2, &wt, &r));
        let (ho, wo) = (3, 3);
        for ch in 0..c {
            for oy in 0..ho {
                for ox in 0..wo {
                    assert_eq!(s2[(ch * ho + oy) * wo + ox], s1[(ch * h + 2 * oy) * w + 2 * ox]);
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
