//! The two inner loops the CPU model spends its time in, written so the compiler vectorises them: dot products
//! with sixteen independent partial sums (a plain `sum()` is a sequential float chain), and axpy. On x86-64 a copy
//! compiled for AVX2 + FMA is picked at run time.

#[inline(always)]
fn dot_body(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = 0.0;
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    let mut h = [0f32; 8];
    for i in 0..8 {
        h[i] = acc[i] + acc[i + 8];
    }
    s + (h[0] + h[4]) + (h[1] + h[5]) + (h[2] + h[6]) + (h[3] + h[7])
}

#[inline(always)]
fn matvec_body(w: &[f32], x: &[f32], y: &mut [f32]) {
    let k = x.len();
    for (r, yr) in y.iter_mut().enumerate() {
        *yr += dot_body(&w[r * k..(r + 1) * k], x);
    }
}

#[inline(always)]
fn axpy_body(y: &mut [f32], a: f32, x: &[f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec(w: &[f32], x: &[f32], y: &mut [f32]) {
        super::matvec_body(w, x, y)
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
        super::axpy_body(y, a, x)
    }
    pub fn avx2() -> bool {
        static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F.get_or_init(|| {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        })
    }
}

/// `y[r] += Σ_i w[r·k + i] · x[i]` for every row r of `y`, with k = `x.len()` (`w` row-major, at least `y.len()·k`).
pub fn matvec(w: &[f32], x: &[f32], y: &mut [f32]) {
    assert!(w.len() >= y.len() * x.len());
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() {
        // SAFETY: the CPU supports AVX2 and FMA (checked above).
        return unsafe { x86::matvec(w, x, y) };
    }
    matvec_body(w, x, y)
}

/// `y[i] += a · x[i]`.
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() {
        // SAFETY: as in `matvec`.
        return unsafe { x86::axpy(y, a, x) };
    }
    axpy_body(y, a, x)
}

/// Dot product (same summation order as `matvec`).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_body(a, b)
}

#[cfg(test)]
mod tests {
    #[test]
    fn matvec_matches_naive() {
        let (rows, k) = (7, 37);
        let w: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let x: Vec<f32> = (0..k).map(|i| ((i * 31) % 17) as f32 / 8.0 - 1.0).collect();
        let mut y = vec![0.5f32; rows];
        super::matvec(&w, &x, &mut y);
        for r in 0..rows {
            let n: f64 = 0.5
                + (0..k)
                    .map(|i| w[r * k + i] as f64 * x[i] as f64)
                    .sum::<f64>();
            assert!((y[r] as f64 - n).abs() < 1e-4, "{r}: {} vs {n}", y[r]);
        }
    }
}
