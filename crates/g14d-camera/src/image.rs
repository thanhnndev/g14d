//! Scaling between the camera frame and the model's input and mask.
use crate::jpeg::Yuv;

/// Area average of one plane down to w2 × h2 (each output pixel averages the input pixels whose centre it covers).
pub(crate) fn shrink(p: &[u8], w: usize, h: usize, w2: usize, h2: usize, out: &mut [f32]) {
    let cut = |n: usize, n2: usize| -> Vec<usize> { (0..=n2).map(|i| i * n / n2).collect() };
    let (xs, ys) = (cut(w, w2), cut(h, h2));
    // Columns first: whole rows add up fast.
    let mut acc = vec![0u16; w];
    for (y, row) in out.chunks_mut(w2).enumerate() {
        let (y0, y1) = (ys[y], ys[y + 1].max(ys[y] + 1));
        acc.fill(0);
        for line in p[y0 * w..y1 * w].chunks(w) {
            for (a, v) in acc.iter_mut().zip(line) {
                *a += *v as u16;
            }
        }
        for (x, o) in row.iter_mut().enumerate() {
            let (x0, x1) = (xs[x], xs[x + 1].max(xs[x] + 1));
            let a: u32 = acc[x0..x1].iter().map(|&v| v as u32).sum();
            *o = a as f32 / ((x1 - x0) * (y1 - y0)) as f32;
        }
    }
}

/// The frame as planar RGB in [0, 1], w2 × h2 (stretched, as the models expect).
pub fn rgb(f: &Yuv, w2: usize, h2: usize) -> Vec<f32> {
    let n = w2 * h2;
    let mut t = vec![0.0; 3 * n];
    {
        let (y, uv) = t.split_at_mut(n);
        let (u, v) = uv.split_at_mut(n);
        shrink(&f.y, f.w, f.h, w2, h2, y);
        shrink(&f.u, f.cw, f.ch, w2, h2, u);
        shrink(&f.v, f.cw, f.ch, w2, h2, v);
        for ((y, u), v) in y.iter_mut().zip(u).zip(v) {
            let (l, cb, cr) = (*y, *u - 128.0, *v - 128.0);
            let c = |x: f32| (x / 255.0).clamp(0.0, 1.0);
            *y = c(l + 1.402 * cr);
            *u = c(l - 0.344_136 * cb - 0.714_136 * cr);
            *v = c(l + 1.772 * cb);
        }
    }
    t
}
