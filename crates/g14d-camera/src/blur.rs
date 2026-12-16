//! Background blur: the mask smoothed over time, a wide Gaussian at 1/8 of the size that only mixes background
//! pixels (so the person does not glow into it), and the blend, straight to the limited-range 4:2:0 the output wants.
//!
//! Planes are expanded sideways once per coarse row; every output row is then a vertical mix of two such rows, which
//! vectorises.

use crate::image::shrink;
use crate::jpeg::Yuv;
use crate::segment::SIZE;

/// Coarse pixels are this many image pixels wide and high.
const CELL: usize = 8;

/// The mask of the frames so far, 0 (background) to 255.
#[derive(Default)]
pub struct Smooth(Vec<u8>);

impl Smooth {
    /// Mix in a new mask: small changes are mostly noise and follow slowly, large ones are movement and follow at once.
    pub fn add(&mut self, new: &[u8]) {
        if self.0.len() != new.len() {
            self.0 = new.to_vec();
        }
        for (m, n) in self.0.iter_mut().zip(new) {
            let d = *n as i32 - *m as i32;
            let k = (d.abs() * 4 + 96).min(256);
            *m = (*m as i32 + ((d * k + 128) >> 8)) as u8;
        }
    }
    pub fn get(&self) -> &[u8] {
        &self.0
    }
    pub fn reset(&mut self) {
        self.0.clear();
    }
}

/// Coarse rows widened to the output's width; an output row is a mix of two of them.
pub(crate) struct Rows {
    data: Vec<u16>,
    w: usize,
    h0: usize,
    /// First output row's position in coarse rows, and the distance between rows.
    from: f32,
    step: f32,
}

impl Rows {
    /// `x` (w0 × h0) to w × h, half-pixel centres, edges clamped.
    pub fn new<T: Copy + Into<u16>>(
        x: &[T],
        (w0, h0): (usize, usize),
        (w, h): (usize, usize),
    ) -> Rows {
        Rows::cut(x, w0, (0.0, w0 as f32, w), (0.0, h0 as f32, h))
    }

    /// The part of `x` (rows of w0) that starts at `x0` and is `wide` wide, as `w` columns; the same for the rows.
    pub fn cut<T: Copy + Into<u16>>(
        x: &[T],
        w0: usize,
        (x0, wide, w): (f32, f32, usize),
        (y0, tall, h): (f32, f32, usize),
    ) -> Rows {
        let h0 = x.len() / w0;
        let at: Vec<(u32, u32)> = (0..w)
            .map(|i| {
                let p = (x0 + (i as f32 + 0.5) * wide / w as f32 - 0.5).clamp(0.0, (w0 - 1) as f32);
                let a = (p as usize).min(w0.saturating_sub(2));
                (a as u32, ((p - a as f32) * 16.0).round() as u32)
            })
            .collect();
        let mut data = vec![0; w * h0];
        for (row, out) in x.chunks(w0).zip(data.chunks_mut(w)) {
            for (o, &(a, k)) in out.iter_mut().zip(&at) {
                let (a, b): (u16, u16) = (row[a as usize].into(), row[a as usize + 1].into());
                *o = ((a as u32 * (16 - k) + b as u32 * k + 8) >> 4) as u16;
            }
        }
        let step = tall / h as f32;
        Rows {
            data,
            w,
            h0,
            from: y0 + 0.5 * step - 0.5,
            step,
        }
    }

    /// The two coarse rows around output row `y`, and the second one's weight (of 16).
    pub fn at(&self, y: usize) -> (&[u16], &[u16], u16) {
        let p = (self.from + y as f32 * self.step).clamp(0.0, (self.h0 - 1) as f32);
        let a = (p as usize).min(self.h0 - 2);
        let k = ((p - a as f32) * 16.0).round() as u16;
        let row = |i: usize| &self.data[i * self.w..][..self.w];
        (row(a), row(a + 1), k)
    }
}

/// Separable Gaussian, edges clamped.
pub(crate) fn gauss(x: &mut [f32], w: usize, h: usize, sigma: f32) {
    let r = (sigma * 2.5).ceil() as usize;
    let mut k: Vec<f32> = (0..=r)
        .map(|i| (-((i * i) as f32) / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum = k[0] + 2.0 * k[1..].iter().sum::<f32>();
    k.iter_mut().for_each(|v| *v /= sum);
    let mut line = vec![0.0f32; w + 2 * r];
    for row in x.chunks_mut(w) {
        line[..r].fill(row[0]);
        line[r..r + w].copy_from_slice(row);
        line[r + w..].fill(row[w - 1]);
        for (o, c) in row.iter_mut().zip(&line[r..]) {
            *o = c * k[0];
        }
        for (i, k) in k.iter().enumerate().skip(1) {
            for ((o, a), b) in row.iter_mut().zip(&line[r - i..]).zip(&line[r + i..]) {
                *o += k * (a + b);
            }
        }
    }
    let src = x.to_vec();
    let row = |y: isize| &src[y.clamp(0, h as isize - 1) as usize * w..][..w];
    for (y, out) in x.chunks_mut(w).enumerate() {
        let y = y as isize;
        for (o, c) in out.iter_mut().zip(row(y)) {
            *o = c * k[0];
        }
        for (i, k) in k.iter().enumerate().skip(1) {
            for ((o, a), b) in out
                .iter_mut()
                .zip(row(y - i as isize))
                .zip(row(y + i as isize))
            {
                *o += k * (a + b);
            }
        }
    }
}

/// Ordered dither for the 4 fraction bits of the blurred planes: no bands in a smooth wall.
const DITHER: [[u16; 8]; 2] = [[0, 8, 2, 10, 1, 9, 3, 11], [12, 4, 14, 6, 13, 5, 15, 7]];

#[derive(Clone, Copy)]
struct Line<'a> {
    /// Blurred background (4 fraction bits) and mask, as two rows and the second one's weight.
    back: (&'a [u16], &'a [u16], u16),
    mask: (&'a [u16], &'a [u16], u16),
    dither: &'a [u16; 8],
    /// Full → limited range: `(v · gain + 128 >> 8) + low`.
    gain: u16,
    low: u16,
}

#[inline(always)]
fn blend_body(out: &mut [u8], x: &[u8], l: Line) {
    let n = out.len() / 8 * 8;
    let (b0, b1, m0, m1) = (
        &l.back.0[..n],
        &l.back.1[..n],
        &l.mask.0[..n],
        &l.mask.1[..n],
    );
    let (out, x) = (&mut out[..n], &x[..n]);
    for i in (0..n).step_by(8) {
        for j in 0..8 {
            let k = i + j;
            let b = (((b0[k] * (16 - l.back.2) + b1[k] * l.back.2) >> 4) + l.dither[j]) >> 4;
            let m = (m0[k] * (16 - l.mask.2) + m1[k] * l.mask.2 + 8) >> 4;
            let t = x[k] as u16 * m + b.min(255) * (255 - m) + 128;
            let v = (t + (t >> 8)) >> 8;
            out[k] = (((v * l.gain + 128) >> 8) + l.low) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn blend_avx2(out: &mut [u8], x: &[u8], l: Line) {
    blend_body(out, x, l)
}

fn blend(out: &mut [u8], x: &[u8], l: Line) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { blend_avx2(out, x, l) };
    }
    blend_body(out, x, l)
}

/// Full-range planes → limited-range 4:2:0, unchanged otherwise.
pub fn plain(f: &Yuv, out: &mut [u8]) {
    let (w, h) = (f.w, f.h);
    let (y, uv) = out.split_at_mut(w * h);
    let (u, v) = uv.split_at_mut(w * h / 4);
    for (o, x) in y.iter_mut().zip(&f.y) {
        *o = (((*x as u16 * 220 + 128) >> 8) + 16) as u8;
    }
    for (o, x) in [(u, &f.u), (v, &f.v)] {
        let mut line = vec![0; w / 2];
        for (r, o) in o.chunks_mut(w / 2).enumerate() {
            chroma_row(f, x, r, &mut line);
            for (o, x) in o.iter_mut().zip(&line) {
                *o = (((*x as u16 * 225 + 128) >> 8) + 15) as u8;
            }
        }
    }
}

/// Swap left and right of a w-wide 4:2:0 picture.
pub fn mirror(out: &mut [u8], (w, h): (usize, usize)) {
    let (y, uv) = out.split_at_mut(w * h);
    y.chunks_mut(w).for_each(<[u8]>::reverse);
    uv.chunks_mut(w / 2).for_each(<[u8]>::reverse);
}

/// Row `r` of a 4:2:0 chroma plane.
fn chroma_row(f: &Yuv, x: &[u8], r: usize, out: &mut [u8]) {
    let w = f.cw;
    if f.ch == f.h {
        let (a, b) = (&x[2 * r * w..][..w], &x[(2 * r + 1) * w..][..w]);
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            *o = ((*a as u16 + *b as u16 + 1) >> 1) as u8;
        }
    } else {
        out.copy_from_slice(&x[r * w..][..w]);
    }
}

/// The frame with its background blurred, limited-range 4:2:0. `mask`: 224×384, 255 = person; `None` blurs
/// everything. `strength` 0..1.
pub fn blur(f: &Yuv, mask: Option<&[u8]>, strength: f32, out: &mut [u8]) {
    let (w, h) = (f.w, f.h);
    let (cw, ch) = (w / CELL, h / CELL);
    let n = cw * ch;
    // How much of each coarse pixel is background. Never zero, so that the middle of a person still has a colour.
    let mut back = vec![1.0f32; n];
    if let Some(m) = mask {
        shrink(m, SIZE.1, SIZE.0, cw, ch, &mut back);
        back.iter_mut().for_each(|b| *b = 1.002 - *b / 255.0);
    }
    let sigma = (1.0 + 4.0 * strength.clamp(0.0, 1.0)) * h as f32 / 720.0;
    let planes: [&[u8]; 3] = [&f.y, &f.u, &f.v];
    let mut small = [const { Vec::new() }; 3];
    for (i, (p, s)) in planes.iter().zip(&mut small).enumerate() {
        let (pw, ph) = if i == 0 { (w, h) } else { (f.cw, f.ch) };
        let mut x = vec![0.0f32; n];
        shrink(p, pw, ph, cw, ch, &mut x);
        x.iter_mut().zip(&back).for_each(|(x, b)| *x *= b);
        gauss(&mut x, cw, ch, sigma);
        *s = x;
    }
    gauss(&mut back, cw, ch, sigma);
    let small = small.map(|x| -> Vec<u16> {
        x.iter()
            .zip(&back)
            .map(|(x, b)| (x / b * 16.0 + 0.5) as u16)
            .collect()
    });
    let one = [0u16; 4];
    let wide: Vec<u16>;
    let (m, size): (&[u16], _) = match mask {
        Some(m) => {
            // Haze far from the edge is dropped: 6 % and 94 % become nothing and all.
            wide = m
                .iter()
                .map(|v| ((*v as i32 - 15) * 290 / 256).clamp(0, 255) as u16)
                .collect();
            (&wide, (SIZE.1, SIZE.0))
        }
        None => (&one, (2, 2)),
    };
    let (y, uv) = out.split_at_mut(w * h);
    let (u, v) = uv.split_at_mut(w * h / 4);
    let mask = Rows::new(m, size, (w, h));
    let luma = Rows::new(&small[0], (cw, ch), (w, h));
    for (r, (o, x)) in y.chunks_mut(w).zip(f.y.chunks(w)).enumerate() {
        let l = Line {
            back: luma.at(r),
            mask: mask.at(r),
            dither: &DITHER[r % 2],
            gain: 220,
            low: 16,
        };
        blend(o, x, l);
    }
    let mask = Rows::new(m, size, (w / 2, h / 2));
    let mut line = vec![0; w / 2];
    for (o, x, s) in [(u, &f.u, &small[1]), (v, &f.v, &small[2])] {
        let back = Rows::new(s, (cw, ch), (w / 2, h / 2));
        for (r, o) in o.chunks_mut(w / 2).enumerate() {
            chroma_row(f, x, r, &mut line);
            let l = Line {
                back: back.at(r),
                mask: mask.at(r),
                dither: &DITHER[r % 2],
                gain: 225,
                low: 15,
            };
            blend(o, &line, l);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize) -> Yuv {
        let mut f = Yuv {
            w,
            h,
            cw: w / 2,
            ch: h,
            y: vec![200; w * h],
            u: vec![100; w * h / 2],
            v: vec![160; w * h / 2],
        };
        // Person (right half) dark, background bright with a black dot.
        for r in f.y.chunks_mut(w) {
            r[w / 2..].fill(50);
        }
        f.y[h / 2 * w + w / 8] = 0;
        f
    }

    #[test]
    fn person_kept_background_blurred_no_glow() {
        let (w, h) = (1280, 720);
        let f = frame(w, h);
        let mut mask = vec![0; SIZE.0 * SIZE.1];
        for r in mask.chunks_mut(SIZE.1) {
            r[SIZE.1 / 2..].fill(255);
        }
        let (mut a, mut b) = (vec![0; w * h * 3 / 2], vec![0; w * h * 3 / 2]);
        plain(&f, &mut a);
        blur(&f, Some(&mask), 0.5, &mut b);
        let mid = h / 2 * w;
        // Inside the person nothing changes; far in the background the dot is gone.
        assert!((a[mid + w - 100] as i32 - b[mid + w - 100] as i32).abs() <= 1);
        assert!((b[mid + w / 8] as i32 - a[mid + w / 4] as i32).abs() <= 2);
        // The background next to the dark person stays bright: the person was not mixed into it.
        let at = mid + w / 2 - 12;
        assert!(
            (b[at] as i32 - a[at] as i32).abs() <= 3,
            "{} {}",
            b[at],
            a[at]
        );
        for k in w * h..w * h * 3 / 2 {
            assert!((a[k] as i32 - b[k] as i32).abs() <= 2);
        }
    }

    #[test]
    fn mirrors_all_planes() {
        let mut p: Vec<u8> = (0..12).collect();
        mirror(&mut p, (4, 2));
        assert_eq!(p, [3, 2, 1, 0, 7, 6, 5, 4, 9, 8, 11, 10]);
    }

    #[test]
    fn limited_range() {
        let mut f = frame(1280, 720);
        f.y.fill(255);
        (f.u[0], f.u[1280 / 2]) = (255, 255);
        f.v.fill(128);
        let mut a = vec![0; 1280 * 720 * 3 / 2];
        plain(&f, &mut a);
        assert_eq!((a[0], a[1280 * 720]), (235, 239));
        assert_eq!(a[1280 * 720 * 5 / 4], 128);
        f.y.fill(0);
        blur(&f, None, 1.0, &mut a);
        assert_eq!(a[640], 16);
    }

    #[test]
    fn smoothing_follows_movement() {
        let mut s = Smooth::default();
        s.add(&[0, 100, 255]);
        s.add(&[255, 100, 0]);
        assert_eq!(s.get(), [255, 100, 0]);
        s.add(&[245, 104, 0]);
        let m = s.get();
        assert!(m[0] > 248 && m[1] < 104, "{m:?}");
    }
}
