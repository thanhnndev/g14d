//! Background blur at 1/8 of the size that only mixes background pixels (so the person does not glow into it), and the
//! blend, straight to the limited-range 4:2:0 the output wants.
//!
//! 0 % is a small Gaussian. Above it a disc follows, as a lens out of focus does: shapes in the room stay recognisable
//! and grow softer, where a wide Gaussian only washes them out. Then the person's edge is moved onto the picture's own
//! edges (a guided filter on the luma) and made steeper, so a strong blur has no wide half-blurred seam around the
//! person. Numbers and pictures: `examples/blur-quality.rs`, docs/studio-effects.md.
//!
//! Planes are expanded sideways once per coarse row; every output row is then a vertical mix of two such rows, which
//! vectorises.

use crate::image::shrink;
use crate::jpeg::Yuv;
use crate::segment::SIZE;

/// Coarse pixels are this many image pixels wide and high.
const CELL: usize = 8;

/// A function, built a second time for AVX2 and that one taken when the CPU has it (the crate builds for plain x86-64).
macro_rules! avx2 {
    ($(#[$m:meta])* fn $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)? $body:block) => {
        $(#[$m])*
        fn $name($($a: $t),*) $(-> $r)? {
            #[inline(always)]
            fn body($($a: $t),*) $(-> $r)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx($($a: $t),*) $(-> $r)? { body($($a),*) }
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: the CPU has AVX2.
                    return unsafe { avx($($a),*) };
                }
            }
            body($($a),*)
        }
    };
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

/// Disc radius at 100 %, in coarse pixels of a 720-row frame (56 image pixels).
const DISC: f32 = 7.0;
/// Below 1, the first steps grow the blur faster.
const CURVE: f32 = 0.9;

/// The blur at `strength` for a frame `h` rows high, in coarse pixels: a Gaussian's sigma (today's 0 %, kept at every
/// strength) and the radius of the disc that follows it (0 at 0 %). The overall spread (per-axis RMS) grows
/// geometrically, a little faster at first (`CURVE`): each quarter then changes the room by the same amount (4.3–4.5 of
/// 255 on average in `examples/blur-quality.rs`; 0.3.0: 7.5, 5.1, 3.6, 2.9, so most of the change came early).
pub fn spread(strength: f32, h: usize) -> (f32, f32) {
    let unit = h as f32 / 720.0;
    let s = strength.clamp(0.0, 1.0);
    // A disc of radius r has a per-axis variance of r²/4.
    let top = (1.0 + DISC * DISC / 4.0).sqrt();
    let rms = top.powf(s.powf(CURVE));
    (unit, 2.0 * (rms * rms - 1.0).max(0.0).sqrt() * unit)
}

avx2! {
    /// Disc of radius `r` (anti-aliased rim), edges clamped. Each of its rows is a span, summed from running sums of the
    /// row, with the span's fractional ends: about 2r + 2 reads per pixel instead of πr².
    fn disc(x: &mut [f32], w: usize, h: usize, r: f32) {
        let n = r.ceil() as isize;
        // Each row of the disc: its offset, and where its ends fall in the running sums (whole step and fraction).
        let mut spans = Vec::new();
        let mut total = 0.0;
        for dy in -n..=n {
            let half = (r * r - (dy * dy) as f32).max(0.0).sqrt();
            if half > 0.0 {
                let (hi, lo) = (half + 0.5, 0.5 - half);
                spans.push((dy, hi.floor() as isize, hi.fract(), lo.floor() as isize, lo - lo.floor()));
                total += 2.0 * half;
            }
        }
        // Running sums of each row padded with its end values: sums[k] adds the first k padded values.
        let o = n as usize + 1;
        let pw = w + 2 * o + 2;
        let mut sums = vec![0.0f32; (pw + 1) * h];
        for (row, s) in x.chunks(w).zip(sums.chunks_mut(pw + 1)) {
            let mut acc = 0.0;
            for j in 0..pw {
                let v = row[j.saturating_sub(o).min(w - 1)];
                s[j] = acc;
                acc += v;
            }
            s[pw] = acc;
        }
        let row = |y: isize| &sums[y.clamp(0, h as isize - 1) as usize * (pw + 1)..][..pw + 1];
        for (y, out) in x.chunks_mut(w).enumerate() {
            out.fill(0.0);
            for &(dy, kh, fh, kl, fl) in &spans {
                let s = row(y as isize + dy);
                let (a, b) = ((o as isize + kh) as usize, (o as isize + kl) as usize);
                let (s0, s1) = (&s[a..][..w], &s[a + 1..][..w]);
                let (s2, s3) = (&s[b..][..w], &s[b + 1..][..w]);
                for i in 0..w {
                    out[i] += (s0[i] + fh * (s1[i] - s0[i])) - (s2[i] + fl * (s3[i] - s2[i]));
                }
            }
            out.iter_mut().for_each(|v| *v /= total);
        }
    }
}

/// How far the mask's edge is moved onto the picture's edges at `strength`: 0 at 0 %, so 0 % stays as it was.
fn edge_weight(strength: f32) -> f32 {
    (strength / 0.5).clamp(0.0, 1.0)
}

/// Mean over a 5×5 box, the box cut at the edges. Five shifted rows added, which vectorises (a running sum would be one
/// long chain of dependent adds).
#[inline(always)]
fn box5(x: &[f32], w: usize, h: usize) -> Vec<f32> {
    const R: usize = 2;
    let count = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| 1.0 / ((i + R + 1).min(n) - i.saturating_sub(R)) as f32)
            .collect()
    };
    let (cx, cy) = (count(w), count(h));
    // Down the columns, whole rows at once.
    let mut t = vec![0.0f32; w * h];
    for (y, out) in t.chunks_mut(w).enumerate() {
        for row in x
            .chunks(w)
            .take((y + R + 1).min(h))
            .skip(y.saturating_sub(R))
        {
            for (o, v) in out.iter_mut().zip(row) {
                *o += v;
            }
        }
        for o in out.iter_mut() {
            *o *= cy[y];
        }
    }
    // Along each row, from a copy padded with zeros.
    let mut line = vec![0.0f32; w + 2 * R];
    for row in t.chunks_mut(w) {
        line[R..R + w].copy_from_slice(row);
        row.fill(0.0);
        for d in 0..=2 * R {
            for (o, v) in row.iter_mut().zip(&line[d..]) {
                *o += v;
            }
        }
        for (o, c) in row.iter_mut().zip(&cx) {
            *o *= c;
        }
    }
    t
}

/// How much steeper the mask's ramp is at full strength: no wide half-blurred seam around the person. Chosen with
/// `examples/blur-quality.rs` (2: a little softer, 3: a cut-out look).
const STEEP: f32 = 2.5;

/// `x` (rows of `mw`) widened to `cols.len()` columns: `(column, weight of the next one in 1/16)` each.
#[inline(always)]
fn widen(x: &[i32], mw: usize, cols: &[(usize, i32)]) -> Vec<i32> {
    let w = cols.len();
    let mut o = vec![0; w * (x.len() / mw)];
    for (row, out) in x.chunks(mw).zip(o.chunks_mut(w)) {
        for (o, &(c, k)) in out.iter_mut().zip(cols) {
            *o = row[c] + (((row[c + 1] - row[c]) * k) >> 4);
        }
    }
    o
}

/// The person's edge moved onto the edges of the picture: a guided filter (He, Sun and Tang) at the mask's size with
/// the luma as guide; its linear coefficients are then applied to the full-size luma ("fast guided filter").
struct Edge {
    /// `mask = (a · luma + b) / 256`, widened to the frame's width, one row per mask row.
    a: Vec<i32>,
    b: Vec<i32>,
    w: usize,
    /// Distance between output rows in mask rows.
    step: f32,
}

avx2! {
    /// The edge for frame `f` and mask `p` (384×224, 0..255); `g` mixes the result with the plain upsampled mask (0:
    /// that mask alone).
    fn edge(f: &Yuv, p: &[u16], g: f32) -> Edge {
        // The box is 5×5 mask pixels (17 image pixels at 720p). `EPS`: the luma variance (of 255²) below which an area
        // counts as flat, about 2 sigma of webcam noise. Chosen with `examples/blur-quality.rs`.
        const EPS: f32 = 25.0;
        let (mw, mh) = (SIZE.1, SIZE.0);
        let (w, h) = (f.w, f.h);
        let n = mw * mh;
        let mut i = vec![0.0f32; n];
        shrink(&f.y, w, h, mw, mh, &mut i);
        let p: Vec<f32> = p.iter().map(|v| *v as f32).collect();
        let ip: Vec<f32> = i.iter().zip(&p).map(|(a, b)| a * b).collect();
        let ii: Vec<f32> = i.iter().map(|a| a * a).collect();
        let (mi, mp, mip, mii) = (box5(&i, mw, mh), box5(&p, mw, mh), box5(&ip, mw, mh), box5(&ii, mw, mh));
        let mut a = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        for k in 0..n {
            let var = mii[k] - mi[k] * mi[k];
            a[k] = (mip[k] - mi[k] * mp[k]) / (var + EPS);
            b[k] = mp[k] - a[k] * mi[k];
        }
        let (a, b) = (box5(&a, mw, mh), box5(&b, mw, mh));
        // Mixed with the plain mask, then the ramp made `STEEP` times steeper around the middle, in 1/256. |a| stays
        // below 13 (|cov| ≤ 128·σ, and σ/(σ² + EPS) ≤ 0.1), so `a · luma` fits easily.
        // Only near the network's own edge: where the mask is 0 (or 255) in all of the 5×5 box (2 mask pixels each way,
        // about the network's own error), it stays so. A strong edge in the room (a shelf, a door frame) a little further
        // out does not become person.
        let flag = |f: fn(f32) -> bool| box5(&p.iter().map(|v| f(*v) as u8 as f32).collect::<Vec<_>>(), mw, mh);
        let (some, short) = (flag(|v| v > 0.0), flag(|v| v < 255.0));
        let gain = 1.0 + g * (STEEP - 1.0);
        let mut fa = vec![0i32; n];
        let mut fb = vec![0i32; n];
        for k in 0..n {
            (fa[k], fb[k]) = match (some[k] > 0.0, short[k] > 0.0) {
                (false, _) => (0, 0),
                (_, false) => (0, 255 * 256),
                _ => (
                    (gain * g * a[k] * 256.0) as i32,
                    ((gain * (g * b[k] + (1.0 - g) * p[k] - 128.0) + 128.0) * 256.0) as i32,
                ),
            };
        }
        let cols: Vec<(usize, i32)> = (0..w)
            .map(|x| {
                let q = ((x as f32 + 0.5) * mw as f32 / w as f32 - 0.5).clamp(0.0, (mw - 1) as f32);
                let c = (q as usize).min(mw - 2);
                (c, ((q - c as f32) * 16.0).round() as i32)
            })
            .collect();
        Edge {
            a: widen(&fa, mw, &cols),
            b: widen(&fb, mw, &cols),
            w,
            step: mh as f32 / h as f32,
        }
    }
}

avx2! {
    /// Mask row `y` (0..255) from that row of the luma.
    fn edge_row(e: &Edge, y: usize, luma: &[u8], out: &mut [u16]) {
        let (w, mh) = (e.w, e.a.len() / e.w);
        let q = ((y as f32 + 0.5) * e.step - 0.5).clamp(0.0, (mh - 1) as f32);
        let r0 = (q as usize).min(mh - 2);
        let k = ((q - r0 as f32) * 16.0).round() as i32;
        let (a0, a1) = (&e.a[r0 * w..][..w], &e.a[(r0 + 1) * w..][..w]);
        let (b0, b1) = (&e.b[r0 * w..][..w], &e.b[(r0 + 1) * w..][..w]);
        let luma = &luma[..w];
        let out = &mut out[..w];
        for x in 0..w {
            let a = a0[x] + (((a1[x] - a0[x]) * k) >> 4);
            let b = b0[x] + (((b1[x] - b0[x]) * k) >> 4);
            out[x] = ((a * luma[x] as i32 + b + 128) >> 8).clamp(0, 255) as u16;
        }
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
    let (sigma, radius) = spread(strength, h);
    let lens = |x: &mut [f32]| {
        gauss(x, cw, ch, sigma);
        if radius > 0.0 {
            disc(x, cw, ch, radius);
        }
    };
    let planes: [&[u8]; 3] = [&f.y, &f.u, &f.v];
    let mut small = [const { Vec::new() }; 3];
    for (i, (p, s)) in planes.iter().zip(&mut small).enumerate() {
        let (pw, ph) = if i == 0 { (w, h) } else { (f.cw, f.ch) };
        let mut x = vec![0.0f32; n];
        shrink(p, pw, ph, cw, ch, &mut x);
        x.iter_mut().zip(&back).for_each(|(x, b)| *x *= b);
        lens(&mut x);
        *s = x;
    }
    lens(&mut back);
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
    // The person's edge follows the picture's own edges, more so the stronger the blur.
    let follow = edge_weight(strength);
    let edge = (mask.is_some() && follow > 0.0).then(|| edge(f, m, follow));
    let rows = Rows::new(m, size, (w, h));
    let half_rows = Rows::new(m, size, (w / 2, h / 2));
    let luma = Rows::new(&small[0], (cw, ch), (w, h));
    let chroma = [1, 2].map(|i| Rows::new(&small[i], (cw, ch), (w / 2, h / 2)));
    let mut line = vec![0; w / 2];
    let mut fine = [vec![0u16; w], vec![0u16; w]];
    let mut half = vec![0u16; w / 2];
    let (mut ys, mut us, mut vs) = (y.chunks_mut(w), u.chunks_mut(w / 2), v.chunks_mut(w / 2));
    // Two luma rows, then the chroma row they share.
    for r in 0..h / 2 {
        for (k, m) in fine.iter_mut().enumerate() {
            let at = 2 * r + k;
            let x = &f.y[at * w..][..w];
            let mask = match &edge {
                Some(e) => {
                    edge_row(e, at, x, m);
                    (&m[..], &m[..], 0)
                }
                None => rows.at(at),
            };
            let l = Line {
                back: luma.at(at),
                mask,
                dither: &DITHER[at % 2],
                gain: 220,
                low: 16,
            };
            blend(ys.next().unwrap(), x, l);
        }
        let mask = match &edge {
            Some(_) => {
                let [a, b] = &fine;
                for (x, o) in half.iter_mut().enumerate() {
                    *o = (a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) >> 2;
                }
                (&half[..], &half[..], 0)
            }
            None => half_rows.at(r),
        };
        for (o, x, back) in [
            (us.next().unwrap(), &f.u, &chroma[0]),
            (vs.next().unwrap(), &f.v, &chroma[1]),
        ] {
            chroma_row(f, x, r, &mut line);
            let l = Line {
                back: back.at(r),
                mask,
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

    /// A textured frame and a soft, wavy mask, blurred; the output hashed.
    fn hashed(strength: f32) -> u64 {
        let (w, h) = (1280, 720);
        let mut f = Yuv {
            w,
            h,
            cw: w / 2,
            ch: h,
            y: vec![0; w * h],
            u: vec![0; w * h / 2],
            v: vec![0; w * h / 2],
        };
        for (i, v) in f.y.iter_mut().enumerate() {
            *v = ((i * 7919) % 251) as u8 / 2 + ((i % w) / 40 % 2 * 100) as u8;
        }
        for (i, v) in f.u.iter_mut().enumerate() {
            *v = 100 + ((i * 31) % 50) as u8;
        }
        for (i, v) in f.v.iter_mut().enumerate() {
            *v = 120 + ((i * 17) % 40) as u8;
        }
        let mut mask = vec![0u8; SIZE.0 * SIZE.1];
        for y in 0..SIZE.0 {
            for x in 0..SIZE.1 {
                let edge = 192.0 + 20.0 * (y as f32 * 0.1).sin();
                mask[y * SIZE.1 + x] = ((edge - x as f32) * 60.0 + 128.0).clamp(0.0, 255.0) as u8;
            }
        }
        let mut out = vec![0; w * h * 3 / 2];
        blur(&f, Some(&mask), strength, &mut out);
        out.iter().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ *b as u64).wrapping_mul(0x100000001b3)
        })
    }

    #[test]
    fn zero_strength_as_before() {
        // The hash of 0.3.0's output (Gaussian only, plain mask): 0 % must not change.
        assert_eq!(hashed(0.0), 0xddfae0c2b1c9b60a);
        assert_eq!(spread(0.0, 720), (1.0, 0.0));
        assert_eq!(edge_weight(0.0), 0.0);
    }

    #[test]
    fn even_steps() {
        // Overall spread (per-axis RMS) of Gaussian then disc, in image pixels at 720p: 8, 11.6, 15.9, 21.6, 29.1.
        let rms = |s: f32| {
            let (g, r) = spread(s, 720);
            8.0 * (g * g + r * r / 4.0).sqrt()
        };
        let q: Vec<f32> = (0..5).map(|i| rms(i as f32 / 4.0)).collect();
        for (got, want) in q.iter().zip([8.0, 11.6, 15.9, 21.6, 29.1]) {
            assert!((got - want).abs() < 0.1, "{q:?}");
        }
        assert!((spread(1.0, 720).1 - DISC).abs() < 1e-4);
        assert!((spread(1.0, 1080).1 - 1.5 * DISC).abs() < 1e-3);
    }

    #[test]
    fn disc_is_flat_and_round() {
        let (w, h) = (41, 41);
        let mut x = vec![0.0f32; w * h];
        x[20 * w + 20] = 1.0;
        disc(&mut x, w, h, 6.0);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
        let at = |dx: isize, dy: isize| x[((20 + dy) * w as isize + 20 + dx) as usize];
        // Flat inside, nothing beyond the rim, the same across and down.
        assert!((at(0, 0) - at(4, 0)).abs() < 1e-6 && (at(0, 0) - at(0, 4)).abs() < 1e-6);
        assert!((at(0, 0) - at(3, 3)).abs() < 1e-6);
        assert_eq!((at(7, 0), at(0, 7), at(5, 5)), (0.0, 0.0, 0.0));
        assert!((at(6, 0) - at(0, 6)).abs() < 0.6 * at(0, 0));
    }

    #[test]
    fn edge_follows_the_picture() {
        // Person (left, flat) ends at x = 640; the room is fine stripes. The mask says x = 643, 1 mask pixel too far.
        let (w, h) = (1280, 720);
        let mut f = frame(w, h);
        for r in f.y.chunks_mut(w) {
            r[..640].fill(50);
            for (x, v) in r.iter_mut().enumerate().skip(640) {
                // Sharp they swing by 60; blurred they are 200.
                *v = if x / 2 % 2 == 0 { 170 } else { 230 };
            }
        }
        let mut mask = vec![0; SIZE.0 * SIZE.1];
        for r in mask.chunks_mut(SIZE.1) {
            r[..193].fill(255);
        }
        let mut out = vec![0; w * h * 3 / 2];
        let row = h / 2 * w;
        // Sharp room left next to the person: stripes two pixels apart differ.
        let sharp = |out: &[u8]| -> i32 {
            (640..680)
                .map(|x| (out[row + x] as i32 - out[row + x + 2] as i32).abs())
                .sum()
        };
        blur(&f, Some(&mask), 0.0, &mut out);
        let before = sharp(&out);
        blur(&f, Some(&mask), 1.0, &mut out);
        let after = sharp(&out);
        // Measured: 122 → 90. Fine texture right at the edge is where the guide helps least.
        assert!(after * 4 < before * 3, "{before} {after}");
        // The person is untouched, the room beyond is smooth.
        for x in 560..638 {
            assert!(
                (out[row + x] as i32 - (16 + 50 * 220 / 256)).abs() <= 2,
                "{x}: {}",
                out[row + x]
            );
        }
        for x in 648..720 {
            assert!(
                (out[row + x] as i32 - (16 + 200 * 220 / 256)).abs() <= 3,
                "{x}: {}",
                out[row + x]
            );
        }
    }
}
