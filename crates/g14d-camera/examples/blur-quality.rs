//! `blur-quality <out dir> [gauss|disc] [rough] [quiet] [time]`: background blur on a synthetic room with a known
//! matte (no webcam, no face): pictures at 0/25/50/75/100 % and numbers for the person's edge, plus time per frame at
//! 720p and 1080p.
//!
//! The person is a drawn silhouette with hair strands; its exact alpha is known at full size. The mask handed to the
//! blur is what the network gives: that silhouette at 384×224, a little soft, without the strands. `rough`: a worse
//! network, softer and with its outline off by up to 1.5 mask pixels, wavy. The frame has webcam noise (luma sigma 2.5)
//! unless `quiet`. `gauss` / `disc` only name the kernel the ideal background is blurred with for `halo` and `grid`.
//!
//! Numbers, each at every strength:
//! - `fine`: detail finer than ~9 px left far from the person, of the input's (RMS).
//! - `coarse`: contrast of shapes ~65 px large left far from the person (washed out: low).
//! - `leak`: sharp room left in the ring 2..24 px outside the person (high-pass of the output projected on that of the
//!   input). A halo of unblurred room around the person. 0 is ideal.
//! - `far`: the same far from the person.
//! - `edge`: 10–90 % width in px of the step from shoulder to wall (1 px in the input).
//! - `harm`: mean change of the person 2..12 px inside the edge (0..255).
//! - `halo`: mean error 0..24 px outside the edge against the room blurred without the person, at half size.
//! - `head`, `body`: mean error within 12 px of the edge, both sides, against the ideal (the input with its room part
//!   blurred), above and below 60 % of the height.
//! - `grid`: the `halo` error far from the person: what the 1/8 grid and its upsampling cost.
use g14d_camera::blur;
use g14d_camera::jpeg::Yuv;
use g14d_camera::segment::SIZE;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// The room, RGB 0..1, at w × h.
fn room(w: usize, h: usize) -> Vec<[f32; 3]> {
    let s = h as f32 / 720.0;
    let mut r = Rng(0x9e3779b97f4a7c15);
    let mut p = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let t = y as f32 / h as f32;
            p[y * w + x] = [0.78 - 0.18 * t, 0.72 - 0.17 * t, 0.62 - 0.15 * t];
        }
    }
    let rect = |p: &mut Vec<[f32; 3]>, x0: f32, y0: f32, x1: f32, y1: f32, c: [f32; 3]| {
        for y in (y0.max(0.0) as usize)..(y1.min(h as f32) as usize) {
            for x in (x0.max(0.0) as usize)..(x1.min(w as f32) as usize) {
                p[y * w + x] = c;
            }
        }
    };
    // Bookshelf, left: shelves of books with dark gaps.
    let (bx0, bx1) = (0.02 * w as f32, 0.30 * w as f32);
    rect(
        &mut p,
        bx0 - 6.0 * s,
        0.12 * h as f32,
        bx1 + 6.0 * s,
        0.9 * h as f32,
        [0.25, 0.16, 0.1],
    );
    for shelf in 0..4 {
        let y0 = (0.14 + 0.19 * shelf as f32) * h as f32;
        let y1 = y0 + 0.16 * h as f32;
        let mut x = bx0;
        while x < bx1 {
            let bw = (8.0 + 22.0 * r.next()) * s;
            let top = y0 + r.next() * 0.04 * h as f32;
            let c = [
                0.15 + 0.8 * r.next(),
                0.15 + 0.7 * r.next(),
                0.15 + 0.7 * r.next(),
            ];
            rect(&mut p, x, top, (x + bw - 2.0 * s).min(bx1), y1, c);
            // A light band on the spine: fine detail.
            rect(
                &mut p,
                x + 2.0 * s,
                top + 0.03 * h as f32,
                (x + bw - 4.0 * s).min(bx1),
                top + 0.03 * h as f32 + 3.0 * s,
                [0.9, 0.85, 0.6],
            );
            x += bw;
        }
    }
    // Window, right: bright sky with a dark frame.
    let (wx0, wx1, wy0, wy1) = (
        0.70 * w as f32,
        0.97 * w as f32,
        0.08 * h as f32,
        0.55 * h as f32,
    );
    rect(&mut p, wx0, wy0, wx1, wy1, [0.2, 0.18, 0.17]);
    rect(
        &mut p,
        wx0 + 8.0 * s,
        wy0 + 8.0 * s,
        wx1 - 8.0 * s,
        wy1 - 8.0 * s,
        [0.92, 0.95, 0.98],
    );
    let mx = (wx0 + wx1) / 2.0;
    let my = (wy0 + wy1) / 2.0;
    rect(
        &mut p,
        mx - 4.0 * s,
        wy0,
        mx + 4.0 * s,
        wy1,
        [0.2, 0.18, 0.17],
    );
    rect(
        &mut p,
        wx0,
        my - 4.0 * s,
        wx1,
        my + 4.0 * s,
        [0.2, 0.18, 0.17],
    );
    // Poster with fine stripes, upper middle-left.
    for y in (0.08 * h as f32) as usize..(0.30 * h as f32) as usize {
        for x in (0.36 * w as f32) as usize..(0.50 * w as f32) as usize {
            let v = if (x / (3.0 * s).max(1.0) as usize + y / (12.0 * s) as usize).is_multiple_of(2)
            {
                0.1
            } else {
                0.85
            };
            p[y * w + x] = [v, v * 0.9, v * 0.7];
        }
    }
    // Plant, lower right: leaves.
    for _ in 0..90 {
        let (cx, cy) = (
            (0.72 + 0.22 * r.next()) * w as f32,
            (0.6 + 0.35 * r.next()) * h as f32,
        );
        let (rx, ry, g) = (
            (10.0 + 14.0 * r.next()) * s,
            (4.0 + 6.0 * r.next()) * s,
            0.25 + 0.5 * r.next(),
        );
        let a = r.next() * std::f32::consts::PI;
        let (ca, sa) = (a.cos(), a.sin());
        for y in (cy - rx) as usize..(cy + rx).min(h as f32 - 1.0) as usize {
            for x in (cx - rx) as usize..(cx + rx).min(w as f32 - 1.0) as usize {
                let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                let (u, v) = (dx * ca + dy * sa, -dx * sa + dy * ca);
                if (u / rx).powi(2) + (v / ry).powi(2) < 1.0 {
                    p[y * w + x] = [0.1, g, 0.12];
                }
            }
        }
    }
    // String lights along the top: small bright points.
    for i in 0..14 {
        let cx = (0.05 + 0.065 * i as f32) * w as f32;
        let cy = (0.05 + 0.03 * ((i as f32) * 0.9).sin()) * h as f32;
        let rr = 3.0 * s;
        for y in (cy - rr) as usize..=(cy + rr) as usize {
            for x in (cx - rr) as usize..=(cx + rr) as usize {
                if (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2) <= rr * rr {
                    p[y * w + x] = [1.0, 0.95, 0.7];
                }
            }
        }
    }
    p
}

/// Head, neck and shoulders: inside test in pixels.
fn body(x: f32, y: f32, w: f32, h: f32) -> bool {
    let cx = 0.5 * w;
    let head = ((x - cx) / (0.105 * h)).powi(2) + ((y - 0.40 * h) / (0.145 * h)).powi(2) < 1.0;
    let neck = (x - cx).abs() < 0.055 * h && y > 0.45 * h && y < 0.66 * h;
    // Shoulders: a rounded top from 0.62 h, half-width 0.36 h at the bottom.
    let t = ((y - 0.62 * h) / (0.38 * h)).clamp(0.0, 1.0);
    let half = 0.36 * h * (0.75 + 0.25 * t);
    let round = 0.12 * h;
    let torso = y > 0.62 * h && {
        let dx = (x - cx).abs();
        if dx < half - round {
            true
        } else {
            let (ex, ey) = (dx - (half - round), (0.62 * h + round) - y);
            ey <= 0.0 && dx < half || (ex * ex + ey * ey < round * round && dx < half)
        }
    };
    head || neck || torso
}

struct Scene {
    w: usize,
    h: usize,
    frame: Yuv,
    /// The room alone, luma 0..255.
    room_y: Vec<f32>,
    /// Exact alpha of the person, strands included.
    alpha: Vec<f32>,
    /// What the network would give: 384×224, 0..255.
    mask: Vec<u8>,
}

fn scene(w: usize, h: usize) -> Scene {
    let bg = room(w, h);
    let (wf, hf) = (w as f32, h as f32);
    let s = hf / 720.0;
    let mut solid = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0.0;
            for (dx, dy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                a += body(x as f32 + dx, y as f32 + dy, wf, hf) as u8 as f32 * 0.25;
            }
            solid[y * w + x] = a;
        }
    }
    // Hair strands: thin arcs off the top of the head, partly transparent.
    let mut alpha = solid.clone();
    let mut r = Rng(12345);
    for _ in 0..60 {
        let ang = -std::f32::consts::PI * (0.1 + 0.8 * r.next());
        let (hx, hy) = (
            0.5 * wf + 0.10 * hf * ang.cos(),
            0.40 * hf + 0.14 * hf * ang.sin(),
        );
        let len = (10.0 + 25.0 * r.next()) * s;
        let bend = (r.next() - 0.5) * 0.8;
        for k in 0..(len as usize * 3) {
            let t = k as f32 / 3.0;
            let a = ang + bend * t / len;
            let (px, py) = (hx + t * a.cos(), hy + t * a.sin());
            let (ix, iy) = (px as usize, py as usize);
            if ix < w && iy < h {
                let i = iy * w + ix;
                alpha[i] = alpha[i].max(0.6);
            }
        }
    }
    let skin = [0.80, 0.60, 0.48];
    let hair = [0.12, 0.08, 0.06];
    let mut rgb = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (xf, yf) = (x as f32, y as f32);
            let head = ((xf - 0.5 * wf) / (0.105 * hf)).powi(2)
                + ((yf - 0.40 * hf) / (0.145 * hf)).powi(2)
                < 1.0;
            let p = if (solid[i] == 0.0 && alpha[i] > 0.0) || (head && yf < 0.33 * hf) {
                hair
            } else if yf < 0.64 * hf {
                let shade = 1.0 - 0.25 * ((xf - 0.5 * wf) / (0.11 * hf)).abs().min(1.0);
                skin.map(|c| c * shade)
            } else {
                // Shirt: dark blue with light stripes.
                if ((xf - 0.5 * wf) / (14.0 * s)).floor() as i32 % 3 == 0 {
                    [0.55, 0.6, 0.75]
                } else {
                    [0.12, 0.16, 0.32]
                }
            };
            let a = alpha[i];
            rgb[i] = std::array::from_fn(|c| p[c] * a + bg[i][c] * (1.0 - a));
        }
    }
    // Webcam noise (indoor light): luma sigma 2.5, chroma 1.5. `quiet`: none.
    let mut nz = Rng(777);
    let quiet = std::env::args().any(|a| a == "quiet");
    let noise = |r: &mut Rng, s: f32| {
        if quiet {
            0.0
        } else {
            (r.next() + r.next() + r.next() - 1.5) * 2.0 * s
        }
    };
    let to_y = |c: [f32; 3]| (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) * 255.0;
    let mut f = Yuv {
        w,
        h,
        cw: w / 2,
        ch: h,
        y: vec![0; w * h],
        u: vec![0; w * h / 2],
        v: vec![0; w * h / 2],
    };
    for y in 0..h {
        for x in 0..w {
            f.y[y * w + x] = (to_y(rgb[y * w + x]) + noise(&mut nz, 2.5))
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        for x in 0..w / 2 {
            let (a, b) = (rgb[y * w + 2 * x], rgb[y * w + 2 * x + 1]);
            let c: [f32; 3] = std::array::from_fn(|k| (a[k] + b[k]) / 2.0);
            let u = 128.0 + (-0.168736 * c[0] - 0.331264 * c[1] + 0.5 * c[2]) * 255.0;
            let v = 128.0 + (0.5 * c[0] - 0.418688 * c[1] - 0.081312 * c[2]) * 255.0;
            f.u[y * w / 2 + x] = (u + noise(&mut nz, 1.5)).round().clamp(0.0, 255.0) as u8;
            f.v[y * w / 2 + x] = (v + noise(&mut nz, 1.5)).round().clamp(0.0, 255.0) as u8;
        }
    }
    // Network mask: area average of the solid body to 384×224, then a soft 3×3.
    let (mw, mh) = (SIZE.1, SIZE.0);
    let mut m = vec![0.0f32; mw * mh];
    for my in 0..mh {
        for mx in 0..mw {
            let (x0, x1) = (mx * w / mw, (mx + 1) * w / mw);
            let (y0, y1) = (my * h / mh, (my + 1) * h / mh);
            let mut a = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    a += solid[y * w + x];
                }
            }
            m[my * mw + mx] = a / ((x1 - x0) * (y1 - y0)) as f32;
        }
    }
    let k = [0.25, 0.5, 0.25];
    let mut t = m.clone();
    for my in 0..mh {
        for mx in 0..mw {
            let mut a = 0.0;
            for (d, kk) in k.iter().enumerate() {
                a += kk * m[my * mw + (mx + d).saturating_sub(1).min(mw - 1)];
            }
            t[my * mw + mx] = a;
        }
    }
    for my in 0..mh {
        for mx in 0..mw {
            let mut a = 0.0;
            for (d, kk) in k.iter().enumerate() {
                a += kk * t[(my + d).saturating_sub(1).min(mh - 1) * mw + mx];
            }
            m[my * mw + mx] = a;
        }
    }
    // `rough`: a network's error too: softer (one more 3×3 twice) and the outline off by up to 1.5 mask px, wavy.
    if std::env::args().any(|a| a == "rough") {
        for _ in 0..2 {
            let src = m.clone();
            for my in 0..mh {
                for mx in 0..mw {
                    let mut a = 0.0;
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let sx = (mx + dx).saturating_sub(1).min(mw - 1);
                            let sy = (my + dy).saturating_sub(1).min(mh - 1);
                            a += k[dx] * k[dy] * src[sy * mw + sx];
                        }
                    }
                    m[my * mw + mx] = a;
                }
            }
        }
        let src = m.clone();
        for my in 0..mh {
            for mx in 0..mw {
                let (fx, fy) = (mx as f32, my as f32);
                let dx = 1.0 * (fy * 0.21).sin() + 0.5 * (fy * 0.53 + 1.0).sin();
                let dy = 1.0 * (fx * 0.17 + 2.0).sin() + 0.5 * (fx * 0.47).sin();
                let (sx, sy) = (
                    (fx + dx).clamp(0.0, mw as f32 - 1.001),
                    (fy + dy).clamp(0.0, mh as f32 - 1.001),
                );
                let (x0, y0) = (sx as usize, sy as usize);
                let (ax, ay) = (sx - x0 as f32, sy - y0 as f32);
                let at = |x: usize, y: usize| src[y.min(mh - 1) * mw + x.min(mw - 1)];
                m[my * mw + mx] = (at(x0, y0) * (1.0 - ax) + at(x0 + 1, y0) * ax) * (1.0 - ay)
                    + (at(x0, y0 + 1) * (1.0 - ax) + at(x0 + 1, y0 + 1) * ax) * ay;
            }
        }
    }
    let mask = m.iter().map(|v| (v * 255.0).round() as u8).collect();
    let room_y = bg.iter().map(|c| to_y(*c)).collect();
    Scene {
        w,
        h,
        frame: f,
        room_y,
        alpha,
        mask,
    }
}

/// Signed distance in px to the person's outline (alpha 0.5): > 0 outside. Chamfer 3-4, two passes.
fn distance(alpha: &[f32], w: usize, h: usize) -> Vec<f32> {
    let side = |inside: bool| {
        let mut d = vec![1e9f32; w * h];
        for i in 0..w * h {
            if (alpha[i] >= 0.5) != inside {
                d[i] = 0.0;
            }
        }
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let mut v = d[i];
                if x > 0 {
                    v = v.min(d[i - 1] + 1.0)
                }
                if y > 0 {
                    v = v.min(d[i - w] + 1.0);
                    if x > 0 {
                        v = v.min(d[i - w - 1] + 1.414)
                    }
                    if x + 1 < w {
                        v = v.min(d[i - w + 1] + 1.414)
                    }
                }
                d[i] = v;
            }
        }
        for y in (0..h).rev() {
            for x in (0..w).rev() {
                let i = y * w + x;
                let mut v = d[i];
                if x + 1 < w {
                    v = v.min(d[i + 1] + 1.0)
                }
                if y + 1 < h {
                    v = v.min(d[i + w] + 1.0);
                    if x + 1 < w {
                        v = v.min(d[i + w + 1] + 1.414)
                    }
                    if x > 0 {
                        v = v.min(d[i + w - 1] + 1.414)
                    }
                }
                d[i] = v;
            }
        }
        d
    };
    let (out, inn) = (side(false), side(true));
    // `side(false)`: distance from background pixels to the person; `side(true)`: from person pixels to background.
    (0..w * h)
        .map(|i| if alpha[i] >= 0.5 { -inn[i] } else { out[i] })
        .collect()
}

/// The new kernel, as `blur::spread` gives it: Gaussian sigma and disc radius in image px.
fn kernel(kind: &str, s: f32, h: usize) -> (f32, f32) {
    match kind {
        "gauss" => ((1.0 + 4.0 * s) * 8.0 * h as f32 / 720.0, 0.0),
        _ => {
            let (sg, r) = blur::spread(s, h);
            (sg * 8.0, r * 8.0)
        }
    }
}

/// Room luma blurred without the person (weights 1 − alpha), at half size: the ideal background.
fn ideal(sc: &Scene, sigma: f32, radius: f32) -> Vec<f32> {
    let (w, h) = (sc.w / 2, sc.h / 2);
    let mut v = vec![0.0f32; w * h];
    let mut wt = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0.0;
            let mut b = 0.0;
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let i = (2 * y + dy) * sc.w + 2 * x + dx;
                let k = 1.0 - sc.alpha[i];
                a += sc.room_y[i] * k;
                b += k;
            }
            v[y * w + x] = a / 4.0;
            wt[y * w + x] = b / 4.0 + 1e-4;
        }
    }
    let conv = |x: &mut Vec<f32>| {
        // Gaussian, separable.
        let sg = sigma / 2.0;
        let r = (sg * 3.0).ceil() as isize;
        let k: Vec<f32> = (-r..=r)
            .map(|i| (-((i * i) as f32) / (2.0 * sg * sg)).exp())
            .collect();
        let sum: f32 = k.iter().sum();
        let mut t = vec![0.0f32; w * h];
        for y in 0..h {
            for xx in 0..w {
                let mut a = 0.0;
                for (j, kk) in k.iter().enumerate() {
                    let sx = (xx as isize + j as isize - r).clamp(0, w as isize - 1) as usize;
                    a += kk * x[y * w + sx];
                }
                t[y * w + xx] = a / sum;
            }
        }
        for y in 0..h {
            for xx in 0..w {
                let mut a = 0.0;
                for (j, kk) in k.iter().enumerate() {
                    let sy = (y as isize + j as isize - r).clamp(0, h as isize - 1) as usize;
                    a += kk * t[sy * w + xx];
                }
                x[y * w + xx] = a / sum;
            }
        }
        // Disc.
        let rr = radius / 2.0;
        if rr > 0.0 {
            let n = rr.ceil() as isize + 1;
            let mut taps = Vec::new();
            for dy in -n..=n {
                for dx in -n..=n {
                    let c = (rr + 0.5 - ((dx * dx + dy * dy) as f32).sqrt()).clamp(0.0, 1.0);
                    if c > 0.0 {
                        taps.push((dx, dy, c));
                    }
                }
            }
            let sum: f32 = taps.iter().map(|t| t.2).sum();
            let src = x.clone();
            for y in 0..h as isize {
                for xx in 0..w as isize {
                    let mut a = 0.0;
                    for &(dx, dy, c) in &taps {
                        let sx = (xx + dx).clamp(0, w as isize - 1) as usize;
                        let sy = (y + dy).clamp(0, h as isize - 1) as usize;
                        a += c * src[sy * w + sx];
                    }
                    x[y as usize * w + xx as usize] = a / sum;
                }
            }
        }
    };
    conv(&mut v);
    conv(&mut wt);
    v.iter().zip(&wt).map(|(a, b)| a / b).collect()
}

/// Output luma back to full range.
fn luma(out: &[u8], n: usize) -> Vec<f32> {
    out[..n]
        .iter()
        .map(|v| (*v as f32 - 16.0) * 255.0 / 220.0)
        .collect()
}

fn highpass(y: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut o = vec![0.0; w * h];
    for r in 1..h - 1 {
        for c in 1..w - 1 {
            let i = r * w + c;
            let m = (y[i - 1] + y[i + 1] + y[i - w] + y[i + w]) / 4.0;
            o[i] = y[i] - m;
        }
    }
    o
}

/// Output (limited 4:2:0) to an RGB crop, as PPM rows.
fn rgb_crop(
    out: &[u8],
    w: usize,
    h: usize,
    (x0, y0, cw, ch): (usize, usize, usize, usize),
    dst: &mut Vec<u8>,
    row: usize,
) {
    let (yp, uv) = out.split_at(w * h);
    let (up, vp) = uv.split_at(w * h / 4);
    let y = y0 + row;
    for x in x0..x0 + cw {
        let l = (yp[y * w + x] as f32 - 16.0) * 255.0 / 219.0;
        let u = (up[y / 2 * w / 2 + x / 2] as f32 - 128.0) * 255.0 / 224.0;
        let v = (vp[y / 2 * w / 2 + x / 2] as f32 - 128.0) * 255.0 / 224.0;
        let c = [
            l + 1.402 * v,
            l - 0.344136 * u - 0.714136 * v,
            l + 1.772 * u,
        ];
        dst.extend(c.map(|c| c.round().clamp(0.0, 255.0) as u8));
    }
    let _ = ch;
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = &a[0];
    let kind = a.get(1).map_or("disc", |s| s.as_str());
    std::fs::create_dir_all(dir).unwrap();
    let sc = scene(1280, 720);
    let (w, h) = (sc.w, sc.h);
    let d = distance(&sc.alpha, w, h);
    let hp_in = highpass(
        &sc.frame.y.iter().map(|v| *v as f32).collect::<Vec<_>>(),
        w,
        h,
    );
    let strengths = [0.0, 0.25, 0.5, 0.75, 1.0];
    let mut outs = Vec::new();
    println!(
        "{kind}: strength  fine   coarse leak   far    edge px  harm   halo   head   body   grid"
    );
    let yin: Vec<f32> = sc.frame.y.iter().map(|v| *v as f32).collect();
    for &s in &strengths {
        let mut out = vec![0; w * h * 3 / 2];
        blur::blur(&sc.frame, Some(&sc.mask), s, &mut out);
        let y = luma(&out, w * h);
        let hp = highpass(&y, w, h);
        let (mut ring, mut ring0, mut far, mut far0, mut harm, mut nh) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0);
        for i in 0..w * h {
            if d[i] >= 2.0 && d[i] <= 24.0 {
                ring += hp[i] * hp_in[i];
                ring0 += hp_in[i] * hp_in[i];
            }
            if d[i] > 120.0 {
                far += hp[i] * hp_in[i];
                far0 += hp_in[i] * hp_in[i];
            }
            if d[i] <= -2.0 && d[i] >= -12.0 {
                harm += (y[i] - sc.frame.y[i] as f32).abs();
                nh += 1;
            }
        }
        // Step from shoulder (shirt) to wall: rows through the shoulders' sides, both sides, 10–90 %.
        let mut widths = Vec::new();
        for r in [
            (0.80 * h as f32) as usize,
            (0.86 * h as f32) as usize,
            (0.92 * h as f32) as usize,
        ] {
            for dir in [-1isize, 1] {
                // Edge column: where d changes sign along the row.
                let row = &d[r * w..][..w];
                let mut e = w / 2;
                let mut c = w / 2;
                while c > 0 && c < w - 1 {
                    if row[c] > 0.0 {
                        e = c;
                        break;
                    }
                    c = (c as isize + dir) as usize;
                }
                let sample =
                    |k: isize| y[r * w + (e as isize + dir * k).clamp(0, w as isize - 1) as usize];
                // Person side well inside (−12) and background well outside (+40), averaged over 3 px.
                let inner = (sample(-14) + sample(-13) + sample(-12)) / 3.0;
                let outer = (sample(38) + sample(39) + sample(40)) / 3.0;
                let span = outer - inner;
                if span.abs() < 20.0 {
                    continue;
                }
                let at = |q: f32| {
                    (-12..=40)
                        .find(|&k| (sample(k) - inner) / span >= q)
                        .unwrap_or(40) as f32
                };
                widths.push(at(0.9) - at(0.1));
            }
        }
        let edge = widths.iter().sum::<f32>() / widths.len().max(1) as f32;
        // Error against the ideal background at half size.
        let (sg, rad) = kernel(kind, s, h);
        let id = ideal(&sc, sg, rad);
        let (w2, h2) = (w / 2, h / 2);
        // The whole edge, both sides, at full size: the ideal is the input with its room part blurred.
        let (mut bnd, mut nb, mut hb, mut nhb) = (0.0f32, 0, 0.0f32, 0);
        for i in 0..w * h {
            if d[i].abs() <= 12.0 {
                let (yy, xx) = (i / w / 2, i % w / 2);
                let want = sc.frame.y[i] as f32
                    - (1.0 - sc.alpha[i])
                        * (sc.room_y[i] - id[(yy.min(h / 2 - 1)) * (w / 2) + xx.min(w / 2 - 1)]);
                if i / w < h * 6 / 10 {
                    hb += (y[i] - want).abs();
                    nhb += 1;
                } else {
                    bnd += (y[i] - want).abs();
                    nb += 1;
                }
            }
        }
        let (mut halo, mut nhalo, mut grid, mut ngrid) = (0.0, 0, 0.0, 0);
        for yy in 0..h2 {
            for xx in 0..w2 {
                let mut o = 0.0;
                let mut dd = 0.0f32;
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let i = (2 * yy + dy) * w + 2 * xx + dx;
                    o += y[i] / 4.0;
                    dd = dd.max(d[i]).min(1e9);
                }
                let mn = [(0, 0), (0, 1), (1, 0), (1, 1)]
                    .iter()
                    .map(|(dy, dx)| d[(2 * yy + dy) * w + 2 * xx + dx])
                    .fold(f32::MAX, f32::min);
                let e = (o - id[yy * w2 + xx]).abs();
                if mn > 0.0 && dd <= 24.0 {
                    halo += e;
                    nhalo += 1;
                }
                if mn > 120.0 {
                    grid += e;
                    ngrid += 1;
                }
            }
        }
        // Out of focus, not washed out: fine detail (below ~9 px) removed, large shapes (~65 px) kept.
        let fin = band(&y, w, h, &d, 4) / band(&yin, w, h, &d, 4);
        let coarse = large(&y, w, h, &d, 32) / large(&yin, w, h, &d, 32);
        println!(
            "{:>12.0} %  {:.3}  {:.3}  {:.3}  {:.3}  {:>6.1}  {:>5.2}  {:>5.2}  {:>5.2}  {:>5.2}  {:>5.2}",
            s * 100.0,
            fin,
            coarse,
            ring / ring0,
            far / far0,
            edge,
            harm / nh as f32,
            halo / nhalo as f32,
            hb / nhb as f32,
            bnd / nb as f32,
            grid / ngrid as f32
        );
        outs.push(out);
    }
    // How much the room changes from one step to the next (mean luma difference far from the person): even steps are
    // equal numbers.
    let step: Vec<String> = outs
        .windows(2)
        .map(|p| {
            let (a, b) = (luma(&p[0], w * h), luma(&p[1], w * h));
            let (mut s, mut n) = (0.0, 0);
            for i in 0..w * h {
                if d[i] > 120.0 {
                    s += (a[i] - b[i]).abs();
                    n += 1;
                }
            }
            format!("{:.2}", s / n as f32)
        })
        .collect();
    println!(
        "change per step (0→25, 25→50, 50→75, 75→100 %): {}",
        step.join("  ")
    );
    // Pictures: the whole frame per strength (half size), and a crop of head and shoulder edge at full size.
    let crops = [
        ("head", (w / 2 - 200, 90, 400, 300)),
        ("shoulder", (w / 2 - 330, 400, 360, 300)),
    ];
    for (name, c) in crops {
        let mut img = format!(
            "P6\n{} {}\n255\n",
            c.2 * outs.len() + 8 * (outs.len() - 1),
            c.3
        )
        .into_bytes();
        for row in 0..c.3 {
            for (k, o) in outs.iter().enumerate() {
                if k > 0 {
                    img.extend(std::iter::repeat_n(255u8, 8 * 3));
                }
                rgb_crop(o, w, h, c, &mut img, row);
            }
        }
        std::fs::write(format!("{dir}/{kind}-{name}.ppm"), img).unwrap();
    }
    for (k, o) in outs.iter().enumerate() {
        let mut img = format!("P6\n{w} {h}\n255\n").into_bytes();
        for row in 0..h {
            rgb_crop(o, w, h, (0, 0, w, h), &mut img, row);
        }
        std::fs::write(
            format!("{dir}/{kind}-full-{:03}.ppm", (strengths[k] * 100.0) as u32),
            img,
        )
        .unwrap();
    }
    let hash = outs[0].iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x100000001b3)
    });
    println!("0 % output hash {hash:016x}");
    if a.iter().any(|s| s == "time") {
        for (w, h) in [(1280, 720), (1920, 1080)] {
            let sc = scene(w, h);
            let mut out = vec![0; w * h * 3 / 2];
            for &s in &strengths {
                let mut t = Vec::new();
                let mut cpu = 0.0;
                for _ in 0..300 {
                    let (t0, c0) = (Instant::now(), thread_cpu());
                    blur::blur(&sc.frame, Some(&sc.mask), s, &mut out);
                    t.push(t0.elapsed().as_secs_f64() * 1e3);
                    cpu += thread_cpu() - c0;
                }
                t.sort_by(f64::total_cmp);
                println!(
                    "{w}x{h} {:>3.0} %: p50 {:.2} ms  p99 {:.2} ms  CPU at 30 fps {:.1} % of a core",
                    s * 100.0,
                    t[150],
                    t[296],
                    cpu / 300.0 * 30.0 * 100.0
                );
            }
        }
    }
}

fn thread_cpu() -> f64 {
    let mut ts = libc_timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid pointer, CLOCK_THREAD_CPUTIME_ID = 3.
    unsafe { clock_gettime(3, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

#[repr(C)]
struct libc_timespec {
    tv_sec: i64,
    tv_nsec: i64,
}
unsafe extern "C" {
    fn clock_gettime(clk: i32, ts: *mut libc_timespec) -> i32;
}

/// Box mean of radius r (integral image), edges clamped by shrinking the box.
fn boxed(y: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut s = vec![0.0f64; (w + 1) * (h + 1)];
    for yy in 0..h {
        for xx in 0..w {
            s[(yy + 1) * (w + 1) + xx + 1] =
                y[yy * w + xx] as f64 + s[yy * (w + 1) + xx + 1] + s[(yy + 1) * (w + 1) + xx]
                    - s[yy * (w + 1) + xx];
        }
    }
    let mut o = vec![0.0; w * h];
    for yy in 0..h {
        for xx in 0..w {
            let (x0, x1) = (xx.saturating_sub(r), (xx + r + 1).min(w));
            let (y0, y1) = (yy.saturating_sub(r), (yy + r + 1).min(h));
            let a = s[y1 * (w + 1) + x1] - s[y0 * (w + 1) + x1] - s[y1 * (w + 1) + x0]
                + s[y0 * (w + 1) + x0];
            o[yy * w + xx] = (a / ((x1 - x0) * (y1 - y0)) as f64) as f32;
        }
    }
    o
}

/// RMS of the detail finer than a box of radius r, far from the person.
fn band(y: &[f32], w: usize, h: usize, d: &[f32], r: usize) -> f32 {
    let b = boxed(y, w, h, r);
    let (mut a, mut n) = (0.0f64, 0);
    for i in 0..w * h {
        if d[i] > 120.0 {
            a += ((y[i] - b[i]) as f64).powi(2);
            n += 1;
        }
    }
    (a / n as f64).sqrt() as f32
}

/// Standard deviation of the picture averaged over a box of radius r, far from the person.
fn large(y: &[f32], w: usize, h: usize, d: &[f32], r: usize) -> f32 {
    let b = boxed(y, w, h, r);
    let v: Vec<f64> = (0..w * h)
        .filter(|&i| d[i] > 120.0)
        .map(|i| b[i] as f64)
        .collect();
    let m = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32
}
