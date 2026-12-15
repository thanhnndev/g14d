//! Liveness cues from one lit/dark IR pair and the face YuNet found in the lit frame (docs/face-unlock.md,
//! "Liveness"). Pure CPU arithmetic over the face box: no model, a fraction of a millisecond per pair.

use crate::camera::{H, W};
use crate::yunet::Face;

/// What one pair says about the face in it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Features {
    /// Mean grey in the face box, lit frame minus dark frame (how much of the face is the emitter's light).
    pub diff: f32,
    /// Standard deviation of the lit face box.
    pub sdev: f32,
    /// `diff` of the band around the face (box grown to 1.6×, box itself left out).
    pub ring: f32,
    /// Mean |horizontal| + |vertical| neighbour difference in the lit face box, over its mean.
    pub grad: f32,
    /// Nose tip patch over the mean of both cheek patches, lit frame.
    pub nose: f32,
    /// Brightest pixel over the patch mean around each eye, the larger of the two (corneal glint).
    pub glint: f32,
    /// Share of saturated (≥ 250) pixels in the lit face box.
    pub sat: f32,
}

fn clamp_box(x0: f32, y0: f32, x1: f32, y1: f32) -> (usize, usize, usize, usize) {
    let c = |v: f32, hi: usize| (v.max(0.0) as usize).min(hi);
    (c(x0, W), c(y0, H), c(x1, W), c(y1, H))
}

/// Mean of `img` over a box, `None` when empty.
fn box_mean(img: &[u8], (x0, y0, x1, y1): (usize, usize, usize, usize)) -> Option<f32> {
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let mut s = 0u64;
    for y in y0..y1 {
        s += img[y * W + x0..y * W + x1]
            .iter()
            .map(|&v| v as u64)
            .sum::<u64>();
    }
    Some(s as f32 / ((x1 - x0) * (y1 - y0)) as f32)
}

/// A square patch of half-size `r` around a point.
fn patch(p: (f32, f32), r: f32) -> (usize, usize, usize, usize) {
    clamp_box(p.0 - r, p.1 - r, p.0 + r + 1.0, p.1 + r + 1.0)
}

impl Features {
    /// `None` when the box is too small to say anything (under 8 pixels a side once clamped).
    pub fn measure(lit: &[u8], dark: &[u8], f: &Face) -> Option<Features> {
        let b = clamp_box(f.x, f.y, f.x + f.w, f.y + f.h);
        let (x0, y0, x1, y1) = b;
        if x1 <= x0 + 8 || y1 <= y0 + 8 {
            return None;
        }
        let (mut sl, mut sd, mut sl2, mut g, mut sat) = (0f64, 0f64, 0f64, 0f64, 0u32);
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * W + x;
                let l = lit[i] as f64;
                sl += l;
                sd += dark[i] as f64;
                sl2 += l * l;
                if lit[i] >= 250 {
                    sat += 1;
                }
                if x + 1 < x1 {
                    g += (lit[i] as i32 - lit[i + 1] as i32).unsigned_abs() as f64;
                }
                if y + 1 < y1 {
                    g += (lit[i] as i32 - lit[i + W] as i32).unsigned_abs() as f64;
                }
            }
        }
        let n = ((x1 - x0) * (y1 - y0)) as f64;
        let (ml, md) = (sl / n, sd / n);
        let sdev = (sl2 / n - ml * ml).max(0.0).sqrt();

        // The band around the face: grown box sums minus the face box sums.
        let (cx, cy) = (f.x + f.w / 2.0, f.y + f.h / 2.0);
        let gb = clamp_box(
            cx - 0.8 * f.w,
            cy - 0.8 * f.h,
            cx + 0.8 * f.w,
            cy + 0.8 * f.h,
        );
        let area = |(a, b2, c, d): (usize, usize, usize, usize)| ((c - a) * (d - b2)) as f32;
        let ring = match (box_mean(lit, gb), box_mean(dark, gb)) {
            (Some(gl), Some(gd)) if area(gb) > area(b) => {
                let (ga, fa) = (area(gb), area(b));
                let l = (gl * ga - ml as f32 * fa) / (ga - fa);
                let d = (gd * ga - md as f32 * fa) / (ga - fa);
                l - d
            }
            _ => 0.0,
        };

        // Landmarks: right eye, left eye, nose, right mouth, left mouth (image left = person's right).
        let k = f.kps;
        let r = (f.w / 16.0).max(2.0);
        let cheek = |e: (f32, f32), m: (f32, f32)| ((e.0 + m.0) / 2.0, (e.1 + m.1) / 2.0);
        let nose = box_mean(lit, patch(k[2], r)).unwrap_or(0.0);
        let cheeks = match (
            box_mean(lit, patch(cheek(k[0], k[3]), r)),
            box_mean(lit, patch(cheek(k[1], k[4]), r)),
        ) {
            (Some(a), Some(b2)) => (a + b2) / 2.0,
            _ => 0.0,
        };
        let glint_at = |e: (f32, f32)| {
            let p = patch(e, r);
            let m = box_mean(lit, p).unwrap_or(0.0);
            let (px0, py0, px1, py1) = p;
            let mut mx = 0u8;
            for y in py0..py1 {
                for x in px0..px1 {
                    mx = mx.max(lit[y * W + x]);
                }
            }
            mx as f32 / m.max(1.0)
        };

        Some(Features {
            diff: (ml - md) as f32,
            sdev: sdev as f32,
            ring,
            grad: (g / n / ml.max(1.0)) as f32,
            nose: nose / cheeks.max(1.0),
            glint: glint_at(k[0]).max(glint_at(k[1])),
            sat: sat as f32 / n as f32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(x: f32, y: f32, w: f32) -> Face {
        Face {
            x,
            y,
            w,
            h: w * 1.2,
            score: 0.9,
            kps: [
                (x + 0.3 * w, y + 0.4 * w),
                (x + 0.7 * w, y + 0.4 * w),
                (x + 0.5 * w, y + 0.6 * w),
                (x + 0.35 * w, y + 0.85 * w),
                (x + 0.65 * w, y + 0.85 * w),
            ],
        }
    }

    /// A lit frame with a bright textured disc, a black dark frame.
    fn frames() -> (Vec<u8>, Vec<u8>) {
        let mut lit = vec![10u8; W * H];
        for y in 0..H {
            for x in 0..W {
                let (dx, dy) = (x as f32 - 320.0, y as f32 - 200.0);
                if dx * dx + dy * dy < 110.0 * 110.0 {
                    lit[y * W + x] = 90 + ((x * 7 + y * 13) % 40) as u8;
                }
            }
        }
        (lit, vec![0u8; W * H])
    }

    #[test]
    fn lit_face_measures() {
        let (lit, dark) = frames();
        let f = Features::measure(&lit, &dark, &face(220.0, 100.0, 200.0)).unwrap();
        assert!(f.diff > 60.0 && f.sdev > 6.0, "{f:?}");
        assert!(f.ring < f.diff, "{f:?}");
        assert!(f.sat == 0.0);
        // a box off the frame says nothing
        assert!(Features::measure(&lit, &dark, &face(700.0, 500.0, 50.0)).is_none());
    }

    /// Cost per pair on the CPU, for the docs (`cargo test -p g14d-face --release liveness -- --nocapture`).
    #[test]
    fn cost() {
        let (lit, dark) = frames();
        let f = face(220.0, 100.0, 200.0);
        let n = 200;
        let t = std::time::Instant::now();
        for _ in 0..n {
            std::hint::black_box(Features::measure(&lit, &dark, std::hint::black_box(&f)));
        }
        eprintln!(
            "liveness::Features::measure, 200×240 face box: {:.1} µs per pair",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
    }
}
