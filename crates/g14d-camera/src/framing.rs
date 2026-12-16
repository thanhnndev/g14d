//! Automatic framing: where the head is, read from the person mask (so it costs no second network), and a view that
//! glides after it. Positions are fractions of the full picture.

use crate::blur::Rows;
use crate::jpeg::Yuv;
use crate::segment::SIZE;

/// The head's box: centre, width and height (hair and chin included).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Head {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

/// Find the head in a person mask ([`SIZE`], 0..255): from the top of the person down to where the part seen so far is
/// as tall as a head of its width. Shoulders are wider, but come after that point.
pub fn head(mask: &[u8]) -> Option<Head> {
    let (h, w) = SIZE;
    let on = |v: &u8| (*v > 127) as u32;
    let count: Vec<u32> = mask.chunks(w).map(|r| r.iter().map(on).sum()).collect();
    if count.iter().sum::<u32>() < (w * h / 100) as u32 {
        return None;
    }
    // A raised finger or a speck of noise is not the top of a head.
    let top = count.iter().position(|c| *c >= (w / 40) as u32)?;
    let mut columns = vec![0u32; w];
    let mut area = 0;
    for y in top..h {
        for (c, v) in columns.iter_mut().zip(&mask[y * w..][..w]) {
            *c += on(v);
        }
        area += count[y];
        let tall = (y + 1 - top) as f32;
        let wide = area as f32 / tall;
        // Average width of an oval is 0.8 of its full width; heads are 1.3 times as tall as wide.
        if (tall < 1.3 * wide / 0.8 || tall < h as f32 / 14.0) && y + 1 < h {
            continue;
        }
        // The median column: an arm beside the head moves it less than the mean.
        let mut sum = 0;
        let x = columns.iter().position(|c| {
            sum += c;
            2 * sum >= area
        })?;
        let wide = (wide / 0.8).min(tall / 1.2);
        return Some(Head {
            x: (x as f32 + 0.5) / w as f32,
            y: (top as f32 + tall / 2.0) / h as f32,
            w: wide / w as f32,
            h: tall / h as f32,
        });
    }
    None
}

/// The part of the picture that is shown: centre, and height (= width) as a fraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    pub x: f32,
    pub y: f32,
    pub size: f32,
}

pub const FULL: View = View {
    x: 0.5,
    y: 0.5,
    size: 1.0,
};

/// What framing keeps constant: the head's share of the shown height (hair to chin), near or far, and how far down its
/// centre sits. The zoom is only the result.
const HEAD: f32 = 0.38;
const CENTRE: f32 = 0.45;
/// Close to the camera the head is larger than that already; the share it may grow to when zooming in to centre it.
const LARGEST: f32 = 0.58;
/// Smallest part of the picture shown: 2.5 times zoom, 432 of the webcam's 1080 lines.
const CLOSEST: f32 = 0.40;
/// The camera operator: stiffness of the pan and of the slower zoom, seconds the head's position and speed are averaged over, seconds to
/// ease into a move, and how far ahead of a walking person to aim.
const GLIDE: f32 = 4.0;
const ZOOM: f32 = 2.5;
const CALM: f32 = 0.25;
const EASE: f32 = 0.25;
const AHEAD: f32 = 0.7;
/// A hand at the head makes it look larger for a moment; its size is averaged over this many seconds.
const SIZED: f32 = 1.2;

impl View {
    fn on(h: Head) -> View {
        // A head off the middle can only be centred by a view small enough to move there.
        let centred = 2.0 * h.x.min(1.0 - h.x);
        let size = (h.h / HEAD)
            .min(centred)
            .max(h.h / LARGEST)
            .clamp(CLOSEST, 1.0);
        let edge = size / 2.0;
        View {
            x: h.x.clamp(edge, 1.0 - edge),
            y: (h.y + (0.5 - CENTRE) * size).clamp(edge, 1.0 - edge),
            size,
        }
    }

    /// A position in the full picture → in the view.
    pub fn place(&self, h: Head) -> Head {
        Head {
            x: (h.x - self.x) / self.size + 0.5,
            y: (h.y - self.y) / self.size + 0.5,
            w: h.w / self.size,
            h: h.h / self.size,
        }
    }
}

/// Follows the head: stays still for small movements, then glides.
pub struct Framer {
    pub view: View,
    /// The head of the last frame.
    pub head: Option<Head>,
    speed: [f32; 3],
    goal: View,
    /// The head, averaged over the last moments.
    calm: Option<Head>,
    /// Its averaged speed sideways, per second.
    walk: f32,
    /// The goal, eased into.
    aim: View,
    /// Seconds the head has been away from the goal, or missing.
    away: f32,
    /// The same for a small offset, which may stay longer before it is corrected.
    aside: f32,
    following: bool,
    lost: f32,
}

impl Default for Framer {
    fn default() -> Self {
        Framer {
            view: FULL,
            head: None,
            speed: [0.0; 3],
            goal: FULL,
            calm: None,
            walk: 0.0,
            aim: FULL,
            away: 0.0,
            aside: 0.0,
            following: false,
            lost: 0.0,
        }
    }
}

impl Framer {
    /// One frame of `dt` seconds. `on` false glides back to the full picture.
    pub fn step(&mut self, head: Option<Head>, on: bool, dt: f32) -> View {
        self.head = head;
        match head {
            _ if !on => self.goal = FULL,
            None => {
                self.lost += dt;
                if self.lost > 2.0 {
                    self.goal = FULL;
                    self.calm = None;
                    self.walk = 0.0;
                }
            }
            Some(h) => {
                self.lost = 0.0;
                let k = 1.0 - (-dt / CALM).exp();
                let c = self.calm.get_or_insert(h);
                let before = c.x;
                let slow = 1.0 - (-dt / SIZED).exp();
                for (a, b, k) in [
                    (&mut c.x, h.x, k),
                    (&mut c.y, h.y, k),
                    (&mut c.w, h.w, slow),
                    (&mut c.h, h.h, slow),
                ] {
                    *a += (b - *a) * k;
                }
                let q = 1.0 - (-dt / (2.0 * CALM)).exp();
                self.walk += ((c.x - before) / dt - self.walk) * q;
                // Small sways are not walking.
                let walk = self.walk.signum() * (self.walk.abs() - 0.03).max(0.0);
                let ahead = (walk * AHEAD).clamp(-0.12, 0.12);
                let t = View::on(Head {
                    x: (c.x + ahead).clamp(0.0, 1.0),
                    ..*c
                });
                let g = self.goal;
                let off = |a: View, place: f32, size: f32| {
                    (t.x - a.x).abs().max((t.y - a.y).abs()) > place * a.size
                        || (t.size / a.size).ln().abs() > size
                };
                self.away = if off(g, 0.05, 0.18) {
                    self.away + dt
                } else {
                    0.0
                };
                self.aside = if off(g, 0.025, 0.1) {
                    self.aside + dt
                } else {
                    0.0
                };
                // Once it moves it follows all the way, and rests when it has arrived.
                self.following = self.away > 0.25
                    || self.aside > 1.2
                    || self.following && off(self.view, 0.015, 0.04);
                if self.following {
                    self.goal = t;
                }
            }
        }
        // Ease into the move, then a critically damped spring: no jump in speed or in acceleration.
        let k = 1.0 - (-dt / EASE).exp();
        for (a, g) in [
            (&mut self.aim.x, self.goal.x),
            (&mut self.aim.y, self.goal.y),
            (&mut self.aim.size, self.goal.size),
        ] {
            *a += (g - *a) * k;
            if (g - *a).abs() < 1e-4 {
                *a = g;
            }
        }
        let v = [&mut self.view.x, &mut self.view.y, &mut self.view.size];
        let goal = [self.aim.x, self.aim.y, self.aim.size];
        for (((p, s), g), w) in v
            .into_iter()
            .zip(&mut self.speed)
            .zip(goal)
            .zip([GLIDE, GLIDE, ZOOM])
        {
            let a = w * w * (g - *p) - 2.0 * w * *s;
            *s += a * dt;
            *p += *s * dt;
            if (g - *p).abs() < 2e-4 && s.abs() < 1e-3 {
                (*p, *s) = (g, 0.0);
            }
        }
        // Positions and size move together: keep the view inside the picture on the way.
        let v = &mut self.view;
        v.size = v.size.clamp(CLOSEST, 1.0);
        let e = v.size / 2.0;
        v.x = v.x.clamp(e, 1.0 - e);
        v.y = v.y.clamp(e, 1.0 - e);
        *v
    }
}

/// Cut `v` out of one plane and scale it to w2 × h2.
fn cut(p: &[u8], (w, h): (usize, usize), v: View, (w2, h2): (usize, usize), out: &mut Vec<u8>) {
    out.resize(w2 * h2, 0);
    let x = (v.x - v.size / 2.0) * w as f32;
    let y = (v.y - v.size / 2.0) * h as f32;
    // Only the rows that are needed are widened.
    let first = (y as usize).saturating_sub(1);
    let last = ((y + v.size * h as f32).ceil() as usize + 1).min(h);
    let rows = Rows::cut(
        &p[first * w..last * w],
        w,
        (x, v.size * w as f32, w2),
        (y - first as f32, v.size * h as f32, h2),
    );
    for (r, o) in out.chunks_mut(w2).enumerate() {
        let (a, b, k) = rows.at(r);
        for ((o, a), b) in o.iter_mut().zip(a).zip(b) {
            *o = ((a * (16 - k) + b * k + 8) >> 4) as u8;
        }
    }
}

/// The view of a frame as a w × h 4:2:0 picture.
pub fn frame(f: &Yuv, v: View, (w, h): (usize, usize), out: &mut Yuv) {
    (out.w, out.h, out.cw, out.ch) = (w, h, w / 2, h / 2);
    cut(&f.y, (f.w, f.h), v, (w, h), &mut out.y);
    cut(&f.u, (f.cw, f.ch), v, (w / 2, h / 2), &mut out.u);
    cut(&f.v, (f.cw, f.ch), v, (w / 2, h / 2), &mut out.v);
}

/// The view of a person mask.
pub fn mask(m: &[u8], v: View, out: &mut Vec<u8>) {
    cut(m, (SIZE.1, SIZE.0), v, (SIZE.1, SIZE.0), out);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A head (ellipse) over shoulders.
    fn person(cx: f32, cy: f32, hw: f32) -> Vec<u8> {
        let (h, w) = SIZE;
        let mut m = vec![0; w * h];
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                let head = (dx / (hw / 2.0)).powi(2) + (dy / (hw * 0.65)).powi(2) < 1.0;
                let neck = dx.abs() < hw * 0.3 && dy > 0.0;
                let body = dy > hw * 0.9 && dx.abs() < hw * 1.3;
                m[y * w + x] = if head || neck || body { 255 } else { 0 };
            }
        }
        m
    }

    #[test]
    fn finds_the_head_over_the_shoulders() {
        let h = head(&person(150.0, 90.0, 50.0)).unwrap();
        assert!((h.x * 384.0 - 150.0).abs() < 3.0, "{h:?}");
        assert!((h.y * 224.0 - 90.0).abs() < 8.0, "{h:?}");
        assert!((h.h * 224.0 - 65.0).abs() < 12.0, "{h:?}");
        // From far away to close: the size is right, so the share can be.
        for hw in [22.0, 28.0, 40.0, 70.0] {
            let h = head(&person(200.0, 90.0, hw)).unwrap();
            assert!((h.h * 224.0 / (hw * 1.3) - 1.0).abs() < 0.2, "{hw}: {h:?}");
        }
        assert_eq!(head(&vec![0; SIZE.0 * SIZE.1]), None);
        // The whole picture is person: still an answer inside it.
        let h = head(&vec![255; SIZE.0 * SIZE.1]).unwrap();
        assert!(h.h <= 1.0 && h.w <= 1.0);
    }

    #[test]
    fn glides_stays_inside_and_rests() {
        let mut f = Framer::default();
        let h = Head {
            x: 0.2,
            y: 0.5,
            w: 0.1,
            h: 0.25,
        };
        let (mut last, mut step) = (f.view, 0.0f32);
        for _ in 0..240 {
            let v = f.step(Some(h), true, 1.0 / 30.0);
            let e = v.size / 2.0;
            assert!(v.x - e > -1e-5 && v.x + e < 1.0 + 1e-5 && v.y + e < 1.0 + 1e-5);
            step = step.max((v.x - last.x).abs());
            last = v;
        }
        assert!(step < 0.04, "{step}");
        let on = View::on(h);
        assert!((last.x - on.x).abs() < 0.01 && (last.size - on.size).abs() < 0.02);
        // Small movements change nothing.
        for i in 0..60 {
            let x = 0.2 + if i % 2 == 0 { 0.01 } else { -0.01 };
            assert_eq!(f.step(Some(Head { x, ..h }), true, 1.0 / 30.0), last);
        }
        // Nobody there: back to the full picture.
        for _ in 0..300 {
            f.step(None, true, 1.0 / 30.0);
        }
        assert_eq!(f.view, FULL);
    }

    #[test]
    fn centres_a_large_head_too() {
        // Close to the camera and off to the side: centred as far as the head's share allows.
        let h = Head {
            x: 0.42,
            y: 0.55,
            w: 0.2,
            h: 0.5,
        };
        let p = View::on(h).place(h);
        assert!((p.x - 0.5).abs() < 0.03 && p.h <= LARGEST + 0.01, "{p:?}");
    }

    #[test]
    fn near_or_far_the_head_has_the_same_share() {
        for h in [0.16, 0.2, 0.25, 0.3, 0.36] {
            let h = Head {
                x: 0.5,
                y: 0.45,
                w: 0.1,
                h,
            };
            let p = View::on(h).place(h);
            assert!(
                (p.h - HEAD).abs() < 0.01 && (p.x - 0.5).abs() < 0.01,
                "{p:?}"
            );
        }
    }

    #[test]
    fn cuts_the_right_part() {
        let (w, h) = (640, 360);
        let mut f = Yuv {
            w,
            h,
            cw: w / 2,
            ch: h,
            y: vec![0; w * h],
            u: vec![90; w * h / 2],
            v: vec![200; w * h / 2],
        };
        for (i, v) in f.y.iter_mut().enumerate() {
            *v = (i % w * 255 / w) as u8;
        }
        let mut o = Yuv::default();
        frame(&f, FULL, (w, h), &mut o);
        assert_eq!((&o.y[..], o.u[5], o.v[9]), (&f.y[..], 90, 200));
        let v = View {
            x: 0.25,
            y: 0.75,
            size: 0.5,
        };
        frame(&f, v, (w, h), &mut o);
        assert!(o.y[0] < 2 && (o.y[w - 1] as i32 - 127).abs() < 3);
    }
}
