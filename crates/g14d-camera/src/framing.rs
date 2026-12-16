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

/// The head's share of the shown height, how far down its centre sits, and the share it never exceeds.
const HEAD: f32 = 0.45;
const CENTRE: f32 = 0.45;
const LARGEST: f32 = 0.70;
/// The view's size: at most 1.5 times zoom, and always some zoom, because the full picture has no room to move in.
const CLOSEST: f32 = 0.67;
const WIDEST: f32 = 0.80;
/// Stiffness of the glide (about 1.5 s to arrive), and how long the head's position is averaged, in seconds.
const GLIDE: f32 = 3.4;
const CALM: f32 = 0.25;

impl View {
    fn on(h: Head) -> View {
        // Only the head's size decides the zoom, not where it is: moving sideways pans and does not zoom.
        let size = (h.h / HEAD)
            .clamp(CLOSEST, WIDEST)
            .max((h.h / LARGEST).min(1.0));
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
    speed: [f32; 3],
    goal: View,
    /// The head, averaged over the last moments.
    calm: Option<Head>,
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
            speed: [0.0; 3],
            goal: FULL,
            calm: None,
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
        match head {
            _ if !on => self.goal = FULL,
            None => {
                self.lost += dt;
                if self.lost > 2.0 {
                    self.goal = FULL;
                    self.calm = None;
                }
            }
            Some(h) => {
                self.lost = 0.0;
                let k = 1.0 - (-dt / CALM).exp();
                let c = self.calm.get_or_insert(h);
                for (a, b) in [
                    (&mut c.x, h.x),
                    (&mut c.y, h.y),
                    (&mut c.w, h.w),
                    (&mut c.h, h.h),
                ] {
                    *a += (b - *a) * k;
                }
                let t = View::on(*c);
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
        // Critically damped spring.
        const W: f32 = GLIDE;
        let v = [&mut self.view.x, &mut self.view.y, &mut self.view.size];
        let goal = [self.goal.x, self.goal.y, self.goal.size];
        for ((p, s), g) in v.into_iter().zip(&mut self.speed).zip(goal) {
            let a = W * W * (g - *p) - 2.0 * W * *s;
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
        for _ in 0..200 {
            f.step(None, true, 1.0 / 30.0);
        }
        assert_eq!(f.view, FULL);
    }

    #[test]
    fn centres_a_large_head_too() {
        // Close to the camera and off to the side: the view moves towards it without growing the head too much.
        let h = Head {
            x: 0.36,
            y: 0.55,
            w: 0.2,
            h: 0.42,
        };
        let p = View::on(h).place(h);
        assert!((p.x - 0.5).abs() < 0.06 && p.h <= LARGEST + 0.01, "{p:?}");
        // The usual seat at a laptop, a head half as tall as the picture: there is room to follow it.
        let at = |x| View::on(Head { x, h: 0.5, ..h });
        assert!((at(0.42).place(Head { x: 0.42, ..h }).x - 0.5).abs() < 0.01);
        assert!(at(0.58).x - at(0.42).x > 0.15 && at(0.58).size == at(0.42).size);
        // With room around it, it is centred.
        let h = Head {
            x: 0.4,
            h: 0.25,
            ..h
        };
        assert!((View::on(h).place(h).x - 0.5).abs() < 0.01);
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
