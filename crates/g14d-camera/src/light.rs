//! Portrait light: lifts the person's shadows and middle tones, strongest on the face, like a soft lamp in front of
//! them. Black stays black and white stays white, so nothing clips; how much depends on how dark the face is.

use crate::blur::Rows;
use crate::framing::Head;
use crate::jpeg::Yuv;
use crate::segment::SIZE;

/// The face brightness (0..255, full range) the light aims for.
const AIM: f32 = 155.0;
/// Light map cells.
const CELLS: (usize, usize) = (96, 56);

#[derive(Default)]
pub struct Light {
    /// Lift now, 0..1; follows its aim within about a second, so the picture never flickers.
    lift: f32,
    seen: bool,
    /// The face's mean brightness before the light.
    pub face: f32,
    map: Vec<u16>,
}

/// Mean brightness of the person inside the head box.
fn brightness(f: &Yuv, mask: &[u8], h: Head) -> Option<f32> {
    let (mut sum, mut n) = (0u32, 0u32);
    for i in 0..24 {
        for j in 0..24 {
            let x = h.x + h.w * (i as f32 / 23.0 - 0.5) * 0.7;
            let y = h.y + h.h * (j as f32 / 23.0 - 0.5) * 0.7;
            if !(0.0..1.0).contains(&x) || !(0.0..1.0).contains(&y) {
                continue;
            }
            let at = |w: usize, h: usize| (y * h as f32) as usize * w + (x * w as f32) as usize;
            if mask[at(SIZE.1, SIZE.0)] > 127 {
                sum += f.y[at(f.w, f.h)] as u32;
                n += 1;
            }
        }
    }
    (n > 60).then(|| sum as f32 / n as f32)
}

impl Light {
    /// Light the frame in place. `strength` 0..1; `dt` seconds since the last frame.
    pub fn apply(&mut self, f: &mut Yuv, mask: &[u8], head: Option<Head>, strength: f32, dt: f32) {
        if let Some(b) = head.and_then(|h| brightness(f, mask, h)) {
            self.face = b;
            // y + lift · y · (255 − y) / 255 reaches the aim; always a little, so the switch is seen to work.
            let need = (AIM - b) * 255.0 / (b * (255.0 - b)).max(1.0);
            let aim = strength * need.clamp(0.15, 1.0);
            let k = if self.seen { (dt / 0.7).min(1.0) } else { 1.0 };
            self.lift += (aim - self.lift) * k;
            self.seen = true;
        }
        let Some(h) = head else { return };
        // The map: person × a wide glow around the head (a third of the light reaches the whole body).
        let (mw, mh) = CELLS;
        let mut m = vec![0.0f32; mw * mh];
        crate::image::shrink(mask, SIZE.1, SIZE.0, mw, mh, &mut m);
        crate::blur::gauss(&mut m, mw, mh, 0.8);
        let lift = self.lift;
        self.map.clear();
        self.map.extend(m.iter().enumerate().map(|(i, m)| {
            let x = ((i % mw) as f32 + 0.5) / mw as f32 - h.x;
            let y = ((i / mw) as f32 + 0.5) / mh as f32 - h.y;
            let d = (x / h.w).powi(2) + (y / h.h).powi(2);
            let glow = 0.33 + 0.67 * (-d / 1.6).exp();
            (m * glow * lift + 0.5) as u16
        }));
        let (w, hh) = (f.w, f.h);
        let rows = Rows::new(&self.map, CELLS, (w, hh));
        for (r, y) in f.y.chunks_mut(w).enumerate() {
            let (a, b, k) = rows.at(r);
            lift_row(y, a, b, k);
        }
        // Colour grows with the light, or the face would look washed out.
        let rows = Rows::new(&self.map, CELLS, (f.cw, f.ch));
        for c in [&mut f.u, &mut f.v] {
            for (r, c) in c.chunks_mut(f.cw).enumerate() {
                let (a, b, k) = rows.at(r);
                for ((c, a), b) in c.iter_mut().zip(a).zip(b) {
                    let m = ((a * (16 - k) + b * k) >> 4) as i16;
                    let d = *c as i16 - 128;
                    *c = (128 + d + ((d * (m >> 1)) >> 9)).clamp(0, 255) as u8;
                }
            }
        }
    }
}

fn lift_row(y: &mut [u8], a: &[u16], b: &[u16], k: u16) {
    for ((y, a), b) in y.iter_mut().zip(a).zip(b) {
        let m = (a * (16 - k) + b * k) >> 4;
        let v = *y as u16;
        // v(255 − v)/255 is at most 64, times m ≤ 255: fits.
        let room = (v * (255 - v) + 128) >> 8;
        *y = (v + ((room * m + 128) >> 8)).min(255) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifts_the_person_only_and_keeps_black_and_white() {
        let (w, h) = (1280, 720);
        let mut f = Yuv {
            w,
            h,
            cw: w / 2,
            ch: h / 2,
            y: vec![70; w * h],
            u: vec![110; w * h / 4],
            v: vec![150; w * h / 4],
        };
        let mid = h / 2 * w + w / 2;
        (f.y[mid], f.y[mid + 1]) = (0, 255);
        let head = Head {
            x: 0.5,
            y: 0.5,
            w: 0.16,
            h: 0.37,
        };
        let mut mask = vec![0; SIZE.0 * SIZE.1];
        for r in mask.chunks_mut(SIZE.1) {
            r[130..254].fill(255);
        }
        let mut l = Light::default();
        l.apply(&mut f, &mask, Some(head), 1.0, 0.033);
        assert_eq!((f.y[mid], f.y[mid + 1]), (0, 255));
        assert!(f.y[mid + 9] > 110, "{}", f.y[mid + 9]);
        assert!(f.y[mid + 9] > f.y[w / 2] && f.y[w / 2] > 72);
        assert_eq!((f.y[100], f.u[10], f.v[10]), (70, 110, 150));
        assert!(f.v[h / 4 * w / 2 + w / 4] > 150);
        // A bright face gets little.
        f.y.fill(170);
        let mut l = Light::default();
        l.apply(&mut f, &mask, Some(head), 1.0, 0.033);
        assert!((171..182).contains(&f.y[mid]), "{}", f.y[mid]);
    }
}
