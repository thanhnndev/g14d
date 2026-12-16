//! The person mask from frame to frame: what belongs to the person, and a mask that stays still where the picture does.
//! The numbers were chosen with `examples/mask-check.rs` on recorded frames.

use crate::segment::SIZE;

const W: usize = SIZE.1;
const H: usize = SIZE.0;
const N: usize = W * H;

/// Radius of the box that tells parts apart: a bridge thinner than this does not join two of them.
const CORE: usize = 6;
/// A part smaller than the largest one divided by this may be an object.
const SMALL: usize = 8;
/// Mean brightness change per frame that counts as movement of a part, and how fast it is forgotten (half in 1.5 s).
const MOVED: f32 = 0.02;
const FORGET: f32 = 0.985;
/// How much of a new mask is taken where nothing moves, and the growth with the brightness change above the noise.
const STILL: f32 = 0.15;
const GAIN: f32 = 60.0;
const NOISE: f32 = 0.008;

/// The mask of the frames so far, 0 (background) to 255, at the network's size.
#[derive(Default)]
pub struct Smooth {
    mask: Vec<f32>,
    shown: Vec<u8>,
    luma: Vec<f32>,
    /// Recent movement of every pixel.
    moved: Vec<f32>,
}

impl Smooth {
    /// Mix in a new mask and the picture (planar RGB in [0, 1]) it was made from.
    pub fn add(&mut self, new: &[u8], rgb: &[f32]) {
        assert!(new.len() == N && rgb.len() == 3 * N);
        let luma: Vec<f32> = (0..N)
            .map(|i| 0.3 * rgb[i] + 0.59 * rgb[N + i] + 0.11 * rgb[2 * N + i])
            .collect();
        let first = self.mask.is_empty();
        let motion = if first {
            self.moved = vec![0.0; N];
            vec![0.0; N]
        } else {
            let d: Vec<f32> = luma
                .iter()
                .zip(&self.luma)
                .map(|(a, b)| (a - b).abs())
                .collect();
            boxed(&d, 3)
        };
        // The webcam setting its exposure changes the whole picture; that is not movement of a part.
        let mean = |x: &[f32]| x.iter().sum::<f32>() / N as f32;
        let exposure = if first {
            0.0
        } else {
            2.0 * (mean(&luma) - mean(&self.luma)).abs()
        };
        self.luma = luma;
        for (a, b) in self.moved.iter_mut().zip(&motion) {
            *a = (*a * FORGET).max(*b - exposure);
        }
        let mut new = new.to_vec();
        drop_objects(&mut new, &self.moved);
        if first {
            self.mask = new.iter().map(|v| *v as f32).collect();
        } else {
            for ((m, n), d) in self.mask.iter_mut().zip(&new).zip(&motion) {
                *m += (*n as f32 - *m) * (STILL + GAIN * (d - NOISE).max(0.0)).min(1.0);
            }
        }
        self.shown.clear();
        self.shown.extend(self.mask.iter().map(|v| (v + 0.5) as u8));
    }

    /// Empty before the first mask.
    pub fn get(&self) -> &[u8] {
        &self.shown
    }

    pub fn reset(&mut self) {
        *self = Smooth::default();
    }
}

/// Mean over a square of 2r + 1 pixels, cut at the edges.
fn boxed(x: &[f32], r: usize) -> Vec<f32> {
    let pass = |x: &[f32], w: usize, h: usize| {
        let mut o = vec![0.0; w * h];
        for (y, row) in x.chunks(w).enumerate() {
            let (mut s, mut n) = (row[..r].iter().sum::<f32>(), r as f32);
            for i in 0..w {
                if i + r < w {
                    s += row[i + r];
                    n += 1.0;
                }
                if i > r {
                    s -= row[i - r - 1];
                    n -= 1.0;
                }
                o[i * h + y] = s / n;
            }
        }
        o
    };
    pass(&pass(x, W, H), H, W)
}

fn around(i: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (i % W, i / W);
    [
        (x > 0).then(|| i - 1),
        (x + 1 < W).then(|| i + 1),
        (y > 0).then(|| i - W),
        (y + 1 < H).then(|| i + W),
    ]
    .into_iter()
    .flatten()
}

/// Clear the parts that are small beside the person, joined to them by no more than a thin bridge, and have not moved:
/// a bag or a chair. Parts are found by their cores and grown back to the mask's edge together.
fn drop_objects(mask: &mut [u8], moved: &[f32]) {
    let hard: Vec<f32> = mask.iter().map(|v| (*v > 127) as u8 as f32).collect();
    let core = boxed(&hard, CORE);
    let mut part = vec![0usize; N];
    // Pixels and movement of every part; 0 is no part.
    let mut found = vec![(0usize, 0.0f32)];
    let mut queue = Vec::with_capacity(N);
    for s in 0..N {
        if part[s] != 0 || core[s] < 0.97 {
            continue;
        }
        let id = found.len();
        found.push((0, 0.0));
        part[s] = id;
        let mut next = queue.len();
        queue.push(s);
        while next < queue.len() {
            for j in around(queue[next]) {
                if part[j] == 0 && core[j] >= 0.97 {
                    part[j] = id;
                    queue.push(j);
                }
            }
            next += 1;
        }
    }
    let mut next = 0;
    while next < queue.len() {
        let i = queue[next];
        next += 1;
        let f = &mut found[part[i]];
        f.0 += 1;
        f.1 += moved[i];
        for j in around(i) {
            if part[j] == 0 && mask[j] > 8 {
                part[j] = part[i];
                queue.push(j);
            }
        }
    }
    let most = found.iter().map(|f| f.0).max().unwrap_or(0);
    let object: Vec<bool> = found
        .iter()
        .map(|&(n, m)| n > 0 && n * SMALL < most && m < MOVED * n as f32)
        .collect();
    for (m, p) in mask.iter_mut().zip(&part) {
        if object[*p] {
            *m = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A person (100 × 160) and a bag (30 × 30) joined by a bridge of 4 pixels.
    fn scene(bag: u8) -> Vec<u8> {
        let mut m = vec![0; N];
        for y in 0..H {
            for x in 0..W {
                if (100..200).contains(&x) && y >= 64 {
                    m[y * W + x] = 255;
                } else if (220..250).contains(&x) && y >= 190 || (200..220).contains(&x) && y >= 220
                {
                    m[y * W + x] = bag;
                }
            }
        }
        m
    }
    const BAG: usize = 205 * W + 235;
    const PERSON: usize = 150 * W + 150;

    #[test]
    fn a_still_object_is_background_and_a_moving_hand_is_not() {
        let grey = vec![0.5; 3 * N];
        let mut s = Smooth::default();
        s.add(&scene(255), &grey);
        assert_eq!((s.get()[PERSON], s.get()[BAG]), (255, 0));
        // The same shape, but the picture changes there: a hand. It stays when it is held still.
        let mut lit = grey.clone();
        for c in 0..3 {
            for y in 180..H {
                lit[(c * H + y) * W + 210..][..50].fill(0.7);
            }
        }
        s.add(&scene(255), &lit);
        for _ in 0..60 {
            s.add(&scene(255), &lit);
        }
        assert_eq!(s.get()[BAG], 255);
    }

    #[test]
    fn noise_is_held_and_movement_followed() {
        let grey = vec![0.5; 3 * N];
        let mut s = Smooth::default();
        s.add(&scene(0), &grey);
        s.add(&vec![0; N], &grey);
        assert!(s.get()[PERSON] > 200, "still picture: {}", s.get()[PERSON]);
        s.add(&vec![0; N], &vec![0.6; 3 * N]);
        assert_eq!(s.get()[PERSON], 0);
        s.reset();
        assert!(s.get().is_empty());
    }
}
