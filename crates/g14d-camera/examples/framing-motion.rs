//! `framing-motion`: how strongly the framed view zooms and moves for simulated heads (no recording needed).
use g14d_camera::framing::{FULL, Framer, Head};

/// Head centre and height at time `t`.
type Path = fn(f32) -> (f32, f32, f32);

fn main() {
    let cases: [(&str, Path); 9] = [
        ("hand at the head", |t| {
            (0.48, 0.55, if t % 6.0 < 1.5 { 0.6 } else { 0.42 })
        }),
        ("far, shifts", |t| {
            (
                if ((t / 5.0) as usize).is_multiple_of(2) {
                    0.4
                } else {
                    0.6
                },
                0.4,
                0.17,
            )
        }),
        ("laptop seat, still", |t| {
            (0.46 + 0.005 * (t * 1.9).sin(), 0.55, 0.5)
        }),
        ("laptop seat, shifts", |t| {
            (
                if ((t / 5.0) as usize).is_multiple_of(2) {
                    0.42
                } else {
                    0.58
                },
                0.55,
                0.5,
            )
        }),
        ("sits close, sways", |t| {
            (0.42 + 0.02 * (t * 1.9).sin(), 0.55, 0.45)
        }),
        ("talks and leans", |t| {
            (
                0.5 + 0.06 * (t * 0.9).sin(),
                0.5,
                0.35 + 0.04 * (t * 0.7).sin(),
            )
        }),
        ("shifts seat every 5 s", |t| {
            (
                if ((t / 5.0) as usize).is_multiple_of(2) {
                    0.4
                } else {
                    0.6
                },
                0.5,
                0.35,
            )
        }),
        ("far, walks across", |t| {
            (0.5 + 0.3 * (t * 0.5).sin(), 0.4, 0.15)
        }),
        ("near the edge", |t| {
            (0.25 + 0.01 * (t * 1.9).sin(), 0.6, 0.4)
        }),
    ];
    println!(
        "{:24} zoom  head h  off mean/max  pan p99/s  pan accel p99/s²  jerk p99/s³  zoom speed p99/s  moving %",
        ""
    );
    for (name, path) in cases {
        let (mut f, mut seed) = (Framer::default(), 7u32);
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65536.0 - 0.5
        };
        let (mut last, mut speed) = (FULL, 0.0f32);
        let (mut pan, mut acc, mut zoom, mut jerk) = (vec![], vec![], vec![], vec![]);
        let (mut before, mut far) = (0.0f32, 0.0f32);
        let (mut size, mut tall, mut off, mut moving, mut n) = (0.0, 0.0, 0.0, 0, 0);
        for i in 0..1800 {
            let (x, y, h) = path(i as f32 / 30.0);
            let h = h + 0.02 * noise();
            let head = Head {
                x: x + 0.008 * noise(),
                y: y + 0.015 * noise(),
                w: h * 0.43,
                h,
            };
            let v = f.step(Some(head), true, 1.0 / 30.0);
            // Shares of the shown picture: what the eye sees.
            let s = (v.x - last.x) / v.size * 30.0;
            if i > 0 {
                pan.push(s.abs());
                let a = (s - speed) * 30.0;
                acc.push(a.abs());
                jerk.push((a - before).abs() * 30.0);
                before = a;
                zoom.push((v.size / last.size).ln().abs() * 30.0);
                moving += (v != last) as usize;
            }
            (last, speed) = (v, s);
            if i > 150 {
                let p = v.place(head);
                size += 1.0 / v.size;
                tall += p.h;
                off += (p.x - 0.5).abs();
                far = far.max((p.x - 0.5).abs());
                n += 1;
            }
        }
        let q = |v: &mut Vec<f32>| {
            v.sort_by(f32::total_cmp);
            v[v.len() * 99 / 100]
        };
        let n = n as f32;
        println!(
            "{name:24} {:.2}  {:.2}    {:.3}/{far:.3}    {:.3}      {:.2}              {:.1}          {:.3}             {}",
            size / n,
            tall / n,
            off / n,
            q(&mut pan),
            q(&mut acc),
            q(&mut jerk),
            q(&mut zoom),
            moving * 100 / 1799
        );
    }
}
