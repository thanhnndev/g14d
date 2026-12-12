//! Minimal WAV reader (PCM 16/24/32, float 32, WAVE_FORMAT_EXTENSIBLE) and float32 writer.
use std::{fs, io, path::Path};

pub struct Wav {
    pub rate: u32,
    pub channels: Vec<Vec<f32>>,
}

fn u16le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

pub fn read(path: &Path) -> io::Result<Wav> {
    let d = fs::read(path)?;
    let bad = |m: &str| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {m}", path.display()),
        )
    };
    if d.len() < 12 || &d[0..4] != b"RIFF" || &d[8..12] != b"WAVE" {
        return Err(bad("not RIFF/WAVE"));
    }
    let (mut fmt, mut data) = (None, None);
    let mut p = 12;
    while p + 8 <= d.len() {
        let id = &d[p..p + 4];
        let len = u32le(&d[p + 4..]) as usize;
        let body = &d[p + 8..(p + 8 + len).min(d.len())];
        match id {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        p += 8 + len + (len & 1);
    }
    let fmt = fmt.ok_or_else(|| bad("no fmt chunk"))?;
    let data = data.ok_or_else(|| bad("no data chunk"))?;
    let mut tag = u16le(fmt);
    let nch = u16le(&fmt[2..]) as usize;
    let rate = u32le(&fmt[4..]);
    let bits = u16le(&fmt[14..]);
    if tag == 0xFFFE {
        tag = u16le(&fmt[24..]);
    }
    let bps = bits as usize / 8;
    let n = data.len() / (bps * nch);
    let mut ch = vec![Vec::with_capacity(n); nch];
    for i in 0..n {
        for (c, v) in ch.iter_mut().enumerate() {
            let s = &data[(i * nch + c) * bps..];
            v.push(match (tag, bits) {
                (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
                (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                _ => return Err(bad(&format!("unsupported format tag {tag} bits {bits}"))),
            });
        }
    }
    Ok(Wav { rate, channels: ch })
}

pub fn write_mono_f32(path: &Path, rate: u32, x: &[f32]) -> io::Result<()> {
    let n = (x.len() * 4) as u32;
    let mut b = Vec::with_capacity(44 + x.len() * 4);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + n).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&n.to_le_bytes());
    for v in x {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, b)
}
