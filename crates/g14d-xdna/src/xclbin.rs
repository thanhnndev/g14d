//! The part of an xclbin (`axlf`, `xrt/detail/xclbin.h`) the NPU host needs: the PDI of the kernel's CU, the
//! partition width, ops per cycle, and the kernel's argument layout (from the EMBEDDED_METADATA XML).
use crate::{Error, Result};

const MAGIC: &[u8; 8] = b"xclbin2\0";
/// `offsetof(struct axlf, m_sections)`: magic 8, signature length 4, reserved 28, key block 256, unique id 8,
/// header 152.
const SECTIONS_AT: usize = 456;
/// `m_header.m_numSections`: header at 304, the count at +144 (the header is padded to 152).
const NUM_SECTIONS_AT: usize = 304 + 144;
const SECTION_HEADER: usize = 40;

const EMBEDDED_METADATA: u32 = 2;
const IP_LAYOUT: u32 = 8;
const AIE_PARTITION: u32 = 32;

/// One kernel argument: where it sits in the command's register map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arg {
    pub name: String,
    pub offset: usize,
    pub size: usize,
    /// `addressQualifier="1"`: a buffer address (set from a BO), else a scalar.
    pub is_buffer: bool,
}

/// What the host takes from an xclbin.
#[derive(Clone, Debug)]
pub struct Xclbin {
    pub kernel: String,
    pub dpu_kernel_id: u64,
    /// `functional` attribute of the kernel → `cu_func` in the CU config.
    pub functional: u8,
    /// Index of the kernel's CU in IP_LAYOUT order (the CU mask bit).
    pub cu_index: u32,
    pub args: Vec<Arg>,
    pub pdi: Vec<u8>,
    pub column_width: u32,
    pub ops_per_cycle: u32,
}

fn rd<const N: usize>(b: &[u8], at: usize) -> Result<[u8; N]> {
    b.get(at..at + N)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| Error::msg(format!("xclbin: read past the end at {at:#x}")))
}
fn u16_at(b: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(rd(b, at)?))
}
fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(rd(b, at)?))
}
fn u64_at(b: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(rd(b, at)?))
}
fn slice(b: &[u8], at: usize, len: usize) -> Result<&[u8]> {
    b.get(
        at..at
            .checked_add(len)
            .ok_or_else(|| Error::msg("xclbin: bad length"))?,
    )
    .ok_or_else(|| Error::msg(format!("xclbin: {len} bytes at {at:#x} past the end")))
}
fn cstr_at(b: &[u8], at: usize) -> Result<String> {
    let s = b
        .get(at..)
        .ok_or_else(|| Error::msg("xclbin: string past the end"))?;
    let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    Ok(String::from_utf8_lossy(&s[..end]).into_owned())
}

fn sections(b: &[u8]) -> Result<Vec<(u32, &[u8])>> {
    if b.get(..8) != Some(MAGIC) {
        return Err(Error::msg("not an xclbin (no xclbin2 magic)"));
    }
    let n = u32_at(b, NUM_SECTIONS_AT)? as usize;
    if n > 0x10000 {
        return Err(Error::msg(format!("xclbin: {n} sections")));
    }
    (0..n)
        .map(|i| {
            let h = SECTIONS_AT + i * SECTION_HEADER;
            let kind = u32_at(b, h)?;
            let off = u64_at(b, h + 24)? as usize;
            let size = u64_at(b, h + 32)? as usize;
            Ok((kind, slice(b, off, size)?))
        })
        .collect()
}

/// Value of `attr="…"` inside one XML tag (`tag` is the text between `<` and `>`).
fn attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let key = format!(" {attr}=\"");
    let i = tag.find(&key)? + key.len();
    let rest = &tag[i..];
    Some(&rest[..rest.find('"')?])
}
fn num(s: &str) -> Option<u64> {
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

/// Tags `<name …>` of the XML in document order, as the text between `<` and `>`.
fn tags<'a>(xml: &'a str, name: &str) -> Vec<&'a str> {
    let open = format!("<{name} ");
    let mut out = Vec::new();
    let mut s = xml;
    while let Some(i) = s.find(&open) {
        let t = &s[i + 1..];
        let Some(end) = t.find('>') else { break };
        out.push(&t[..end]);
        s = &t[end..];
    }
    out
}

impl Xclbin {
    pub fn read(path: &std::path::Path) -> Result<Xclbin> {
        let b = std::fs::read(path).map_err(|e| Error::msg(format!("{}: {e}", path.display())))?;
        Xclbin::parse(&b, None).map_err(|e| Error::msg(format!("{}: {e}", path.display())))
    }

    /// Parse `b`; `kernel` picks the kernel by name (default: the first in the metadata).
    pub fn parse(b: &[u8], kernel: Option<&str>) -> Result<Xclbin> {
        let secs = sections(b)?;
        let find = |k: u32| {
            secs.iter()
                .find(|s| s.0 == k)
                .map(|s| s.1)
                .ok_or_else(|| Error::msg(format!("xclbin: no section of kind {k}")))
        };

        // ---- kernel metadata (XML) ----
        let xml = String::from_utf8_lossy(find(EMBEDDED_METADATA)?).into_owned();
        let mut chunks = xml.split("<kernel ").skip(1);
        let chunk = loop {
            let c = chunks
                .next()
                .ok_or_else(|| Error::msg(format!("xclbin: kernel {kernel:?} not in metadata")))?;
            let c = c.split("</kernel>").next().unwrap_or(c);
            let head = format!("<kernel {c}");
            let name = attr(&head, "name").unwrap_or("");
            if kernel.is_none_or(|k| k == name) {
                break head;
            }
        };
        let head = &chunk[..chunk.find('>').unwrap_or(chunk.len())];
        let name = attr(head, "name").unwrap_or("").to_string();
        let ext = tags(&chunk, "extended-data");
        let ext = ext
            .first()
            .ok_or_else(|| Error::msg("xclbin: kernel has no extended-data"))?;
        let dpu_kernel_id = attr(ext, "dpu_kernel_id")
            .and_then(num)
            .ok_or_else(|| Error::msg("xclbin: no dpu_kernel_id"))?;
        let functional = attr(ext, "functional").and_then(num).unwrap_or(0) as u8;
        let mut args = Vec::new();
        for t in tags(&chunk, "arg") {
            let get = |k| attr(t, k).and_then(num).map(|v| v as usize);
            args.push(Arg {
                name: attr(t, "name").unwrap_or("").to_string(),
                offset: get("offset").ok_or_else(|| Error::msg("xclbin: arg without offset"))?,
                size: get("size").ok_or_else(|| Error::msg("xclbin: arg without size"))?,
                is_buffer: attr(t, "addressQualifier") == Some("1"),
            });
        }

        // ---- CU index: position in IP_LAYOUT (struct ip_layout { i32 count; ip_data[] }, ip_data = 80 bytes,
        // name at +16, 64 bytes "kernel:instance") ----
        let ip = find(IP_LAYOUT)?;
        let count = u32_at(ip, 0)? as usize;
        let mut cu_index = None;
        for i in 0..count {
            let at = 8 + i * 80;
            let n = cstr_at(slice(ip, at + 16, 64)?, 0)?;
            if n.split(':').next() == Some(name.as_str()) {
                cu_index = Some(i as u32);
                break;
            }
        }
        let cu_index =
            cu_index.ok_or_else(|| Error::msg(format!("xclbin: no CU of kernel {name}")))?;

        // ---- AIE_PARTITION: struct aie_partition (184 bytes) ----
        let p = find(AIE_PARTITION)?;
        let ops_per_cycle = u32_at(p, 8)?;
        let column_width = u16_at(p, 32)? as u32; // info at 32: u16 column_width
        let (npdi, pdis_at) = (u32_at(p, 120)? as usize, u32_at(p, 124)? as usize); // aie_pdi array_offset
        let mut pdi = None;
        'pdis: for i in 0..npdi {
            let a = pdis_at + i * 96; // struct aie_pdi: uuid 16, pdi_image 8, cdo_groups 8, reserved 64
            let (img_len, img_at) = (u32_at(p, a + 16)? as usize, u32_at(p, a + 20)? as usize);
            let (ngrp, grp_at) = (u32_at(p, a + 24)? as usize, u32_at(p, a + 28)? as usize);
            for g in 0..ngrp {
                let c = grp_at + g * 96; // struct cdo_group: name 4, type 1, pad 3, pdi_id 8, kernel ids 8, …
                let (nk, k_at) = (u32_at(p, c + 16)? as usize, u32_at(p, c + 20)? as usize);
                for k in 0..nk {
                    if u64_at(p, k_at + k * 8)? == dpu_kernel_id {
                        pdi = Some(slice(p, img_at, img_len)?.to_vec());
                        break 'pdis;
                    }
                }
            }
        }
        let pdi = pdi.ok_or_else(|| {
            Error::msg(format!("xclbin: no PDI for kernel id {dpu_kernel_id:#x}"))
        })?;

        Ok(Xclbin {
            kernel: name,
            dpu_kernel_id,
            functional,
            cu_index,
            args,
            pdi,
            column_width,
            ops_per_cycle,
        })
    }

    /// Register-map size in 32-bit words: up to the end of the last argument (as XRT computes it).
    pub fn regmap_words(&self) -> usize {
        self.args
            .iter()
            .map(|a| a.offset + a.size)
            .max()
            .unwrap_or(0)
            / 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attrs() {
        let t = r#"arg name="bo0" addressQualifier="1" id="3" size="0x8" offset="0x14""#;
        assert_eq!(attr(t, "name"), Some("bo0"));
        assert_eq!(attr(t, "offset").and_then(num), Some(0x14));
        assert_eq!(attr(t, "id").and_then(num), Some(3));
        assert_eq!(attr(t, "missing"), None);
    }

    #[test]
    fn rejects_garbage() {
        assert!(Xclbin::parse(b"not an xclbin at all", None).is_err());
        assert!(Xclbin::parse(&[0u8; 8], None).is_err());
    }
}
