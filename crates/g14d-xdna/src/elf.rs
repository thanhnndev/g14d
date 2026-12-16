//! The part of an AIE2P "full ELF" (`aiecc --get-full-elf`, OS/ABI 69) the NPU host needs, read the way XRT's
//! `elf_aie_gen2` reads it (`xrt/src/runtime_src/core/common/api/xrt_elf.cpp`, `elf_patcher.cpp`):
//!
//! - kernels are `.group` sections: the group's signature symbol is the sub-kernel (`run`), whose `st_shndx` is
//!   (ab)used as the symbol index of the parent kernel function (`_Z4mainPcPcPcPc` → `main`); `main:run` names one;
//! - the control code of a kernel is its group's `.ctrltext*` sections, concatenated;
//! - PDIs are `.pdi.*` sections, keyed by name (every section of that name, concatenated);
//! - `.rela.dyn` entries patch the control code: type 5 (`shim_dma_48`) adds a buffer argument's address to a
//!   shim DMA buffer descriptor, type 8 (`address_64`) writes a PDI's device address; the argument may also be the
//!   symbol `control-packet`, the buffer with the group's `.ctrldata*` section;
//! - `.note.xrt.configuration` holds the partition size in columns.
use crate::{Error, Result};

const ELFOSABI_AIE2P: u8 = 69;
const SHT_SYMTAB: u32 = 2;
const SHT_GROUP: u32 = 17;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;

/// `patcher_symbol_type::shim_dma_48`.
pub const R_SHIM_DMA_48: u8 = 5;
/// `patcher_symbol_type::address_64`.
pub const R_ADDRESS_64: u8 = 8;

/// One patch in the control code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Patch {
    /// Add the address of buffer argument `arg` (+ `addend`) into the shim BD at `offset`.
    Arg {
        offset: usize,
        arg: usize,
        addend: u32,
    },
    /// Write the device address of PDI `pdi` (an index into [`FullElf::pdis`]) at `offset`.
    Pdi { offset: usize, pdi: usize },
    /// Add the address of the control packets ([`FullElf::packets`]) + `addend` into the shim BD at `offset`.
    Packets { offset: usize, addend: u32 },
}

/// One kernel of a full ELF, ready to load.
#[derive(Clone, Debug)]
pub struct FullElf {
    pub kernel: String,
    pub partition_columns: u32,
    /// Control code before patching.
    pub ctrl: Vec<u8>,
    /// (section name, bytes) of every PDI the control code loads.
    pub pdis: Vec<(String, Vec<u8>)>,
    pub patches: Vec<Patch>,
    /// Control packets (`aiecc --load-pdi-to-ctrl-pkt`): configuration the control code streams into the array with
    /// shim DMAs. Empty when the design has none.
    pub packets: Vec<u8>,
    /// ELF ABI major version ≥ 1: XRT then sends the preempt payload layout.
    pub group_elf: bool,
}

struct Sec<'a> {
    name: String,
    ty: u32,
    link: u32,
    info: u32,
    data: &'a [u8],
}

#[derive(Clone)]
struct Sym {
    name: String,
    ty: u8,
    shndx: u16,
}

fn u16_at(b: &[u8], at: usize) -> Result<u16> {
    b.get(at..at + 2)
        .map(|s| u16::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| Error::msg(format!("ELF: read past the end at {at:#x}")))
}
fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| Error::msg(format!("ELF: read past the end at {at:#x}")))
}
fn cstr(b: &[u8], at: usize) -> String {
    let s = b.get(at..).unwrap_or(&[]);
    let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    String::from_utf8_lossy(&s[..end]).into_owned()
}

/// `_Z4mainPcPcPcPc` → `main` (Itanium mangling of a plain function; XRT demangles and cuts at `(`).
fn kernel_name(mangled: &str) -> String {
    let Some(rest) = mangled.strip_prefix("_Z") else {
        return mangled.to_string();
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    match digits.parse::<usize>() {
        Ok(n) if rest.len() >= digits.len() + n => rest[digits.len()..digits.len() + n].to_string(),
        _ => mangled.to_string(),
    }
}

fn symbols(b: &[u8], sec: &Sec, strtab: &[u8]) -> Result<Vec<Sym>> {
    let _ = b;
    (0..sec.data.len() / 16)
        .map(|i| {
            let e = &sec.data[i * 16..i * 16 + 16];
            Ok(Sym {
                name: cstr(strtab, u32_at(e, 0)? as usize),
                ty: e[12] & 0xf,
                shndx: u16_at(e, 14)?,
            })
        })
        .collect()
}

impl FullElf {
    pub fn read(path: &std::path::Path, kernel: &str) -> Result<FullElf> {
        let b = std::fs::read(path).map_err(|e| Error::msg(format!("{}: {e}", path.display())))?;
        FullElf::parse(&b, kernel).map_err(|e| Error::msg(format!("{}: {e}", path.display())))
    }

    /// Parse `b` and pick `kernel` (`"main:run"`, or `"main"` if it has one sub-kernel).
    pub fn parse(b: &[u8], kernel: &str) -> Result<FullElf> {
        if b.get(..4) != Some(b"\x7fELF") || b.get(4) != Some(&1) || b.get(5) != Some(&1) {
            return Err(Error::msg("not a little-endian ELF32 file"));
        }
        if b[7] != ELFOSABI_AIE2P {
            return Err(Error::msg(format!(
                "ELF OS/ABI {} (want {ELFOSABI_AIE2P}, AIE2P)",
                b[7]
            )));
        }
        let group_elf = (b[8] >> 4) >= 1; // ABI version: major in the high nibble
        let shoff = u32_at(b, 0x20)? as usize;
        let shentsize = u16_at(b, 0x2e)? as usize;
        let shnum = u16_at(b, 0x30)? as usize;
        let shstrndx = u16_at(b, 0x32)? as usize;
        if shentsize != 40 || shnum == 0 {
            return Err(Error::msg("ELF: bad section headers"));
        }
        let raw: Vec<(u32, u32, u32, u32, u32, u32)> = (0..shnum)
            .map(|i| {
                let h = shoff + i * 40;
                Ok((
                    u32_at(b, h)?,      // name
                    u32_at(b, h + 4)?,  // type
                    u32_at(b, h + 16)?, // offset
                    u32_at(b, h + 20)?, // size
                    u32_at(b, h + 24)?, // link
                    u32_at(b, h + 28)?, // info
                ))
            })
            .collect::<Result<_>>()?;
        let data = |off: u32, size: u32| {
            b.get(off as usize..off as usize + size as usize)
                .ok_or_else(|| Error::msg("ELF: section past the end"))
        };
        let shstr = data(raw[shstrndx].2, raw[shstrndx].3)?;
        let secs: Vec<Sec> = raw
            .iter()
            .map(|&(n, ty, off, size, link, info)| {
                Ok(Sec {
                    name: cstr(shstr, n as usize),
                    ty,
                    link,
                    info,
                    data: if ty == 8 { &[] } else { data(off, size)? }, // SHT_NOBITS has no data
                })
            })
            .collect::<Result<_>>()?;
        let by_name = |n: &str| secs.iter().position(|s| s.name == n);

        // symtab (kernel / sub-kernel names)
        let st = secs
            .iter()
            .position(|s| s.ty == SHT_SYMTAB)
            .ok_or_else(|| Error::msg("ELF: no .symtab"))?;
        let symtab = symbols(b, &secs[st], secs[secs[st].link as usize].data)?;

        // groups → (kernel:subkernel, member sections)
        let mut want = None;
        let mut names = Vec::new();
        for (gi, g) in secs.iter().enumerate().filter(|(_, s)| s.ty == SHT_GROUP) {
            let sub = symtab
                .get(g.info as usize)
                .ok_or_else(|| Error::msg("ELF: group symbol out of range"))?;
            if sub.ty != STT_OBJECT {
                return Err(Error::msg("ELF: group symbol is not a sub-kernel object"));
            }
            let k = symtab
                .get(sub.shndx as usize)
                .filter(|k| k.ty == STT_FUNC)
                .ok_or_else(|| Error::msg("ELF: sub-kernel does not point to a kernel function"))?;
            let full = format!("{}:{}", kernel_name(&k.name), sub.name);
            let members: Vec<usize> = (1..g.data.len() / 4)
                .map(|i| u32_at(g.data, i * 4).map(|v| v as usize))
                .collect::<Result<_>>()?;
            names.push(full.clone());
            let hit = if kernel.contains(':') {
                full == kernel
            } else {
                full.split(':').next() == Some(kernel)
            };
            if hit {
                if want.is_some() && !kernel.contains(':') {
                    return Err(Error::msg(format!(
                        "ELF: kernel {kernel} has several sub-kernels"
                    )));
                }
                want = Some((gi, full, members));
            }
        }
        let (_gi, full, members) =
            want.ok_or_else(|| Error::msg(format!("ELF: no kernel {kernel} (have {names:?})")))?;

        // control code of the group, and where each member section starts in it
        let mut ctrl = Vec::new();
        let mut packets = Vec::new();
        let mut starts = std::collections::HashMap::new();
        for &m in &members {
            let s = secs
                .get(m)
                .ok_or_else(|| Error::msg("ELF: group member out of range"))?;
            if s.name.starts_with(".ctrltext") {
                starts.insert(m, ctrl.len());
                ctrl.extend_from_slice(s.data);
            } else if s.name.starts_with(".ctrldata") {
                if !packets.is_empty() {
                    return Err(Error::msg("ELF: several .ctrldata sections in one kernel"));
                }
                packets = s.data.to_vec();
            }
        }
        if ctrl.is_empty() {
            return Err(Error::msg(format!("ELF: kernel {full} has no .ctrltext")));
        }

        // relocations into this group's control code
        let mut pdis: Vec<(String, Vec<u8>)> = Vec::new();
        let mut patches = Vec::new();
        if let (Some(ds), Some(dstr), Some(rela)) =
            (by_name(".dynsym"), by_name(".dynstr"), by_name(".rela.dyn"))
        {
            let dynsym = symbols(b, &secs[ds], secs[dstr].data)?;
            for r in secs[rela].data.as_chunks::<12>().0 {
                let offset = u32_at(r, 0)? as usize;
                let info = u32_at(r, 4)?;
                let addend = u32_at(r, 8)?;
                let (symi, ty) = ((info >> 8) as usize, (info & 0xff) as u8);
                let sym = dynsym.get(symi).ok_or_else(|| {
                    Error::msg(format!("ELF: relocation symbol {symi} out of range"))
                })?;
                if !starts.contains_key(&(sym.shndx as usize)) {
                    continue; // another kernel's control code
                }
                // XRT uses the offset as is in the group's (concatenated) control code.
                if offset >= ctrl.len() {
                    return Err(Error::msg(format!(
                        "ELF: relocation offset {offset:#x} past the control code"
                    )));
                }
                match ty {
                    R_SHIM_DMA_48 if sym.name == "control-packet" => {
                        patches.push(Patch::Packets { offset, addend });
                    }
                    R_SHIM_DMA_48 => {
                        let arg = sym.name.parse::<usize>().map_err(|_| {
                            Error::msg(format!(
                                "ELF: argument symbol {:?} is not an index",
                                sym.name
                            ))
                        })?;
                        patches.push(Patch::Arg {
                            offset,
                            arg,
                            addend,
                        });
                    }
                    R_ADDRESS_64 if sym.name.contains("pdi") => {
                        let pdi = match pdis.iter().position(|p| p.0 == sym.name) {
                            Some(i) => i,
                            None => {
                                let bytes: Vec<u8> = secs
                                    .iter()
                                    .filter(|s| s.name == sym.name)
                                    .flat_map(|s| s.data.iter().copied())
                                    .collect();
                                if bytes.is_empty() {
                                    return Err(Error::msg(format!(
                                        "ELF: no PDI section {}",
                                        sym.name
                                    )));
                                }
                                pdis.push((sym.name.clone(), bytes));
                                pdis.len() - 1
                            }
                        };
                        patches.push(Patch::Pdi { offset, pdi });
                    }
                    t => {
                        return Err(Error::msg(format!(
                            "ELF: relocation type {t} for {:?} not supported (only shim_dma_48 and pdi address_64)",
                            sym.name
                        )));
                    }
                }
            }
        }

        // partition size: first note of .note.xrt.configuration (namesz, descsz, type, name, desc)
        let note = by_name(".note.xrt.configuration")
            .map(|i| secs[i].data)
            .ok_or_else(|| Error::msg("ELF: no .note.xrt.configuration"))?;
        let namesz = u32_at(note, 0)? as usize;
        let desc_at = 12 + namesz.div_ceil(4) * 4;
        let partition_columns = u32_at(note, desc_at)?;

        Ok(FullElf {
            kernel: full,
            partition_columns,
            ctrl,
            pdis,
            patches,
            packets,
            group_elf,
        })
    }
}

/// `symbol_patcher::patch_shim48`: add `patch` + the DDR→AIE offset (0x8000_0000) to the 48-bit address in words
/// 1–2 of a shim buffer descriptor.
pub fn patch_shim48(bd: &mut [u32], patch: u64) {
    let base = ((bd[2] as u64 & 0xFFFF) << 32) | bd[1] as u64;
    let base = base.wrapping_add(patch).wrapping_add(0x8000_0000);
    bd[1] = (base & 0xFFFF_FFFC) as u32;
    bd[2] = (bd[2] & 0xFFFF_0000) | (base >> 32) as u32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(kernel_name("_Z4mainPcPcPcPc"), "main");
        assert_eq!(kernel_name("_Z4flowPcPcPcPc"), "flow");
        assert_eq!(kernel_name("plain"), "plain");
    }

    #[test]
    fn shim48_matches_xrt() {
        // XRT: base = ((bd2 & 0xffff) << 32 | bd1) + patch + 0x80000000; bd1 = base & ~3; bd2 keeps its high half.
        let mut bd = [0u32, 0x0000_4600, 0xABCD_0000, 0];
        patch_shim48(&mut bd, 0x7f12_3456_7000);
        let want = 0x4600u64 + 0x7f12_3456_7000 + 0x8000_0000;
        assert_eq!(bd[1], (want & 0xFFFF_FFFC) as u32);
        assert_eq!(bd[2], 0xABCD_0000 | (want >> 32) as u32);
    }

    #[test]
    fn rejects_garbage() {
        assert!(FullElf::parse(b"not an elf", "main:run").is_err());
    }
}
