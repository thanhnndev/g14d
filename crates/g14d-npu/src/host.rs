//! The NPU host consumers use: one [`Design`] type over either backend.
//!
//! - feature `xdna`: [`g14d_xdna`], straight to the amdxdna driver (no libxrt, no extra thread, ~4 MB less RSS);
//! - feature `xrt`: the XRT shim ([`crate::xrt`]), kept as the fallback.
//!
//! With both features built in, `xdna` is used unless `G14D_NPU_HOST=xrt` is set in the environment (read at each
//! load). The API is the one `xrt::Design` had: load, add data buffers in argument order, dispatch.
use std::fmt;
use std::ops::Range;
use std::path::Path;

/// Error from the host (driver, XRT or file).
#[derive(Debug, Clone)]
pub struct Error(pub String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(feature = "xdna")]
impl From<g14d_xdna::Error> for Error {
    fn from(e: g14d_xdna::Error) -> Error {
        Error(e.to_string())
    }
}
#[cfg(feature = "xrt")]
impl From<crate::xrt::Error> for Error {
    fn from(e: crate::xrt::Error) -> Error {
        Error(e.0)
    }
}

/// Which backend [`Design`]'s loaders pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Xdna,
    Xrt,
}

/// The backend the next load uses: `xdna` when built in, unless `G14D_NPU_HOST=xrt` and `xrt` is built in too.
pub fn backend() -> Backend {
    let want_xrt = std::env::var_os("G14D_NPU_HOST").is_some_and(|v| v == "xrt");
    if cfg!(feature = "xdna") && !(cfg!(feature = "xrt") && want_xrt) {
        Backend::Xdna
    } else {
        Backend::Xrt
    }
}

enum Inner {
    #[cfg(feature = "xdna")]
    Xdna(Box<g14d_xdna::Design>),
    #[cfg(feature = "xrt")]
    Xrt(crate::xrt::Design),
}

/// A loaded design with its data buffers. Load once (tens of ms), dispatch many times. Dropping it closes the hw
/// context and, when it was the last user, the device (and its 64 MiB heap under `xdna`).
pub struct Design(Inner);

macro_rules! each {
    ($self:expr, $d:ident => $e:expr) => {
        match $self {
            #[cfg(feature = "xdna")]
            Inner::Xdna($d) => $e,
            #[cfg(feature = "xrt")]
            Inner::Xrt($d) => $e,
        }
    };
}

impl Design {
    /// mlir-aie xclbin + instruction stream file (`insts.bin`); kernel is usually `MLIR_AIE`.
    pub fn xclbin_insts(xclbin: &Path, insts: &Path, kernel: &str) -> Result<Design> {
        Ok(Design(match backend() {
            #[cfg(feature = "xdna")]
            Backend::Xdna => Inner::Xdna(Box::new(g14d_xdna::Design::xclbin_insts(
                xclbin, insts, kernel,
            )?)),
            #[cfg(feature = "xrt")]
            Backend::Xrt => Inner::Xrt(crate::xrt::Design::xclbin_insts(xclbin, insts, kernel)?),
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }))
    }

    /// mlir-aie full ELF (`aiecc --get-full-elf`); kernel is `"<device>:<runtime_sequence>"`, e.g. `main:run`.
    pub fn full_elf(elf: &Path, kernel: &str) -> Result<Design> {
        Ok(Design(match backend() {
            #[cfg(feature = "xdna")]
            Backend::Xdna => Inner::Xdna(Box::new(g14d_xdna::Design::full_elf(elf, kernel)?)),
            #[cfg(feature = "xrt")]
            Backend::Xrt => Inner::Xrt(crate::xrt::Design::full_elf(elf, kernel)?),
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }))
    }

    /// [`Self::full_elf`] with several kernels of the file in one context, on the same buffers: [`Self::select`] says
    /// which the next dispatches run. `priority` is an `AMDXDNA_QOS_*_PRIORITY`, 0 for the default. Feature `xdna` only.
    pub fn full_elf_entries(elf: &Path, kernels: &[&str], priority: u32) -> Result<Design> {
        #[cfg(feature = "xdna")]
        {
            let d = g14d_xdna::Design::full_elf_entries(elf, kernels, priority)?;
            Ok(Design(Inner::Xdna(Box::new(d))))
        }
        #[cfg(not(feature = "xdna"))]
        {
            let _ = (elf, kernels, priority);
            Err(Error("several kernels need the xdna feature".into()))
        }
    }

    /// The kernel the next dispatches run, an index into the ones given to [`Self::full_elf_entries`].
    pub fn select(&mut self, entry: usize) {
        match &mut self.0 {
            #[cfg(feature = "xdna")]
            Inner::Xdna(d) => d.select(entry),
            #[cfg(feature = "xrt")]
            Inner::Xrt(_) => assert_eq!(entry, 0),
        }
    }

    /// XRT recipe flow (xclbin + control ELF, as AMD's validate archive). XRT only.
    pub fn xclbin_elf(xclbin: &Path, elf: &Path, kernel: &str) -> Result<Design> {
        #[cfg(feature = "xrt")]
        {
            Ok(Design(Inner::Xrt(crate::xrt::Design::xclbin_elf(
                xclbin, elf, kernel,
            )?)))
        }
        #[cfg(not(feature = "xrt"))]
        {
            let _ = (xclbin, elf, kernel);
            Err(Error("xclbin + control ELF needs the xrt feature".into()))
        }
    }

    /// The backend this design was loaded with.
    pub fn backend(&self) -> Backend {
        match &self.0 {
            #[cfg(feature = "xdna")]
            Inner::Xdna(_) => Backend::Xdna,
            #[cfg(feature = "xrt")]
            Inner::Xrt(_) => Backend::Xrt,
        }
    }

    /// Add the next data buffer (argument order). Returns its index.
    pub fn add_buffer(&mut self, len: usize) -> Result<usize> {
        Ok(each!(&mut self.0, d => d.add_buffer(len)?))
    }
    pub fn buffer(&self, i: usize) -> &[u8] {
        each!(&self.0, d => d.buffer(i))
    }
    pub fn buffer_mut(&mut self, i: usize) -> &mut [u8] {
        each!(&mut self.0, d => d.buffer_mut(i))
    }

    /// Sync the buffers in `to_device` (bit i = buffer i), dispatch, wait, sync the buffers in `from_device` back.
    pub fn dispatch(&mut self, to_device: u64, from_device: u64, timeout_ms: u32) -> Result<()> {
        each!(&mut self.0, d => d.dispatch(to_device, from_device, timeout_ms).map_err(Error::from))
    }

    /// [`Self::dispatch`] with only parts of the buffers synced: (buffer, bytes), ends on 64-byte boundaries. XRT
    /// syncs the whole buffers.
    pub fn dispatch_ranges(
        &mut self,
        to_device: &[(usize, Range<usize>)],
        from_device: &[(usize, Range<usize>)],
        timeout_ms: u32,
    ) -> Result<()> {
        match &mut self.0 {
            #[cfg(feature = "xdna")]
            Inner::Xdna(d) => Ok(d.dispatch_ranges(to_device, from_device, timeout_ms)?),
            #[cfg(feature = "xrt")]
            Inner::Xrt(d) => {
                let mask =
                    |v: &[(usize, Range<usize>)]| v.iter().fold(0u64, |m, (i, _)| m | 1 << i);
                Ok(d.dispatch(mask(to_device), mask(from_device), timeout_ms)?)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_choice() {
        // Without the override the built-in preference holds.
        let b = backend();
        if cfg!(feature = "xdna") && std::env::var_os("G14D_NPU_HOST").is_none() {
            assert_eq!(b, Backend::Xdna);
        }
        if !cfg!(feature = "xdna") {
            assert_eq!(b, Backend::Xrt);
        }
    }
}
