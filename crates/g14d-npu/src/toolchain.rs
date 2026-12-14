//! The native NPU build tools: Peano `clang++` (AIE2P kernels) and `aiecc` (MLIR → xclbin + insts, or full ELF).
//! Both are native binaries shipped inside the `mlir_aie` / `llvm-aie` wheels; nothing here runs Python.
//!
//! One location for the whole project: `$G14D_NPU_TOOLCHAIN`, else `~/.local/share/g14d/npu/mlir-aie-venv`
//! (mlir-aie 1.5.0 + llvm-aie 22, installed with the user's approval; build-time only, never shipped).
use std::path::{Path, PathBuf};
use std::process::Command;

pub const DEFAULT_REL: &str = ".local/share/g14d/npu/mlir-aie-venv";

#[derive(Debug, Clone)]
pub struct Toolchain {
    /// `.../site-packages/mlir_aie`
    pub mlir_aie: PathBuf,
    /// `.../site-packages/llvm-aie`
    pub peano: PathBuf,
}

impl Toolchain {
    /// Find the toolchain under `$G14D_NPU_TOOLCHAIN` or the default location.
    pub fn discover() -> Result<Toolchain, String> {
        let root = match std::env::var_os("G14D_NPU_TOOLCHAIN") {
            Some(p) => PathBuf::from(p),
            None => {
                PathBuf::from(std::env::var_os("HOME").ok_or("HOME not set")?).join(DEFAULT_REL)
            }
        };
        Self::at(&root)
    }

    /// `root` is the venv (or any prefix) holding `lib/python*/site-packages/{mlir_aie,llvm-aie}`.
    pub fn at(root: &Path) -> Result<Toolchain, String> {
        let lib = root.join("lib");
        let entries = std::fs::read_dir(&lib).map_err(|e| format!("{}: {e}", lib.display()))?;
        for e in entries.flatten() {
            let sp = e.path().join("site-packages");
            let (m, p) = (sp.join("mlir_aie"), sp.join("llvm-aie"));
            if m.join("bin/aiecc").is_file() && p.join("bin/clang++").is_file() {
                return Ok(Toolchain {
                    mlir_aie: m,
                    peano: p,
                });
            }
        }
        Err(format!("no mlir_aie + llvm-aie under {}", lib.display()))
    }

    pub fn aiecc(&self) -> PathBuf {
        self.mlir_aie.join("bin/aiecc")
    }
    pub fn clang(&self) -> PathBuf {
        self.peano.join("bin/clang++")
    }

    /// Flags for an AIE2P (Strix / Krackan) kernel, as the face research build used them.
    pub fn kernel_flags(&self) -> Vec<String> {
        let m = self.mlir_aie.display();
        let mut v: Vec<String> = vec![
            format!("-I{m}/include"),
            format!("-I{m}/aie_runtime_lib/AIE2P"),
        ];
        v.extend(
            [
                "-std=c++20",
                "-O2",
                "-DNDEBUG",
                "-Wno-parentheses",
                "-Wno-attributes",
                "-Wno-macro-redefined",
                "-Wno-empty-body",
                "-Wno-deprecated-declarations",
                "-D__AIE_API_AIE_ADF_HPP__",
                "--target=aie2p-none-unknown-elf",
                "-ffunction-sections",
                "-fdata-sections",
                "-fstack-size-section",
            ]
            .map(String::from),
        );
        v
    }

    /// Compile one kernel source to `out` (object file): [`Self::kernel_flags`] (target aie2p, the IRON flag set)
    /// plus `extra` (any `-D` / `-I` / `-O` flags; later flags win).
    pub fn compile_kernel(&self, src: &Path, out: &Path, extra: &[String]) -> Result<(), String> {
        let st = self
            .guarded(&self.clang())
            .args(self.kernel_flags())
            .args(extra)
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(out)
            .status()
            .map_err(|e| e.to_string())?;
        if st.success() {
            Ok(())
        } else {
            Err(format!("clang++ failed on {}", src.display()))
        }
    }

    /// `aiecc` in `dir` on `mlir` (kernel objects referenced by `link_with` must be in `dir`) → full ELF `elf_name`.
    pub fn build_full_elf(
        &self,
        dir: &Path,
        mlir: &str,
        elf_name: &str,
    ) -> Result<PathBuf, String> {
        self.build_full_elf_with(dir, mlir, elf_name, &[])
    }

    /// [`Self::build_full_elf`] with extra aiecc flags (e.g. `--no-progress`, a device cache), placed before `mlir`.
    pub fn build_full_elf_with(
        &self,
        dir: &Path,
        mlir: &str,
        elf_name: &str,
        extra: &[&str],
    ) -> Result<PathBuf, String> {
        let name = format!("--full-elf-name={elf_name}");
        let mut args = vec!["--get-full-elf", name.as_str()];
        args.extend_from_slice(extra);
        args.push(mlir);
        self.aiecc_run(dir, &args)?;
        Ok(dir.join(elf_name))
    }

    /// `aiecc` in `dir` on `mlir` → (`final.xclbin`, `insts.bin`), kernel name `MLIR_AIE`.
    pub fn build_xclbin(&self, dir: &Path, mlir: &str) -> Result<(PathBuf, PathBuf), String> {
        self.aiecc_run(
            dir,
            &[
                "--xclbin-name=final.xclbin",
                "--npu-insts-name=insts.bin",
                "--xclbin-kernel-name=MLIR_AIE",
                "--get-xclbin",
                "--get-npu-insts",
                mlir,
            ],
        )?;
        Ok((dir.join("final.xclbin"), dir.join("insts.bin")))
    }

    fn aiecc_run(&self, dir: &Path, args: &[&str]) -> Result<(), String> {
        let log = dir.join("aiecc.log");
        let f = std::fs::File::create(&log).map_err(|e| e.to_string())?;
        let st = self
            .guarded(&self.aiecc())
            .current_dir(dir)
            .arg(format!("--peano={}", self.peano.display()))
            .args(args)
            .stdout(f.try_clone().map_err(|e| e.to_string())?)
            .stderr(f)
            .status()
            .map_err(|e| e.to_string())?;
        if st.success() {
            Ok(())
        } else {
            Err(format!("aiecc failed, see {}", log.display()))
        }
    }

    /// A command with the toolchain bins first on PATH (then the system: `xclbinutil` from `xrt`, only for the
    /// legacy [`Self::build_xclbin`]) and no Python
    /// environment. aiecc and Peano do not call Python (checked on the face branch with a trapping `python3`).
    fn guarded(&self, prog: &Path) -> Command {
        let mut c = Command::new(prog);
        let path = format!(
            "{}:{}:/usr/bin:/bin",
            self.mlir_aie.join("bin").display(),
            self.peano.join("bin").display()
        );
        c.env("PATH", path)
            .env_remove("PYTHONPATH")
            .env_remove("VIRTUAL_ENV");
        c
    }
}
