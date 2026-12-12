# Draft: packaging report for `xrt-plugin-amdxdna` (not filed)

Status: **draft for review, not filed.** Where to file: the Arch package is in `extra`, so the Arch GitLab issue
tracker for `archlinux/packaging/packages/xrt-plugin-amdxdna`; CachyOS rebuilds it (`xrt 1:2.25.0-2.1`), so a short
note to CachyOS may also help. Check first whether a newer `xrt-plugin-amdxdna` already fixed it.

---

**Title:** `xrt-plugin-amdxdna` 1:2.21.75 fails to load with `xrt` 1:2.25.0 (undefined symbol), `xrt-smi` sees no NPU

**Packages**

- `xrt 1:2.25.0` (installed from CachyOS as `1:2.25.0-2.1`; `xrt-smi` build hash `3923b2b5be55dfea72dee3c49d5cf13c02eda25a`)
- `xrt-plugin-amdxdna 1:2.21.75`

**System:** Ryzen AI 9 HX 370 (Strix, NPU `1022:17f0` rev `10`), kernel 7.3.8 with the in-tree `amdxdna` driver
(0.10.0), firmware `amdnpu/17f0_10/npu_7.sbin`, `/dev/accel/accel0` present.

**Problem.** With both packages installed from the repos, `xrt-smi examine` lists 0 devices. The plugin
`libxrt_driver_xdna.so` fails to load because it needs a symbol that XRT 2.25 no longer exports:

```
undefined symbol: _ZN8xrt_core7elf_int18get_partition_sizeERKN3xrt3elfE
  (xrt_core::elf_int::get_partition_size(xrt::elf const&))
```

XRT 2.25 exports `xrt::elf::get_partition_size()` instead. The plugin 2.21.75 was built against an older XRT, and the
`depends` of the package do not pin the XRT version, so the mismatch is not caught at install time.

**Steps to reproduce**

1. Install `xrt` and `xrt-plugin-amdxdna` from the repos on a Strix/Krackan machine with `amdxdna` loaded.
2. `xrt-smi examine` → no devices.
3. `LD_DEBUG=symbols` or `ldd -r /usr/lib/libxrt_driver_xdna.so.2` → the undefined symbol above.

**Fix that works here.** Rebuild the userspace plugin from `amd/xdna-driver` with its XRT submodule set to the exact
commit the repo `xrt` was built from:

- `amd/xdna-driver` at `c2cb4244adb2db6262e8225d84204f173a799310` (its XRT submodule is the 2.25 branch point)
- XRT submodule checked out at `3923b2b5be55dfea72dee3c49d5cf13c02eda25a`
- only the userspace shim (`libxrt_driver_xdna.so`), no kernel module (the in-tree `amdxdna` is used)
- `-Werror` stripped for GCC 15+

PKGBUILD: <https://github.com/thanhnndev/g14d/blob/main/packaging/xrt-plugin-amdxdna/PKGBUILD> (based on the existing
Arch PKGBUILD). With it installed as `1:2.25.0-100`, `xrt-smi examine` reports:

```
NPU Firmware Version : 1.1.2.64
|[0000:66:00.1]  |NPU Strix  |aie2p         |6x8       |
```

**Suggestions**

1. Rebuild `xrt-plugin-amdxdna` against the current `xrt` (from the `xdna-driver` commit matching XRT 2.25).
2. Pin the dependency (`depends=('xrt=1:2.25.0')` or a `>=`/`<` range) so the two packages move together.
3. Possibly worth a note in the package or the wiki: `xrt-smi` locks 64 MB, so with the default 8 MB memlock limit it
   fails with `mmap ... failed (err=-11)` even once the plugin loads; `ulimit -l` has to be raised (e.g. the
   `realtime` group, or a `limits.d` entry).

---

Notes for the reviewer (not part of the report):

- The `ldd -r` line in step 3 is the standard way to show it; the original error was seen when XRT loaded the plugin.
  Re-run it with the repo plugin before filing if you want the exact text from `ldd`.
- No personal details are in the text; the PKGBUILD link points at the public repo.
