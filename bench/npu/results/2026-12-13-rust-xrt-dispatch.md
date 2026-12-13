# Raw output: NPU driven from Rust through XRT (2026-12-13)

`bench/npu` (`cargo build --release --offline`). Artifacts from AMD's `xrt_smi_strx.a` (xrt-smi validate
archive, Xilinx/VTD a51edafd80), extracted to git-ignored `data/strx/`. See [docs/npu-rust.md](../../../docs/npu-rust.md).

## Conditions

```
kernel        7.3.8-1-cachyos
profile       quiet  AC online 0
npu            Power Mode : default 
pkg           xrt 1:2.25.0-2.1
pkg           xrt-plugin-amdxdna 1:2.25.0-100
rustc         rustc 1.100.1 (20ddd0171 2026-11-25)
```

## `nop 10000` (no-op control code, back to back)

open (device + xclbin + hw context + elf + kernel): 48.2 ms
first 5 runs (µs): 406, 119, 85, 89, 85

| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |
|---|---|---|---|---|---|---|---|
| nop back-to-back | 10000 | 50.0 | 67.2 | 120.5 | 161.5 | 303.9 | 69.1 |
| control: same CPU work each time | 10000 | 39.6 | 39.8 | 62.2 | 86.0 | 693.3 | 41.7 |

## `nop-paced 2000 8000` and `16000` (one dispatch per audio hop, NPU idle in between)

| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |
|---|---|---|---|---|---|---|---|
| nop every 8 ms | 2000 | 72.4 | 174.2 | 392.2 | 824.4 | 1000.6 | 184.8 |
| control: same CPU work each time | 2000 | 39.7 | 56.5 | 63.0 | 124.1 | 147.8 | 52.4 |

| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |
|---|---|---|---|---|---|---|---|
| nop every 16 ms | 2000 | 88.0 | 209.0 | 621.7 | 3707.6 | 9851.5 | 256.8 |
| control: same CPU work each time | 2000 | 39.6 | 40.3 | 67.4 | 100.7 | 114.6 | 47.7 |

## `sanity 100` (AMD's Strix sanity network: 53.6 MB weights, 401 KB in, 2 KB out)

open: 69.8 ms; weights 53591040 B, input 401408 B, output 2048 B
output bit-exact vs AMD's reference: 100 of 100 runs

| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |
|---|---|---|---|---|---|---|---|
| sanity net start+wait | 100 | 15066.0 | 16312.3 | 18175.7 | 18486.6 | 18486.6 | 16242.1 |

## NPU estimated power (`xrt-smi examine -r platform`, firmware estimate)

Sampled by hand 2026-12-13: idle 0.000–0.002 W; while `sanity 400` ran back to back 1.1 → 2.2 W.
