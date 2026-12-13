# VCTK-DEMAND café, 10 files: the 48 kHz DeepFilterNet family vs DTLN (2026-12-13)

Question: is DTLN the strongest filter we can get, or is there a better open model to target?
Same quick check as `2026-12-13-vctk-cafe-10.md`: the first 10 café files of the VCTK-DEMAND test set (Valentini 2017),
scored against the clean studio recording (SI-SDR, STOI) and with DNSMOS (P.835 SIG/BAK/OVRL, P.808). Engines run at
48 kHz, 10 ms hops, one ORT thread; outputs aligned by each engine's measured latency.

```sh
cd bench/mic && ./fetch-models.sh && cargo build --release --offline
ORT_DYLIB_PATH=/path/to/libonnxruntime.so ./target/release/g14d-bench-mic vctk --noise cafe --limit 10 \
  --engines rnnoise,gtcrn,dtln,dtln-npu,dpdfnet2,dpdfnet8,opennc,dfn3
ORT_DYLIB_PATH=... ./target/release/g14d-bench-mic pace --seconds 10 --engines dtln-npu,dpdfnet2,dpdfnet8,opennc
ORT_DYLIB_PATH=... ./target/release/g14d-bench-mic latency
```

New engines (`src/dfn.rs`):
- `dpdfnet2` / `dpdfnet8`: DPDFNet (Ceva, Apache-2.0, 2026), the released streaming ONNX (`*_48khz_hr`), host STFT as
  its `infer_dpdfnet_onnx.py` (Vorbis 960 / hop 480, state init from the ONNX metadata).
- `opennc`: OpenNC v1 (Apache-2.0, 2026), per-frame DFN3-family graph, host side as its `inference/engine.py`.
  Caveat from its model card: the VCTK test speakers are in its training speech, so its VCTK numbers are optimistic.
- `dfn3`: DeepFilterNet3 (2023), the released ONNX (enc / erb_dec / df_dec over a whole sequence) run on the whole
  file, as `df.enhance` does. Not a streaming run: no CPU figure; its streaming latency is 40 ms (2 hops lookahead).

## Results (all 10 files)

| SNR dB | engine | n | SI-SDR dB | STOI | DNSMOS SIG | BAK | OVRL | P.808 |
|---|---|---|---|---|---|---|---|---|
| all | noisy | 10 | 9.90 | 0.918 | 3.30 | 2.77 | 2.54 | 2.90 |
| all | rnnoise | 10 | 13.19 | 0.891 | 3.28 | 3.91 | 2.96 | 3.40 |
| all | gtcrn | 10 | 14.90 | 0.913 | 3.18 | 3.88 | 2.86 | 3.38 |
| all | dtln | 10 | 15.55 | 0.926 | 3.21 | 3.78 | 2.84 | 3.20 |
| all | dtln-npu | 10 | 15.55 | 0.927 | 3.21 | 3.78 | 2.85 | 3.19 |
| all | dpdfnet2 | 10 | 17.02 | 0.932 | 3.36 | 3.98 | 3.07 | 3.52 |
| all | dpdfnet8 | 10 | 17.18 | 0.929 | 3.38 | 4.02 | 3.11 | 3.52 |
| all | opennc | 10 | 16.63 | 0.908 | 3.33 | 4.06 | 3.08 | 3.46 |
| all | dfn3 | 10 | 16.79 | 0.932 | 3.44 | 4.10 | 3.18 | 3.45 |

## Per input SNR

| SNR dB | engine | n | SI-SDR dB | STOI | DNSMOS SIG | BAK | OVRL | P.808 |
|---|---|---|---|---|---|---|---|---|
| 2.5 | noisy | 2 | 1.55 | 0.859 | 2.38 | 2.13 | 1.96 | 2.62 |
| 2.5 | rnnoise | 2 | 11.62 | 0.858 | 3.07 | 3.81 | 2.76 | 3.30 |
| 2.5 | gtcrn | 2 | 12.26 | 0.880 | 2.86 | 3.72 | 2.57 | 3.22 |
| 2.5 | dtln | 2 | 12.63 | 0.899 | 2.90 | 3.47 | 2.48 | 3.01 |
| 2.5 | dtln-npu | 2 | 12.62 | 0.899 | 2.90 | 3.49 | 2.49 | 3.01 |
| 2.5 | dpdfnet2 | 2 | 15.52 | 0.908 | 3.25 | 3.69 | 2.87 | 3.41 |
| 2.5 | dpdfnet8 | 2 | 15.86 | 0.912 | 3.36 | 3.71 | 2.97 | 3.52 |
| 2.5 | opennc | 2 | 14.45 | 0.889 | 3.23 | 3.96 | 2.96 | 3.31 |
| 2.5 | dfn3 | 2 | 14.50 | 0.903 | 3.42 | 4.10 | 3.17 | 3.32 |
| 7.5 | noisy | 2 | 6.39 | 0.891 | 3.54 | 2.39 | 2.40 | 2.65 |
| 7.5 | rnnoise | 2 | 11.90 | 0.862 | 3.50 | 4.08 | 3.24 | 3.33 |
| 7.5 | gtcrn | 2 | 11.87 | 0.888 | 3.38 | 3.87 | 3.03 | 3.33 |
| 7.5 | dtln | 2 | 13.46 | 0.895 | 3.27 | 3.84 | 2.93 | 3.09 |
| 7.5 | dtln-npu | 2 | 13.45 | 0.895 | 3.28 | 3.84 | 2.93 | 3.08 |
| 7.5 | dpdfnet2 | 2 | 15.26 | 0.910 | 3.49 | 4.02 | 3.20 | 3.61 |
| 7.5 | dpdfnet8 | 2 | 15.61 | 0.897 | 3.53 | 4.16 | 3.31 | 3.58 |
| 7.5 | opennc | 2 | 14.49 | 0.904 | 3.44 | 4.06 | 3.18 | 3.60 |
| 7.5 | dfn3 | 2 | 14.41 | 0.918 | 3.56 | 4.18 | 3.34 | 3.57 |
| 12.5 | noisy | 3 | 11.15 | 0.927 | 3.46 | 2.85 | 2.58 | 2.92 |
| 12.5 | rnnoise | 3 | 13.15 | 0.901 | 3.09 | 3.83 | 2.76 | 3.31 |
| 12.5 | gtcrn | 3 | 15.19 | 0.916 | 3.05 | 3.87 | 2.73 | 3.33 |
| 12.5 | dtln | 3 | 15.78 | 0.927 | 3.05 | 3.65 | 2.64 | 3.14 |
| 12.5 | dtln-npu | 3 | 15.78 | 0.927 | 3.05 | 3.65 | 2.64 | 3.14 |
| 12.5 | dpdfnet2 | 3 | 16.35 | 0.934 | 3.14 | 3.97 | 2.87 | 3.29 |
| 12.5 | dpdfnet8 | 3 | 16.46 | 0.934 | 3.17 | 4.01 | 2.92 | 3.27 |
| 12.5 | opennc | 3 | 16.18 | 0.891 | 3.20 | 4.06 | 2.95 | 3.23 |
| 12.5 | dfn3 | 3 | 16.27 | 0.942 | 3.26 | 4.05 | 2.99 | 3.27 |
| 17.5 | noisy | 3 | 16.54 | 0.967 | 3.61 | 3.38 | 2.98 | 3.23 |
| 17.5 | rnnoise | 3 | 15.14 | 0.923 | 3.47 | 3.92 | 3.12 | 3.61 |
| 17.5 | gtcrn | 3 | 18.38 | 0.949 | 3.39 | 3.98 | 3.08 | 3.58 |
| 17.5 | dtln | 3 | 18.68 | 0.965 | 3.52 | 4.07 | 3.23 | 3.46 |
| 17.5 | dtln-npu | 3 | 18.67 | 0.966 | 3.52 | 4.07 | 3.23 | 3.45 |
| 17.5 | dpdfnet2 | 3 | 19.85 | 0.961 | 3.56 | 4.16 | 3.33 | 3.77 |
| 17.5 | dpdfnet8 | 3 | 19.83 | 0.956 | 3.52 | 4.12 | 3.27 | 3.73 |
| 17.5 | opennc | 3 | 19.95 | 0.941 | 3.46 | 4.12 | 3.22 | 3.70 |
| 17.5 | dfn3 | 3 | 20.41 | 0.952 | 3.54 | 4.11 | 3.27 | 3.62 |

## Latency and cost (live-paced 10 ms frames, process CPU, one ORT thread)

| engine | latency | CPU % of one core | call p50 µs | p99 µs |
|---|---|---|---|---|
| dtln-npu | 32 ms | 1.24 | 770 | 1699 |
| dpdfnet2 | 50 ms (2400 samples, measured) | 35.6 | 3503 | 4567 |
| dpdfnet8 | 50 ms (2367 measured) | 72.3 | 7158 | 8714 |
| opennc | 10 ms (480, measured) | 28.8 | 2809 | 4160 |
| dfn3 | 40 ms (from its config, not run streaming) | — | — | — |

## Reading

- DTLN is not the strongest filter. Every DFN-family model beats it on café noise: SI-SDR +1.1 to +1.6 dB, DNSMOS
  OVRL +0.23 to +0.34, BAK +0.2 to +0.3. The gap is largest at low SNR (2.5 dB: DTLN 12.6, DPDFNet2 15.5, DFN3 14.5 dB).
- DPDFNet2 has the best SI-SDR and STOI (with DFN3) and the best P.808; DFN3 has the best SIG / BAK / OVRL.
  DPDFNet8 adds little over DPDFNet2 for twice the cost.
- Cost on the CPU is the catch: 29–72 % of a core through ORT vs 1.2 % for DTLN on the NPU. These need the NPU.
- 10 files is a quick check (differences under ~0.3 dB SI-SDR are within noise at this size).
