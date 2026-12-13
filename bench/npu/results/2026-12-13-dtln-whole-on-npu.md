# Raw output: whole DTLN on the NPU, one dispatch per hop (2026-12-13)

Build: `g14d-bench-npu build-dtln` (Rust): ONNX weights read in Rust, kernel `aie/dtln.cc` compiled by Peano
`clang++` (llvm-aie 22.0.0.2026120415), `aie/dtln.mlir` by `aiecc` (mlir-aie 1.5.0, native binary). No Python;
the build below ran with `env -i PATH=/usr/bin:/bin` (no venv, no python on PATH). Runtime: Rust + XRT shim.

```
kernel 7.3.8-1-cachyos; profile performance; AC 1; NPU  Power Mode : default 
built /home/thanhnndev/projects/g14d/.claude/worktrees/mic-denoise-research-92020b/bench/npu/data/dtln: 1169408 weights (2284 KiB bf16) in 571 chunks of 2048
```

## `g14d-bench-mic dtln-cmp` (20 s, voiced + pink noise at 5 dB; equivalence, not a quality claim)

```
dtln: 0.85 s for 20.0 s of audio
dtln-rs: 15.89 s for 20.0 s of audio
dtln-npu: 1.75 s for 20.0 s of audio
```

| engine | SNR vs dtln (ORT) dB | DNSMOS SIG | BAK | OVRL | P.808 |
|---|---|---|---|---|---|
| input | — | 3.26 | 1.92 | 1.88 | 2.19 |
| dtln | — | 2.86 | 3.55 | 2.42 | 2.58 |
| dtln-rs | 124.4 | 2.86 | 3.55 | 2.42 | 2.58 |
| dtln-npu | 48.4 | 2.87 | 3.54 | 2.42 | 2.58 |

## `g14d-bench-npu dtln 2000` (16 s speech-like signal, hop by hop; error sources)

SNR vs CPU f32 per second (dB): NPU          47 45 46 45 46 46 44 37 35 42 46 36 25 29 27 36
SNR vs CPU f32 per second (dB): CPU, bf16 weights 54 54 54 54 54 54 53 49 49 50 50 47 47 43 36 38
SNR vs CPU f32 per second (dB): emu, packed bf16 w, f32 z 54 54 54 55 55 54 54 50 49 50 52 47 47 43 40 36
SNR vs CPU f32 per second (dB): emu, packed bf16 w, bf16 z 50 51 51 51 51 51 51 49 49 49 48 46 45 47 40 39
CPU f32 output level per second (dBFS): -31 -31 -31 -30 -31 -31 -31 -31 -31 -31 -32 -34 -33 -38 -63 -62
CPU time spent in the NPU engine's hop (this thread, incl. waiting in XRT): 0.103 s per 16.0 s of audio = 0.65 % of one core
2000 hops (16.0 s audio): NPU vs CPU f32 reference SNR 35.9 dB, max |diff| 0.00767; output/input energy -1.64 dB

| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |
|---|---|---|---|---|---|---|---|
| NPU exec (one dispatch = whole DTLN hop), back-to-back | 2000 | 611.1 | 683.7 | 1630.5 | 1923.8 | 6087.4 | 742.7 |
| NPU hop incl. DFT (naive f64 here), pack, sync, OLA, back-to-back | 2000 | 630.8 | 707.6 | 1656.2 | 1943.7 | 6107.6 | 767.1 |

## `g14d-bench-npu dtln-pace 1250` (NPU engine alone, one hop every 8 ms)

1250 hops paced at 8 ms (10.0 s): process CPU 0.067 s = 0.67 % of one core; 53.4 µs CPU per hop

| run | n | min µs | p50 µs | p99 µs | p99.9 µs | max µs | mean µs |
|---|---|---|---|---|---|---|---|
| NPU DTLN hop (FFT, pack, sync, dispatch + wait, sync, OLA), every 8 ms | 1250 | 629.0 | 695.0 | 867.6 | 905.6 | 968.0 | 701.9 |

## `g14d-bench-mic pace --seconds 10` (48 kHz frames every 10 ms, process CPU incl. all threads)

| engine | CPU % of one core (process) | CPU µs per 10 ms | call p50 µs | p99 µs | max µs |
|---|---|---|---|---|---|
| rnnoise | 1.44 | 144 | 132 | 225 | 334 |
| webrtc-ns-moderate | 0.38 | 38 | 31 | 66 | 82 |
| gtcrn | 8.90 | 889 | 1184 | 2241 | 2613 |
| dtln | 6.49 | 649 | 579 | 1318 | 1728 |
| dtln-npu | 1.24 | 124 | 782 | 1888 | 6811 |

## `g14d-bench-mic latency` (DTLN rows; rerun separately, the scripted run stopped here)

| engine | declared (samples) | measured lag (samples) | measured lag (ms) | xcorr peak |
|---|---|---|---|---|
| dtln | 1536 | 1536 | 32.00 | 1.000 |
| dtln-rs | 1536 | 1536 | 32.00 | 1.000 |
| dtln-npu | 1536 | 1536 | 32.00 | 1.000 |

Earlier runs of `pace` the same day: dtln 6.71 / 6.94 / 7.09 %, dtln-npu 1.85 / 1.85 / 1.93 %.
