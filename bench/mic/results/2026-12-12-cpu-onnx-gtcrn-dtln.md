# Raw output: all CPU engines incl. GTCRN and DTLN via ONNX Runtime (2026-12-12)

Same harness and synthetic signals as [2026-12-12-cpu-rnnoise-webrtc.md](2026-12-12-cpu-rnnoise-webrtc.md): delay, cost and
noise-only numbers, **not quality scores**. See [docs/mic-benchmark.md](../../../docs/mic-benchmark.md).

## Conditions

```
kernel        7.3.8-1-cachyos
cpu           AMD Ryzen AI 9 HX 370 w/ Radeon 890M
profile       performance  governor performance  AC online 1
load (1 min)  0.92
rustc         rustc 1.100.1 (20ddd0171 2026-11-25)
pkg           rnnoise 1:0.2-1.1
pkg           webrtc-audio-processing-1 1.3-6.1
onnxruntime   1.23.2 CPU EP, 1 intra-op thread, graph opt level 3 (libonnxruntime.so.1.23.2 already on disk
              from another local project; ort crate 2.0.0-rc.9, load-dynamic)
models        sha256 (upstream commits: gtcrn 502ebfab, DTLN 1de1f15a, DNS-Challenge 785ab122)
              f648b02f2d7ff96ebcb0eec2219688a08ed12fe7e3d50f248605a90eba8cad17  gtcrn/gtcrn.onnx
              b4718df6228e7bdf1a8a435cf98f838636eb2fd331acabf86ba87c5192ebcb87  gtcrn/gtcrn_simple.onnx
              22b91cae3855e5a0620e66a917ca6c82c58db0e842c770f58d86751c5e8d4ae3  dtln/model_1.onnx
              e20c92f9233fccf29cddf86970d0d0161a03aebccc26d6f4d5639c4d5ec2e639  dtln/model_2.onnx
              9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91  dnsmos/model_v8.onnx
              269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd  dnsmos/sig_bak_ovr.onnx
```

## `latency`

| engine | declared (samples) | measured lag (samples) | measured lag (ms) | xcorr peak |
|---|---|---|---|---|
| passthrough | 0 | 0 | 0.00 | 1.000 |
| rnnoise | 960 | 959 | 19.98 | 0.990 |
| webrtc-ns-low | 335 | 335 | 6.98 | 0.977 |
| webrtc-ns-moderate | 335 | 335 | 6.98 | 0.974 |
| webrtc-ns-high | 335 | 335 | 6.98 | 0.970 |
| webrtc-ns-veryhigh | 335 | 335 | 6.98 | 0.965 |
| gtcrn | 1536 | 1536 | 32.00 | 0.998 |
| gtcrn-simple | 1536 | 1536 | 32.00 | 0.998 |
| dtln | 1536 | 1536 | 32.00 | 1.000 |

## `noise`

Level change, last 5 s of 10 s, output minus input (dB). Noise rows: more negative = more removed.
The voiced row is a synthetic signal, not speech: a large negative value only flags that an engine
treats it as noise; it is not a quality score.

| engine | pink −45 dBFS | fan-like −45 dBFS | pink −30 dBFS | voiced synthetic −26 dBFS (not speech) |
|---|---|---|---|---|
| passthrough | +0.0 | +0.0 | +0.0 | +0.0 |
| rnnoise | -67.1 | -22.4 | -79.7 | -0.0 |
| webrtc-ns-low | -8.8 | -8.4 | -8.6 | -1.8 |
| webrtc-ns-moderate | -14.8 | -14.4 | -14.5 | -0.9 |
| webrtc-ns-high | -20.1 | -19.6 | -19.7 | -0.9 |
| webrtc-ns-veryhigh | -22.8 | -22.4 | -22.4 | -1.1 |
| gtcrn | -9.2 | -9.0 | -19.7 | -0.2 |
| gtcrn-simple | -9.2 | -9.0 | -19.7 | -0.2 |
| dtln | -9.0 | -9.1 | -28.8 | -0.0 |

## `timing --seconds 120`

GTCRN runs one model call per 16 ms hop and DTLN one per 8 ms, so per-10 ms-frame times are bimodal (0, 1 or 2
model calls in a frame); the mean and CPU % are the comparable figures. ONNX Runtime allocates tensors per call.

Per 10 ms frame (120 s of audio, pinned to CPU 2, first 100 frames skipped). Times in µs.

| engine | p50 | p99 | p99.9 | max | mean | CPU % of one core |
|---|---|---|---|---|---|---|
| passthrough | 0.2 | 0.4 | 0.4 | 10.0 | 0.2 | 0.00 |
| rnnoise | 43.3 | 49.3 | 57.9 | 85.7 | 43.8 | 0.44 |
| webrtc-ns-low | 7.7 | 9.4 | 11.0 | 37.0 | 7.8 | 0.08 |
| webrtc-ns-moderate | 8.0 | 9.4 | 10.6 | 41.7 | 8.0 | 0.08 |
| webrtc-ns-high | 7.8 | 9.3 | 10.1 | 16.6 | 7.8 | 0.08 |
| webrtc-ns-veryhigh | 7.8 | 9.5 | 11.2 | 28.2 | 7.9 | 0.08 |
| gtcrn | 381.6 | 435.8 | 476.9 | 544.6 | 250.7 | 2.51 |
| gtcrn-simple | 379.8 | 402.9 | 462.6 | 514.1 | 248.4 | 2.48 |
| dtln | 138.6 | 266.2 | 298.8 | 337.2 | 168.5 | 1.68 |

Per PipeWire-sized callback through a FIFO frame adapter (offline simulation, not a live graph).
Adapter latency = extra delay the adapter needs on top of the engine's own latency.

| engine | quantum | budget µs | adapter latency (samples / ms) | p99 µs | max µs | p99 % of budget | over budget |
|---|---|---|---|---|---|---|---|
| passthrough | 1024 | 21333 | 448 / 9.33 | 1.8 | 5.5 | 0.0 | 0 of 5579 |
| passthrough | 256 | 5333 | 448 / 9.33 | 0.5 | 4.5 | 0.0 | 0 of 22313 |
| passthrough | 128 | 2667 | 448 / 9.33 | 0.3 | 2.6 | 0.0 | 0 of 44625 |
| passthrough | 64 | 1333 | 448 / 9.33 | 0.1 | 3.7 | 0.0 | 0 of 89250 |
| rnnoise | 1024 | 21333 | 448 / 9.33 | 136.8 | 172.0 | 0.6 | 0 of 5579 |
| rnnoise | 256 | 5333 | 448 / 9.33 | 48.5 | 80.5 | 0.9 | 0 of 22313 |
| rnnoise | 128 | 2667 | 448 / 9.33 | 46.4 | 81.4 | 1.7 | 0 of 44625 |
| rnnoise | 64 | 1333 | 448 / 9.33 | 45.8 | 105.6 | 3.4 | 0 of 89250 |
| webrtc-ns-low | 1024 | 21333 | 448 / 9.33 | 26.2 | 30.4 | 0.1 | 0 of 5579 |
| webrtc-ns-low | 256 | 5333 | 448 / 9.33 | 9.7 | 40.2 | 0.2 | 0 of 22313 |
| webrtc-ns-low | 128 | 2667 | 448 / 9.33 | 8.7 | 35.3 | 0.3 | 0 of 44625 |
| webrtc-ns-low | 64 | 1333 | 448 / 9.33 | 8.3 | 37.0 | 0.6 | 0 of 89250 |
| webrtc-ns-moderate | 1024 | 21333 | 448 / 9.33 | 26.3 | 45.8 | 0.1 | 0 of 5579 |
| webrtc-ns-moderate | 256 | 5333 | 448 / 9.33 | 9.0 | 21.7 | 0.2 | 0 of 22313 |
| webrtc-ns-moderate | 128 | 2667 | 448 / 9.33 | 8.9 | 61.4 | 0.3 | 0 of 44625 |
| webrtc-ns-moderate | 64 | 1333 | 448 / 9.33 | 8.4 | 20.3 | 0.6 | 0 of 89250 |
| webrtc-ns-high | 1024 | 21333 | 448 / 9.33 | 26.2 | 39.4 | 0.1 | 0 of 5579 |
| webrtc-ns-high | 256 | 5333 | 448 / 9.33 | 9.1 | 33.4 | 0.2 | 0 of 22313 |
| webrtc-ns-high | 128 | 2667 | 448 / 9.33 | 8.6 | 17.7 | 0.3 | 0 of 44625 |
| webrtc-ns-high | 64 | 1333 | 448 / 9.33 | 8.3 | 28.8 | 0.6 | 0 of 89250 |
| webrtc-ns-veryhigh | 1024 | 21333 | 448 / 9.33 | 26.1 | 43.5 | 0.1 | 0 of 5579 |
| webrtc-ns-veryhigh | 256 | 5333 | 448 / 9.33 | 9.1 | 20.7 | 0.2 | 0 of 22313 |
| webrtc-ns-veryhigh | 128 | 2667 | 448 / 9.33 | 8.6 | 58.0 | 0.3 | 0 of 44625 |
| webrtc-ns-veryhigh | 64 | 1333 | 448 / 9.33 | 8.3 | 36.5 | 0.6 | 0 of 89250 |
| gtcrn | 1024 | 21333 | 448 / 9.33 | 821.4 | 927.4 | 3.9 | 0 of 5579 |
| gtcrn | 256 | 5333 | 448 / 9.33 | 403.0 | 555.9 | 7.6 | 0 of 22313 |
| gtcrn | 128 | 2667 | 448 / 9.33 | 404.3 | 537.3 | 15.2 | 0 of 44625 |
| gtcrn | 64 | 1333 | 448 / 9.33 | 394.0 | 614.6 | 29.6 | 0 of 89250 |
| gtcrn-simple | 1024 | 21333 | 448 / 9.33 | 808.6 | 927.6 | 3.8 | 0 of 5579 |
| gtcrn-simple | 256 | 5333 | 448 / 9.33 | 407.4 | 540.0 | 7.6 | 0 of 22313 |
| gtcrn-simple | 128 | 2667 | 448 / 9.33 | 396.2 | 547.2 | 14.9 | 0 of 44625 |
| gtcrn-simple | 64 | 1333 | 448 / 9.33 | 388.9 | 562.8 | 29.2 | 0 of 89250 |
| dtln | 1024 | 21333 | 448 / 9.33 | 535.6 | 678.1 | 2.5 | 0 of 5579 |
| dtln | 256 | 5333 | 448 / 9.33 | 255.5 | 342.2 | 4.8 | 0 of 22313 |
| dtln | 128 | 2667 | 448 / 9.33 | 253.3 | 346.8 | 9.5 | 0 of 44625 |
| dtln | 64 | 1333 | 448 / 9.33 | 250.8 | 345.0 | 18.8 | 0 of 89250 |
