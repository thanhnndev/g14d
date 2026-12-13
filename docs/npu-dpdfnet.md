# DPDFNet2 on the NPU: port plan (2026-12-13)

The user chose DPDFNet2 (Ceva, Apache-2.0) after the café checks: it was the best on VCTK café SI-SDR (17.0 dB vs DTLN 15.6)
and clearly the best on a real café recording from the internal mic (DNSMOS OVRL 2.71 vs DFN3 2.23 and DTLN-NPU 1.88).
See [mic-benchmark.md](mic-benchmark.md). Through ONNX Runtime it costs 35 % of a core, so it has to run on the NPU.

## Reference

- `bench/npu/src/onnx_run.rs`: a plain-Rust ONNX interpreter for the ops of the exported streaming graph (26 op types,
  bidirectional GRU, grouped convs, reflect pad). Engine `dpdfnet2-rs` in `bench/mic` runs the graph with it:
  **equal to ONNX Runtime at 136.8 dB SNR** (max |diff| 9e-8) on a VCTK café file. It can hand out any intermediate
  tensor by name, which is what each NPU stage is checked against.
- `g14d-bench-mic onnx-macs <model> [name filter]`: MACs and weights per node, shapes of intermediates.

- `bench/npu/src/dpdf.rs`: the model written out layer by layer (features, encoders, dual-path RNN blocks, embedding
  GRUs, decoders, mask + deep filter), weights read from the graph. Engine `dpdfnet2-st`: **equal to ONNX Runtime at
  135.6 dB** (max |diff| 1.2e-7), 2.5× faster than the interpreter. This is the structure the NPU kernels follow.
- **bf16 weights are free**: `dpdfnet2-bf16w` (all weight matrices rounded to bf16, f32 math) differs from ORT by
  58.8 dB and scores exactly the same on the café quick check (SI-SDR 17.02, STOI 0.932, OVRL 3.07, P.808 3.52).

## The model per 10 ms frame (from the graph)

22.8 M MAC per frame, 2.57 M weights.

| part | shape | MAC / frame | weights |
|---|---|---|---|
| features (log-magnitude + mean norm on 481 bins, unit norm on 96 complex bins) | 481, 96×2 | small | — |
| erb encoder: conv 3×3 over the last 3 frames → 64×480, then 3 × (depthwise stride 3/2/2 + pointwise 64×64) → 64×40 | | 1.4 M | 17 k |
| dprnn_erb: 2 blocks on 40 positions × 64 ch: intra **bidirectional GRU over the 40 positions** (h 64), fc 128→64, LN, residual; inter GRU cell per position (state across frames), fc, LN, residual | | 7.7 M | 150 k |
| df encoder: 2 × conv 3×3 (re, im) over the last 3 frames → 64×96, pointwise, depthwise stride 2 + pointwise → 64×48 | | 0.7 M | 9 k |
| dprnn_df: same as dprnn_erb on 48 positions | | 9.2 M | 150 k |
| embedding: grouped linears 2560→512 and 3072→512, concat, 1024→256, GRU cell 256, →512 | | 0.6 M | 0.5 M |
| erb decoder: →256, 2 GRU cells 256, →512 → 2560 (40×64); 3 up-stages (skip 1×1 + convs + pixel-shuffle + pointwise) to 64×480; conv 1×3 → 1, sigmoid → mask 480 (+1 reflect) | | 4.2 M | 1.0 M |
| df decoder: →256, 2 GRU cells 256, skip, temporal conv 5×1 over a 5-frame buffer, →960 deep-filter coefs (96 bins × order 5 × re/im), tanh | | 0.9 M | 0.9 M |
| mask on the delayed spectrum, deep filter over 5 frames (96 bins) | | small | — |

The weight mass is the six 256-unit GRU cells and the grouped linears (≈ 2.4 M, used once per frame). The compute mass is
the four bidirectional intra GRUs (8.6 M MAC, 352 sequential GRU steps of h = 64 per frame) and the inter GRUs / pointwise
convs, whose weights (≈ 0.3 M) are reused 40–480 times per frame.

## NPU plan

DTLN's single-core design (all weights streamed from DDR each hop, one row dot product at a time) ran 1.2 M MAC in 0.7 ms,
bound by the weight stream. Scaled to 22.8 M MAC that would take ~13 ms per 10 ms hop, so DPDFNet2 needs a different design:

1. **Host (CPU)**: STFT, features (needs their running states), mask application, deep filter, buffers. All O(481) per frame.
2. **NPU, resident weights**: the reused weights (convs, dprnn blocks, ≈ 0.4 M bf16 = 0.8 MB) live in core / memory-tile
   memory, loaded once at open. The big once-per-frame matrices (≈ 2.2 M bf16 = 4.4 MB) are streamed per hop
   (DTLN streamed 2.3 MB in < 0.7 ms) or kept in memory tiles where they fit (4 MB total).
3. **Several cores**: the intra BiGRU's 50 k weights do not fit one core's 64 KB with its state; split the two directions
   (and the erb / df paths) over cores, connected by object FIFOs. GRU / matvec kernels with weights in local memory,
   bf16 multiply, f32 accumulate and gates (the exact-multiply and Eigen-tanh lessons from DTLN apply).
4. **Order of work**: (a) a structured Rust f32 implementation with the NPU's layouts, checked against `onnx_run` layer by
   layer (also a CPU fallback without ORT); (b) bf16 emulation of it to see the accuracy budget; (c) NPU kernels stage by
   stage, each checked against the reference intermediates; (d) whole frame on the NPU, then latency / CPU / café checks;
   (e) wire it into the g14d node with the CPU fallback and check the whole chain end to end.

Latency: DPDFNet2's algorithmic delay is 50 ms (measured, 2400 samples at 48 kHz); the NPU adds the per-hop compute time.
