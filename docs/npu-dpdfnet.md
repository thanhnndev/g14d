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

DTLN's design (one core, all weights streamed from DDR every hop, one dispatch per hop) does not carry over as it is:
- **program memory**: DTLN alone filled most of one core's 16 KB of program memory; DPDFNet2 has ~15 kinds of stages;
- **data memory**: the full-resolution activations (480 × 64) alone are 61 KB in bf16, one core has 64 KB;
- **compute**: 22.8 M MAC per hop, 20× DTLN, of which 8.6 M is 352 sequential GRU steps.

Weight bandwidth is not the problem: 5.1 MB of bf16 weights per hop at DTLN's measured stream rate (2.3 MB in < 0.7 ms)
is ~1.5 ms of a 10 ms hop. So the plan is **one dispatch per hop, several cores in a pipeline, each core one stage**:

| core | stage | weights | persistent state on the core |
|---|---|---|---|
| E1 | erb encoder: conv0 computed on the fly (never stored), dw/pw convs → e1 160×64, e2 80×64, e3 40×64 | resident, 13 k (26 KB bf16) | — |
| E2 | dprnn_erb, 2 blocks (intra BiGRU via precomputed input projections, so only R stays resident during the recursion) | streamed, 174 k per hop | inter-GRU h 2×40×64 |
| D1 | df encoder (conv0 re/im, pw, dw/pw) → 48×64, and the df_convp temporal conv kept as 5 running partial sums | resident, 10 k | partial sums 5×96×10 |
| D2 | dprnn_df, 2 blocks | streamed, 174 k | inter-GRU h 2×48×64 |
| M | embedding: grouped linears, 5 GRU cells of 256, erb-decoder / df-decoder heads → d 40×64, coefs 96×10 | streamed, ~2.3 M (4.6 MB) | 5 × h 256 |
| U | erb decoder: skips + 3 up-stages + conv0_out → mask 481 (the 480-wide stage recomputes conv0 per position window instead of storing it) | resident, ~14 k | — |

Skips e1/e2/e3 go from E1 to U through a memory tile. The host keeps the STFT, the features (two running norms),
the 3-frame input buffers, the mask on the delayed spectrum and the deep filter: all O(481) per hop.
GRU states stay in core memory between dispatches (reset by a flag word from the host); to be verified first.

Order of work: (1) check state persistence across dispatches and a GRU-cell kernel on one core against `dpdf.rs`;
(2) one stage per core, each against the reference intermediates; (3) the pipeline; (4) whole-hop accuracy vs ORT,
latency, CPU, café + real recording; (5) wire into the g14d node with a CPU fallback and check the whole chain.

Latency: DPDFNet2's algorithmic delay is 50 ms (measured, 2400 samples at 48 kHz); the NPU adds the per-hop compute time.
