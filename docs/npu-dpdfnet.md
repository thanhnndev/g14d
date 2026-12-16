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
- **bf16 activations too**: `dpdfnet2-bf16` (weights and every matmul/conv input rounded to bf16, f32 accumulate and
  f32 elementwise/state) is 55.9 dB from ORT, café scores again identical. So every MAC can use the native bf16
  multiplier; only GRU gate math, LayerNorm, norms and states stay f32.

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

## Shared op library (decided 2026-12-13)

The user chose a shared NPU op library over a one-off port: DPDFNet2 is its first model, not a hand-written design.

**Standard routes checked first** (why the library is built on mlir-aie directly):
- AMD Ryzen AI 1.9 (ONNX Runtime + VitisAI EP, binary): Ubuntu 24.04 + Python 3.12 + XRT 2.26 only, targets CNN
  INT8/BF16, BERT-class BF16 and LLMs; no RNN/GRU support is documented. Downloads are open (no login):
  `RAI_1.9_Linux_NPU_XRT.zip` 90 MB, `ryzen-ai-runtime_1.9.0-1_amd64.deb` 2.4 GB, `ryzen_ai-1.9.0.tgz` 12.9 GB.
- IREE + iree-amd-aie: "early-phase", matmul/conv focus, last substantive commit 2026-06.
- mlir-aie (Apache-2.0, already local at `~/.local/share/g14d/iron/src`, commit a08e3ab): ships reusable AIE2P kernel
  sources the library builds on: `linalg/mv_bf16.cc` + `common/row_sums.h` (bf16 GEMV, 4 rows at a time),
  `common/f32_split.h` / `bf16_limbs.h` (exact f32 from bf16 limbs), `common/activations.h` (tanh/sigmoid, LUT or
  native; native vtanh is inaccurate near 0), `norm/layer_norm_aie2p.h`, `transformer/layer_norm_f32.cc`,
  `conv/dwconv1d_channels_last.cc`, `common/exp_f32.h`.

**Op set** (each a C++ kernel compiled with Peano from Rust, each tested on the NPU against a Rust reference):
`matvec_bf16` (bias, optional relu, f32 out), `gru_cell` (PyTorch r,z,n and ONNX z,r,h orders, linear_before_reset),
`bigru` (whole sequence on one core, W resident), `grouped_linear`, `dwconv1x3` (stride 1/2/3), `pointwise`,
`convt_k` (k depthwise convs interleaved), `conv3x3_t` (time × freq, 1 input channel), `layer_norm`, `sigmoid`/`tanh`
(f32 accurate), `skip_add_relu`.

**Rust side** (`g14d_npu::ops`, location to be agreed with the g14d-npu owner): a plan = list of op instances with
their weights, placed on cores, joined by object FIFOs / memtile buffers; the planner emits the MLIR and the weight
blob, builds the design (a full ELF since 2026-12-14) through `Toolchain`, and runs one dispatch per hop through `Design`.

### Op results on the NPU (`cargo run --release -p g14d-npu --features xrt --example ops-check -- gru …`)

| op | config | one-step max err vs reference | 100-step trajectory | dispatch p50 |
|---|---|---|---|---|
| `GruStream` (weights streamed) | in 64, h 64, ONNX order | 3.0e-7 | 2.4e-6 | 138 µs |
| `GruStream` | in 256, h 256, PyTorch order (786 KB/step) | 3.6e-7 | 9.5e-4 (random weights amplify last-bit differences) | 325 µs |

The state stays on the core between dispatches (only a reset flag on step 0). **Rounding mode matters**: the core's
default f32 → bf16 conversion is not round-to-nearest-even; without `aie::set_rounding(conv_even)` the same kernel was
5e-3 off the reference. (The DTLN design does not set it either: a likely part of its 48 dB gap to ORT.)

Library rules agreed with the coordinator (2026-12-13): every bf16 kernel sets `conv_even` rounding on entry;
`ops::build` for chained designs passes `--expand-load-pdis --reconfig-teardown` by default (via
`Toolchain::build_full_elf_with`; SFace 6.96 → 4.67 ms, bit-exact). To do when DTLN is next touched: rerun it with
`conv_even` and report whether its 48.4 dB gap to ORT closes. **Done: 53.0 dB vs ORT, 50.6 dB vs f32 = the bf16
emulation ceiling** ([results](../bench/npu/results/2026-12-13-dtln-conv-even.md)).

### Step: embedding + decoder heads on the NPU (2026-12-13)

`bench/npu/src/dpdf_npu.rs` builds DPDFNet2's middle (erb/df fc_emb, embedding GRU, erb-decoder head with 2 GRUs,
df-decoder head with 2 GRUs + skip + tanh; 2.3 M weights) from `g14d_npu::ops` as three workers (one core each,
W0 → W1 ∥ W2), weights streamed (4.3 MB per hop), GRU states on the cores. The rest of the hop stays on the CPU
(`dpdf.rs`, bf16 emulation). Engine `dpdfnet2-npu`:

| check | result |
|---|---|
| vs ORT (p257_008) | 56.0 dB (bf16 emulation: 55.9 dB; NPU vs emulation 62.3 dB) |
| café quick check, 10 files | SI-SDR 17.02, STOI 0.932, SIG 3.36, BAK 3.98, OVRL 3.07, P.808 3.52 (= f32) |
| dispatch per hop | p50 1.19 ms, p99 1.60 ms, max 2.05 ms |

Library pieces this needed: workers with several ops in an arena, run-time sized kernels (one object per kernel
type), a FIFO carrying two elements per dispatch (a core has two input DMA channels; one is the weights), shared
temporaries per worker, element-wise add/tanh/relu.

### Step: both dual-path RNN paths on the NPU; per-dispatch state in host memory (2026-12-13)

**No state may stay in core memory between dispatches.** With the mid design and two RNN designs loaded, the
inter-frame GRU state was lost every hop (the NPU output matched the CPU run with the state zeroed each hop), while a
lone design kept it. Each design is its own hardware context, and the driver runs every context on all columns in
turn: npu4 firmware ≥ 6.12 sets `AIE2_TEMPORAL_ONLY` (`xdna-driver/drivers/accel/amdxdna/npu4_regs.c`, used in
`aie2_ctx.c: aie2_alloc_resource`), so another context's dispatch overwrites core memory. Face unlock shares the NPU
the same way. Library change: `Builder::state(bytes)` hands out offsets in a per-worker state element (a FIFO element
bound to arena slot 15). The runtime sequence fills it from the weight buffer at the head of the worker's weight
stream and the core releases it back there at the end; `Session::reset_state` zeroes it by syncing the weight buffer
again. The GRU cell op keeps its h there now. ops-check: gru 64 3.6e-7, chain 3.0e-5 (unchanged).

New ops (`ops::dprnn`, kernels `pos_linear_bf16.cc`, `gru_gates_bf16.cc`, `ln_res_bf16.cc`): position-wise linear
(input-major weights, broadcast MAC over outputs), GRU gate update of 16 hidden units at every position, LayerNorm +
residual (f32 math). `GruBatch` runs DPDFNet2's inter-frame GRU (one cell per position) as 4 groups of 16 units:
two position-wise projections + the gate update. ops-check `gbatch 40`: 1.96e-3 over 10 steps (bf16 state, 1 ulp),
890 µs.

Design per path (`dpdf_npu::rnn_design`), two blocks of three cores: R_f and R_b run the intra BiGRU directions
(`gru_seq`); R_f also copies x into its output (`[x | y_f]`); a memtile joins `[x | y_f]` and `y_b` into the tail
core D (fc_intra, LN + residual, inter GRU batch with its state in the state element, fc_inter, LN + residual).
(Joining x straight from the previous block's output at the memtile failed once D had a second output: aiecc's pool
check reports "segment 2 has no drainer".) Per-core arenas now have their own sizes (`Worker::arena`).

| check | result |
|---|---|
| engine `dpdfnet2-npu` (mid + both RNN paths on the NPU) vs ORT, p257_008 | 52.6 dB (bf16-store emulation 52.5 dB; NPU vs emulation 58.8 dB) |
| per hop, erb RNN vs CPU blocks (`G14D_DEBUG_RNN`) | max abs gap ≤ 3.8e-2 over 559 hops (values up to 4) |
| café quick check, 10 files | SI-SDR 17.02, STOI 0.932, SIG 3.36, BAK 3.98, OVRL 3.07, P.808 3.52 (= f32) |
| dispatch p50 / p99 per hop | mid 1.40 / 1.95 ms, erb RNN 3.84 / 4.51 ms, df RNN 4.43 / 5.06 ms |

Too slow as it stands: 9.7 ms of dispatches per 10 ms hop. Next: speed (fewer dispatches, the D core's serial
work, gate math), then the encoders and the erb decoder.

### Step: the whole network on the NPU (2026-12-13)

Encoders (`enc_design`, 4 cores: ERB conv0 + stride-3 dw/pw in 10 strips of the 480-position stage, then e2, e3;
DF conv0 + pointwise + stride-2 dw/pw), the ERB decoder and convp (`dec_design`, 6 cores) joined the mid stage and
both RNN paths. Only the features (ERB dB / spectrum normalisation, patches for the two conv0) and the deep filter
stay on the host. New library pieces: `ops::conv` (depthwise 3-tap with stride or sub-pixel phases and global
position indices for strips, skip path, 3-tap head + sigmoid), PosLinear on the 4x8x8 mmul with an accumulate mode,
`Builder::op`, multi-element host outputs, a dw3 `gap` for reading a memtile join of two halves in place.

Rule learned (aiecc): a core has 2 input DMA channels and one is its weight stream, so every core gets ONE data
input; several sources are joined at a memtile first (`tile requires 4 input/1 output DMA channels` otherwise).

| check | result |
|---|---|
| encoders vs CPU (`G14D_DEBUG_ENC`) | e0..e3, c0, xd within bf16 rounding (max gap ≈ 1 ulp of the max) |
| decoder vs CPU (`G14D_DEBUG_DEC`) | mask ≤ 1.8e-5, convp ≤ 1.2e-7 |
| engine `dpdfnet2-npu` vs ORT, p257_008 | 52.4 dB |
| café quick check, 10 files | SI-SDR 17.02, STOI 0.932, SIG 3.36, BAK 3.98, OVRL 3.07, P.808 3.52 (= f32) |
| dispatch p50 per hop (5 designs) | encoders 1.04, erb RNN 1.81, df RNN 2.04, mid 1.46, decoder 1.56 ms (≈ 7.9 ms) |

Kernel speedups on the way: position-wise linear and the GRU-over-sequence input projection on the native
`mmul<4,8,8>` bf16 (gbatch 834 → 397 µs, gseq 673 → 327 µs). The core's tanh unit is too coarse for GRU gates
(5e-2 vs 4e-3), so gate math stays f32-accurate.

Next: fewer dispatches (merge designs; the limit is 16 shim MM2S channels for 25 weight streams), then CPU load and
the g14d node / GUI wiring.

### Step: three dispatches per hop (2026-12-13)

`Design::combine` puts several designs side by side in one dispatch (FIFOs, workers and memtiles renumbered);
`Design::connect` feeds a host input from another part's host output inside the device. Now: encoders (4 cores) →
both RNN paths (12 cores) → mid stage + ERB decoder + convp (9 cores, the mid stage's `d` goes straight into the
decoder through a memtile join).

aiecc quirk: combining [mid, decoder] in that order fails with `objectfifo.pool ... segment 0 has no drainer` on a
memtile join that compiles fine alone; [decoder, mid] builds. The combined builds take minutes (core placement).

| check | result |
|---|---|
| engine vs ORT, p257_008 | 52.4 dB |
| café quick check, 10 files | identical to f32 (SI-SDR 17.02, OVRL 3.07, P.808 3.52) |
| dispatch p50 per hop | encoders 0.97, RNNs 2.38, mid+dec 2.74 ms = 6.1 ms (was 7.9 ms over 5 dispatches) |

All 25 cores in one dispatch would need 25 weight streams against 16 shim MM2S channels; that needs weights
distributed through memtiles or shared shim channels.

## Integration: "G14 Mic" (2026-12-13)

```
mic (or InputDevice) ──passive capture──▶ filter-chain child of g14d ──▶ "G14 Mic" (Audio/Source)
                                            └ LADSPA g14d_denoise (crate g14d-mic)
                                                └ g14d_denoise::rt::Threaded ─ worker ─ NPU (1 dispatch) │ CPU
```

- **Engine.** `g14d_denoise::dpdf::Dpdfnet` loads the ONNX file (`$XDG_DATA_HOME/g14d/models/dpdfnet2_48khz_hr.onnx`),
  checks every weight size, and runs a hop on the CPU (vectorized, AVX2+FMA when present: 136 dB vs ORT, ~2 ms/hop)
  or the NPU (`open_npu`; designs from `$XDG_DATA_HOME/g14d/npu/designs`, keyed by MLIR + kernel sources through
  `g14d_npu::ops::cache`, the cache face unlock uses too).
- **Designs at install time.** `g14d-mic-setup` builds the program with aiecc + Peano (about 75 s) and runs one
  hop. The plugin never compiles: no designs means the CPU.
- **Real time.** `rt::Threaded`: the audio callback copies samples into lock-free rings and back; the worker runs the
  model. Added latency = model latency (2400) + HOP + max(quantum, HOP) + `SLACK` (one hop): 80 ms at a 256
  quantum, 91 ms at 1024, 113 ms at 2048. A hop that is not back in time is replaced by the delayed input at the last gain (counted as `FallbackCount`); an NPU
  dispatch error switches to the CPU for good (`LastError` says why).
- **Plugin.** Mono, 48 kHz (other rates pass through). Controls `Enabled`, `Engine` (0 auto, 1 NPU, 2 CPU), `Strength`
  (wet/dry). A non-RT thread writes a status file every 100 ms (`$G14D_MIC_STATUS`).
- **Daemon.** `crates/g14d/src/mic.rs`: config `mic.enabled`, `mic.node_name`, `mic.description`, `mic.plugin`; state
  `mic.enabled`, `mic.engine`, `mic.strength`, `mic.input_device`. Controls go live with `pw-cli set-param`; a new
  input device restarts the chain. The daemon does not change the default source (the owner chose G14 Mic as default
  on 2026-12-13, after the live install).
- **Listen live.** D-Bus property `Monitor` (never saved, off at every daemon start): a `pw-loopback` child of the
  daemon plays G14 Mic to the default output (or `mic.monitor_target`), like EasyEffects' monitor, so the owner hears
  what apps get. It dies with the daemon and restarts with the chain. The GUI's "Listen live" section switches
  Cleaned / Original (`Enabled`; the delay stays the same, so the switch compares fairly) and shows the Mic / You hear
  meters. Checked in `tools/verify/mic-daemon.sh` into a private null sink: one link in, out to that sink, no node
  left after `Monitor = false`.

Checks (VCTK-DEMAND p257_008 played into a private source):

| Path | Result |
|---|---|
| Plugin, Enabled = 0 | bit-exact delayed input (200 dB) |
| Plugin NPU vs plugin CPU through PipeWire | 50.4 dB |
| DNSMOS OVRL / P.808: unprocessed, offline model, plugin NPU, plugin CPU | 2.20 / 2.75, 2.95 / 3.83, 3.05 / 3.69, 3.02 / 3.69 |
| Filter-chain process CPU while recording, NPU / CPU engine | 5.6 % / 22 % of one core |
| Same, nothing recording (passive capture) | 0 % |
| Late hops in a 5.6 s run, no switching / with engine switches | 2 / 15 (at start and on each switch) |

- **Sharing the NPU.** After `rt::NPU_IDLE` (3 s) without audio (nothing records from G14 Mic, or it is disabled) the
  worker closes its NPU contexts, so face unlock gets the NPU whole; the next audio reopens them in ~65 ms (those first
  hops pass through). Test `npu_released_when_idle_and_reopened`.

Live on the owner's machine (2026-12-13, internal mic at 35 %, quantum 1024): NPU engine, 4–5.5 % of one core while
recording, 0.4 % after, 91 ms added, 3 late hops at the start of recording (NPU reopening), none after; levels −24…−29 dBFS
in, background −26 dB in → −56…−97 dB out between words.

Open: battery power is not measured yet.

## Column cap (2026-12-13)

`Design::cap_columns(n)` targets `aie.device(npu2_<n>col)` instead of the whole array, and `Design::min_columns()` is
the fewest columns that can hold a design: its cores (4 per column), its memory tiles (1 per column), and its shim DMA
channels (2 down and 2 up per column; each host FIFO uses one, and each core uses one for its weight stream and one more
each way for a state element). `dpdf::Builds::get` caps every DPDFNet2 design at its minimum (`G14D_NPU_NO_COLUMN_CAP`
turns that off, for comparison).

| Design | Cores | Columns |
|---|---|---|
| Encoders | 4 | 3 (shim channels) |
| Both RNN paths | 12 | 7 (one weight stream per core) |
| Mid + decoder | 13 | 7 |

The output is identical to the uncapped designs (52.4 dB vs ORT), and dispatch p50 is unchanged (1.02 / 2.43 / 2.78 ms).
Little is gained for now: the two large designs still take 7 of the 8 columns, because each core streams its own weights
from a shim. Packing them tighter would mean sharing weight streams through a memory tile. The cap changes the MLIR, so
it changes the cache keys: designs built before it are not found, and `g14d-mic-setup` has to run again.

Found while testing: **on battery** (performance profile), the threaded NPU path missed about one hop per second at a
1024-sample block (3–13 late hops in 5 s; the commit before this one did the same). Per-hop time on battery, with hops
coming as PipeWire delivers them (`examples/npu-pace.rs`): p50 6.77 ms, p99 8.14 ms, max 17 ms (a few hops per thousand
take 13–17 ms). A 1024-sample callback completes two or three hops at once, and they were due within one callback
period (21.3 ms). Three hops at ~6.8 ms left about 1 ms of margin, so one slow hop made the next one late. **Fix:**
`rt::SLACK`, one more hop (10 ms) for the worker. With it there are 0 late hops on battery in all `rt` tests, and the
output matches the offline model exactly. Through PipeWire the recording equals the one made on AC, shifted by
480 samples. The cost is +10 ms latency.

## Mic and face on the NPU at the same time (2026-12-14)

`bench/npu` `share` runs DPDFNet2 through `rt::Threaded` (1024-sample blocks every 21.3 ms from a SCHED_FIFO thread,
worker at nice −11 like the plugin's −12) and face recognition (`g14d_face::runtime::Npu`: YuNet + 3 SFace parts on
the NPU, one real IR frame from the camera) in the same process; `bench/mic/share-live.sh` does the same with the
installed "G14 Mic" and `g14 face test` (g14d-faced, root). The machine was under heavy load from other processes
(load average 3–12), so every case ran several times.

| Case | Mic late hops | Face per frame (p50 / p99 / max) |
|---|---|---|
| Mic alone, 20 s | 0 of 2000 | — |
| Face alone, back to back | — | 9.5 / 11.0 / 11.3 ms |
| Face at camera pace (7.5 fps, as g14d-faced runs it), 5 × 30 s | **0 of 15000** | 13.1–16.0 / 17.3–27.8 / 18.1–39.5 ms |
| Same, worker at nice 0, 3 × 30 s | 3, 0, 0 of 3000 | 13.9–14.9 / 16.6–27.1 / 17.1–34.0 ms |
| Face at 7.5 fps, designs reopened every 3 s (each auth), 3 × 30 s | 0, 0 (third run overlapped another NPU test) | reopen 8–11 ms |
| Face back to back (NPU oversubscribed), 3 × 30 s | 96–104 % (all) | 15.5–18.9 / 19.8–35.4 / 25–48 ms |
| Live: G14 Mic recording + 8 × `g14 face test` | 0 | 287–303 ms per test (283–300 ms with the mic off) |

- At the rate face really runs (one lit frame per camera pair, ~7.5/s, or ~8/s with the enrollment pacer) the mic
  keeps every deadline. The two share the NPU by time: a face frame grows from 9.5 to ~14 ms p50 while the mic runs,
  and a face test takes the same time end to end (camera bound).
- The NPU is not partitioned between the two: back-to-back face work (~100 % of the NPU on its own) starves the mic
  completely. Nothing in g14d does that; it would need a second heavy NPU user.
- No mic hop fell back to the CPU in any run (an NPU dispatch error would switch the engine to the CPU; none happened).
- XRT QoS: the amdxdna driver has hardware-context priorities (`AMDXDNA_QOS_*_PRIORITY`; XRT `hw_context` cfg_param
  `priority`), but `g14d-npu` does not set them, and whether the in-tree driver of this kernel passes them to the
  firmware is not checked. Not needed at the measured load.

**Fix: drop stale hops.** After a stall the worker used to process every queued hop, all of them already played dry,
which kept it late. Now the audio side publishes the first hop it can still play (`wanted`) and the worker skips older
hops unprocessed. With a 1 s burst of back-to-back face work (`G14D_SHARE_BURST=1`, 3 runs each): **late hops
46 / 49 / 47 → 22 / 39 / 18**; recovery after the burst is under 0.1 s in both. The model state misses the skipped
hops, so the first hops after a stall are slightly off.

**Fix: no wakeups while idle.** The worker parks with no timeout while asleep (after `NPU_IDLE`), disabled or failed;
the next hop and the setters wake it. Measured with `share idle` (voluntary context switches of the worker thread,
10 s per phase, 2 runs): **asleep 49.9 → 0 /s, disabled 10 → 0 /s**. Reopening is unchanged (NPU back in 43–213 ms,
3 hops pass through). A failed open is not retried per hop (1 attempt over 2 s of audio, test
`failed_open_not_retried_per_hop`).

**Fix: free the model when idle (2026-12-14).** On the idle release (`NPU_IDLE`, or disabled) the worker now drops the
whole `Dpdfnet` (NPU contexts and ~14 MB of weights), not only the NPU, and calls `malloc_trim(0)`. The next hop
reloads it (~9 ms) and opens the NPU (~50 ms); those first hops pass through as before (test
`npu_released_when_idle_and_reopened`: reopened in 75 ms, 0 late hops). RSS of a private mic filter-chain
(`docs/npu-xdna-direct.md` recipe: hardware mic, 8 s capture, 6 s idle, 5 cycles, 2 runs each):

| stage | before | after |
|---|---|---|
| started, never used | 8.4–8.5 MB | 8.4–8.6 MB |
| capturing (NPU open) | 110.6–116.1 MB | 110.7–116.1 MB |
| 6 s after each stop, run 1 | 10.3, 20.6, 20.5, 20.6, 42.8 MB | **10.3, 10.3, 10.3, 10.7, 10.3 MB** |
| 6 s after each stop, run 2 | 10.4, 20.7, 42.9, 21.1, 20.6 MB | **10.2, 10.6, 10.6, 10.2, 10.2 MB** |

## Keeping up under load: one program, realtime worker (2026-12-16)

With the machine loaded the mic missed its deadline (at a 1024 quantum 31 ms for the two or three hops of a callback). All
numbers here are from `examples/mic-load.rs`: blocks fed like PipeWire does, loads `cpu` = 20 × `openssl speed`,
`mem` = 24 × `dd` in 64 MiB blocks, `both`.

| Load | Before: late hops | p50 / p99 | After: late hops | p50 / p99 / max |
|---|---|---|---|---|
| idle | 0 of 800 | 6.64 / 8.82 ms | **0 of 1501** | 5.03 / 6.40 / 12.45 ms |
| cpu | 2 of 800 | 8.09 / 9.21 ms | **0 of 1501** | 5.14 / 6.59 / 7.06 ms |
| mem | 707 of 800 | 13.87 / 18.20 ms | **0 of 1501** | 6.76 / 8.63 / 11.37 ms |
| both | 566 of 800 | 10.55 / 16.63 ms | **0 of 1501** | 6.14 / 7.77 / 9.32 ms |

Live, a private filter-chain on the internal mic recorded to `/dev/null`: 0 late of 1500 in each of the four cases
(the plugin before: cpu 0, mem 705, both 244 of 1000).

**Where the time went.** Not mainly in streaming the weights from DDR. The sum of the three dispatches (p50), each
design run back to back against the three in turn: idle 4.3 → 6.2 ms, cpu 5.5 → 8.3 ms, mem 4.9 → 8.0 ms. Changing the
design costs 2–3 ms a hop, and each dispatch also costs the worker a wakeup and the conversion of every tensor that
goes from one design to the next.

**One program** (`g14d_npu::ops::program`, `dpdf::npu::NpuHop`). The three designs are three stages of one full ELF: one
hardware context, one dispatch. A stage reads the outputs of earlier stages where they were written in DDR, through
chained shim buffer descriptors. The output is bit for bit that of the three designs (30,000 hops with a reset, 0 of
14.4 M samples differ: `examples/npu-parity.rs`), so the quality numbers above hold. Flags, p50 of a dispatch:

| Switching stages by | p50 |
|---|---|
| PDI load by the firmware (no flag) | 5.95 ms |
| register writes, `--expand-load-pdis` (**used**) | **4.91 ms** |
| control packets, `--load-pdi-to-ctrl-pkt` without teardown | 5.23 ms |
| anything with `--reconfig-teardown` | hangs at the dispatch |

The program has its own cache key: **`g14d-mic-setup` has to run again after the update** (75 s). Until then the plugin
uses the three older designs if they are there (6.4 ms a hop idle) and says so on stderr.

**Realtime worker** (`sched.rs`). While hops come the worker runs at SCHED_RR 10: above the camera (5), below PipeWire
(83). It is at normal priority while it opens the model, while disabled and 3 s after the last hop. Both changes are
needed: the program alone was late in 373 (mem) and 257 (both) of 601 hops.

**What a late hop plays** (`rt::LateGain`). It used to play the delayed input: a burst of the noise the model had been
removing. Simulated on 20 VCTK café files with the CPU model (SI-SDR; level of the late hops against the same hops on
time; on time 17.95 dB):

| Late hops | Input | Input × last gain | Silence | Last gain, then back |
|---|---|---|---|---|
| 1 %, single | 17.71, +18.9 dB | 17.89, +0.5 dB | 16.11 | 17.89, +0.5 dB |
| 20 %, three in a row | 15.96, +12.2 dB | 16.21, +0.7 dB | 8.14 | 16.21, +0.7 dB |
| 20 %, 40 in a row | 17.27, +8.6 dB | 16.70, +0.9 dB | — | 17.18, +4.7 dB |

(Silence at 20 % is from an earlier run of the simulation, in which the input scored 15.66.) The last column is what
runs: the level ratio of the last hop that was on time, held for 5 late hops, then back to the plain input over the next
20, because in a long stall an old gain cuts speech. DNSMOS was not run on these.

**Idle.** 0 context switches of the whole filter-chain in 20 s, 10.2 MB after use as before, 95 MB while capturing
(108 MB before). One more fix was needed: glibc raises its trim threshold after large frees and `malloc_trim` leaves the
free top of a thread's arena, which kept up to 10 MB in an idle worker. The worker now pins the threshold at its default
(128 KiB).

**Limit.** With the memory load *and* G14 Camera running (frames replayed from JPEG files,
`cargo run --release -p g14d-camera --example replay-load`), some hops are still late: live 12 (mem) and 3 (both) of 1000,
and 37 and 1 of 1501 in two longer runs with `mem`. The dispatch then stalls for 52–64 ms, seen only while the camera
runs at realtime priority. The driver's kernel worker runs at normal priority, so starvation is likely, but that is not
proven (it needs a root trace). The camera itself drops to 17 fps under the memory load, with the old mic code too;
beside the mic without that load it holds 29–30 fps.

Not measured: battery power and late hops on battery, the XRT fallback host (not built here).
