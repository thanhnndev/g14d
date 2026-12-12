English | [Tiếng Việt](README.vi.md)

# g14d

A small native Rust companion for the **ASUS ROG Zephyrus G14 2025 (GA403WM)** on Linux
(CachyOS, Umbriel compositor, Noctalia shell).

It covers the OEM extras that kept this laptop on Windows **and that asusctl does not cover**:

| Area | What g14d does | Status |
|---|---|---|
| Speakers | Rebuilds the measured Dolby Atmos speaker response (EQ, virtualizer, dialog enhancer, leveler, limiter) as a PipeWire filter chain | In progress: offline checks pass, not on the speakers yet |
| Microphone | Real-time noise suppression; the engine is chosen by benchmark, **NPU (XDNA2) evaluated first** | Benchmark |
| Display | Per-app colour profiles: switch the factory GameVisual ICC and HDR mode when a matching app is focused | Research |

Status: **pre-alpha, nothing usable yet.** The plan and its order are in [ROADMAP.md](ROADMAP.md).

## What g14d does not do

ASUS hardware control stays with **[asusctl / asusd](https://gitlab.com/asus-linux/asusctl)**. g14d does not reimplement it.
On this laptop asusctl 6.5 already handles:

- performance profiles (`asusctl profile`)
- fan curves for CPU, GPU and mid fans (`asusctl fan-curve`)
- battery charge limit and one-shot charge (`asusctl battery`)
- firmware attributes: GPU MUX, dGPU disable, NVIDIA TGP / dynamic boost / temp target, PPT PL1–PL3, panel overdrive, boot sound (`asusctl armoury`)
- keyboard backlight and Aura effects (`asusctl aura`, `asusctl leds`)
- the Slash LED bar commands (`asusctl slash`)

g14d only adds something ASUS-specific when asusctl cannot do it on this model, and only after checking.
Where a gap exists, the preferred fix is a patch to asusctl, not a parallel implementation.

## Design rules

- **No root daemon.** g14d runs in the user session. Privileged hardware access goes through asusd.
- **Audio DSP runs inside PipeWire**, not in g14d. g14d writes and switches filter-chain presets; switching a preset changes
  control values on a running filter, so audio does not drop out. Custom DSP that PipeWire lacks ships as a LADSPA plugin (`g14d-dsp`).
- **Decide by measurement.** Every engine choice (mic denoiser, speaker chain, display switching) is benchmarked on this laptop
  before it becomes the default. Results are committed under `bench/`.
- **Idle cost close to zero.** The daemon sleeps on events; the GUI only starts when opened.
- **No Dolby code or files.** The speaker chain is rebuilt from black-box loopback measurements, not from Dolby binaries or tuning files.

## Layout

```
crates/
  g14d-core/     speaker model and filter-chain generator, per-app display rules
  g14d/          user-session daemon: PipeWire presets, display profiles, tray
  g14/           command-line client
  g14d-dsp/      LADSPA plugins for PipeWire filter-chain (leveler, limiter)
  g14d-denoise/  mic noise-suppression backends behind one trait (NPU, CPU)
bench/mic/       mic denoiser benchmark: harness, method, results
presets/speaker/ generated speaker filter-chain presets
docs/            design notes
```

A GUI crate is added once the daemon works (iced is the current candidate; see ROADMAP.md).

## Hardware

| Part | Detail |
|---|---|
| CPU / iGPU | AMD Ryzen AI 9 HX 370 / Radeon 890M |
| NPU | AMD XDNA2 `1022:17f0`, kernel driver `amdxdna` |
| dGPU | NVIDIA RTX 5060 Laptop |
| Display | Samsung OLED `SDC419C`, 2880×1800 120 Hz, HDR |
| Audio | Realtek ALC285 + 2× Cirrus Logic CS35L56 amps, internal mic on ALC285 |

## Related

- [zephyrus-g14-linux-migration](https://github.com/thanhnndev/zephyrus-g14-linux-migration): the Dolby loopback measurements
  (19 profile states) and migration research this project builds on.

## Building

```bash
cargo build --release
```

Requires Rust 1.90 or later. Nothing is installed or enabled yet.

## License

MIT. Not affiliated with ASUS, Dolby Laboratories, AMD or Cirrus Logic. Dolby, Dolby Atmos and Dolby Vision are trademarks of
Dolby Laboratories.
