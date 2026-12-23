English | [Tiếng Việt](README.vi.md)

# g14d

A small native Rust companion for the **ASUS ROG Zephyrus G14 2025 (GA403WM)** on Linux
(CachyOS, Umbriel compositor, Noctalia shell).
Made by [thanhnndev](https://github.com/thanhnndev) · [Sponsor on GitHub](https://github.com/sponsors/thanhnndev).

It covers the OEM extras that kept this laptop on Windows **and that asusctl does not cover**:

| Area | What g14d does | Status |
|---|---|---|
| Speakers | Rebuilds the measured Dolby Atmos speaker response (EQ, virtualizer, dialog enhancer, leveler, limiter) as a PipeWire filter chain, 19 measured presets | Working: offline checks pass, running on the owner's laptop, listening test in progress |
| Microphone | Real-time noise suppression on the NPU (DPDFNet2, chosen by benchmark), CPU fallback; "G14 Mic" source | Working on the owner's laptop; quality by ear not checked yet |
| Camera | "G14 Camera", a virtual camera with background blur, automatic framing, portrait light and mirror; the person is found on the NPU; the webcam opens only while an app reads it | Working on the owner's laptop (30 fps at 720p); Zoom, Discord and battery not tested; needs a [manual setup](docs/studio-effects.md#setup) |
| Face unlock | IR-camera face login for greetd, lock screen, sudo and polkit; detection and recognition on the NPU; password stays as fallback | Working for the owner, one face per look (glasses / no glasses); separate root package `g14d-face` |
| Display | Per-app colour profiles: switch the factory GameVisual ICC and HDR mode when a matching app is focused | Working on the owner's laptop through Umbriel's IPC (ICC needs HDR off; an HDR switch blanks ~1.2 s); ICCs not yet compared with Windows by eye |

Status: **alpha, tested on one laptop.** Latest release: [v0.3.0](https://github.com/thanhnndev/g14d/releases/tag/v0.3.0). The plan and its order are in [ROADMAP.md](ROADMAP.md).

## The app

![G14 Settings: one screen with live readings, mode, sound, microphone, face unlock, battery, GPU, keyboard and display](docs/images/g14d-settings.png)

- **G14 Settings** (`g14d-gui`) is one screen, no side menu: live CPU temperature, package power and the three fans;
  the performance mode (and which one to use on the charger and on battery); speaker presets; noise suppression;
  face unlock; charge limit, GPU mode, keyboard light and panel overdrive. Anything you set once (fan curves, power
  limits, lighting effects, adding a face, mic engine…) opens as a dialog; Esc closes it.
- It draws on the Radeon iGPU (Vulkan limited to its driver, so the NVIDIA GPU stays asleep), about 2 ms a frame;
  the software renderer is the fallback. Nothing runs when the window is closed.
- **Noctalia panel** (plugin `thanhnn/g14d`): the everyday controls from the bar, in the shell's own theme with g14d's
  red for what is selected. On other desktops a tray icon (`g14d-tray`) opens a small popover instead.
- **Default devices** (General): one switch makes G14 Mic the default input, another puts G14 Camera first in Edge,
  Chrome, Chromium, Brave and Vivaldi, so apps get them without choosing; off brings back the choice from before.
  Other apps pick their own camera ([what each app does](docs/default-devices.md)). Also `g14 defaults`.
- **Click to Do** (General): starts the sister app [Click to Do](https://github.com/thanhnndev/click-to-do-linux) (freeze the screen, then
  copy text, links, QR codes, colours or a region), or shows where to get it. Its text detector runs on g14d's NPU code. The button is newer than v0.3.0:
  until the next release it needs a build from a checkout.
- **About** (General): version, author, source code and a Sponsor button; links open in your browser. Also
  `g14 about`.
- **Listen live** (hear yourself through G14 Mic) works only with headphones: through the built-in speakers the mic
  would pick itself up.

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

- **No root daemon for the main app.** g14d runs in the user session; privileged hardware access goes through asusd.
  The one exception is face unlock (`g14d-faced`), which must run as root for the login screen; it ships as its own package.
- **Audio DSP runs inside PipeWire**, not in g14d. g14d writes and switches filter-chain presets; switching a preset changes
  control values on a running filter, so audio does not drop out. Custom DSP that PipeWire lacks ships as a LADSPA plugin (`g14d-dsp`).
- **Decide by measurement.** Every engine choice (mic denoiser, speaker chain, display switching) is benchmarked on this laptop
  before it becomes the default. Results are committed under `bench/`.
- **Idle cost close to zero.** The daemon sleeps on events; the GUI only starts when opened.
- **No Dolby code or files.** The speaker chain is rebuilt from black-box loopback measurements, not from Dolby binaries or tuning files.

## Layout

```
crates/
  g14d-core/     speaker model and filter-chain generator, D-Bus names, per-app display rules
  g14d/          user-session daemon: speaker and mic filter-chains, D-Bus API
  g14/           command-line client and `g14 setup`
  g14d-gui/      settings window, tray and Noctalia shell helper (iced)
  g14d-dsp/      LADSPA plugins for PipeWire filter-chain (leveler, limiter)
  g14d-mic/      LADSPA plugin: DPDFNet2 noise suppression for "G14 Mic"
  g14d-denoise/  mic noise-suppression engines behind one trait (NPU, CPU)
  g14d-npu/      shared XDNA2 layer: NPU host, MLIR helpers, native aiecc + Peano toolchain, op library
  g14d-xdna/     NPU host straight on the amdxdna driver (ioctls, no XRT)
  g14d-camera/   "G14 Camera": webcam, person mask on the NPU, blur, framing, light, v4l2loopback output
  g14d-face/     face unlock: g14d-faced service, YuNet + SFace on the NPU, setup
  pam-g14face/   PAM module that asks g14d-faced
bench/           mic and NPU benchmarks: harness, method, results
packaging/       release bundle, Arch packages, systemd units, Noctalia and Umbriel plugins
tools/           EQ fit, offline PipeWire checks, listening sweeps
docs/            design notes and measurements
```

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

## Install

Everything installs per user, without root, into `~/.local`. The installer then runs `g14 setup`: it starts the
`g14d` user service and makes "G14 Speakers" the default sink at your current volume (the speakers go to 100 % and
the volume control moves after the processing, so nothing gets louder) and sets the internal mic to 35 %, the
highest level that does not clip it.

**From a release** (downloads the latest bundle and checks its SHA-256):

```bash
curl -fsSLO https://github.com/thanhnndev/g14d/releases/latest/download/install.sh && bash install.sh
```

**Arch / CachyOS package** (builds from git; then run `g14 setup` once as your user):

```bash
cd packaging/arch && makepkg -si
```

**From a checkout** (needs Rust 1.90 or later):

```bash
./install.sh --build
```

G14 Mic runs on the NPU through the in-kernel `amdxdna` driver; AMD XRT is not needed to run it. Run
`g14d-mic-setup` once, and again after an update (about 75 s), to build the NPU design (with the bundled aiecc + Peano toolchain, no XRT).
Without it the mic runs on the CPU. The DPDFNet2 model is not shipped; the installer says where to put it.
Face unlock is a separate root package: see [packaging/face](packaging/face/README.md).

Options: `--no-setup` (files only), `--tray` / `--no-tray` (the tray is enabled when Noctalia is not installed),
`--force` (speaker processing on another model; the presets are measured on the GA403WM). Needs PipeWire,
WirePlumber and `pactl`; the settings window and the panel need `asusd` for the ASUS controls.

Remove it again: `~/.local/share/g14d/install.sh --uninstall` restores the previous default sink and volume, stops
the services and deletes the installed files (your settings in `~/.config/g14d` stay). For the package:
`g14 setup --undo`, then `sudo pacman -R g14d-git`.

Releases are built with `packaging/release/publish.sh` (the bundle does not link XRT). CI on GitHub checks
formatting, lints and tests with the NPU code built in; tests that need the NPU itself are skipped there.

## Support

If g14d is useful to you, you can support its development:

- [GitHub Sponsors](https://github.com/sponsors/thanhnndev) (no fee for personal sponsors)
- [Ko-fi](https://ko-fi.com/thanhnndev)
- MoMo (Vietnam): **0346542636**

## License

MIT, © thanhnndev. Not affiliated with ASUS, Dolby Laboratories, AMD or Cirrus Logic. Dolby, Dolby Atmos and Dolby Vision are trademarks of
Dolby Laboratories.
