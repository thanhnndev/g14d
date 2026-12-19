# Default devices: G14 Mic and G14 Camera without choosing them in every app

Settings → General → **Default devices**, or `g14 defaults mic|camera on|off`. Kept by the daemon (`MakeDefault` on
`dev.thanhnn.G14d1.Mic` and `dev.thanhnn.G14d1.Camera`, state keys `mic.make_default`, `camera.make_default`). Turning
a switch off brings back what was chosen before.

![Default devices on the General page (demo mode)](images/g14d-default-devices.png)

## Microphone

PipeWire has a real default source, and apps that record from "the default" follow it (Edge and Chrome list "Default"
first and use it unless a site remembers another input).

- **On**: the configured default source (`default.configured.audio.source`, which WirePlumber keeps across reboots) is
  remembered, then set to `g14d.mic`. The daemon sets it again each time G14 Mic starts, so it stays the default across
  g14d restarts. A default you pick by hand later lasts until the next start of G14 Mic.
- **Off**: if G14 Mic is still the default, the remembered source is the default again (else the internal mic).
- **No loop**: G14 Mic's capture stream used to follow the default source when no input was chosen. With G14 Mic as the
  default that would be itself, so while the default is (or is about to be) G14 Mic the capture names a real device:
  the previous default, else the internal mic, never a `g14d.*` node (`mic::capture_target`, test
  `never_captures_itself_when_it_is_the_default`). WirePlumber would also refuse a link inside one filter-chain
  (`node.link-group`), but would then pick its own "best" device instead of the one you had.
- **No real source yet** (at login before WirePlumber lists the internal mic, or no mic at all): while the capture has
  to be pinned and nothing real is listed, G14 Mic does not start (it would follow the default, itself); the
  daemon's existing 2 s watch tick tries again, so once it runs there is no extra wakeup. When a source appears the
  chain starts pinned to it and only then becomes the default (test `waits_for_a_real_source_instead_of_following_itself`,
  and the last step of the live test below).
- **G14 Mic missing**: nothing is set while the chain cannot start. If it goes away later, the configured default stays
  `g14d.mic` and WirePlumber uses the internal mic until it is back.

Measured on the GA403WM (2026-12-19, `G14D_LIVE_MIC=1 cargo test -p g14d live_default_source -- --ignored --nocapture`,
a second chain `g14d.mictest` beside the real G14 Mic; nothing recorded):

| Step | Configured default source | In effect |
|---|---|---|
| before | `alsa_input.pci-0000_65_00.6.analog-stereo` | same |
| chain cannot start, switch on | unchanged | same |
| on | `g14d.mictest` (capture linked from `alsa_input…:capture_FL/FR`) | same |
| off | `alsa_input.pci-0000_65_00.6.analog-stereo` | same |
| on, then the chain stops | `g14d.mictest` | `alsa_input.pci-0000_65_00.6.analog-stereo` |
| login: on, no source listed | unchanged (`alsa_input…`), chain not started | same |
| next tick, internal mic listed | `g14d.mictest`, capture linked from `alsa_input…:capture_FL/FR` | same |

## Camera

Linux has no system-wide default camera; each app decides. What was measured (2026-12-19, device lists only, the webcam
never streamed; `enumerateDevices()` in a headless browser with a temporary profile and camera permission granted
through DevTools):

| App | What decides the first camera | Without g14d | With the switch on |
|---|---|---|---|
| Microsoft Edge 159, Google Chrome 159 | Per-profile list `media.video_input.user_preference_ranking` in `Preferences` (what edge://settings/content/camera and the site prompt change); without it the V4L2 order | `ASUS FHD webcam`, `G14 Camera` | `G14 Camera`, `ASUS FHD webcam` |
| Same, the owner's real Edge profile (copy) | The owner's list was `["ASUS FHD webcam"]` | webcam first | G14 Camera first, list kept after Edge quits |
| Sites that remember a device id (Meet, Teams…) | The site's own storage | their choice | their choice (pick G14 Camera once there) |
| Firefox | Its own V4L2 order or the PipeWire camera portal | not installed: not measured | — |
| PipeWire camera portal apps (OBS PipeWire source, Firefox/Chrome with the PipeWire camera) | WirePlumber's `Video/Source` nodes | **G14 Camera has no node**: WirePlumber probed `/dev/video20` at boot before g14d opened it, when `exclusive_caps=1` showed it as an output only | not handled |

The switch therefore rewrites that list in every profile of Edge (stable, beta, dev), Chrome (stable, beta, dev),
Chromium, Brave and Vivaldi, native or Flatpak: "G14 Camera" first, the others after it in their order. The list
before is saved in the state file and put back when the switch is turned off (unless you chose another camera in the
browser since: that stays). Only that one member of `Preferences` changes; the file keeps its permissions. A browser
rewrites `Preferences` from memory while it runs, so the profiles of a running browser wait and are written once it
has quit (its `SingletonLock` is gone; checked on the daemon's existing 2 s tick, only while something waits). A
browser left running gets the new order only once it is **fully** closed: Edge and Chrome often keep running in the
background after the last window closes ("Continue running background extensions and apps"), so quit it from its tray
icon or turn that option off. The
page shows each browser as "G14 Camera first", "open: … after you close it" or "its own camera order".

### Not done, with their costs (for the owner to choose)

- **Portal apps**: give G14 Camera a PipeWire node. Either WirePlumber probes it again after g14d-camera has opened the
  loopback (a `udevadm trigger` on `/dev/video20` needs root; restarting WirePlumber cuts all sound for about a
  second), or the daemon creates the node itself (`api.v4l2.source` on `/dev/video20`), which needs measuring with a
  portal app first; none is installed here.
- **Hide the real webcam from apps** (so G14 Camera is the only camera): needs root (udev rule or ACL on
  `/dev/video0`), and g14d-camera runs as the same user, so it would also lose the webcam unless it moved to a
  privileged helper. Not recommended.
