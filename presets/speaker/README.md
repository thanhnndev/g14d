# Speaker presets (PipeWire filter-chain)

One `libpipewire-module-filter-chain` config per measured preset, written by `tools/speaker-presets.sh` from
`g14 speaker render <preset>`. Do not edit them: change `g14d-core` and regenerate (`--check` says whether they are
current). g14d does not read these files: the daemon renders the chain itself and switches presets on the running
filter. They are here for using the chain without g14d, or for reading what a preset does.

The graph is the same in every file (10 `bq_raw` EQ slots per channel, mid/side widener with 6 slots on the side
signal, `g14d_leveler`, `g14d_limiter`, then the volume gains); only the values differ. `off.conf` is the same graph
with flat values.

Without g14d (one preset at a time; every file creates the same `g14d.speaker.*` nodes):

```bash
mkdir -p ~/.config/pipewire/filter-chain.conf.d
cp presets/speaker/dynamic.conf ~/.config/pipewire/filter-chain.conf.d/g14d-speaker.conf
LADSPA_PATH=/path/to/dir/with/libg14d_dsp.so pipewire -c filter-chain.conf
```

Then pick the "G14 Speakers" sink. The output goes to the GA403WM's speaker sink
(`alsa_output.pci-0000_65_00.6.analog-stereo`, `target.object` in `playback.props`); on another machine, change it.
The presets are measured on the GA403WM's speakers and are meant only for them.
