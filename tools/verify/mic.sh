#!/bin/bash
# Run a test recording through the "G14 Mic" filter-chain (LADSPA g14d_denoise) in isolation and record its output.
#
#   tools/verify/mic.sh <signal.wav (48 kHz)> <out.raw (f32 mono)> [Prop=value@seconds ...]
#
# Nothing touches the real microphone, the default devices or the PipeWire config:
# - the signal is played into a private mono null sink (`g14d.mictest.src`), which stands in for the microphone;
# - the filter-chain runs in its own `pipewire -c filter-chain.conf` process with a private config dir and captures
#   that null sink's monitor; its source is `g14d.mictest.mic` (priority 0, so it is never picked as the default);
# - the recorder captures only that source; everything created here is removed on exit.
# Prop=value@seconds: set a plugin control while playing (Enabled, Engine, Strength), e.g. Engine=2@3.
# The status file the plugin writes is printed at the end.
# Env: G14D_MIC_MODEL, G14D_NPU_CACHE (see g14d_denoise::rt::Config::default_paths). Needs the release build.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SIGNAL=$1 OUT=$2; shift 2
SRC=g14d.mictest.src MIC=g14d.mictest.mic CAP=g14d.mictest.capture
WORK=$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/g14d-mictest.XXXXXX")
PW_PID= REC_PID= SRC_ID=
node_id() { pw-cli ls Node | awk -v n="node.name = \"$1\"" '/^\tid /{id=$2} index($0, n){gsub(",", "", id); print id}'; }
cleanup() {
  [ -n "$REC_PID" ] && kill "$REC_PID" 2>/dev/null && wait "$REC_PID" 2>/dev/null
  [ -n "$PW_PID" ] && kill "$PW_PID" 2>/dev/null && wait "$PW_PID" 2>/dev/null
  [ -n "$SRC_ID" ] && pw-cli destroy "$SRC_ID" >/dev/null 2>&1
  rm -rf "$WORK"
}
trap cleanup EXIT INT TERM
for n in $SRC $MIC $CAP; do [ -z "$(node_id $n)" ] || { echo "$n already exists (another run?)" >&2; exit 1; }; done

pw-cli create-node adapter "{ factory.name=support.null-audio-sink node.name=$SRC node.description=g14d-mictest
  media.class=Audio/Sink audio.channels=1 audio.position=[MONO] object.linger=true priority.session=0 }" >/dev/null
for _ in $(seq 20); do SRC_ID=$(node_id $SRC); [ -n "$SRC_ID" ] && break; sleep 0.1; done
[ -n "$SRC_ID" ] || { echo "null sink was not created" >&2; exit 1; }

mkdir -p "$WORK/pw/filter-chain.conf.d"
cp /usr/share/pipewire/filter-chain.conf "$WORK/pw/"
cat > "$WORK/pw/filter-chain.conf.d/g14d-mic.conf" <<CONF
context.modules = [
  { name = libpipewire-module-filter-chain
    args = {
      node.description = "g14d mic test"
      media.name = "g14d mic test"
      audio.rate = 48000
      audio.channels = 1
      audio.position = [ MONO ]
      filter.graph = {
        nodes = [ { type = ladspa name = denoise plugin = $ROOT/target/release/libg14d_mic.so label = g14d_denoise
                    control = { "Enabled" = 1 "Engine" = 0 "Strength" = 1 } } ]
      }
      capture.props = { node.name = "$CAP" target.object = "$SRC" stream.capture.sink = true node.passive = true }
      playback.props = { node.name = "$MIC" media.class = Audio/Source priority.session = 0 }
    }
  }
]
CONF
G14D_MIC_STATUS=$WORK/status PIPEWIRE_CONFIG_DIR=$WORK/pw pipewire -c filter-chain.conf >"$WORK/pipewire.log" 2>&1 &
PW_PID=$!
for _ in $(seq 50); do [ -n "$(node_id $MIC)" ] && break; sleep 0.1; done
[ -n "$(node_id $MIC)" ] || { echo "filter-chain did not start:" >&2; cat "$WORK/pipewire.log" >&2; exit 1; }
# wait for the engine to load (status file says active=npu-... or cpu-...)
for _ in $(seq 100); do grep -qE '^active=(npu|cpu)' "$WORK/status" 2>/dev/null && break; sleep 0.1; done

pw-record --raw --format f32 --channels 1 --rate 48000 --target "$MIC" "$OUT" &
REC_PID=$!
sleep 1
if ! pw-link -l | grep -A3 "^$MIC:capture_MONO" | grep -q pw-record; then
  pw-link -l | grep -A3 "$MIC" >&2 || true
  echo "recorder is not on $MIC: stopped, recording deleted" >&2
  kill "$REC_PID"; wait "$REC_PID" 2>/dev/null || true; REC_PID=; rm -f "$OUT"; exit 1
fi
CAP_ID=$(node_id $CAP)
START=$(date +%s.%N)
pw-play --target "$SRC" "$SIGNAL" &
PLAY_PID=$!
for sw in "$@"; do
  prop=${sw%%=*} rest=${sw#*=}; val=${rest%@*} at=${rest#*@}
  sleep "$(python3 -I -c "print(max(0.0, $at - ($(date +%s.%N) - $START)))")"
  pw-cli set-param "$CAP_ID" Props "{ params = [ \"denoise:$prop\" $val ] }" >/dev/null
  echo "set $prop=$val at $(python3 -I -c "print(round($(date +%s.%N) - $START, 2))") s" >&2
done
wait $PLAY_PID
sleep 1
echo "--- status" >&2; cat "$WORK/status" >&2
kill -INT "$REC_PID"; wait "$REC_PID" 2>/dev/null || true; REC_PID=
grep -iE "error|warn|g14d" "$WORK/pipewire.log" | head -5 >&2 || true
echo "recorded $(stat -c %s "$OUT") bytes" >&2
