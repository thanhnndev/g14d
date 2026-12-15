#!/bin/bash
# Play a test signal through one speaker preset in an isolated PipeWire filter-chain and record its output.
#
#   tools/verify/run.sh [--linear] [--switch|--switch-hard PRESET@SECONDS ...] <preset> <signal.raw> <out.raw>
#
# Nothing reaches the speakers and the mic is never recorded:
# - the filter-chain runs in its own `pipewire -c filter-chain.conf` process with a private config dir, and its output
#   is retargeted to a private null sink (`g14d.verify.null`) instead of the speaker sink;
# - the recorder captures that null sink's monitor, and recording stops (file deleted) unless PipeWire shows it linked
#   to exactly that monitor;
# - everything this script created is removed on exit, also on error or Ctrl-C.
# --linear sets every leveler gain to 0 dB and the dialog lift to 0, and switches the steering fold and keep-panned
# off (they would fold the side tones, which are anti-phase), so only the linear part (EQ + widener) is measured.
# --switch switches the running filter to another preset that many seconds after playback starts, the way the daemon
#   will: the click-free sequence of `g14 speaker switch` (fade out in the limiter, apply, fade in), no reload.
# --switch-hard applies the new values in one Props update (`g14 speaker controls`), to compare.
#
# Needs: the release build (`cargo build --release`), pipewire, pw-cli, pw-link, pw-play, pw-record.
set -euo pipefail

LINEAR=0
SWITCHES=()
while [ $# -gt 0 ]; do
  case $1 in
    --linear) LINEAR=1; shift ;;
    --switch) SWITCHES+=("fade:$2"); shift 2 ;;
    --switch-hard) SWITCHES+=("hard:$2"); shift 2 ;;
    *) break ;;
  esac
done
if [ $# -ne 3 ]; then sed -n '2,17p' "$0" >&2; exit 2; fi
PRESET=$1 SIGNAL=$(realpath "$2") OUT=$(realpath -m "$3")

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
G14=$ROOT/target/release/g14
[ -x "$G14" ] && [ -f "$ROOT/target/release/libg14d_dsp.so" ] || { echo "build first: cargo build --release" >&2; exit 1; }

NULL=g14d.verify.null
INPUT=g14d.verify.input
SPEAKER_SINK=alsa_output.pci-0000_65_00.6.analog-stereo  # g14d_core::filter_chain::Target::ga403wm_speakers()
WORK=$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/g14d-verify.XXXXXX")
PW_PID= REC_PID= NULL_ID=

node_id() { pw-cli ls Node | awk -v n="node.name = \"$1\"" '/^\tid /{id=$2} index($0, n){gsub(",", "", id); print id}'; }
has_node() { [ -n "$(node_id "$1")" ]; }

cleanup() {
  [ -n "$REC_PID" ] && kill "$REC_PID" 2>/dev/null && wait "$REC_PID" 2>/dev/null
  [ -n "$PW_PID" ] && kill "$PW_PID" 2>/dev/null && wait "$PW_PID" 2>/dev/null
  [ -n "$NULL_ID" ] && pw-cli destroy "$NULL_ID" >/dev/null 2>&1
  rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

if has_node "$NULL" || has_node "$INPUT"; then
  echo "a $NULL or $INPUT node already exists (another run?); stop it first" >&2; exit 1
fi

# Private null sink. object.linger keeps it after pw-cli exits, so cleanup destroys it by id.
pw-cli create-node adapter "{ factory.name=support.null-audio-sink node.name=$NULL node.description=g14d-verify
  media.class=Audio/Sink audio.channels=2 audio.position=[FL FR] object.linger=true }" >/dev/null
for _ in $(seq 20); do NULL_ID=$(node_id "$NULL"); [ -n "$NULL_ID" ] && break; sleep 0.1; done
[ -n "$NULL_ID" ] || { echo "null sink was not created" >&2; exit 1; }

# Filter-chain config: the preset, retargeted from the speakers to the null sink.
mkdir -p "$WORK/pw/filter-chain.conf.d"
cp /usr/share/pipewire/filter-chain.conf "$WORK/pw/"
"$G14" speaker render "$PRESET" \
  | sed -e "s/$SPEAKER_SINK/$NULL/" -e 's/g14d\.speaker/g14d.verify/g' -e 's/"G14 Speakers"/"g14d verify"/' \
  | if [ $LINEAR = 1 ]; then sed -E 's/("Gain at -?[0-9]+ dBFS"|"Dialog lift dB"|"Fold"|"Keep panned") = -?[0-9.]+/\1 = 0.00/g'; else cat; fi \
  > "$WORK/pw/filter-chain.conf.d/g14d.conf"
grep -q "$SPEAKER_SINK" "$WORK/pw/filter-chain.conf.d/g14d.conf" && { echo "config still targets the speakers" >&2; exit 1; }

PIPEWIRE_CONFIG_DIR=$WORK/pw LADSPA_PATH=$ROOT/target/release pipewire -c filter-chain.conf >"$WORK/pipewire.log" 2>&1 &
PW_PID=$!
for _ in $(seq 50); do has_node "$INPUT" && break; sleep 0.1; done
has_node "$INPUT" || { echo "filter-chain did not start:" >&2; cat "$WORK/pipewire.log" >&2; exit 1; }
sleep 0.5

pw-record --raw --format f32 --channels 2 --rate 48000 --target "$NULL" -P '{ stream.capture.sink=true node.name=g14d.verify.rec }' "$OUT" &
REC_PID=$!
sleep 1
# The recorder has its own node name, so another pw-record running at the same time is not counted.
# Every source linked into the recorder's input ports must be this null sink's monitor (FL and FR), nothing else.
# (Reading only the recorder's own ports: other nodes' links, such as the mic chain on alsa_input, are not ours.)
SOURCES=$(pw-link -l | awk '/^[^ \t]/ {port = $0} /^[ \t]*\|<-/ && port ~ /^g14d\.verify\.rec:input_/ {print $2}' | sort)
if [ "$SOURCES" != "$(printf '%s\n' "$NULL:monitor_FL" "$NULL:monitor_FR")" ]; then
  echo "recorder sources: ${SOURCES:-none}" >&2
  echo "recorder is not on the null sink monitor: stopped, recording deleted" >&2
  kill "$REC_PID"; wait "$REC_PID" 2>/dev/null || true; REC_PID=; rm -f "$OUT"; exit 1
fi

PLAY_START=$(date +%s.%N)
pw-play --raw --format f32 --channels 2 --rate 48000 --target "$INPUT" "$SIGNAL" &
PLAY_PID=$!
FILTER_ID=$(node_id "$INPUT")
for sw in "${SWITCHES[@]}"; do
  mode=${sw%%:*} spec=${sw#*:}
  to=${spec%@*} at=${spec#*@}
  if [ "$mode" = hard ]; then
    STEPS="0 $("$G14" speaker controls "$to")"
  else
    STEPS=$("$G14" speaker switch "$to")
  fi
  sleep "$(python3 -I -c "print(max(0.0, $at - ($(date +%s.%N) - $PLAY_START)))")"
  while read -r wait_ms props; do
    pw-cli set-param "$FILTER_ID" Props "$props" >/dev/null
    [ "$wait_ms" -gt 0 ] && sleep "$(python3 -I -c "print($wait_ms / 1000)")"
  done <<<"$STEPS"
  echo "switched to $to ($mode) at $(python3 -I -c "print(round($(date +%s.%N) - $PLAY_START, 2))") s" >&2
done
wait $PLAY_PID
sleep 1
kill -INT "$REC_PID"; wait "$REC_PID" 2>/dev/null || true; REC_PID=
echo "recorded $(stat -c %s "$OUT") bytes from $PRESET$([ $LINEAR = 1 ] && echo ' (linear)')" >&2
