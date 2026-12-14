#!/bin/bash
# Added latency and CPU cost of one speaker preset at one quantum, in an isolated PipeWire filter-chain.
#
#   tools/verify/perf.sh <preset> <quantum|default> [seconds]
#
# Nothing reaches the speakers and the mic is never recorded. A private 4-channel null sink (FL FR RL RR) takes the
# filter-chain's output on FL/FR and the same test signal, linked straight from the player, on RL/RR. One recorder
# captures that sink's monitor, so processed and direct audio share one clock and the chain's added latency is the
# offset between them (`g14d-bench-speaker lag`). Recording stops unless every source of the recorder is that monitor.
#
# The quantum is forced on the player stream (node.force-quantum); the null sink drives its own graph, so the rest of
# the session keeps its quantum (checked: the printed pw-top line shows the null sink as driver).
# CPU: user+system time of the filter-chain process over the middle of the playback, in % of one core, plus pw-top's
# BUSY (DSP time per cycle) for the chain nodes; then the same process idle for 10 s after playback.
#
# Needs: cargo build --release -p g14 -p g14d-dsp, and bench/speaker built (cargo build --release in bench/speaker).
set -euo pipefail

if [ $# -lt 2 ]; then sed -n '2,16p' "$0" >&2; exit 2; fi
PRESET=$1 QUANT=$2 SECS=${3:-30}

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
G14=$ROOT/target/release/g14
BENCH=$ROOT/bench/speaker/target/release/g14d-bench-speaker
[ -x "$G14" ] && [ -f "$ROOT/target/release/libg14d_dsp.so" ] && [ -x "$BENCH" ] || { sed -n '16p' "$0" >&2; exit 1; }

NULL=g14d.perf.null
INPUT=g14d.perf.input
SPEAKER_SINK=alsa_output.pci-0000_65_00.6.analog-stereo  # g14d_core::filter_chain::Target::ga403wm_speakers()
WORK=$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/g14d-perf.XXXXXX")
PW_PID= REC_PID= PLAY_PID= NULL_ID=

node_id() { pw-cli ls Node | awk -v n="node.name = \"$1\"" '/^\tid /{id=$2} index($0, n){gsub(",", "", id); print id}'; }
has_node() { [ -n "$(node_id "$1")" ]; }
ticks() { awk '{print $14 + $15}' "/proc/$1/stat"; }

cleanup() {
  [ -n "$PLAY_PID" ] && kill "$PLAY_PID" 2>/dev/null && wait "$PLAY_PID" 2>/dev/null
  [ -n "$REC_PID" ] && kill "$REC_PID" 2>/dev/null && wait "$REC_PID" 2>/dev/null
  [ -n "$PW_PID" ] && kill "$PW_PID" 2>/dev/null && wait "$PW_PID" 2>/dev/null
  [ -n "$NULL_ID" ] && pw-cli destroy "$NULL_ID" >/dev/null 2>&1
  rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

if has_node "$NULL" || has_node "$INPUT"; then echo "a $NULL or $INPUT node already exists; stop it first" >&2; exit 1; fi

pw-cli create-node adapter "{ factory.name=support.null-audio-sink node.name=$NULL node.description=g14d-perf
  media.class=Audio/Sink audio.channels=4 audio.position=[FL FR RL RR] object.linger=true }" >/dev/null
for _ in $(seq 20); do NULL_ID=$(node_id "$NULL"); [ -n "$NULL_ID" ] && break; sleep 0.1; done
[ -n "$NULL_ID" ] || { echo "null sink was not created" >&2; exit 1; }

mkdir -p "$WORK/pw/filter-chain.conf.d"
cp /usr/share/pipewire/filter-chain.conf "$WORK/pw/"
"$G14" speaker render "$PRESET" \
  | sed -e "s/$SPEAKER_SINK/$NULL/" -e 's/g14d\.speaker/g14d.perf/g' -e 's/"G14 Speakers"/"g14d perf"/' \
  > "$WORK/pw/filter-chain.conf.d/g14d.conf"
grep -q "$SPEAKER_SINK" "$WORK/pw/filter-chain.conf.d/g14d.conf" && { echo "config still targets the speakers" >&2; exit 1; }

PIPEWIRE_CONFIG_DIR=$WORK/pw LADSPA_PATH=$ROOT/target/release pipewire -c filter-chain.conf >"$WORK/pipewire.log" 2>&1 &
PW_PID=$!
for _ in $(seq 50); do has_node "$INPUT" && break; sleep 0.1; done
has_node "$INPUT" || { echo "filter-chain did not start:" >&2; cat "$WORK/pipewire.log" >&2; exit 1; }
sleep 0.5

"$BENCH" noise "$SECS" "$WORK/noise.raw"
REC=$WORK/rec.raw
pw-record --raw --format f32 --channels 4 --channel-map FL,FR,RL,RR --rate 48000 --target "$NULL" \
  -P '{ stream.capture.sink=true node.name=g14d.perf.rec }' "$REC" &
REC_PID=$!
sleep 1
SOURCES=$(pw-link -l | awk '/^[^ \t]/ {port = $0} /^[ \t]*\|<-/ && port ~ /^g14d\.perf\.rec:input_/ {print $2}' | sort)
if [ "$SOURCES" != "$(printf '%s\n' "$NULL:monitor_FL" "$NULL:monitor_FR" "$NULL:monitor_RL" "$NULL:monitor_RR")" ]; then
  echo "recorder sources: ${SOURCES:-none}: not the null sink monitor, stopped, recording deleted" >&2
  kill "$REC_PID"; wait "$REC_PID" 2>/dev/null || true; REC_PID=; rm -f "$REC"; exit 1
fi

PLAY_PROPS='{ node.name=g14d.perf.play }'
[ "$QUANT" != default ] && PLAY_PROPS="{ node.name=g14d.perf.play node.force-quantum=$QUANT node.latency=$QUANT/48000 }"
pw-play --raw --format f32 --channels 2 --rate 48000 --target "$INPUT" -P "$PLAY_PROPS" "$WORK/noise.raw" &
PLAY_PID=$!
# direct copy of the signal to RL/RR; the signal starts with 1 s of silence, so the link is up before it plays
for _ in $(seq 30); do pw-link -o 2>/dev/null | grep -q '^g14d.perf.play:output_FL' && break; sleep 0.05; done
pw-link g14d.perf.play:output_FL "$NULL:playback_RL"
pw-link g14d.perf.play:output_FR "$NULL:playback_RR"

# CPU over the middle of the playback
sleep $((SECS / 4 + 1))
T0=$(ticks "$PW_PID") W0=$(date +%s.%N)
pw-top -b -n 4 >"$WORK/top.txt" 2>/dev/null || true
sleep $((SECS / 2 - 1))
T1=$(ticks "$PW_PID") W1=$(date +%s.%N)
wait "$PLAY_PID"; PLAY_PID=
sleep 0.5
kill -INT "$REC_PID"; wait "$REC_PID" 2>/dev/null || true; REC_PID=
# idle: playback ended, the filter-chain process stays
sleep 2
I0=$(ticks "$PW_PID") IW0=$(date +%s.%N)
sleep 10
I1=$(ticks "$PW_PID") IW1=$(date +%s.%N)
HZ=$(getconf CLK_TCK)
RSS=$(awk '/VmRSS/ {print $2}' "/proc/$PW_PID/status")

echo "== $PRESET, quantum $QUANT"
awk -v t=$((T1 - T0)) -v hz="$HZ" -v a="$W0" -v b="$W1" 'BEGIN {printf "cpu_playing %.2f %% of one core\n", t / hz / (b - a) * 100}'
awk -v t=$((I1 - I0)) -v hz="$HZ" -v a="$IW0" -v b="$IW1" 'BEGIN {printf "cpu_idle %.2f %% of one core\n", t / hz / (b - a) * 100}'
echo "rss ${RSS} kB"
# last pw-top frame: the driver (null sink) and the chain's nodes
awk '/^S +ID/ {frame = ""} {frame = frame $0 "\n"} END {printf "%s", frame}' "$WORK/top.txt" \
  | grep -E '^S +ID|g14d\.perf' || true
"$BENCH" lag "$REC" 4
