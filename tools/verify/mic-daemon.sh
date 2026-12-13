#!/usr/bin/env bash
# End-to-end check of the daemon's "G14 Mic": a private session bus (dbus-run-session), private config/state/runtime
# dirs, the speaker chain off, and the mic's input set to a private virtual source fed from a test file, so the real
# microphone, the speakers, the default devices and the real session bus are never touched.
# Checks: the chain starts, D-Bus properties and methods, live control changes (Engine, Enabled) reach the plugin,
# levels while recording, state saved, nothing left after stop. Prints, does not assert.
# Usage: tools/verify/mic-daemon.sh <signal.wav (48 kHz)> <out.raw>   (needs the release libg14d_mic.so)
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
(cd "$REPO" && cargo build -q -p g14d -p g14) || exit 1
BIN=$REPO/target/debug
SIGNAL=$1 OUT=$2
W=$(mktemp -d "$XDG_RUNTIME_DIR/g14d-micdaemon.XXXXXX")
SRC=g14d.micdaemon.src MIC=g14d.micdaemon.mic MON=g14d.micdaemon.monsink
id_of() { pw-cli ls Node | awk -v n="node.name = \"$1\"" '/^\tid /{id=$2; sub(",","",id)} index($0,n){print id; exit}'; }
cleanup() {
  [ -n "${SRC_ID:-}" ] && pw-cli destroy "$SRC_ID" >/dev/null 2>&1
  [ -n "${MON_ID:-}" ] && pw-cli destroy "$MON_ID" >/dev/null 2>&1
  rm -rf "$W"
}
trap cleanup EXIT
pw-cli create-node adapter "{ factory.name=support.null-audio-sink node.name=$SRC node.description=g14d-micdaemon
  media.class=Audio/Source/Virtual audio.channels=1 audio.position=[MONO] object.linger=true priority.session=0 }" >/dev/null
# the monitor plays here, not to the speakers
pw-cli create-node adapter "{ factory.name=support.null-audio-sink node.name=$MON node.description=g14d-micdaemon-monitor
  media.class=Audio/Sink audio.channels=2 audio.position=[FL FR] object.linger=true priority.session=0 }" >/dev/null
sleep 0.5; SRC_ID=$(id_of $SRC); MON_ID=$(id_of $MON); echo "test source id $SRC_ID, monitor sink id $MON_ID"
mkdir -p "$W/config" "$W/state" "$W/run"
printf 'speaker.enabled = false\nmic.node_name = %s\nmic.description = g14d mic daemon test\nmic.plugin = %s\nmic.monitor_target = %s\n' \
  $MIC "$REPO/target/release/libg14d_mic.so" $MON > "$W/config/config"
printf 'mic.input_device = %s\n' $SRC > "$W/state/state"
export G14D_CONFIG_DIR=$W/config G14D_STATE_DIR=$W/state G14D_RUNTIME_DIR=$W/run
export BIN W SIGNAL OUT MIC SRC MON
dbus-run-session -- bash -c '
  P="busctl --user"; I=dev.thanhnn.G14d1.Mic; O="dev.thanhnn.G14d /dev/thanhnn/G14d"
  get() { $P get-property $O $I "$1" | cut -d" " -f2-; }
  "$BIN"/g14d 2> "$W/daemon.log" & DPID=$!
  for i in $(seq 50); do $P get-property $O $I Enabled >/dev/null 2>&1 && break; sleep 0.1; done
  echo "--- properties at start"
  for p in Enabled Engine Strength InputDevice ActiveEngine NpuAvailable LastError; do echo "$p = $(get $p)"; done
  echo "--- AvailableEngines"; $P call $O $I AvailableEngines
  echo "--- InputDevices"; $P call $O $I InputDevices
  pw-record --raw --format f32 --channels 1 --rate 48000 --target "$MIC" "$OUT" & REC=$!
  sleep 1
  pw-link -l | grep -A2 "^$MIC:capture_MONO" | grep -q pw-record && echo "recorder on $MIC" || { echo "recorder NOT on $MIC"; kill $REC; }
  pw-link -l | grep -B1 -A2 "$MIC.capture:input" | head -4
  # playback streams are not linked to sources automatically: link it by hand
  pw-play -P "{ node.name = g14d.micdaemon.play node.autoconnect = false }" "$SIGNAL" & PLAY=$!
  for i in $(seq 20); do pw-link g14d.micdaemon.play:output_MONO "$SRC:input_MONO" 2>/dev/null && break; sleep 0.05; done
  sleep 2; echo "levels while playing: $($P call $O $I GetLevels)  active=$(get ActiveEngine) cpu%=$(get CpuPercent) latency=$(get LatencyMs)"
  $P set-property $O $I Engine s cpu-dpdfnet2; sleep 1.5; echo "after Engine=cpu: active=$(get ActiveEngine) cpu%=$(get CpuPercent)"
  $P set-property $O $I Engine s nope 2>&1 | head -1
  $P set-property $O $I Strength d 0.5; $P set-property $O $I Enabled b false; sleep 1; echo "after Enabled=false: active=$(get ActiveEngine) cpu%=$(get CpuPercent)"
  $P set-property $O $I Enabled b true; $P set-property $O $I Engine s auto
  echo "--- monitor (to the private sink $MON)"; $P set-property $O $I Monitor b true; sleep 1
  echo "Monitor = $(get Monitor)"; pw-link -l | grep -A3 "^$MIC:capture_MONO" | grep -c "input.$MIC.monitor" | sed "s/^/links from $MIC into the monitor: /"
  pw-link -l | grep -A1 "^$MON:playback_FL" | head -2
  $P call $O $I GetLevels | sed "s/^/levels with only the monitor listening: /"
  $P set-property $O $I Monitor b false; sleep 0.5; echo "after Monitor=false, loopback nodes: $(pw-cli ls Node | grep -c "$MIC.monitor")"
  wait $PLAY; sleep 0.5; kill -INT $REC; wait $REC 2>/dev/null
  echo "late hops: $(get FallbackCount)"
  echo "--- idle (nothing recording) cpu% over 3 s"; get CpuPercent >/dev/null; sleep 3; echo "cpu%=$(get CpuPercent)"
  echo "--- state file"; cat "$W/state/state"
  kill $DPID; wait $DPID 2>/dev/null; sleep 0.5
  echo "--- nodes left after stop: $(pw-cli ls Node | grep -c "$MIC")"
  echo "--- daemon log"; cat "$W/daemon.log"
'
echo "recorded $(stat -c %s "$OUT" 2>/dev/null) bytes"
