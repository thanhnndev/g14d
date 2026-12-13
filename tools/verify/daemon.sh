#!/usr/bin/env bash
# End-to-end check of the g14d daemon: a private session bus (dbus-run-session), a private null sink as the output,
# and private config/state/runtime dirs. It never touches the speakers, the default devices or the real session bus.
# Checks: start with the default preset, the filter output linked to the null sink, `g14 speaker set` (timing, live
# control value), unknown ids rejected, state saved, watchdog restart of a killed filter-chain, saved preset after a
# daemon restart, no filter nodes left after stop. Read the output: it prints, it does not assert.
# Usage: tools/verify/daemon.sh   (builds the debug binaries first)
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
(cd "$REPO" && cargo build -q -p g14d -p g14 -p g14d-dsp) || exit 1
BIN=$REPO/target/debug
W=$(mktemp -d "$XDG_RUNTIME_DIR/g14d-daemontest.XXXXXX")
NULL=g14d.daemontest.null
PREFIX=g14d.daemontest
id_of() { pw-cli ls Node | awk -v n="node.name = \"$1\"" '/^\tid /{id=$2; sub(",","",id)} index($0,n){print id; exit}'; }
cleanup() {
  [ -n "${DPID:-}" ] && kill "$DPID" 2>/dev/null; sleep 0.5
  [ -n "${NULL_ID:-}" ] && pw-cli destroy "$NULL_ID" >/dev/null 2>&1
  rm -rf "$W"
}
trap cleanup EXIT
pw-cli create-node adapter "{ factory.name=support.null-audio-sink node.name=$NULL node.description=g14d-daemontest
  media.class=Audio/Sink audio.channels=2 audio.position=[FL FR] object.linger=true }" >/dev/null
sleep 0.5; NULL_ID=$(id_of $NULL); echo "null sink id $NULL_ID"
mkdir -p "$W/config" "$W/state" "$W/run"
printf 'speaker.sink = %s\nspeaker.node_prefix = %s\nspeaker.description = g14d daemon test\nmic.enabled = false\n' $NULL $PREFIX > "$W/config/config"
export G14D_CONFIG_DIR=$W/config G14D_STATE_DIR=$W/state G14D_RUNTIME_DIR=$W/run
dbus-run-session -- bash -c '
  '"$BIN"'/g14d 2> "'"$W"'/daemon.log" & DPID=$!
  for i in $(seq 50); do '"$BIN"'/g14 speaker get >/dev/null 2>&1 && break; sleep 0.1; done
  echo "--- get (fresh state, expect dynamic)"; '"$BIN"'/g14 speaker get
  ID=$(pw-cli ls Node | awk "/^\tid /{id=\$2; sub(\",\",\"\",id)} /node.name = \"'"$PREFIX"'.input\"/{print id; exit}")
  echo "filter node $ID; links into null sink:"; pw-link -l | grep -A2 "'"$PREFIX"'.output" | grep -c "'"$NULL"'"
  echo "--- set movie-detailed"; time '"$BIN"'/g14 speaker set movie-detailed; '"$BIN"'/g14 speaker get
  echo "--- live value check"
  want=$('"$BIN"'/g14 speaker controls movie-detailed | grep -o "\"eq_l_0:b0\" [-0-9.e]*" | cut -d" " -f2)
  got=$(pw-dump $ID | grep -A1 "\"eq_l_0:b0\"" | tail -1 | tr -d " ,")
  echo "eq_l_0:b0 expected $want live $got"
  echo "--- bad id"; '"$BIN"'/g14 speaker set nope; echo "exit $?"
  busctl --user call dev.thanhnn.G14d /dev/thanhnn/G14d dev.thanhnn.G14d1.Speaker SetPreset s nope; echo "busctl exit $?"
  echo "--- state file"; cat "'"$W"'/state/state"
  echo "--- kill filter-chain, watchdog should restart it"
  pid=$(pgrep -P $DPID pipewire)
  echo "child pid $pid"; kill $pid; sleep 3.5; '"$BIN"'/g14 speaker get
  echo "--- restart daemon, expect saved preset"
  kill $DPID; wait $DPID 2>/dev/null; sleep 0.5
  echo "leftover filter nodes: $(pw-cli ls Node | grep -cE "node.name = .'"$PREFIX"'.(input|output)")"
  '"$BIN"'/g14d 2>> "'"$W"'/daemon.log" & DPID=$!
  for i in $(seq 50); do '"$BIN"'/g14 speaker get >/dev/null 2>&1 && break; sleep 0.1; done
  '"$BIN"'/g14 speaker get
  kill $DPID; wait $DPID 2>/dev/null; sleep 1.5
  echo "leftover filter nodes after stop: $(pw-cli ls Node | grep -cE "node.name = .'"$PREFIX"'.(input|output)")"
'
echo "--- daemon log"; cat "$W/daemon.log"
echo "--- defaults"; pactl get-default-sink; pactl get-default-source
