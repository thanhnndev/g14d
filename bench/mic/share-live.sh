#!/bin/bash
# Live check of mic and face sharing the NPU: record from "G14 Mic" (the installed chain) and run `g14 face test`
# N times meanwhile (g14d-faced, root). Prints the mic's late hops during the face tests (from the plugin's status
# file, after a 4 s warm-up so the NPU reopening is not counted) and each test's time as g14d-faced reports it.
#   bench/mic/share-live.sh [tests] [gap seconds]     (mic off: G14D_SHARE_NO_MIC=1)
set -u
N=${1:-10}
GAP=${2:-2}
ms=/run/user/$(id -u)/g14d/mic/status
rec=""
if [ -z "${G14D_SHARE_NO_MIC:-}" ]; then
    pw-record --target g14d.mic --rate 48000 --channels 1 /dev/null &
    rec=$!
    trap 'kill $rec 2>/dev/null' EXIT
    sleep 4
fi
late() { grep -s '^late_hops=' "$ms" | cut -d= -f2; }
l0=$(late)
for i in $(seq 1 "$N"); do
    g14 face test 2500 | tail -1
    sleep "$GAP"
done
l1=$(late)
if [ -n "$rec" ]; then
    echo "mic late hops during the tests: $((l1 - l0)) ($(grep '^active=' $ms))"
fi
