#!/bin/bash
# Write one PipeWire filter-chain config per speaker preset into presets/speaker/, from `g14 speaker render`.
#
#   tools/speaker-presets.sh           regenerate presets/speaker/*.conf
#   tools/speaker-presets.sh --check   exit 1 if any file differs from what the current build renders
#
# Needs the release build of the CLI: cargo build --release -p g14
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
G14=$ROOT/target/release/g14
OUT=$ROOT/presets/speaker
[ -x "$G14" ] || { echo "build first: cargo build --release -p g14" >&2; exit 1; }
CHECK=0; [ "${1:-}" = --check ] && CHECK=1

mapfile -t IDS < <("$G14" speaker list | awk '{print $1}')
STATUS=0
for id in "${IDS[@]}"; do
  f=$OUT/$id.conf
  if [ $CHECK = 1 ]; then
    if ! "$G14" speaker render "$id" | cmp -s - "$f"; then echo "stale: $f" >&2; STATUS=1; fi
  else
    "$G14" speaker render "$id" > "$f"
  fi
done
# no file for a preset that no longer exists
for f in "$OUT"/*.conf; do
  id=$(basename "$f" .conf)
  printf '%s\n' "${IDS[@]}" | grep -qx "$id" && continue
  if [ $CHECK = 1 ]; then echo "unknown preset: $f" >&2; STATUS=1; else rm -f "$f"; fi
done
[ $CHECK = 1 ] && [ $STATUS = 0 ] && echo "presets/speaker: ${#IDS[@]} files current"
exit $STATUS
