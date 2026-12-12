#!/bin/bash
# Run the whole speaker-chain verification and print one result line per check.
#
#   tools/verify/verify.sh [MEASUREMENTS_DIR] [PRESET...]
#
# MEASUREMENTS_DIR defaults to ../zephyrus-g14-linux-migration/dolby-capture/data2 next to this repo.
# PRESET defaults to every preset except off. Per preset:
#   linear  tones with leveler gains at 0 dB  -> EQ shape and widener against the Windows data
#   levels  1 kHz at -60..-1 dBFS, full chain  -> leveler static curve against the measured gains
# About 1 minute per preset. Recordings go to a temporary directory and are deleted at the end.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HERE=$ROOT/tools/verify
DATA=${1:-$ROOT/../zephyrus-g14-linux-migration/dolby-capture/data2}
[ $# -gt 0 ] && shift
[ -d "$DATA" ] || { echo "measurements not found: $DATA" >&2; exit 1; }

(cd "$ROOT" && cargo build -q --release)
G14=$ROOT/target/release/g14
mapfile -t PRESETS < <(if [ $# -gt 0 ]; then printf '%s\n' "$@"; else "$G14" speaker list | awk '$1 != "off" {print $1}'; fi)

WORK=$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/g14d-verify-all.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
python3 -I "$HERE/signals.py" tones "$WORK/tones"
python3 -I "$HERE/signals.py" levels "$WORK/levels"

for p in "${PRESETS[@]}"; do
  state=$("$G14" speaker list | awk -v p="$p" '$1 == p {print $2}')
  feat=$DATA/$state/features.json
  [ -f "$feat" ] || { echo "$p: no $feat" >&2; exit 1; }
  echo "== $p ($state)"
  "$HERE/run.sh" --linear "$p" "$WORK/tones.raw" "$WORK/$p.tones.raw"
  python3 -I "$HERE/analyze.py" tones "$WORK/$p.tones.raw" "$WORK/tones.json" "$feat"
  "$G14" speaker measured "$p" > "$WORK/$p.measured"
  "$HERE/run.sh" "$p" "$WORK/levels.raw" "$WORK/$p.levels.raw"
  python3 -I "$HERE/analyze.py" levels "$WORK/$p.levels.raw" "$WORK/levels.json" "$WORK/$p.measured"
done
