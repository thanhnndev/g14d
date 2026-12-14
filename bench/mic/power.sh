#!/bin/bash
# Power with "G14 Mic": nothing recording (off), recording on the NPU, recording on the CPU fallback.
# States are interleaved (off, npu, cpu) for ROUNDS rounds of SECS seconds each; the first 5 s of each state are
# dropped (engine switch, NPU reopen). Samples every 0.5 s:
#   - APU package power: amdgpu hwmon power1_average ("PPT", W; readable as a user),
#   - battery discharge: BAT current_now × voltage_now (W; only meaningful on battery).
# Restores the daemon's Engine afterwards. Needs the g14d user service with the mic chain running.
#   bench/mic/power.sh [rounds] [secs] > results.tsv
set -u
ROUNDS=${1:-4}
SECS=${2:-30}
BUS=(busctl --user)
OBJ=(dev.thanhnn.G14d /dev/thanhnn/G14d dev.thanhnn.G14d1.Mic)
hw=$(grep -l amdgpu /sys/class/hwmon/hwmon*/name | head -1 | xargs dirname)
bat=$(ls -d /sys/class/power_supply/BAT* | head -1)
old=$("${BUS[@]}" get-property "${OBJ[@]}" Engine | awk '{print $2}' | tr -d '"')
rec=""
cleanup() {
    [ -n "$rec" ] && kill "$rec" 2>/dev/null
    "${BUS[@]}" set-property "${OBJ[@]}" Engine s "$old"
}
trap cleanup EXIT
echo -e "round\tstate\tt\tpkg_w\tbat_w\tbat_status\tlate_hops\tactive\tsys_cpu_pct"
# whole-system CPU busy % since the previous sample (other processes add noise to the power readings)
prev=($(awk '/^cpu /{print $2+$3+$4+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat))
for r in $(seq 1 "$ROUNDS"); do
    for s in off npu cpu; do
        [ -n "$rec" ] && { kill "$rec" 2>/dev/null; wait "$rec" 2>/dev/null; rec=""; }
        case $s in
            npu) "${BUS[@]}" set-property "${OBJ[@]}" Engine s npu-dpdfnet2 ;;
            cpu) "${BUS[@]}" set-property "${OBJ[@]}" Engine s cpu-dpdfnet2 ;;
        esac
        if [ "$s" != off ]; then
            pw-record --target g14d.mic --rate 48000 --channels 1 /dev/null &
            rec=$!
        fi
        start=$(date +%s%3N)
        while :; do
            ms_=$(( $(date +%s%3N) - start ))
            (( ms_ >= SECS * 1000 )) && break
            t=$(awk -v m=$ms_ 'BEGIN{printf "%.1f", m/1000}')
            if (( ms_ >= 5000 )); then
                p=$(awk '{printf "%.3f", $1/1e6}' "$hw/power1_average")
                b=$(awk -v c="$(cat $bat/current_now)" -v v="$(cat $bat/voltage_now)" 'BEGIN{printf "%.3f", c*v/1e12}')
                st=$(tr -d ' ' < "$bat/status")
                ms=/run/user/$(id -u)/g14d/mic/status
                late=$(grep -s '^late_hops=' $ms | cut -d= -f2)
                act=$(grep -s '^active=' $ms | cut -d= -f2)
                cur=($(awk '/^cpu /{print $2+$3+$4+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat))
                cpu=$(awk -v b=$((cur[0]-prev[0])) -v t=$((cur[1]-prev[1])) 'BEGIN{printf "%.1f", t ? 100*b/t : 0}')
                prev=("${cur[@]}")
                printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$r" "$s" "$t" "$p" "$b" "$st" "${late:-}" "${act:-}" "$cpu"
            fi
            sleep 0.5
        done
    done
done
