#!/usr/bin/env bash
# Records the visualizer window (only that window) playing one scene from start to end, as a .mov.
#
# Usage: scripts/viz/record.sh <out.mov> <puzzle> [app options...]
#   app options are aoc2026-viz's (--part, --speed, --window, --example, ...); the script adds
#   --hold (so the recording starts on the first frame) and --quit-at-end (which ends it).
#   RECORD_HOLD=<seconds> sets the hold (default 1.5).
#
# Needs Screen Recording permission for the terminal (the same as window screenshots).
# Example: scripts/viz/record.sh ~/Desktop/day01-part1.mov 1 --part 1 --window 1280x720
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
cd "$root"

if (($# < 2)); then
    sed -n '2,11s/^# \{0,1\}//p' "$0"
    exit 2
fi
out=$1
shift

swift build -c release --product aoc2026-viz >/dev/null
app="$(swift build -c release --show-bin-path)/aoc2026-viz"

"$app" "$@" --hold "${RECORD_HOLD:-1.5}" --quit-at-end >"$root/.build/viz-record.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT

"$here/tool.sh" window wait "$pid" >/dev/null
sleep 0.3  # let the launch-time resize (--window) land
window=$("$here/tool.sh" window list "$pid" | awk '/layer 0 on-screen/ { print $1; exit }')
[[ -n "$window" ]] || { echo "no on-screen window for pid $pid" >&2; exit 1; }

rm -f "$out"
screencapture -x -o -v -l"$window" "$out" &  # -o: no window shadow
recorder=$!
wait "$pid" || true
kill -INT "$recorder" 2>/dev/null || true
wait "$recorder" || true
trap - EXIT

[[ -s "$out" ]] || { echo "recording failed: $out is missing or empty" >&2; exit 1; }
echo "$out: window $window of pid $pid"
