#!/usr/bin/env bash
# Stress harness for a rare spin of the sidebar tests under the wgpu
# simulator (see docs/known-issues.md). Runs the `iced_luminate` widget
# interaction tests (`widgets::interaction::`) without ICED_TEST_BACKEND
# (iced_test then picks wgpu) in
# parallel lanes, each run under `gdb`, until a deadline:
# - the tests' own watchdog (`luminate/tests/it/watchdog.rs`) bounds each test;
#   under gdb (LUMINATE_TEST_UNDER_GDB=1) a timeout interrupts the process
#   and gdb prints every thread's backtrace before the run ends;
# - per run: its duration and each test's (LUMINATE_TEST_TIMING=1);
# - every 10 s: load average, available memory and, if visible, the GPU.
# Contention (a CPU-bound build, a GPU workload) is the caller's to start
# and stop; this script only observes.
#
# Usage: tools/stress-widgets.sh OUT_DIR [SECONDS=3600] [LANES=4]
#   GDB=/path/to/gdb (default: `gdb` on PATH, else `nix-shell -p gdb`)
#   LUMINATE_TEST_TIMEOUT_SECS overrides the tests' limit.
set -euo pipefail
export LUMINATE_GPU_PERMITS="${LUMINATE_GPU_PERMITS:-on}"
cd "$(dirname "$0")/.."
OUT=${1:?output directory}
SECONDS_BUDGET=${2:-3600}
LANES=${3:-4}
mkdir -p "$OUT"
GDB=${GDB:-$(command -v gdb || nix-shell -p gdb --run 'command -v gdb' 2>/dev/null | tail -1)}
cargo test -p iced_luminate --all-features --test it --no-run 2> "$OUT/build.log"
BIN=$(grep -o 'target/debug/deps/it-[0-9a-f]*' "$OUT/build.log" | tail -1)
[ -x "$BIN" ] || { echo "no iced_luminate test binary" >&2; exit 1; }
BIN=$PWD/$BIN
DEADLINE=$(( $(date +%s) + SECONDS_BUDGET ))
echo "binary $BIN, gdb $GDB, $LANES lanes until $(date -d @$DEADLINE +%T)" | tee "$OUT/summary.log"

monitor() {
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -1 || true)
    mem=$(awk '/MemAvailable/ {print int($2/1024) " MiB"}' /proc/meminfo)
    echo "$(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) avail $mem gpu ${gpu:-n/a}"
    sleep 10
  done > "$OUT/resources.log"
}

lane() {
  local lane=$1 run=0
  cd luminate
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    run=$((run + 1))
    local log="$OUT/lane$lane-run$run.log" start end
    start=$(date +%s.%N)
    env -u ICED_TEST_BACKEND LUMINATE_TEST_TIMING=1 LUMINATE_TEST_UNDER_GDB=1 \
      "$GDB" -q -batch -ex 'handle SIGPIPE nostop noprint' -ex run \
      -ex 'thread apply all bt 40' -ex kill --args "$BIN" --nocapture widgets::interaction:: > "$log" 2>&1 || true
    end=$(date +%s.%N)
    local status=ok
    grep -q '=== watchdog' "$log" && status=WATCHDOG
    # gdb's own thread messages can interleave with libtest's summary line,
    # so success is the inferior exiting normally with no failed test.
    if [ "$status" = ok ] && { ! grep -q 'exited normally\]' "$log" || grep -q '^test .* FAILED' "$log"; }; then
      status=FAILED
    fi
    echo "$(date +%T) lane $lane run $run $(awk "BEGIN {printf \"%.2f\", $end - $start}") s $status" >> "$OUT/runs.log"
    grep '^timing ' "$log" | sed "s/^/lane $lane run $run /" >> "$OUT/timings.log" || true
    # Keep only the logs worth reading.
    [ "$status" = ok ] && rm -f "$log"
  done
}

monitor &
for l in $(seq 1 "$LANES"); do lane "$l" & done
wait
{
  echo "runs: $(wc -l < "$OUT/runs.log"), watchdog: $(grep -c WATCHDOG "$OUT/runs.log" || true), failed: $(grep -c FAILED "$OUT/runs.log" || true)"
  awk '{print $(NF-2)}' "$OUT/runs.log" | sort -n | awk '{a[NR]=$1} END {print "run seconds: median " a[int(NR/2)+1] ", p99 " a[int(NR*0.99)+1] ", max " a[NR]}'
  awk '{print $(NF-1)}' "$OUT/timings.log" | sort -n | awk '{a[NR]=$1} END {print "test ms: median " a[int(NR/2)+1] ", p99 " a[int(NR*0.99)+1] ", max " a[NR]}'
} | tee -a "$OUT/summary.log"
