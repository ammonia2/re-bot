#!/usr/bin/env bash
# Benchmark both detector backends on the Pixel 7 proxy target and record Pi telemetry.
# Target: Raspberry Pi 5, 8 GB, 64-bit OS. See docs/piBenchmark.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
FRAMES="${FRAMES:-$ROOT/data/fixedCamera}"
OUT="${OUT:-$ROOT/benchmarks}"
TELEMETRY="${TELEMETRY:-$OUT/piTelemetry.log}"
ITERATIONS="${ITERATIONS:-100}"
WARMUP="${WARMUP:-10}"
THREADS="${THREADS:-1}"
BACKENDS="${BACKENDS:-onnx ultralytics}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing $PYTHON; run: uv sync --python 3.12" >&2
  exit 1
fi
if ! compgen -G "$FRAMES/*.png" > /dev/null; then
  echo "No PNG frames in $FRAMES; copy data/fixedCamera/*.png there." >&2
  exit 1
fi

model="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)"
arch="$(uname -m)"
memKb="$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
memGiB="$(( (memKb + 524288) / 1048576 ))"
echo "host: $model ($arch), ${memGiB} GiB RAM"
if [[ "$arch" != "aarch64" ]]; then
  echo "warning: not aarch64; this is a smoke test, not a Pi result" >&2
fi
if [[ "$model" != *"Raspberry Pi 5"* ]]; then
  echo "warning: proxy target is Raspberry Pi 5 8GB; this host differs" >&2
fi
if (( memGiB < 8 )); then
  echo "warning: proxy target has 8 GiB; this host has ${memGiB} GiB" >&2
fi

readTemperature() {
  local raw
  raw="$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0)"
  awk -v raw="$raw" 'BEGIN { printf "%.1fC", raw / 1000 }'
}

readThrottled() {
  if command -v vcgencmd > /dev/null 2>&1; then
    vcgencmd get_throttled 2>/dev/null | cut -d= -f2 || echo unknown
  else
    echo unavailable
  fi
}

readArmClock() {
  if command -v vcgencmd > /dev/null 2>&1; then
    vcgencmd measure_clock arm 2>/dev/null | cut -d= -f2 || echo unknown
  else
    echo unavailable
  fi
}

sampler() {
  while true; do
    printf '%s %s throttled=%s arm_clock=%s\n' "$(date +%s)" "$(readTemperature)" "$(readThrottled)" "$(readArmClock)"
    sleep 2
  done
}

mkdir -p "$OUT"
: > "$TELEMETRY"
sampler > "$TELEMETRY" 2>&1 &
samplerPid=$!
trap 'kill "$samplerPid" 2>/dev/null || true' EXIT

for backend in $BACKENDS; do
  echo "== $backend =="
  OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" YOLO_AUTOINSTALL=false \
    "$PYTHON" -B "$ROOT/benchmarks/benchmarkDetector.py" \
    --backend "$backend" --frames "$FRAMES" --output "$OUT/pi${backend}.json" \
    --iterations "$ITERATIONS" --warmup "$WARMUP" --threads "$THREADS"
done

"$PYTHON" - "$OUT" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
print()
print(f"{'backend':12s} {'FPS':>7s} {'mean ms':>8s} {'p95 ms':>8s} {'peak MiB':>9s} {'detections':>10s}")
for backend in ("onnx", "ultralytics"):
    path = out / f"pi{backend}.json"
    if not path.is_file():
        continue
    result = json.loads(path.read_text())
    print(f"{backend:12s} {result['fps']:7.2f} {result['latencyMeanMs']:8.2f} "
          f"{result['latencyP95Ms']:8.2f} {result['processPeakRssMiB']:9.1f} "
          f"{result['framesWithDetections']:10d}")
PY
