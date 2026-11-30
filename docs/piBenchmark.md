# Pi benchmark profile: Pixel 7 proxy

The deployment target in `docs/reBotHardwareGuide.docx` is an Android phone, not a Pi. This document defines the Pi used only as a stand-in for a normal Google Pixel 7 while the phone app does not exist, and records what that proxy can and cannot prove.

## Chosen target

**Raspberry Pi 5, 8 GB**, 64-bit Raspberry Pi OS, active cooler, official 27 W USB-C supply (5 V / 5 A), A2 microSD or NVMe.

| | Pixel 7 (Tensor G2) | Pi 5 8 GB (proxy) | Pi 4 8 GB |
| --- | --- | --- | --- |
| CPU | 2x Cortex-X1 2.85 GHz + 2x A78 2.35 GHz + 4x A55 1.8 GHz | 4x Cortex-A76 2.4 GHz | 4x Cortex-A72 1.8 GHz |
| RAM | 8 GB LPDDR5, about 51 GB/s | 8 GB LPDDR4X-4267, about 17 GB/s | 8 GB LPDDR4-3200, about 12.8 GB/s |
| GPU | Mali-G710 | VideoCore VII | VideoCore VI |
| Use | real target | **chosen proxy** | too slow |

No Pi matches the Pixel 7's X1/A78 cores or LPDDR5 bandwidth. The Pi 5 is the closest available board and is slower on both compute and memory, so a real-time result on it is a conservative lower bound: the phone should not be slower. It is not a phone measurement. In reports, label it **"Pi 5 8 GB proxy for Pixel 7"**, never "Pixel 7 result".

Pi 5 4 GB was rejected because the PyTorch/Ultralytics stack is tight there and an out-of-memory failure would look like a model result. Record peak RSS instead and compare it with the phone's usable memory budget.

An RK3588 board (Orange Pi 5, Radxa Rock 5B) is closer in CPU topology (4x A76 + 4x A55) but is not a Pi and is not the contract's deployment path. Keep the Pi 5 as the primary proxy.

## What is invalid

- x86 laptop or GPU-lab numbers are not Pi numbers, even when single-threaded.
- QEMU/ARM emulation is for compatibility only; timings are dominated by translation.
- Cgroup or thread caps on x86 do not emulate ARM cores or LPDDR4X bandwidth.

## Setup on the Pi

```bash
sudo apt update
sudo apt install -y python3-venv libopenblas0 libgl1 libglib2.0-0
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/ammonia2/re-bot.git
cd re-bot
~/.local/bin/uv sync --python 3.12

# Models and frames are gitignored; copy them from the development machine:
#   models/yolo11n.pt
#   models/yolo11n.onnx     (exported at detectorInputSize, 224)
#   data/fixedCamera/*.png
# or export the ONNX model on the Pi:
~/.local/bin/uv run python benchmarks/exportOnnx.py
```

The ONNX model must match `detectorInputSize` in `config/robotConfig.yaml`. The recorded 320 px laptop results are not comparable with the current 224 px configuration; this profile measures 224 px.

## Run

```bash
chmod +x tools/piBenchmark.sh
tools/piBenchmark.sh
```

The runner refuses to start without PNG frames and a Python environment. It warns when the host is not a Pi 5 with 8 GB but still runs, so it can be smoke-tested on another machine. It writes:

- `benchmarks/piOnnx.json` and `benchmarks/piUltralytics.json`, the same schema as the laptop results;
- `benchmarks/piTelemetry.log`, temperature, throttled flags and ARM clock every 2 s;
- a printed side-by-side summary.

Run it on the official supply, with the cooler fitted and nothing else running. For a thermal result, repeat the full run for at least 10 minutes and keep the telemetry log; a single 100-call run is a latency result, not a sustained one.

## What to report

| Field | Why |
| --- | --- |
| FPS, mean / p95 latency | real-time check against the 30 FPS camera |
| Process CPU % | one core saturated means no headroom for tracking |
| Peak RSS | compare with the phone's usable memory, not its marketing 8 GB |
| `throttled` flags | `0x0` throughout is required for a valid sustained number |
| Temperature | shows whether the cooler and case are adequate |
| Model hash and input size | keeps the comparison honest |

The Pixel 7's 8 GB is shared with Android. Treat peak RSS above roughly 2 GB as a deployment risk even on an 8 GB phone.

## ARM64 runner estimate (no Pi required)

GitHub's public-repo ARM64 runner (`ubuntu-24.04-arm`) is a real ARM64 CPU, so it gives a second data point while the Pi is unavailable. `.github/workflows/edgeBench.yml` runs the 224 px pipeline for both backends on three committed Webots frames at four threads (the multi-core ceiling) and at one thread (the shipped `detectorThreads: 1`), then measures a model-only YOLO11n ONNX 640 reference and writes `benchmarks/armResults.json` and `benchmarks/armResults-1t.json`.

The scaling reference is the published Ultralytics Pi 5 number: **147.20 ms** for YOLO11n, ONNX, FP32, 640 px, model inference only, Ultralytics 8.4.14 ([Raspberry Pi guide](https://docs.ultralytics.com/guides/raspberry-pi/)). The workflow computes

    scaling = 147.20 ms / (YOLO11n ONNX 640 on the runner)

and multiplies the measured 224 px pipeline latency by that factor.

This is an **estimate, not a Pi 5 measurement**:

- The runner is a Cobalt 100 / Neoverse N2 class VM, newer and faster than the Pi 5 Cortex-A76. Raw runner FPS is optimistic; the scaling factor only partly corrects for it.
- GitHub runners are shared VMs. Use p50/p95 and repeat runs, not a single mean.
- The estimate assumes the Pi 5 / runner ratio is the same at 224 px as at 640 px.
- No thermal throttling, sustained load, LPDDR4X bandwidth, power draw or camera IO is modeled.
- The published reference is model-only; the 224 px pipeline includes pre/postprocessing.

Keep the Pi 5 8 GB run as the deployment number. Use the ARM estimate only to bracket it.

## Closed-loop latency check

`perceptionLatencySeconds` holds the last observation for `ceil(perceptionLatencySeconds / controlStepSeconds)` control steps, which approximates a detector that updates less often than the control loop. Set it in the config for a permanent test, or override it for one headless run:

```bash
REBOT_PERCEPTION_LATENCY=0.08 .venv/bin/python experiments/simDiagnostics.py \
  --seconds 120 --commands "3:follow red" --observation vision \
  --webots ~/webots/webots
```

At the 32 ms control step, 0.08 s refreshes perception every 3rd step (96 ms between detector frames). Values below 32 ms round to one step and behave like the baseline. This models the perception update rate, not wall-clock blocking, thermal throttling or a queue of late frames.

| Latency | Control steps held | Detector period |
| ---: | ---: | ---: |
| 0.03 s | 1 | 32 ms |
| 0.08 s | 3 | 96 ms |
| 0.15 s | 5 | 160 ms |
