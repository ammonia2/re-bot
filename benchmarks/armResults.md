# ARM64 runner and Pi 5 estimate

Workflow: `edgeBench` on GitHub's `ubuntu-24.04-arm` runner, commit `08be807`.

- Run 1 (push, 4 threads): https://github.com/ammonia2/re-bot/actions/runs/46462514185
- Run 2 (manual repeat, 4 threads): https://github.com/ammonia2/re-bot/actions/runs/46463457843
- Run 3 (4 threads and 1 thread): https://github.com/ammonia2/re-bot/actions/runs/46464801867
- Run 4 (final workflow repeat): https://github.com/ammonia2/re-bot/actions/runs/46466295554

The final repeat produced scaling 2.60 and estimates of 25.4 ms (ONNX, 4 threads) and 64.2 ms (ONNX, 1 thread), consistent with the 25-28 ms and 63-64 ms ranges above.

`armOnnx224.json`, `armUltralytics224.json`, `armReference640.json` and `armResults.json` are the run 1 four-thread artifact. The `*-1t.json` files and `armResults-1t.json` are the run 3 single-thread results and estimate, recomputed with the four-thread reference as described below.

## Measured on the ARM64 runner

Hardware: 4 vCPU (Cobalt 100 / Neoverse N2 class), 15.6 GiB RAM, aarch64, Python 3.12.16, onnxruntime 1.32.0, ultralytics 8.4.223, torch 2.15.0. Four inference threads, 100 measured calls over the three committed Webots frames.

| Backend | 224 px mean / p50 / p95 | FPS | Peak RSS | Init | Detections |
| --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime | 10.36 / 9.56 / 15.95 ms | 96.5 | 132.8 MiB | 56.3 ms | 66/100 |
| Ultralytics/PyTorch | 23.42 / 23.32 / 24.22 ms | 42.7 | 1027.4 MiB | 1227.4 ms | 66/100 |

The shipped config uses `detectorThreads: 1`, so run 3 also measured the single-thread baseline on the same runner:

| Backend | 224 px mean / p50 / p95 | FPS | Peak RSS | Init | Detections |
| --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime | 23.74 / 23.72 / 24.01 ms | 42.1 | 135.6 MiB | 47.3 ms | 66/100 |
| Ultralytics/PyTorch | 34.93 / 34.93 / 35.35 ms | 28.6 | 1029.6 MiB | 1153.4 ms | 66/100 |

## Scaling reference

- Published Pi 5: YOLO11n, ONNX, FP32, 640 px, model inference only: **147.20 ms** (Ultralytics 8.4.14, [Raspberry Pi guide](https://docs.ultralytics.com/guides/raspberry-pi/)).
- Runner: same model and input, raw ONNX Runtime, 4 threads: **55.31 ms** mean (55.03 ms p50, 56.59 ms p95).
- Scaling factor: 147.20 / 55.31 = **2.66**.
- Applied to the 224 px pipeline, which includes pre/postprocessing.
- The runner's 1-thread 640 measure is 178.93 ms, but it is not used as the divisor: the published Pi 5 reference is a 4-thread result. The 1-thread pipeline estimate reuses the 4-thread machine factor.

## Estimated Pi 5 (not measured)

| Backend | Threads | Estimated mean / p95 | Estimated FPS |
| --- | ---: | ---: | ---: |
| ONNX Runtime | 4 | 27.6 / 42.5 ms | 36.3 |
| Ultralytics/PyTorch | 4 | 62.3 / 64.5 ms | 16.0 |
| ONNX Runtime | 1 | 63.2 / 63.9 ms | 15.8 |
| Ultralytics/PyTorch | 1 | 93.0 / 94.1 ms | 10.8 |

The single-thread rows match the shipped config; the four-thread rows are the multi-core ceiling.

### Repeat run

| Run | ONNX 224 mean / p95 | PyTorch 224 mean / p95 | Reference 640 mean | Scaling | Estimated ONNX mean / p95 | Estimated PyTorch mean / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.36 / 15.95 ms | 23.42 / 24.22 ms | 55.31 ms | 2.66 | 27.6 / 42.5 ms | 62.3 / 64.5 ms |
| 2 | 9.98 / 11.60 ms | 24.09 / 24.82 ms | 55.57 ms | 2.65 | 26.4 / 30.7 ms | 63.8 / 65.7 ms |

Run-to-run means agree within about 4%. The ONNX p95 varies more (11.6-15.9 ms on the runner), so use the worst p95 (42.5 ms estimated) for timing budgets. The PyTorch estimate is consistently about 62-64 ms.

The ONNX mean estimate is 26-28 ms, below the 32 ms control step, so the control loop can keep up on average. The p95 estimate is 31-43 ms, so occasional late frames remain a risk. The PyTorch estimate is well below real time.

## Caveats

- The runner is a Cobalt 100 / Neoverse N2 class VM, newer and faster than the Pi 5 Cortex-A76. Raw runner FPS is optimistic; the scaling factor only partly corrects for it.
- GitHub runners are shared VMs. The two runs are a repeatability check; use p50/p95, not one mean.
- The estimate assumes the Pi 5 / runner ratio is the same at 224 px as at 640 px and that pre/postprocessing scales similarly.
- The single-thread estimate applies the four-thread machine factor to the single-thread pipeline; it assumes the Pi 5's four A76 cores scale like the runner's four cores.
- No thermal throttling, sustained load, LPDDR4X bandwidth, power draw or camera IO is modeled.
- The published reference is model-only; the 224 px pipeline includes pre/postprocessing.
- **These are estimates, not Pi 5 measurements.** Only the actual board can produce the deployment number.

## Closed-loop latency check

`perceptionLatencySeconds` (or `REBOT_PERCEPTION_LATENCY`) holds the last observation for `ceil(latency / controlStepSeconds)` control steps. It models a fixed perception period, not jitter or thermal drift.

Short headless runs (30 s, `follow red`):

| Hold | Target in view | Median distance | Range sensor closest | Steps inside rover radius | Storage-room steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 ms (baseline) | 78% | 2.7 m | 0.42 m | 0 | 0 |
| 80 ms | 81% | 2.7 m | 0.42 m | 0 | 0 |
| 150 ms | 83% | 3.0 m | 0.42 m | 0 | 0 |

A 120 s red+blue run at 80 ms kept red in view 73% (baseline 67%, median 2.4 m vs 2.5 m) and found blue 45% in its 60-120 s window (baseline 0%); it had one range-sensor step at 0.23 m and zero storage-room steps. The full 420 s 62 ms run is the stricter test.

Full 420 s standard scenario, baseline vs. the PyTorch estimate (62 ms hold, 2 control steps):

| Metric | Baseline | 62 ms hold |
| --- | ---: | ---: |
| Red: target in view | 64% | 49% |
| Red: median distance | 2.7 m | 3.2 m |
| Red: end distance | 4.6 m | 12.2 m |
| Blue: target in view | 31% | 0% |
| Blue: median distance | 2.8 m | 12.8 m |
| Yellow: target in view | 0% | 0% |
| Distance travelled | 142 m | 119 m |
| Odometry drift | 3.43 m | 0.96 m |
| Range sensor closest | 0.28 m | 0.20 m |
| Steps inside rover radius (0.27 m) | 0 | 46 |
| Storage-room steps (must be 0) | 0 | 0 |
| State mix | following 35%, pursuing 12%, searching 27%, idle 24%, blocked 1% | following 19%, pursuing 8%, searching 36%, idle 36%, blocked 0% |

The 62 ms run is a pessimistic proxy for the slower PyTorch path, and because the hold is quantized to control steps, it is also the same 2-step hold produced by the ONNX p95 estimate (42.5 ms). It lost red earlier, never acquired blue, and spent 46 steps with the range sensor inside the 0.27 m footprint (minimum 0.20 m), although it never entered the storage room. The short 80 ms and 150 ms runs kept red, but the full run shows that a sustained 2-step perception hold is not safe.

The ONNX mean estimate (27.6 ms) is below the 32 ms control step, so the hold is one step and the wrapper behaves like the baseline. Its p95 estimate (42.5 ms) is a 2-step hold and inherits the stress case above. A full 420 s run on an actual Pi 5 with the real camera is still required.
