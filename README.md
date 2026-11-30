# re-bot
A companion robot that follows you around

The robot is simulated in [Webots](https://cyberbotics.com/) as a differential-drive rover with a camera, a 2D lidar and wheel encoders, in an indoor world with walls, doorways, obstacles and four walking people. You tell it whom to follow by voice or keyboard. Controllers are written in Python and run with the project's own virtual environment.

## Requirements

| Tool | Version | Notes |
|------|---------|-------|
| [Webots](https://github.com/cyberbotics/webots/releases/tag/R2025a) | **R2025a** | Use exactly this version so world files open the same for everyone. |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | latest | Manages Python and the project's dependencies. |
| Python | 3.12 | uv installs this for you. You don't need a system Python. |

## Setup

### 1. Install Webots R2025a

Download R2025a for your OS from the [GitHub release page](https://github.com/cyberbotics/webots/releases/tag/R2025a) and install it the usual way:

- **Ubuntu:** the `.deb` package or the `.tar.bz2` archive.
- **Windows 11:** the `.exe` installer.

Open Webots once to check that it starts.

### 2. Install uv and the project environment

Install uv using the [official instructions](https://docs.astral.sh/uv/getting-started/installation/) for your OS. Then, from the repo root:

```
uv sync
```

This creates `.venv/` with Python 3.12 and every dependency, including the dev group.

### 3. Point Webots at the project's Python

In Webots, open **Tools → Preferences → General** and set **Python command** to the **absolute path** of the venv interpreter:

- **Ubuntu:** `<repo>/.venv/bin/python`
- **Windows 11:** `<repo>\.venv\Scripts\python.exe`

Replace `<repo>` with the folder where you cloned the project. A relative path won't work.

If you skip this, Webots runs controllers with whatever system Python it finds, and imports like `cv2` or `onnxruntime` will fail.

## Project layout

```
config/            robot configuration (robotConfig.yaml)
src/               robot code: core (driving, navigation), perception (camera), voice (commands), adapters (Webots)
sim/webots/
  worlds/          Webots world files (.wbt)
  controllers/     Python controllers (companionController for the rover, walker for the people)
models/            model weights
experiments/       headless test runner and unit tests
benchmarks/        detector speed, accuracy and range-estimate checks
```

## Running the simulation

From the repository root, run:

```
uv sync
webots sim/webots/worlds/companionArena.wbt
# Webots > Preferences > Python command: <repo>/.venv/bin/python
# after any world file change: File > Reload World
```

1. Open Webots and choose **File → Open World…**, then pick a world in `sim/webots/worlds/`.
2. Press **▶** if the clock is not running. The rover starts idle and waits for a command. Controller output shows up in the **Console** panel, and the rover's state is printed in the top-left corner of the 3D view.

### The world

A 20 × 20 m floor with a central corridor, three rooms joined by doorways, pillars, boxes and furniture. The storage room in the bottom-right corner can only be entered through a 0.5 m gap. The rover is wider than that, so it must never go in. Four people walk their own routes and stop now and then. They wear red, blue, green and yellow shirts.

### Commands

Click once inside the 3D view so it has keyboard focus, then press a key. You can also say the command out loud.

| Key | Say | What the rover does |
|-----|-----|---------------------|
| F | "follow me" | follows the person nearest the middle of its camera view |
| R / B / G / Y | "follow red" (blue, green, yellow) | finds and follows the person in that shirt |
| N | "next", "follow someone else" | switches to a different person |
| S | "stop", "wait" | stops where it is |
| C | "go", "continue" | carries on with the same person |

Speech recognition is offline ([Vosk](https://alphacephei.com/vosk/), small English model). The first launch downloads the model (about 40 MB) into `models/`. If no microphone is found the keyboard still works.

### What the rover does

| State | Meaning |
|-------|---------|
| `idle` | waiting for a command, or gave up searching |
| `following` | the person is in view: it drives to stay about 2.5 m behind them and matches their walking speed |
| `pursuing` | the person just went out of view: it retraces the path they walked (for example through a doorway) to where they were last seen, then a little further in the direction they were heading |
| `searching` | still not found: it circles slowly to look all the way around, then drives a few meters into open space it has not searched yet and looks again. After about a minute it gives up and goes idle |
| `blocked` | the only way on is too narrow or something is right in front of it: it waits and keeps facing the person |

Sensing uses only what a real robot would have: the camera (person detection, tracking and recognising the same person again by clothing colour), a 2D lidar for obstacles, and wheel encoders for its own position. Ground-truth positions from the simulator are used only for logging and scoring.

The person carries nothing. The path used while `pursuing` is the rover's own memory: every time the camera sees the person, the rover combines its own position (from the wheel encoders) with the person's direction and distance (from the camera) to get a point on the floor. It keeps one point for every 0.5 m the person walks. These points are approximate, since camera distance can be off by 5–15% and wheel odometry slowly drifts. So the rover goes back to following the person directly as soon as it sees them again.

### Headless test runs

`experiments/simDiagnostics.py` runs the world without a window, plays scripted commands as if they were spoken, and prints a report: time spent in each state, distance to the followed person, how close the rover came to obstacles, and whether it ever entered the storage room.

```
uv run python experiments/simDiagnostics.py                                  # default scenario, 420 s
uv run python experiments/simDiagnostics.py --seconds 200 --commands "3:follow red"
uv run python experiments/simDiagnostics.py --observation groundTruth        # perfect sensing, to test driving only
uv run python experiments/simDiagnostics.py --summarizeOnly                  # re-print the last report
```

The step-by-step log is written to `data/simDiagnostics/steps.jsonl`.

### Latest results

Default 420 s scenario, camera only (`observationSource: vision`):

| Command | Result |
|---------|--------|
| "follow red" | followed red round the full loop through every doorway, median 3.3 m behind |
| "follow blue" | found blue and followed, median 3.9 m behind |
| "next" | switched to another person and followed them |
| "stop" | stopped |

It never entered the storage room.

### Detector benchmarks

The person detector runs on 224 px frames. `detectorBackend` in `config/robotConfig.yaml` selects `ultralytics` (PyTorch, the development default) or `onnx` (ONNX Runtime, the deployment path); both use YOLO11n. `detectorThreads` sets the inference threads (default 1). Each row is 100 timed calls over the three committed Webots frames, including pre- and post-processing.

| Machine | Backend | Threads | Mean / p95 | FPS | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| i7-14700 (GPU lab) | ONNX | 1 | 6.62 / 6.72 ms | 151.0 | 143 MiB |
| i7-14700 (GPU lab) | Ultralytics | 1 | 8.85 / 8.98 ms | 112.9 | 882 MiB |
| i5-5200U (laptop) | ONNX | 1 | 38.08 / 44.36 ms | 26.3 | 136 MiB |
| i5-5200U (laptop) | Ultralytics | 1 | 53.88 / 58.74 ms | 18.6 | 764 MiB |
| ARM64 CI runner | ONNX | 4 | 10.36 / 15.95 ms | 96.5 | 133 MiB |
| ARM64 CI runner | Ultralytics | 4 | 23.42 / 24.22 ms | 42.7 | 1027 MiB |
| ARM64 CI runner | ONNX | 1 | 23.74 / 24.01 ms | 42.1 | 136 MiB |
| ARM64 CI runner | Ultralytics | 1 | 34.93 / 35.35 ms | 28.6 | 1030 MiB |

The ARM64 runner is GitHub's free `ubuntu-24.04-arm` VM (4 vCPU, Cobalt 100 / Neoverse N2 class), not a Pi. `.github/workflows/edgeBench.yml` runs it on detector or benchmark changes to the `benchmarks` branch, and on demand. The raw results are the JSON files in `benchmarks/`; the repeat run, scaling method and caveats are in `benchmarks/armResults.md`.

#### Pi 5 estimate

There is no Pi 5 measurement yet. To bracket the deployment target, CI measures a model-only YOLO11n ONNX 640 px reference on the ARM runner (55.31 ms) and divides the published Pi 5 figure for the same model (147.20 ms) by it. The resulting 2.66 machine factor is applied to the 224 px pipeline:

| Backend | Threads | Estimated mean / p95 | Estimated FPS |
| --- | ---: | ---: | ---: |
| ONNX | 4 | 27.6 / 42.5 ms | 36.3 |
| Ultralytics | 4 | 62.3 / 64.5 ms | 16.0 |
| ONNX | 1 | 63.2 / 63.9 ms | 15.8 |
| Ultralytics | 1 | 93.0 / 94.1 ms | 10.8 |

The table uses the committed run-1 artifact. A repeat of the final commit measured 25.4 ms for 4-thread ONNX and 64.2 ms for 1-thread ONNX; across runs the 4-thread ONNX estimate stayed in 25.4-27.6 ms (36-39 FPS), 4-thread Ultralytics in 62.3-62.8 ms, and 1-thread Ultralytics in 93.0-93.1 ms.

The 1-thread rows match the shipped config (`detectorThreads: 1`); the 4-thread rows show the multi-core ceiling. **These are estimates, not Pi 5 measurements.** The runner is newer and faster than the Pi 5's Cortex-A76, runners are shared VMs, and the scaling does not include thermal throttling, LPDDR4X bandwidth, power draw or camera IO. A real Pi 5 run with `tools/piBenchmark.sh` is still required for the deployment number.

At the 32 ms control step, the 4-thread ONNX mean fits one step but its p95 is a two-step hold; the 1-thread estimates are two-step holds as well. A full 420 s run with a 62 ms perception hold dropped red in-view time from 64% to 49% and spent 46 steps with the range sensor inside the 0.27 m footprint, though it never entered the storage room. Use `REBOT_PERCEPTION_LATENCY` to reproduce a slower detector in simulation (see `docs/piBenchmark.md`).

#### Accuracy against simulator ground truth

Speed alone does not say whether the detector finds the person. `benchmarks/groundTruthAccuracy.py` places the rover at 1000 random poses while the walkers move, and has Webots render a mask of where each person really is (occlusion included). It then scores YOLO11n (Ultralytics) on those frames at confidence 0.35 and IoU 0.5:

| Input | Recall | Precision | Fully visible, 2-6 m | Fully visible, 8 m+ | Cut by frame edge | Partly hidden | Range within 20% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 224 px | 57% | 90% | 90% | 47% | 40% | 14% | 91% |
| 640 px | 56% | 91% | 58% | 80% | 29% | 42% | 88% |

At the 2.5 m following distance, 224 px finds the person about 90% of the time, with a median bearing error of 0.25 deg and range error of 3.7%. Most of its errors are misses, not false alarms, and they come from far, edge-cut and doorway-occluded people. Method and the full breakdown are in `benchmarks/README.md`; raw numbers in `benchmarks/groundTruthAccuracy.json`.

### Known limitations

- A person who has not been seen yet and is in a different room is often not found before the search gives up (about a minute).
- The walkers follow scripted routes and walk straight through the rover if it is in their way. Real people would step around it.
- Distance comes from one camera, so it assumes flat ground and an upright person. Someone sitting or partly hidden behind furniture reads as further away.
- The real microphone and the on-screen status label have only been checked briefly with the Webots window open.

### Tests

```
uv run python -m pytest experiments/test*.py benchmarks/test*.py
```

### Tuning

All settings live in `config/robotConfig.yaml`. The ones you are most likely to change:

| Key | Effect |
|-----|--------|
| `targetFollowDistance` | how far behind the person the rover stays (m) |
| `distanceGain`, `maxWheelSpeed`, `maxWheelAccel` | how hard it drives to close the gap, its top wheel speed (rad/s) and how quickly it speeds up |
| `searchTurnSpeed`, `searchCreepSpeed` | turning and forward wheel speed while circling to look around |
| `searchRoamDistance`, `searchRoamSpeed` | how far and how fast it drives between look-arounds |
| `searchTimeoutSteps` | how long it searches before giving up (steps of 32 ms) |
| `robotRadius`, `safetyMargin` | the rover's size and the space it keeps from obstacles |
| `voiceEnabled` | turn the microphone off |

## Troubleshooting

- **`ModuleNotFoundError` in the console:** the Python command preference is wrong or empty (see step 3), or you haven't run `uv sync` yet.
- **Webots looks broken on Linux with Wayland:** the official launcher already forces X11 (`QT_QPA_PLATFORM=xcb`). Launch Webots with the `webots` command, not by running `webots-bin` directly.
- **Lots of `Fontconfig` warnings on Linux at startup:** these are harmless and you can ignore them.
- **`sim/webots/worlds/.companionArena.wbproj` shows as changed after a run:** Webots saved its window layout. Don't commit it: `git checkout sim/webots/worlds/.companionArena.wbproj`.
