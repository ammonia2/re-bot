import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import time
from zoneinfo import ZoneInfo

import numpy as np
import onnxruntime as ort
import psutil

PUBLISHED_PI5_YOLO11N_ONNX_640_MS = 147.20
PUBLISHED_PI5_SOURCE = "https://docs.ultralytics.com/guides/raspberry-pi/"


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Measure raw ONNX Runtime latency for the Pi 5 scaling reference")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 1 or args.threads < 1:
        parser.error("iterations, warmup and threads must be positive")
    if not args.model.is_file():
        parser.error(f"missing model: {args.model}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    modelInput = session.get_inputs()[0]
    tensor = np.random.default_rng(0).standard_normal((1, 3, args.imgsz, args.imgsz), dtype=np.float32)
    for _ in range(args.warmup):
        session.run(None, {modelInput.name: tensor})
    latencies = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        session.run(None, {modelInput.name: tensor})
        latencies.append((time.perf_counter() - start) * 1000)

    cpuName = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpuName = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                        if line.startswith("model name")), cpuName)
    results = {
        "measuredAt": datetime.now(ZoneInfo("Asia/Karachi")).isoformat(),
        "purpose": "Pi 5 scaling reference",
        "runtime": "onnxruntime", "device": "cpu", "cpu": cpuName,
        "platform": platform.platform(), "python": platform.python_version(),
        "physicalCores": psutil.cpu_count(logical=False), "logicalCores": psutil.cpu_count(),
        "ramGiB": psutil.virtual_memory().total / 2 ** 30,
        "threads": args.threads, "imgsz": args.imgsz,
        "model": args.model.name, "modelSha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "inputShape": list(modelInput.shape),
        "iterations": args.iterations, "warmup": args.warmup,
        "latencyMeanMs": float(np.mean(latencies)),
        "latencyP50Ms": float(np.median(latencies)),
        "latencyP95Ms": float(np.percentile(latencies, 95)),
        "fps": 1000.0 / float(np.mean(latencies)),
        "publishedPi5": {
            "model": "YOLO11n", "format": "ONNX", "imgsz": 640, "precision": "FP32",
            "latencyMs": PUBLISHED_PI5_YOLO11N_ONNX_640_MS,
            "source": PUBLISHED_PI5_SOURCE,
            "conditions": "Ultralytics 8.4.14, Raspberry Pi 5, model inference only",
        },
        "scope": "Raw ONNX Runtime session.run, model inference only; no pre/postprocessing, disk IO, camera or tracking.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
