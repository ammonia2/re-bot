import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def load(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description="Scale ARM runner results to a Pi 5 estimate")
    parser.add_argument("--onnx224", type=Path, required=True)
    parser.add_argument("--pytorch224", type=Path, required=True)
    parser.add_argument("--reference640", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    onnx = load(args.onnx224)
    pytorch = load(args.pytorch224)
    reference = load(args.reference640)
    published = reference["publishedPi5"]["latencyMs"]
    scaling = published / reference["latencyMeanMs"]

    def estimate(result, label):
        mean = result["latencyMeanMs"] * scaling
        p95 = result["latencyP95Ms"] * scaling
        return {
            "backend": label,
            "threads": result.get("threads"),
            "measuredLatencyMeanMs": result["latencyMeanMs"],
            "measuredLatencyP95Ms": result["latencyP95Ms"],
            "measuredFps": result["fps"],
            "estimatedPi5LatencyMeanMs": mean,
            "estimatedPi5LatencyP95Ms": p95,
            "estimatedPi5Fps": 1000.0 / mean,
        }

    onnxEstimate = estimate(onnx, "onnx")
    pytorchEstimate = estimate(pytorch, "ultralytics")
    results = {
        "generatedAt": datetime.now(ZoneInfo("Asia/Karachi")).isoformat(),
        "method": "Multiply the 224 px pipeline latency by the ratio of the published Pi 5 YOLO11n ONNX 640 latency to the same model measured on this ARM runner.",
        "reference": {
            "model": reference["publishedPi5"]["model"],
            "format": reference["publishedPi5"]["format"],
            "imgsz": reference["publishedPi5"]["imgsz"],
            "publishedPi5LatencyMs": published,
            "runnerLatencyMeanMs": reference["latencyMeanMs"],
            "runnerLatencyP95Ms": reference["latencyP95Ms"],
            "runnerFps": reference["fps"],
            "threads": reference["threads"],
            "scalingFactor": scaling,
            "source": reference["publishedPi5"]["source"],
            "conditions": reference["publishedPi5"]["conditions"],
        },
        "runner": {
            "cpu": onnx.get("cpu"), "platform": onnx.get("platform"),
            "physicalCores": onnx.get("physicalCores"), "logicalCores": onnx.get("logicalCores"),
            "ramGiB": onnx.get("ramGiB"), "threads": onnx.get("threads"),
            "python": onnx.get("python"), "packages": onnx.get("packages"),
        },
        "sources": {
            "onnx224": {"model": onnx.get("model"), "modelSha256": onnx.get("modelSha256"),
                        "inputSize": onnx.get("inputSize"), "frames": onnx.get("frames")},
            "ultralytics224": {"model": pytorch.get("model"), "modelSha256": pytorch.get("modelSha256"),
                               "inputSize": pytorch.get("inputSize"), "frames": pytorch.get("frames")},
        },
        "estimates": {
            "onnx224": onnxEstimate,
            "ultralytics224": pytorchEstimate,
        },
        "caveats": [
            "The GitHub ARM runner is a Cobalt 100 / Neoverse N2 class machine, newer and faster than the Pi 5 Cortex-A76. Raw runner numbers are optimistic; the scaling factor only partially corrects for that.",
            "GitHub runners are shared VMs. Treat p50/p95 and repeated runs as the signal, not one mean.",
            "The estimate assumes the Pi 5 / runner latency ratio is the same at 224 px as at 640 px and that pre/postprocessing scales similarly.",
            "No thermal throttling, sustained load, memory bandwidth, power draw or camera IO is modeled.",
            "The published Pi 5 reference is model inference only (Ultralytics 8.4.14, ONNX, FP32, 640); the 224 px pipeline includes pre/postprocessing.",
            "This is an estimate, not a Pi 5 measurement. Only the actual board can produce the deployment number.",
        ],
        "conclusion": f"Estimated Pi 5 224 px: ONNX {onnxEstimate['estimatedPi5LatencyMeanMs']:.1f} ms "
                      f"({onnxEstimate['estimatedPi5Fps']:.1f} FPS); Ultralytics "
                      f"{pytorchEstimate['estimatedPi5LatencyMeanMs']:.1f} ms "
                      f"({pytorchEstimate['estimatedPi5Fps']:.1f} FPS). These are estimates, not measurements.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
