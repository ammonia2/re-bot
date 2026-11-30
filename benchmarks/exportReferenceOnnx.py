import argparse
import os
from pathlib import Path
import shutil


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Export a fixed-size raw FP32 YOLO11n ONNX for the Pi scaling reference")
    parser.add_argument("--model", type=Path, default=root / "models/yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, default=root / "models/yolo11n-640.onnx")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("Download the official weights into models/ first; see benchmarks/README.md")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / "data/ultralyticsSettings"))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import onnx
    from ultralytics import YOLO

    model = YOLO(str(args.model.resolve()), task="detect")
    exported = Path(model.export(
        format="onnx", imgsz=args.imgsz, batch=1,
        dynamic=False, simplify=False, half=False, nms=False, device="cpu", opset=17,
    ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != args.output.resolve():
        shutil.move(str(exported), str(args.output))
    onnx.checker.check_model(str(args.output))
    print(f"Validated reference ONNX model: {args.output} ({args.imgsz} px)")


if __name__ == "__main__":
    main()
