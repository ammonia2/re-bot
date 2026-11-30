"""Detector accuracy against Webots ground truth.

Capture: the committed world runs in a temporary project with the walkers moving as usual. The rover is
teleported to random poses along the walkers' paths, mostly facing a person, and each camera frame is saved
together with a per-person segmentation mask rendered by Webots. The mask gives the visible box of each person,
so walls, door frames, furniture and other people occluding them are accounted for.

Evaluate: the saved frames are run through personDetector at any input size, with no simulator needed, and
compared against the masks: recall, precision, AP@0.5, box IoU and bearing/range error, split by distance and
by how much of the person is visible.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import urllib.request

root = Path(__file__).resolve().parents[1]
worldPath = "sim/webots/worlds/companionArena.wbt"
pedestrianUrl = "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/humans/pedestrian/protos/"
# segmentation colours, one per person; only used in the rendered mask, the camera image keeps the real shirts
maskColours = {"red": (1, 0, 0), "blue": (0, 0, 1), "green": (0, 1, 0), "yellow": (1, 0, 1)}
noGoZone = (3.1, 10.0, -10.0, -2.1)
roverHeight = 0.0975
# below this many mask pixels a person is too small or too hidden to count either way
minVisiblePixels = 150
minVisibleHeight = 16
rangeBins = ((0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, math.inf))


def isolateWebotsSettings(environment, folder):
    settings = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "Cyberbotics"
    copy = Path(folder) / "settings"
    if settings.is_dir():
        shutil.copytree(settings, copy / "Cyberbotics")
    environment["XDG_CONFIG_HOME"] = str(copy)


def parsePaths(world):
    # the walkers' waypoint loops are known free floor, so the rover is placed on them
    paths = []
    for text in re.findall(r'"--trajectory=([^"]+)"', world):
        points = [tuple(float(value) for value in entry.split(":")[0].split()) for entry in text.split(",")]
        paths.append(points + points[:1])
    return paths


def groundTruthPedestrianProto():
    text = urllib.request.urlopen(pedestrianUrl + "Pedestrian.proto", timeout=60).read().decode()
    text = re.sub(r'EXTERNPROTO "(\w+\.proto)"', lambda match: f'EXTERNPROTO "{pedestrianUrl}{match[1]}"', text)
    text = text.replace("PROTO Pedestrian [", "PROTO GroundTruthPedestrian [\n  field MFColor recognitionColors []", 1)
    # every body part carries the colour so the whole person is painted in the segmentation mask
    text, count = re.subn(r"\b(Robot|Solid) \{", r"\1 {\n  recognitionColors IS recognitionColors", text)
    if count < 10:
        raise RuntimeError("Unexpected Pedestrian.proto layout; update groundTruthAccuracy.py")
    return text


def captureWorld(world):
    world = world.replace('controller "companionController"', 'controller "groundTruthCapture"', 1)
    world = world.replace(f'EXTERNPROTO "{pedestrianUrl}Pedestrian.proto"',
                          'EXTERNPROTO "../protos/GroundTruthPedestrian.proto"', 1)
    for colour, rgb in maskColours.items():
        name = "person" + colour.capitalize()
        world, count = re.subn(rf"DEF {name} Pedestrian \{{",
                               f"DEF {name} GroundTruthPedestrian {{\n  recognitionColors [ {' '.join(map(str, rgb))} ]", world)
        if count != 1:
            raise RuntimeError(f"{name} not found in the world")
    camera = lambda match: ("DEF captureCamera " + match.group(0)[:-1]
                            + " recognition Recognition { segmentation TRUE maxRange 30 } }")
    world, count = re.subn(r"Camera\s*\{[^{}]*\}", camera, world, count=1)
    if count != 1:
        raise RuntimeError("Expected one Camera node without child nodes")
    return world


def capture():
    import cv2
    import numpy as np
    from adapters.webotsRobot import webotsRobot

    output = Path(os.environ["REBOT_GT_OUTPUT"])
    count, seed = int(os.environ["REBOT_GT_COUNT"]), int(os.environ["REBOT_GT_SEED"])
    paths = json.loads(os.environ["REBOT_GT_PATHS"])
    (output / "frames").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rover = webotsRobot()
    camera = rover.camera
    camera.recognitionEnable(rover.timeStep)
    camera.enableRecognitionSegmentation()
    width, height, fov = camera.getWidth(), camera.getHeight(), camera.getFov()
    focal = (width / 2) / math.tan(fov / 2)
    selfNode = rover.robot.getSelf()
    cameraNode = rover.robot.getFromDef("captureCamera")
    people = {colour: rover.robot.getFromDef("person" + colour.capitalize()) for colour in maskColours}
    segments = [(a, b) for path in paths for a, b in zip(path, path[1:])]
    lengths = [math.dist(a, b) for a, b in segments]

    def freePose():
        while True:
            (ax, ay), (bx, by) = rng.choices(segments, weights=lengths)[0]
            share = rng.random()
            x, y = ax + share * (bx - ax) + rng.uniform(-0.3, 0.3), ay + share * (by - ay) + rng.uniform(-0.3, 0.3)
            xMin, xMax, yMin, yMax = noGoZone
            spots = [node.getPosition()[:2] for node in people.values()]
            if not (xMin < x < xMax and yMin < y < yMax) and all(math.dist((x, y), spot) > 0.8 for spot in spots):
                return x, y, spots

    for _ in range(30):
        rover.step()
    rows = []
    with (output / "groundTruth.jsonl").open("w") as log:
        while len(rows) < count:
            for _ in range(rng.randint(5, 30)):
                rover.step()
            x, y, spots = freePose()
            if rng.random() < 0.75:
                # face a person, sometimes far enough off-axis that they are cut by the frame edge or out of view
                px, py = rng.choice(spots)
                yaw = math.atan2(py - y, px - x) + rng.uniform(-0.75, 0.75)
            else:
                yaw = rng.uniform(-math.pi, math.pi)
            selfNode.getField("translation").setSFVec3f([x, y, roverHeight])
            selfNode.getField("rotation").setSFRotation([0, 0, 1, yaw])
            selfNode.resetPhysics()
            for _ in range(2):
                if not rover.step():
                    raise RuntimeError("Simulation ended during capture")
            frame = rover.getFrame()
            mask = np.frombuffer(camera.getRecognitionSegmentationImage(), np.uint8).reshape(height, width, 4)[:, :, :3]
            pose = np.asarray(cameraNode.getPose()).reshape(4, 4)
            name = f"frame{len(rows):04d}.png"
            row = {"frame": name, "time": rover.getTime(), "rover": [x, y, yaw], "people": {}}
            for colour, rgb in maskColours.items():
                position = people[colour].getPosition()
                relative = pose[:3, :3].T @ (np.asarray(position) - pose[:3, 3])
                bgr = np.array(rgb[::-1]) * 255
                ys, xs = np.nonzero(np.all(np.abs(mask.astype(int) - bgr) < 8, axis=2))
                entry = {"bearing": math.atan2(relative[1], relative[0]), "range": math.hypot(relative[0], relative[1]),
                         "forward": float(relative[0]), "pixels": int(len(xs)), "box": None}
                if len(xs):
                    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                    entry["box"] = box
                    # share of the body height that is visible, against a pinhole projection of the whole person
                    if relative[0] > 0:
                        entry["visibleHeightShare"] = (box[3] - box[1]) / (focal * 1.84 / relative[0])
                    entry["edgeCut"] = box[0] <= 1 or box[2] >= width - 1 or box[1] <= 1 or box[3] >= height - 1
                row["people"][colour] = entry
            if not cv2.imwrite(str(output / "frames" / name), frame):
                raise RuntimeError(f"Unable to save {name}")
            log.write(json.dumps(row) + "\n")
            rows.append(row)
    (output / "camera.json").write_text(json.dumps({"width": width, "height": height, "fov": fov}) + "\n")
    rover.robot.simulationQuit(0)


def runCapture(args):
    world = subprocess.check_output(["git", "show", f"{args.revision}:{worldPath}"], cwd=root, text=True)
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    environment = dict(os.environ)
    environment.update({"REBOT_GT_OUTPUT": str(output), "REBOT_GT_COUNT": str(args.frames), "REBOT_GT_SEED": str(args.seed),
                        "REBOT_GT_PATHS": json.dumps(parsePaths(world))})
    with TemporaryDirectory(prefix="rebotGroundTruth-") as folder:
        isolateWebotsSettings(environment, folder)
        project = Path(folder)
        for sub in ("worlds", "protos", "controllers/groundTruthCapture"):
            (project / sub).mkdir(parents=True)
        (project / "protos/GroundTruthPedestrian.proto").write_text(groundTruthPedestrianProto())
        (project / "worlds/groundTruth.wbt").write_text(captureWorld(world))
        (project / "controllers/walker").symlink_to(root / "sim/webots/controllers/walker")
        # an executable controller runs this script with the current interpreter, whatever Webots' Python setting is
        launcher = project / "controllers/groundTruthCapture/groundTruthCapture"
        launcher.write_text(f"#!/bin/sh\nexec {sys.executable} -c \"import os, sys, runpy; sys.path[:0] = [{str(root / 'src')!r}, "
                            f"os.path.join(os.environ['WEBOTS_HOME'], 'lib/controller/python')]; "
                            f"runpy.run_path({str(Path(__file__).resolve())!r}, run_name='__webots_controller__')\"\n")
        launcher.chmod(0o755)
        subprocess.run(["webots", "--batch", "--mode=fast", "--stdout", "--stderr", "--minimize", "--no-rendering",
                        str(project / "worlds/groundTruth.wbt")], env=environment, check=True, timeout=3600)
    if not (output / "camera.json").is_file():
        raise RuntimeError("Webots exited before the capture finished; inspect its controller console")


def iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


def averagePrecision(scored, positives):
    # all-point interpolated area under the precision-recall curve (VOC style)
    scored = sorted(scored, key=lambda item: -item[0])
    truePositives = falsePositives = 0
    points = []
    for _, isTrue in scored:
        truePositives += isTrue
        falsePositives += not isTrue
        points.append((truePositives / positives, truePositives / (truePositives + falsePositives)))
    area, previousRecall = 0.0, 0.0
    for index, (recall, _) in enumerate(points):
        best = max(precision for _, precision in points[index:])
        area += (recall - previousRecall) * best
        previousRecall = recall
    return area


def share(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def median(values):
    values = sorted(values)
    return round(values[len(values) // 2], 4) if values else None


def evaluate(folder, inputSize, backend, iouThreshold):
    import cv2
    import yaml
    sys.path.insert(0, str(root / "src"))
    from perception.detector import personDetector
    from perception.estimator import estimateTargetWithCrop

    config = yaml.safe_load((root / "config/robotConfig.yaml").read_text())
    camera = json.loads((folder / "camera.json").read_text())
    config.update({"cameraWidth": camera["width"], "cameraHeight": camera["height"], "cameraFov": camera["fov"]})
    operatingPoint = float(config["detectorConfidence"])
    detector = personDetector({**config, "detectorInputSize": inputSize, "detectorConfidence": 0.05}, backend=backend)
    rows = [json.loads(line) for line in (folder / "groundTruth.jsonl").read_text().splitlines()]
    scored, people, falsePositiveFrames = [], [], 0
    for row in rows:
        frame = cv2.imread(str(folder / "frames" / row["frame"]))
        detections = detector.detect(frame)
        truths, ignored = [], []
        for colour, entry in row["people"].items():
            box = entry["box"]
            if box and entry["pixels"] >= minVisiblePixels and box[3] - box[1] >= minVisibleHeight:
                truths.append({**entry, "colour": colour, "frame": row["frame"], "match": None})
            elif box:
                ignored.append(box)
        taken = set()
        frameFalsePositive = False
        for detection in detections:  # already sorted by confidence
            box, confidence = detection[:4], detection[4]
            candidates = [(iou(box, truth["box"]), index) for index, truth in enumerate(truths) if index not in taken]
            best, index = max(candidates, default=(0.0, None))
            if best >= iouThreshold:
                taken.add(index)
                truths[index]["match"] = {"confidence": confidence, "iou": best, "box": box}
                scored.append((confidence, True))
            elif any(iou(box, other) >= iouThreshold for other in ignored):
                continue  # a person too small or too hidden to be scored either way
            else:
                scored.append((confidence, False))
                frameFalsePositive |= confidence >= operatingPoint
        falsePositiveFrames += frameFalsePositive
        people.extend(truths)

    found = lambda person: person["match"] is not None and person["match"]["confidence"] >= operatingPoint
    def recallOf(group):
        return {"people": len(group), "recall": share(sum(map(found, group)), len(group))}

    hits = [person for person in people if found(person)]
    falsePositives = sum(1 for confidence, isTrue in scored if not isTrue and confidence >= operatingPoint)
    bearingErrors, rangeErrors, noRange = [], [], 0
    for person in hits:
        bearing, estimated = estimateTargetWithCrop(person["match"]["box"], config)
        bearingErrors.append(abs(math.degrees(bearing - person["bearing"])))
        if estimated is None:
            noRange += 1
        else:
            rangeErrors.append(abs(estimated - person["range"]) / person["range"])
    full = [p for p in people if not p["edgeCut"] and p.get("visibleHeightShare", 0) >= 0.85]
    partial = [p for p in people if p not in full]
    byRange = {f"{low}-{high if high < math.inf else ''} m".replace("- m", "+ m"): recallOf(
        [p for p in full if low <= p["range"] < high]) for low, high in rangeBins}
    return {
        "backend": backend, "inputSize": inputSize, "frames": len(rows), "operatingConfidence": operatingPoint,
        "iouThreshold": iouThreshold, "peopleInView": len(people),
        "recall": share(len(hits), len(people)),
        "precision": share(len(hits), len(hits) + falsePositives),
        "falsePositives": falsePositives, "framesWithFalsePositive": falsePositiveFrames,
        "ap50": round(averagePrecision(scored, len(people)), 4) if people else None,
        "medianIoU": median([person["match"]["iou"] for person in hits]),
        "medianBearingErrorDeg": median(bearingErrors),
        "medianRangeRelativeError": median(rangeErrors),
        "rangeWithin20Percent": share(sum(error <= 0.2 for error in rangeErrors), len(rangeErrors)),
        "matchesWithoutRange": noRange,
        "fullyVisible": recallOf(full), "partlyVisible": recallOf(partial),
        "partlyVisibleEdgeCut": recallOf([p for p in partial if p["edgeCut"]]),
        "partlyVisibleOccluded": recallOf([p for p in partial if not p["edgeCut"]]),
        "fullyVisibleRecallByRange": byRange,
    }


def printSummary(result):
    print(f"\n{result['backend']} {result['inputSize']} px, {result['frames']} frames, {result['peopleInView']} people in view, "
          f"confidence >= {result['operatingConfidence']}, IoU >= {result['iouThreshold']}")
    print(f"  recall {result['recall']}, precision {result['precision']} ({result['falsePositives']} false positives), "
          f"AP@0.5 {result['ap50']}, median IoU {result['medianIoU']}")
    print(f"  median bearing error {result['medianBearingErrorDeg']} deg, median range error "
          f"{result['medianRangeRelativeError']}, within 20%: {result['rangeWithin20Percent']}, no range: {result['matchesWithoutRange']}")
    for key in ("fullyVisible", "partlyVisibleEdgeCut", "partlyVisibleOccluded"):
        print(f"  {key}: {result[key]}")
    print("  fully visible recall by range: " + ", ".join(
        f"{label} {value['recall']} (n={value['people']})" for label, value in result["fullyVisibleRecallByRange"].items()))


def main():
    parser = argparse.ArgumentParser(description="Measure detector accuracy against Webots ground-truth person masks")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--revision", default="HEAD", help="Committed world revision to capture from")
    parser.add_argument("--output", type=Path, default=root / "data/groundTruthAccuracy")
    parser.add_argument("--evaluateOnly", action="store_true", help="Reuse the frames already captured in --output")
    parser.add_argument("--inputSizes", type=int, nargs="+", default=[224, 640])
    parser.add_argument("--backend", choices=("ultralytics", "onnx"), default="ultralytics")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--report", type=Path, help="Write the results as JSON here")
    args = parser.parse_args()
    if not args.evaluateOnly:
        started = time.time()
        runCapture(args)
        print(f"captured {args.frames} frames in {time.time() - started:.0f} s")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / "data/ultralyticsSettings"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    results = [evaluate(args.output.resolve(), size, args.backend, args.iou) for size in args.inputSizes]
    for result in results:
        printSummary(result)
    if args.report:
        args.report.write_text(json.dumps({"seed": args.seed, "revision": subprocess.check_output(
            ["git", "rev-parse", "--short", args.revision], cwd=root, text=True).strip(), "results": results}, indent=2) + "\n")


if __name__ == "__webots_controller__":
    capture()
elif __name__ == "__main__":
    main()
