import math
from pathlib import Path

from perception.detector import personDetector
from perception.estimator import estimateTargetWithCrop
from perception.targetSelector import targetSelector
from perception.tracker import personTracker

repoRoot = Path(__file__).resolve().parents[2]


def makeDetector(config):
    # deployment picks backend, model and thread count through config; defaults keep the development setup
    options = {}
    if config.get("detectorBackend"):
        options["backend"] = config["detectorBackend"]
    if config.get("detectorModelPath"):
        path = Path(config["detectorModelPath"])
        options["modelPath"] = path if path.is_absolute() else repoRoot / path
    if config.get("detectorThreads") is not None:
        options["inferenceThreads"] = int(config["detectorThreads"])
    return personDetector(config, **options)


def withPerceptionLatency(observe, config):
    # simulation-only: hold the last observation for the number of control steps a slower detector would miss
    latency = float(config.get("perceptionLatencySeconds", 0) or 0)
    if latency <= 0:
        return observe
    steps = max(1, math.ceil(latency / float(config.get("controlStepSeconds", 0.032))))
    cached = None
    remaining = 0

    def delayed(*args, **kwargs):
        nonlocal cached, remaining
        if cached is None or remaining <= 0:
            cached = observe(*args, **kwargs)
            delayed.lastTracks = getattr(observe, "lastTracks", [])
            delayed.lastFrame = getattr(observe, "lastFrame", None)
            remaining = steps
        remaining -= 1
        return cached

    delayed.selector = getattr(observe, "selector", None)
    delayed.lastTracks = getattr(observe, "lastTracks", [])
    delayed.lastFrame = getattr(observe, "lastFrame", None)
    return delayed


def toRoverFrame(bearingError, distance, config):
    # the estimator measures from the camera, the controller expects range from the rover center
    offset = config.get("cameraForwardOffset", 0.0)
    forward = distance * math.cos(bearingError) + offset
    left = distance * math.sin(bearingError)
    return math.atan2(left, forward), math.hypot(forward, left)


def boxToObservation(box, config, fovScale, personHeight=None):
    if box is None:
        return False, 0.0, 0.0
    cameraBearing, cameraDistance = estimateTargetWithCrop(box, config, personHeight)
    if cameraDistance is None:
        # range unknown (body cut at both ends, so very close): keep facing the target but never drive closer
        bearingError = toRoverFrame(cameraBearing, config["targetFollowDistance"], config)[0]
        distance = config["targetFollowDistance"]
    else:
        bearingError, distance = toRoverFrame(cameraBearing, cameraDistance, config)
    # narrower cone while searching, same as the ground-truth observation
    visible = abs(bearingError) < config["cameraHalfFov"] * fovScale
    return visible, bearingError, distance


def makeVisionObservation(config):
    detector = makeDetector(config)
    tracker = personTracker(config)
    selector = targetSelector(config)

    def visionObservation(rover, config, fovScale=1.0):
        frame = rover.getFrame()
        detections = detector.detect(frame)
        tracks = tracker.update(detections, frame)
        box = selector.select(tracks, frame)
        visionObservation.lastTracks, visionObservation.lastFrame = tracks, frame
        return boxToObservation(box, config, fovScale, selector.targetHeight())

    # lets the controller change who is followed (selector.requestTarget)
    visionObservation.selector = selector
    visionObservation.lastTracks, visionObservation.lastFrame = [], None
    return withPerceptionLatency(visionObservation, config)


def makeDirectVisionObservation(config):
    # temporary integration stand-in: no tracking or identity, just the most central person box
    detector = makeDetector(config)
    centerX = config["cameraWidth"] / 2

    def directVisionObservation(rover, config, fovScale=1.0):
        detections = detector.detect(rover.getFrame())
        box = min(detections, key=lambda d: abs((d[0] + d[2]) / 2 - centerX), default=None)
        return boxToObservation(box and box[:4], config, fovScale)

    return withPerceptionLatency(directVisionObservation, config)
