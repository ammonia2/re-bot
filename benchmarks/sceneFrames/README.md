# Webots scene fixtures

Three 640x480 frames from the project Webots world, captured with the calibrated camera at 3/4/5 m from the walking pedestrian. `captureMetadata.json` records the camera pose and the detections found when the frames were captured.

They are committed only as a small (about 540 KB) CI fixture so the ARM benchmark runs on the project's own scene instead of a generic COCO image. They are not a validation dataset and are not used for training. This is a deliberate, size-limited exception to the "share recorded inputs through Drive" rule in `CONTRACT.md`; do not grow this folder into a dataset.
