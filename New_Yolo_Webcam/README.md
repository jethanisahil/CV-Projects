# New_Yolo_Webcam

Real-time webcam object detection using Ultralytics YOLO with an optimized Windows camera pipeline.

## Highlights
- Live multi-class detection with bounding boxes and confidence labels.
- Smoothed FPS overlay for stable performance readout.
- Camera backend selection tuned for Windows (DSHOW/MSMF).
- Low-latency defaults (smaller input size, small buffer, MJPG capture).

## Requirements
- Python 3.x
- `ultralytics`
- `opencv-python`

## Install
Create and activate a virtual environment, then install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install ultralytics opencv-python
```

## Run
From the project root:

```bash
python webcam.py
```

Press `Q` in the preview window to quit.

## Configuration
Edit these constants in `webcam.py` to tune behavior:

- `CONFIDENCE_THRESHOLD` (default `0.45`)
- `IOU_THRESHOLD` (default `0.45`)
- `INFER_SIZE` (default `320`)
- `PREFERRED_CAMERA_INDEXES` (default `[0, 1, 2, 3]`)

The model file is loaded from `yolo11n.pt` in the project root.

## Troubleshooting
- No window appears: your OpenCV build may be headless. Reinstall `opencv-python` (not `opencv-python-headless`).
- Camera won’t open: close other apps using the webcam (Zoom/Teams/Meet), then retry.
- Laggy video: reduce `INFER_SIZE` or ensure the camera is using MJPG.

## Project Files
- `webcam.py`: main entry script for live detection.
- `yolo11n.pt`: YOLO model weights.
- `ScreenShots/`: saved screenshots (if any).
- `Real.pdf`: project reference or report.
