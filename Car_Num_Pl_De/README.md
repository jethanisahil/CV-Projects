# Car Overspeed and Plate Detection

This project detects vehicles in a video stream, estimates their speed, flags overspeeding events, and attempts to read license plates. It writes an annotated video, short event clips, and a CSV log for each run.

## Features
- Vehicle detection via YOLOv8 (with motion-based fallback if the model is missing)
- Per-track speed estimation using pixel displacement and a meters-per-pixel calibration
- Overspeed event logging with cooldown to reduce duplicate entries
- Optional license-plate detection + OCR when a plate model is available
- Output video, clips, and a CSV report

## Project Structure
- `detect.py` — main script
- `weights/yolov8n.pt` — vehicle detector (required for best accuracy)
- `weights/best.pt` — plate detector (optional)
- `passing_car.mp4`, `Vech_Det.mp4` — sample videos
- `output/` — generated results

## Requirements
Python 3.9+ is recommended.

Key libraries used by `detect.py`:
- `opencv-python`
- `ultralytics`
- `easyocr`
- `torch` (required by Ultralytics and EasyOCR)

Install dependencies (example):
```bash
pip install opencv-python ultralytics easyocr torch
```

## Quick Start
Run with the default sample video:
```bash
python detect.py
```

Run with a specific video:
```bash
python detect.py --source Vech_Det.mp4
```

Run with a webcam index (example uses camera 0):
```bash
python detect.py --source 0
```

## Command Line Options
- `--source` — video path or webcam index (default: `passing_car.mp4`)
- `--speed-limit` — speed limit in km/h (default: `80`)
- `--meters-per-pixel` — calibration value for speed (default: `0.08`)
- `--no-display` — run without a GUI window
- `--max-frames` — stop after N frames (default: `0` = process all)

Example with custom values:
```bash
python detect.py --source passing_car.mp4 --speed-limit 60 --meters-per-pixel 0.05
```

## Outputs
Each run resets the output CSV and writes fresh results:
- `output/annotated_overspeed.mp4` — full annotated video
- `output/overspeed_records.csv` — event log (one row per overspeed event)
- `output/overspeed_clips/event_*.mp4` — short clips for overspeed events

## Notes
- If `weights/yolov8n.pt` is missing, the script falls back to motion-based detection.
- If `weights/best.pt` is missing, plate extraction is disabled.
- The speed estimate depends on `--meters-per-pixel`; tune it for your camera setup.
- The CSV file is recreated on each run to avoid mixing results.

## Troubleshooting
- If the output CSV stays empty while the file is open in Excel, close it and rerun.
- If GUI windows do not appear, remove `--no-display` or ensure your environment supports OpenCV windows.

## Author

**Sahil Jethani**

Computer Science student at **Thar Institute of Engineering Sciences and Technology, NED University**.  
This project was developed to demonstrate **real-time vehicle detection, speed estimation, and license plate recognition** using Python, OpenCV, YOLOv8, and EasyOCR. It showcases how computer vision techniques can be applied to monitor traffic, detect overspeeding, and generate automated logs and event clips for analysis.