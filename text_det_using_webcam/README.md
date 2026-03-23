Text Detection Using Webcam
===========================

Real-time text detection from a webcam feed using EasyOCR and OpenCV. The OCR runs in a background thread so the preview stays responsive.

Features
--------
- Live webcam preview with text boxes and confidence scores
- Adjustable OCR interval and scale for performance tuning
- Camera backend fallback on Windows (DSHOW, MSMF, ANY)

Requirements
------------
- Python 3.8+ recommended
- A webcam (built-in or external)

Install
-------
1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:
```powershell
pip install opencv-python easyocr
```

Run
---
Basic:
```powershell
python app.py
```

Select a specific camera index:
```powershell
python app.py --camera 1
```

Useful options:
```powershell
python app.py --width 1280 --height 720 --ocr-interval-ms 300 --ocr-scale 0.35 --conf-threshold 0.55
```

Command-line options
--------------------
- `--camera`: Camera index (default: `1` in this project)
- `--width`: Capture width (default: `640`)
- `--height`: Capture height (default: `360`)
- `--ocr-interval-ms`: OCR interval in milliseconds (default: `300`)
- `--ocr-scale`: OCR resize scale (default: `0.35`)
- `--conf-threshold`: Minimum confidence to draw text (default: `0.55`)

Notes
-----
- If the wrong camera opens, try a different index: `--camera 0`, `--camera 1`, `--camera 2`, etc.
- If the camera fails to open, close other apps using the camera and try again.
- EasyOCR runs on CPU by default in this project (`gpu=False`). You can enable GPU in `app.py` if your setup supports it.

Project structure
-----------------
- `app.py`: Main application
- `ScreenShots/`: Output screenshots (if you add capture logic)
- `text-det-extra-using-webcam.pdf`: Reference material

## Author

**Sahil Jethani**

Computer Science student at **Thar Institute of Engineering Sciences and Technology, NED University**.
This project was developed to demonstrate **real-time text detection and recognition using a webcam** by integrating EasyOCR with OpenCV. It showcases how Optical Character Recognition (OCR) techniques can be applied to live video streams to detect and read text directly from camera frames.
