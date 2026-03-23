# Laptop Camera RealSense-like Demo

## Features
- Split screen window:
  - Left: shadow/depth-like visualization
  - Right: live camera with face detection
- Auto video recording:
  - Starts when a face is detected
  - Stops when face is absent for 2 seconds
- Capture photo with `C`
- Quit with `Q`

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## Output folders
- `captures/` for photos
- `recordings/` for videos

## Author

**Sahil Jethani**

Computer Science student at **Thar Institute of Engineering Sciences and Technology, NED University**.
This project was developed to simulate **RealSense-like depth visualization using a standard laptop webcam**. It demonstrates real-time computer vision techniques such as face detection, automatic video recording, and pseudo depth visualization using Python and OpenCV.
