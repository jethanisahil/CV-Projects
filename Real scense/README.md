# RealSense Live Capture

**Overview**
This project provides a simple, reliable live preview and recording tool for Intel RealSense cameras using Python, OpenCV, and the RealSense SDK. It shows color and depth streams side by side, lets you capture photos, and records color video on demand.

**Features**
- Live color + depth preview at 640x480 @ 30 FPS
- On-demand photo capture
- Start/stop video recording with a keypress
- Basic connection recovery to handle temporary frame drops

**Requirements**
- Python 3.8+ (3.10+ recommended)
- Intel RealSense camera (ex: D435i, D415, L515)
- Intel RealSense SDK 2.0 installed with drivers
- USB 3.0 cable/port
- Python packages in `requirements.txt`

**Setup**
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Connect your RealSense camera via USB 3.0.

**Quick Start**
Run the main live preview app:
```bash
python main.py
```

Controls:
- `P` = Capture photo (saves a PNG)
- `R` = Start/stop recording (saves an AVI)
- `Q` = Quit

**Other Scripts**
- `test_camera.py`  
  Minimal live preview test.
- `test_realsense.py`  
  Records color and depth videos to `realsense_recordings`.
- `realsense_live.py`  
  A reusable class that can optionally save streams to `recordings`. Example:
  ```bash
  python -c "from realsense_live import RealSenseCamera; RealSenseCamera(save=True).show_live()"
  ```

**Outputs**
- Photos: `photo_<timestamp>.png`
- Videos: `video_<timestamp>.avi`
- Test recordings: `realsense_recordings/` and `recordings/`

**Project Structure**
- `main.py`  
  Primary live preview + photo + recording workflow with reconnect logic.
- `realsense_live.py`  
  Simple class wrapper for streaming and optional saving.
- `test_camera.py`  
  Quick camera sanity check.
- `test_realsense.py`  
  Color + depth recording demo.
- `requirements.txt`  
  Python dependencies.

**Troubleshooting**
- If you see “Frames did not arrive,” verify USB 3.0 cable/port and RealSense drivers.
- Close other applications that might be using the camera.
- Unplug/replug the camera if it becomes unresponsive.

**Suggested `.gitignore`**
If you plan to push to GitHub, consider ignoring outputs and local envs:
```
realsense_env/
__pycache__/
recordings/
realsense_recordings/
*.avi
photo_*.png
```
## Author

**Sahil Jethani**
Computer Science Student
Thar Institute of Engineering Sciences and Technology, NED University

Developed this project to demonstrate live color and depth streaming using Intel RealSense cameras with Python and OpenCV.

