# Head Pose Direction Detection

Real-time head pose direction detection using a webcam, MediaPipe Face Landmarker, and OpenCV. The app estimates pitch, yaw, and roll from facial landmarks, then labels the direction (left, right, up, down, forward) with on-screen overlays.

**What It Does**
1. Detects a single face in each frame using MediaPipe Face Landmarker.
2. Estimates head pose via `solvePnP` using a lightweight 3D face model.
3. Smooths angles and displays direction, pose angles, FPS, and face centering status.

**Screenshots**
- `Screenshots/looking_left.jpeg`
- `Screenshots/looking_right.jpeg`
- `Screenshots/looking_up.jpeg`
- `Screenshots/looking_down.jpeg`

**Requirements**
- Python 3.8+
- A webcam
- Packages: `opencv-python`, `mediapipe`, `numpy`

**Quick Start**
```bash
pip install opencv-python mediapipe numpy
python face_direction.py
```

The first run downloads the MediaPipe Face Landmarker model into `models/face_landmarker.task`.

**Controls**
- `Q` or `ESC` to quit

**Configuration**
Edit these constants in `face_direction.py`:
- `CAMERA_INDEX` to choose a different webcam.
- `MIRROR_VIEW` to mirror the preview (useful for selfie view).
- `SMOOTHING_ALPHA` to balance smoothness vs responsiveness.

**Output Overlay**
- Direction label: Looking Left/Right/Up/Down/Forward
- Pose angles: Pitch, Yaw, Roll
- Centering indicator: Face centered or offset
- FPS counter

**Troubleshooting**
- If the camera is in use, close other apps or change `CAMERA_INDEX`.
- If model download fails, check internet access and rerun.
- If performance is low, reduce camera resolution in `open_camera`.

## Author

**Sahil Jethani**

Computer Science student at **Thar Institute of Engineering Sciences and Technology, NED University**.
This project was developed as part of practical learning and experimentation in **Computer Vision**, focusing on real-time head pose estimation using MediaPipe and OpenCV.

The implementation demonstrates how facial landmarks can be used to estimate head orientation and classify directional movements such as left, right, up, down, and forward in real time using a webcam.
