import cv2
import numpy as np
import os
from datetime import datetime

# ===============================
# Create folders
# ===============================
os.makedirs("photos", exist_ok=True)
os.makedirs("videos", exist_ok=True)

print("\nControls:")
print(" p  -> Capture Photo")
print(" r  -> Start/Stop Recording")
print(" q  -> Quit\n")

# ===============================
# Start Webcam (Stable)
# ===============================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Cannot access camera")
    exit()

fourcc = cv2.VideoWriter_fourcc(*"XVID")
recording = False
video_writer = None


# ===============================
# EXACT EDGE STYLE (Like Your Image)
# ===============================
def simulate_depth(frame):

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Strong contrast boost
    gray = cv2.equalizeHist(gray)

    # Slight blur to remove noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Sharp edge detection
    edges = cv2.Canny(blur, 40, 120)

    # Make edges bold
    kernel = np.ones((2,2), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Create dark blue background (exact tone)
    depth = np.zeros_like(frame)
    depth[:] = (100, 0, 0)   # Dark blue (BGR)

    # Draw red edges
    depth[edges != 0] = (0, 0, 0)

    return depth


# ===============================
# Main Loop
# ===============================
while True:

    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)

    depth_view = simulate_depth(frame)

    combined = np.hstack((frame, depth_view))

    cv2.imshow("Laptop RealSense Style Simulator", combined)

    if recording and video_writer is not None:
        video_writer.write(combined)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("p"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(f"photos/rgb_depth_{timestamp}.jpg", combined)
        print("Photo saved")

    elif key == ord("r"):
        if not recording:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            height, width, _ = combined.shape
            video_writer = cv2.VideoWriter(
                f"videos/record_{timestamp}.avi",
                fourcc,
                20.0,
                (width, height)
            )
            recording = True
            print("Recording started")
        else:
            recording = False
            video_writer.release()
            video_writer = None
            print("Recording stopped")

    elif key == ord("q"):
        break

cap.release()
if video_writer:
    video_writer.release()

cv2.destroyAllWindows()
print("Program closed safely")


# Command to run the program is python main.py 