import cv2
import mediapipe as mp
import time
import numpy as np
import urllib.request
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    cv2.setLogLevel(cv2.LOG_LEVEL_ERROR)
except Exception:
    pass

CAMERA_INDEX = 0  # set to your USB camera index
MIRROR_VIEW = True
SMOOTHING_ALPHA = 0.6  # higher = smoother, lower = more responsive

def warmup_read(cap_try, tries=8, delay=0.05):
    for _ in range(tries):
        ok, _ = cap_try.read()
        if ok:
            return True
        time.sleep(delay)
    return False


def open_camera(index=CAMERA_INDEX):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    for backend in backends:
        cap_try = cv2.VideoCapture(index, backend)
        if cap_try.isOpened():
            cap_try.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap_try.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap_try.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap_try.set(cv2.CAP_PROP_FPS, 30)
        if cap_try.isOpened() and warmup_read(cap_try):
            return cap_try
        cap_try.release()
    return None


cap = open_camera()

if cap is None:
    print(f"Camera index {CAMERA_INDEX} not detected or already in use")
    raise SystemExit(1)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "face_landmarker.task"

# 3D model points for a generic face (in millimeters)
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -63.6, -12.5),      # Chin
        (-43.3, 32.7, -26.0),     # Left eye left corner
        (43.3, 32.7, -26.0),      # Right eye right corner
        (-28.9, -28.9, -24.1),    # Left mouth corner
        (28.9, -28.9, -24.1)      # Right mouth corner
    ],
    dtype=np.float64
)

# MediaPipe FaceMesh landmark indices
FACE_LANDMARKS = [1, 152, 33, 263, 61, 291]


def ensure_model():
    if MODEL_PATH.exists():
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading Face Landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, str(MODEL_PATH))


def direction_from_angles(yaw, pitch, yaw_thresh=15.0, pitch_thresh=15.0):
    if yaw > yaw_thresh:
        return "Looking Right"
    if yaw < -yaw_thresh:
        return "Looking Left"
    if pitch > pitch_thresh:
        return "Looking Down"
    if pitch < -pitch_thresh:
        return "Looking Up"
    return "Looking Forward"


def normalize_angle(angle):
    return (angle + 180.0) % 360.0 - 180.0


ensure_model()

base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1,
    running_mode=vision.RunningMode.VIDEO,
)

with vision.FaceLandmarker.create_from_options(options) as face_landmarker:

    smooth_yaw = 0.0
    smooth_pitch = 0.0
    smooth_roll = 0.0

    while True:
        success, frame = cap.read()
        if not success:
            cap.release()
            cap = open_camera()
            if cap is None:
                print("Failed to read frame")
                break
            continue

        start = time.time()

        if MIRROR_VIEW:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.time() * 1000)
        results = face_landmarker.detect_for_video(mp_image, timestamp_ms)

        rgb.flags.writeable = True
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if results.face_landmarks:
            face_landmarks = results.face_landmarks[0]

            image_points = []
            for idx in FACE_LANDMARKS:
                lm = face_landmarks[idx]
                image_points.append((lm.x * w, lm.y * h))
            image_points = np.array(image_points, dtype=np.float64)

            focal_length = w
            center = (w / 2.0, h / 2.0)
            camera_matrix = np.array(
                [
                    [focal_length, 0, center[0]],
                    [0, focal_length, center[1]],
                    [0, 0, 1],
                ],
                dtype=np.float64,
            )
            dist_coeffs = np.zeros((4, 1), dtype=np.float64)

            success_pnp, rvec, tvec = cv2.solvePnP(
                MODEL_POINTS, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success_pnp:
                rmat, _ = cv2.Rodrigues(rvec)
                angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
                pitch, yaw, roll = [normalize_angle(a) for a in angles]
                if MIRROR_VIEW:
                    yaw = -yaw

                smooth_yaw = SMOOTHING_ALPHA * smooth_yaw + (1.0 - SMOOTHING_ALPHA) * yaw
                smooth_pitch = SMOOTHING_ALPHA * smooth_pitch + (1.0 - SMOOTHING_ALPHA) * pitch
                smooth_roll = SMOOTHING_ALPHA * smooth_roll + (1.0 - SMOOTHING_ALPHA) * roll

                direction = direction_from_angles(smooth_yaw, smooth_pitch)

                nose_end_3d = np.array([(0.0, 0.0, 1000.0)], dtype=np.float64)
                nose_end_2d, _ = cv2.projectPoints(
                    nose_end_3d, rvec, tvec, camera_matrix, dist_coeffs
                )
                nose_tip_2d = (int(image_points[0][0]), int(image_points[0][1]))
                nose_end_2d = (int(nose_end_2d[0][0][0]), int(nose_end_2d[0][0][1]))

                cv2.line(frame, nose_tip_2d, nose_end_2d, (0, 255, 255), 2)

                cv2.putText(
                    frame,
                    f"{direction}",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 0),
                    3,
                )
                cv2.putText(
                    frame,
                    f"Pitch: {smooth_pitch:.1f}  Yaw: {smooth_yaw:.1f}  Roll: {smooth_roll:.1f}",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                xs = [lm.x for lm in face_landmarks]
                ys = [lm.y for lm in face_landmarks]
                face_cx = int(np.mean(xs) * w)
                face_cy = int(np.mean(ys) * h)
                frame_cx, frame_cy = w // 2, h // 2

                cv2.drawMarker(
                    frame,
                    (frame_cx, frame_cy),
                    (255, 255, 0),
                    markerType=cv2.MARKER_CROSS,
                    markerSize=24,
                    thickness=2,
                )
                cv2.circle(frame, (face_cx, face_cy), 6, (0, 255, 255), -1)

                dx = face_cx - frame_cx
                dy = face_cy - frame_cy
                status = "Face Centered" if abs(dx) < 40 and abs(dy) < 40 else f"Offset dx={dx} dy={dy}"
                cv2.putText(
                    frame,
                    status,
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                )
        else:
            cv2.putText(
                frame,
                "No face detected",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )

        end = time.time()
        fps = 1.0 / max(end - start, 1e-6)

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            "Press Q or ESC to quit",
            (20, h - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Head Pose Direction", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break

cap.release()
cv2.destroyAllWindows() 


# Command to run the program is python face_direction.py