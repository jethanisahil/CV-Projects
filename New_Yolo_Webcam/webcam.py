from ultralytics import YOLO
import cv2
import time

# Load YOLO11 model
model = YOLO("yolo11n.pt")

# Tuned for smoother webcam behavior on CPU
CONFIDENCE_THRESHOLD = 0.45
IOU_THRESHOLD = 0.45
INFER_SIZE = 320
PREFERRED_CAMERA_INDEXES = [0, 1, 2, 3]


def ensure_gui_available():
    # imshow requires a GUI-capable OpenCV build.
    try:
        cv2.namedWindow("gui_test", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("gui_test")
        return True
    except cv2.error:
        return False


def open_camera():
    # For physical webcams on Windows, DSHOW is usually the most stable backend.
    backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]

    for index in PREFERRED_CAMERA_INDEXES:
        for backend_name, backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"Connected camera index={index} backend={backend_name}")
                return cap

            cap.release()

    return None


if not ensure_gui_available():
    print("Error: OpenCV GUI backend is missing, so webcam window cannot be shown.")
    print("Fix:")
    print("  python -m pip uninstall -y opencv-python-headless")
    print("  python -m pip install --upgrade --force-reinstall opencv-python")
    raise SystemExit(1)


cap = open_camera()
if cap is None:
    print("Error: Cannot open any camera. Check USB connection and close Zoom/Teams/Meet.")
    raise SystemExit(1)

# Lower resolution and small buffer reduce lag
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

print("Press Q to Quit")

prev_time = time.time()
smoothed_fps = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        time.sleep(0.02)
        continue

    # Multi-class mode: detect all classes in frame
    result = model(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=INFER_SIZE,
        agnostic_nms=False,
        verbose=False,
    )[0]

    annotated_frame = frame.copy()
    boxes = result.boxes

    # Draw one box for each detected object
    if boxes is not None and len(boxes) > 0:
        for cls_t, conf_t, xyxy_t in zip(boxes.cls, boxes.conf, boxes.xyxy):
            cls_id = int(cls_t.item())
            conf = float(conf_t.item())
            x1, y1, x2, y2 = xyxy_t.int().tolist()
            name = model.names.get(cls_id, str(cls_id))

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated_frame,
                f"{name} {conf:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    current_time = time.time()
    inst_fps = 1.0 / max(current_time - prev_time, 1e-6)
    prev_time = current_time

    # Smooth the displayed FPS to avoid jittery numbers
    if smoothed_fps == 0.0:
        smoothed_fps = inst_fps
    else:
        smoothed_fps = 0.9 * smoothed_fps + 0.1 * inst_fps

    cv2.putText(
        annotated_frame,
        f"FPS: {smoothed_fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        annotated_frame,
        "Mode: multi-class (all detections)",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2,
    )

    cv2.imshow("YOLO11 Live Object Detection", annotated_frame)

    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# Command to run the program is python webcam.py 