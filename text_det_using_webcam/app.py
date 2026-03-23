import argparse
import threading
import time

import cv2
import easyocr


def parse_args():
    parser = argparse.ArgumentParser(
        description="Speed-optimized live text extraction using EasyOCR"
    )
    parser.add_argument("--camera", type=int, default=1, help="Camera index")
    parser.add_argument("--width", type=int, default=640, help="Capture width")
    parser.add_argument("--height", type=int, default=360, help="Capture height")
    parser.add_argument(
        "--ocr-interval-ms",
        type=int,
        default=300,
        help="Run OCR every N milliseconds",
    )
    parser.add_argument(
        "--ocr-scale",
        type=float,
        default=0.35,
        help="OCR frame scale (0.25 to 1.0). Lower is faster",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.55,
        help="Minimum confidence to draw text",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.ocr_interval_ms < 100:
        raise ValueError("--ocr-interval-ms must be >= 100")
    if not (0.25 <= args.ocr_scale <= 1.0):
        raise ValueError("--ocr-scale must be between 0.25 and 1.0")

    def open_camera(index: int):
        backends = [
            ("DSHOW", cv2.CAP_DSHOW),
            ("MSMF", cv2.CAP_MSMF),
            ("ANY", cv2.CAP_ANY),
        ]
        for name, api in backends:
            cap_try = cv2.VideoCapture(index, api)
            if cap_try is not None and cap_try.isOpened():
                return cap_try, name
            if cap_try is not None:
                cap_try.release()
        return None, None

    cap, backend = open_camera(args.camera)
    if cap is None:
        raise RuntimeError(
            f"Cannot open camera index {args.camera} with DSHOW/MSMF/ANY. "
            "Try a different index like --camera 0 or --camera 2."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    print(f"Camera index {args.camera} opened with {backend}")

    reader = easyocr.Reader(["en"], gpu=False)

    lock = threading.Lock()
    shared = {
        "running": True,
        "pending_frame": None,
        "pending_scale": 1.0,
        "detections": [],
        "ocr_ms": 0.0,
    }

    def ocr_worker():
        while True:
            with lock:
                running = shared["running"]
                frame_for_ocr = shared["pending_frame"]
                scale = shared["pending_scale"]
                if frame_for_ocr is not None:
                    shared["pending_frame"] = None

            if not running:
                break

            if frame_for_ocr is None:
                time.sleep(0.004)
                continue

            rgb = cv2.cvtColor(frame_for_ocr, cv2.COLOR_BGR2RGB)
            start = time.time()
            raw = reader.readtext(
                rgb,
                detail=1,
                paragraph=False,
                decoder="greedy",
                beamWidth=1,
                batch_size=1,
                canvas_size=960,
                mag_ratio=1.0,
            )
            ocr_ms = (time.time() - start) * 1000.0

            inv = 1.0 / scale
            mapped = []
            for box, text, conf in raw:
                mapped_box = [[p[0] * inv, p[1] * inv] for p in box]
                mapped.append((mapped_box, text, conf))

            with lock:
                shared["detections"] = mapped
                shared["ocr_ms"] = ocr_ms

    worker = threading.Thread(target=ocr_worker, daemon=True)
    worker.start()

    print("Press Q to quit")

    last_fps = 0.0
    fps_count = 0
    fps_start = time.time()
    next_ocr_at = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Warning: failed to read frame from camera")
            break

        now = time.time()
        fps_count += 1
        if now - fps_start >= 1.0:
            last_fps = fps_count / (now - fps_start)
            fps_count = 0
            fps_start = now

        if now >= next_ocr_at:
            next_ocr_at = now + (args.ocr_interval_ms / 1000.0)
            if args.ocr_scale < 1.0:
                ocr_frame = cv2.resize(
                    frame,
                    None,
                    fx=args.ocr_scale,
                    fy=args.ocr_scale,
                    interpolation=cv2.INTER_AREA,
                )
            else:
                ocr_frame = frame.copy()

            # Keep only latest frame; discard old OCR backlog.
            with lock:
                shared["pending_frame"] = ocr_frame
                shared["pending_scale"] = args.ocr_scale

        with lock:
            detections = list(shared["detections"])
            last_ocr_time = shared["ocr_ms"]

        for box, text, conf in detections:
            if conf < args.conf_threshold:
                continue
            p0 = tuple(int(v) for v in box[0])
            p2 = tuple(int(v) for v in box[2])
            cv2.rectangle(frame, p0, p2, (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{text} ({conf:.2f})",
                (p0[0], max(20, p0[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            f"OCR:{last_ocr_time:.0f}ms FPS:{last_fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Live Text Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    with lock:
        shared["running"] = False
    worker.join(timeout=1.0)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


# Command to run the program is python app.py --camera 0
