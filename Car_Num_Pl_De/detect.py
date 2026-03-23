from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import re
import time

import cv2
import easyocr
from ultralytics import YOLO


VEHICLE_MODEL_CANDIDATES = [Path("weights") / "yolov8n.pt", Path("yolov8n.pt")]
PLATE_MODEL_PATH = Path("weights") / "best.pt"
OUTPUT_DIR = Path("output")
CLIPS_DIR = OUTPUT_DIR / "overspeed_clips"
CSV_PATH = OUTPUT_DIR / "overspeed_records.csv"
ANNOTATED_VIDEO_PATH = OUTPUT_DIR / "annotated_overspeed.mp4"

VEHICLE_CLASSES = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck
CLASS_NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

MIN_MOTION_AREA = 1400
MAX_TRACK_DISTANCE_PX = 80.0
MAX_TRACK_MISSES = 20
LOG_COOLDOWN_SECONDS = 8.0
OCR_MIN_SCORE = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overspeed video detector")
    parser.add_argument("--source", default="passing_car.mp4", help="Video path or webcam index")
    parser.add_argument("--speed-limit", type=float, default=80.0, help="Speed limit in km/h")
    parser.add_argument("--meters-per-pixel", type=float, default=0.08, help="Calibration value")
    parser.add_argument("--no-display", action="store_true", help="Run without display window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = all)")
    return parser.parse_args()


def ensure_outputs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    # Always reset CSV so each run starts with fresh records only.
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "timestamp",
                "event_id",
                "track_id",
                "vehicle_type",
                "speed_kmh",
                "plate_number",
                "frame_index",
                "clip_path",
            ]
        )


def resolve_source(raw_source: str) -> int | str:
    if raw_source.isdigit():
        return int(raw_source)
    path = Path(raw_source)
    if not path.exists():
        raise FileNotFoundError(f"Source not found: {raw_source}")
    return str(path)


def load_vehicle_model() -> YOLO | None:
    for p in VEHICLE_MODEL_CANDIDATES:
        if p.exists():
            print(f"[INFO] Using vehicle model: {p.resolve()}")
            return YOLO(str(p))
    print("[WARN] yolov8n.pt not found. Using motion fallback.")
    return None


def load_plate_model() -> YOLO | None:
    if PLATE_MODEL_PATH.exists():
        print(f"[INFO] Using plate model: {PLATE_MODEL_PATH.resolve()}")
        return YOLO(str(PLATE_MODEL_PATH))
    print("[WARN] Plate model not found. Plate extraction disabled.")
    return None


def center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def detect_vehicles_yolo(frame, model: YOLO) -> list[dict]:
    result = model.predict(source=frame, classes=VEHICLE_CLASSES, conf=0.35, verbose=False)[0]
    detections: list[dict] = []
    if result.boxes is None:
        return detections
    h, w = frame.shape[:2]
    for b in result.boxes:
        x1, y1, x2, y2 = b.xyxy[0].int().tolist()
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        cls_id = int(b.cls.item())
        detections.append(
            {
                "bbox": (x1, y1, x2, y2),
                "type": CLASS_NAMES.get(cls_id, "vehicle"),
                "conf": float(b.conf.item()),
            }
        )
    return detections


def detect_vehicles_motion(frame, bg_sub) -> list[dict]:
    mask = bg_sub.apply(frame)
    _, thresh = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_DILATE, kernel, iterations=2)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = frame.shape[:2]
    detections: list[dict] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_MOTION_AREA:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append({"bbox": (x1, y1, x2, y2), "type": "vehicle", "conf": 1.0})
    return detections


def update_tracks(detections: list[dict], tracks: dict[int, dict], next_id: int) -> tuple[list[dict], int]:
    for tr in tracks.values():
        tr["misses"] += 1

    matched: set[int] = set()
    objects: list[dict] = []
    for det in detections:
        det_center = center(det["bbox"])
        best_tid = None
        best_dist = float("inf")
        for tid, tr in tracks.items():
            if tid in matched:
                continue
            d = distance(det_center, tr["center"])
            if d < best_dist:
                best_dist = d
                best_tid = tid

        if best_tid is not None and best_dist <= MAX_TRACK_DISTANCE_PX:
            tid = best_tid
            tracks[tid].update(
                {
                    "center": det_center,
                    "bbox": det["bbox"],
                    "type": det["type"],
                    "conf": det["conf"],
                    "misses": 0,
                }
            )
        else:
            tid = next_id
            next_id += 1
            tracks[tid] = {
                "center": det_center,
                "bbox": det["bbox"],
                "type": det["type"],
                "conf": det["conf"],
                "misses": 0,
            }

        matched.add(tid)
        objects.append({"track_id": tid, **tracks[tid]})

    stale = [tid for tid, tr in tracks.items() if tr["misses"] > MAX_TRACK_MISSES]
    for tid in stale:
        tracks.pop(tid, None)

    return objects, next_id


def append_csv_row(
    pending_rows: list[list],
    event_id: int,
    track_id: int,
    vehicle_type: str,
    speed_kmh: float,
    plate_number: str,
    frame_index: int,
    clip_path: Path,
) -> None:
    row = [
        datetime.now().isoformat(timespec="seconds"),
        event_id,
        track_id,
        vehicle_type,
        f"{speed_kmh:.2f}",
        plate_number,
        frame_index,
        str(clip_path),
    ]
    pending_rows.append(row)
    flush_pending_rows(pending_rows)


def flush_pending_rows(pending_rows: list[list]) -> None:
    if not pending_rows:
        return
    try:
        with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(pending_rows)
        pending_rows.clear()
    except PermissionError:
        # CSV is locked by another process; keep rows in memory and retry later.
        pass


def extract_plate_number(
    frame,
    vehicle_bbox: tuple[int, int, int, int],
    plate_model: YOLO | None,
    ocr_reader: easyocr.Reader | None,
) -> str:
    if plate_model is None or ocr_reader is None:
        return ""

    x1, y1, x2, y2 = vehicle_bbox
    vehicle_crop = frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
    if vehicle_crop.size == 0:
        return ""

    plate_result = plate_model.predict(source=vehicle_crop, conf=0.35, verbose=False)[0]
    if plate_result.boxes is not None and len(plate_result.boxes) > 0:
        best_idx = int(plate_result.boxes.conf.argmax().item())
        b = plate_result.boxes[best_idx]
        px1, py1, px2, py2 = b.xyxy[0].int().tolist()
        px1 = max(0, px1)
        py1 = max(0, py1)
        px2 = min(vehicle_crop.shape[1], px2)
        py2 = min(vehicle_crop.shape[0], py2)
        plate_crop = vehicle_crop[py1:py2, px1:px2]
        if plate_crop.size == 0:
            plate_crop = vehicle_crop
    else:
        plate_crop = vehicle_crop

    ocr_result = ocr_reader.readtext(plate_crop)
    best_text = ""
    best_score = 0.0
    for _, txt, score in ocr_result:
        cleaned = re.sub(r"[^A-Z0-9-]", "", txt.upper())
        if cleaned and score > best_score:
            best_text = cleaned
            best_score = score

    return best_text if best_score >= OCR_MIN_SCORE else ""


def main() -> None:
    args = parse_args()
    ensure_outputs()

    source = resolve_source(str(args.source))
    model = load_vehicle_model()
    plate_model = load_plate_model()
    ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False) if plate_model is not None else None

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = source_fps if source_fps and source_fps > 1 else 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    is_video = isinstance(source, str)

    full_writer = cv2.VideoWriter(
        str(ANNOTATED_VIDEO_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    bg_sub = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=32, detectShadows=False)
    tracks: dict[int, dict] = {}
    next_track_id = 1
    speed_state: dict[int, tuple[tuple[float, float], float]] = {}
    last_logged_at: dict[int, float] = {}
    latest_plate_by_track: dict[int, str] = {}

    event_writer = None
    event_id = 0
    event_clip_path: Path | None = None
    event_idle_frames = 0
    event_tail_frames = max(1, int(fps * 2.0))
    pending_csv_rows: list[list] = []

    wall_prev = time.perf_counter()
    sim_t = 0.0
    frame_index = 0

    print(f"[INFO] Source: {source}")
    print(f"[INFO] Speed limit: {args.speed_limit:.0f} km/h")
    print(f"[INFO] Single CSV file: {CSV_PATH.resolve()}")
    print(f"[INFO] Full annotated video: {ANNOTATED_VIDEO_PATH.resolve()}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if is_video:
                    print("[INFO] End of video.")
                    break
                time.sleep(0.1)
                continue

            frame_index += 1
            if args.max_frames > 0 and frame_index > args.max_frames:
                break

            detections = (
                detect_vehicles_yolo(frame, model) if model is not None else detect_vehicles_motion(frame, bg_sub)
            )
            tracked, next_track_id = update_tracks(detections, tracks, next_track_id)
            output = frame.copy()

            if is_video:
                sim_t += 1.0 / fps
                now_t = sim_t
                dt_floor = 1.0 / fps
            else:
                now_t = time.perf_counter()
                dt_floor = 1e-6

            overspeed_this_frame = False
            for obj in tracked:
                tid = obj["track_id"]
                x1, y1, x2, y2 = obj["bbox"]
                curr_center = obj["center"]

                speed_kmh = 0.0
                if tid in speed_state:
                    prev_center, prev_t = speed_state[tid]
                    dt = max(now_t - prev_t, dt_floor)
                    px_dist = distance(curr_center, prev_center)
                    speed_kmh = ((px_dist * args.meters_per_pixel) / dt) * 3.6
                speed_state[tid] = (curr_center, now_t)

                overspeed = speed_kmh > args.speed_limit
                overspeed_this_frame = overspeed_this_frame or overspeed
                color = (0, 0, 255) if overspeed else (0, 255, 0)
                plate_tag = latest_plate_by_track.get(tid, "")
                label = f"ID {tid} {obj['type']} {speed_kmh:.1f} km/h"
                if plate_tag:
                    label = f"{label} | {plate_tag}"

                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    output,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

                if overspeed:
                    now_real = time.time()
                    if now_real - last_logged_at.get(tid, 0.0) >= LOG_COOLDOWN_SECONDS:
                        plate_number = extract_plate_number(
                            frame=frame,
                            vehicle_bbox=(x1, y1, x2, y2),
                            plate_model=plate_model,
                            ocr_reader=ocr_reader,
                        )
                        if plate_number:
                            latest_plate_by_track[tid] = plate_number
                        if event_writer is None:
                            event_id += 1
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            event_clip_path = CLIPS_DIR / f"event_{event_id}_{ts}.mp4"
                            event_writer = cv2.VideoWriter(
                                str(event_clip_path),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                fps,
                                (width, height),
                            )
                        append_csv_row(
                            pending_rows=pending_csv_rows,
                            event_id=event_id,
                            track_id=tid,
                            vehicle_type=obj["type"],
                            speed_kmh=speed_kmh,
                            plate_number=plate_number,
                            frame_index=frame_index,
                            clip_path=event_clip_path if event_clip_path else Path(""),
                        )
                        last_logged_at[tid] = now_real

            if overspeed_this_frame:
                event_idle_frames = 0
            else:
                event_idle_frames += 1

            if event_writer is not None:
                event_writer.write(output)
                if event_idle_frames > event_tail_frames:
                    event_writer.release()
                    event_writer = None
                    event_clip_path = None
                    event_idle_frames = 0

            wall_now = time.perf_counter()
            vis_fps = 1.0 / max(wall_now - wall_prev, 1e-6)
            wall_prev = wall_now
            cv2.putText(
                output,
                f"FPS:{vis_fps:.1f} Limit:{args.speed_limit:.0f} km/h q=quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

            full_writer.write(output)
            flush_pending_rows(pending_csv_rows)

            if not args.no_display:
                cv2.imshow("Overspeed Detection", output)
                if cv2.getWindowProperty("Overspeed Detection", cv2.WND_PROP_VISIBLE) < 1:
                    break
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        full_writer.release()
        if event_writer is not None:
            event_writer.release()
        flush_pending_rows(pending_csv_rows)
        cv2.destroyAllWindows()

    if pending_csv_rows:
        print(
            f"[WARN] {len(pending_csv_rows)} CSV rows still pending because "
            f"{CSV_PATH} is locked. Close the file and run again to flush."
        )
    print("[INFO] Done.")


if __name__ == "__main__":
    main()

# Command to run the program is python detect.py 