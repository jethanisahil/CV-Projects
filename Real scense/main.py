import time

import cv2
import numpy as np
import pyrealsense2 as rs


class RealSenseCamera:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        # Real-time profile for smoother live preview.
        self.fps = 30
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, self.fps)
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, self.fps)

        self.align = rs.align(rs.stream.color)

        self.running = False
        self.recording = False
        self.video_writer = None
        self.startup_timeout_ms = 3000
        self.startup_warmup_frames = 10
        self.reconnect_delay_sec = 2
        self.poll_sleep_sec = 0.005
        self.max_consecutive_misses = 120
        self.last_restart_time = 0.0
        self.restart_cooldown_sec = 3.0

    def start_pipeline(self):
        try:
            print("Starting RealSense pipeline...")
            self.pipeline.start(self.config)
            # Warm-up device so first frames are stable.
            for _ in range(self.startup_warmup_frames):
                self.pipeline.wait_for_frames(timeout_ms=self.startup_timeout_ms)
            print("Camera started successfully.")
            self.running = True
            return True
        except Exception as e:
            print("Failed to start pipeline:", e)
            self.running = False
            return False

    def restart_pipeline(self):
        now = time.time()
        if now - self.last_restart_time < self.restart_cooldown_sec:
            return

        print("Reconnecting camera pipeline...")
        try:
            self.pipeline.stop()
        except Exception:
            pass
        time.sleep(self.reconnect_delay_sec)
        started = self.start_pipeline()
        if started:
            self.last_restart_time = now

    def get_frames_nonblocking(self):
        frames = self.pipeline.poll_for_frames()
        if not frames:
            return None, None

        aligned = self.align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return None, None

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03),
            cv2.COLORMAP_JET,
        )
        return color_image, depth_colormap

    def capture_photo(self, frame):
        filename = f"photo_{int(time.time())}.png"
        cv2.imwrite(filename, frame)
        print(f"[PHOTO SAVED] {filename}")

    def toggle_recording(self, frame_shape):
        if not self.recording:
            filename = f"video_{int(time.time())}.avi"
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            self.video_writer = cv2.VideoWriter(
                filename, fourcc, self.fps, (frame_shape[1], frame_shape[0])
            )
            self.recording = True
            print(f"[RECORDING STARTED] {filename}")
        else:
            self.video_writer.release()
            self.recording = False
            print("[RECORDING STOPPED]")

    def show_live(self):
        print("Press P = Photo | R = Record | Q = Quit")
        consecutive_misses = 0
        last_combined = None

        while self.running:
            try:
                color, depth = self.get_frames_nonblocking()
            except Exception as e:
                print(f"[WARN] Unexpected frame error: {e}")
                self.restart_pipeline()
                continue

            if color is None:
                consecutive_misses += 1
                if consecutive_misses % 60 == 0:
                    print(f"[WARN] Waiting for frames... misses={consecutive_misses}")
                if consecutive_misses >= self.max_consecutive_misses:
                    print("[WARN] No frames for too long. Restarting stream...")
                    self.restart_pipeline()
                    consecutive_misses = 0
                if last_combined is not None:
                    cv2.imshow("RealSense Live", last_combined)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("p"):
                        self.capture_photo(last_combined)
                time.sleep(self.poll_sleep_sec)
                continue

            consecutive_misses = 0
            combined = np.hstack((color, depth))
            last_combined = combined

            if self.recording and self.video_writer:
                self.video_writer.write(color)

            cv2.imshow("RealSense Live", combined)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("p"):
                self.capture_photo(combined)
            if key == ord("r"):
                self.toggle_recording(color.shape)

        self.stop()

    def stop(self):
        self.running = False
        if self.recording and self.video_writer:
            self.video_writer.release()
        try:
            self.pipeline.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()
        print("Camera stopped safely.")


if __name__ == "__main__":
    cam = RealSenseCamera()
    started = cam.start_pipeline()
    if not started:
        print("Camera did not start. Check USB 3.0 cable/port and RealSense driver.")
        raise SystemExit(1)
    try:
        cam.show_live()
    except KeyboardInterrupt:
        cam.stop()
