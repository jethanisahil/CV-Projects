import pyrealsense2 as rs
import numpy as np
import cv2
import os
import datetime

class RealSenseCamera:
    def __init__(self, width=640, height=480, fps=30, save=False):
        self.width = width
        self.height = height
        self.fps = fps
        self.save = save

        # Setup recording folder if saving
        if save:
            self.save_dir = "recordings"
            os.makedirs(self.save_dir, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.color_file = os.path.join(self.save_dir, f"color_{timestamp}.avi")
            self.depth_file = os.path.join(self.save_dir, f"depth_{timestamp}.avi")
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            self.color_writer = cv2.VideoWriter(self.color_file, fourcc, fps, (width, height))
            self.depth_writer = cv2.VideoWriter(self.depth_file, fourcc, fps, (width, height))

        # Configure RealSense
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        self.pipeline.start(self.config)
        print("RealSense camera started successfully.")

    def get_frames(self):
        frames = self.pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return None, None

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03),
            cv2.COLORMAP_JET
        )

        # Save videos if enabled
        if self.save:
            self.color_writer.write(color_image)
            self.depth_writer.write(depth_colormap)

        return color_image, depth_colormap

    def show_live(self):
        print("Live stream started. Press 'q' to exit...")
        while True:
            color_image, depth_colormap = self.get_frames()
            if color_image is None or depth_colormap is None:
                continue
            combined = np.hstack((color_image, depth_colormap))
            cv2.imshow("RealSense Live", combined)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        self.release()

    def release(self):
        self.pipeline.stop()
        if self.save:
            self.color_writer.release()
            self.depth_writer.release()
            print(f"Videos saved in folder: {self.save_dir}")
        cv2.destroyAllWindows()
        print("RealSense camera stopped.")