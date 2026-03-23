import pyrealsense2 as rs
import numpy as np
import cv2
import datetime
import os

# ----------------------
# Setup save folder
# ----------------------
save_dir = "realsense_recordings"
os.makedirs(save_dir, exist_ok=True)
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
color_filename = os.path.join(save_dir, f"color_{timestamp}.avi")
depth_filename = os.path.join(save_dir, f"depth_{timestamp}.avi")

# ----------------------
# Video writer settings
# ----------------------
frame_width = 640
frame_height = 480
fps = 30
fourcc = cv2.VideoWriter_fourcc(*'XVID')
color_writer = cv2.VideoWriter(color_filename, fourcc, fps, (frame_width, frame_height))
depth_writer = cv2.VideoWriter(depth_filename, fourcc, fps, (frame_width, frame_height))

# ----------------------
# Configure RealSense pipeline
# ----------------------
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, frame_width, frame_height, rs.format.bgr8, fps)
config.enable_stream(rs.stream.depth, frame_width, frame_height, rs.format.z16, fps)

# Start streaming
pipeline.start(config)
print("Recording started. Press 'q' to stop...")

try:
    while True:
        try:
            # Wait indefinitely for frames until they arrive
            frames = pipeline.wait_for_frames()
        except RuntimeError:
            print("Frames did not arrive! Check USB 3.0 connection.")
            continue

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue

        # Convert frames to numpy arrays
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        # Apply color map to depth
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03),
            cv2.COLORMAP_JET
        )

        # Show both streams side by side
        combined = np.hstack((color_image, depth_colormap))
        cv2.imshow("RealSense Live Recording", combined)

        # Save to video
        color_writer.write(color_image)
        depth_writer.write(depth_colormap)

        # Stop recording on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Recording stopped by user.")
            break

finally:
    pipeline.stop()
    color_writer.release()
    depth_writer.release()
    cv2.destroyAllWindows()
    print(f"Videos saved in folder: {save_dir}")