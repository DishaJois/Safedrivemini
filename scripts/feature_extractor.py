import cv2
import os
import pandas as pd
import numpy as np

from detector import detect_vehicles
from lane_detector import detect_lanes


# -------------------------------
# Feature Functions
# -------------------------------

def compute_brightness(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_val = np.mean(gray)

    if mean_val < 85:
        return 0
    elif mean_val < 170:
        return 1
    else:
        return 2


def compute_lane_offset(frame, lines):
    height, width = frame.shape[:2]

    if lines is None:
        return 0.5

    lane_points = []

    for line in lines:
        x1, y1, x2, y2 = line[0]
        lane_points.extend([x1, x2])

    lane_mid = np.mean(lane_points)
    frame_center = width / 2

    offset = abs(lane_mid - frame_center)
    offset_norm = offset / frame_center

    return min(offset_norm, 1.0)


# -------------------------------
# MAIN
# -------------------------------

if __name__ == "__main__":
    print("🚀 Feature extraction started")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    video_path = os.path.join(base_dir, "data", "test.mp4")
    output_csv = os.path.join(base_dir, "data", "features_raw.csv")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Cannot open video")
        exit()

    data = []
    frame_id = 0
    MAX_FRAMES = 500

    try:
        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                print("✅ Video ended")
                break

            # 🔥 Skip frames for speed (important)
            if frame_id % 3 != 0:
                frame_id += 1
                continue

            # ---- FEATURES ----
            vehicle_count, avg_conf, _ = detect_vehicles(frame)
            lines = detect_lanes(frame)

            offset_norm = compute_lane_offset(frame, lines)
            brightness = compute_brightness(frame)

            data.append([
                frame_id,
                vehicle_count,
                avg_conf,
                offset_norm,
                brightness
            ])

            # ---- Progress ----
            if frame_id % 20 == 0:
                print(f"Frame {frame_id} processed")

            # ---- Display ----
            cv2.imshow("Feature Extraction", frame)

            # ---- ESC STOP ----
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                print("🛑 ESC pressed — stopping")
                break

            # ---- Safety Stop ----
            if frame_id >= MAX_FRAMES:
                print(f"⏹️ Stopped after {MAX_FRAMES} frames")
                break

            frame_id += 1

    except KeyboardInterrupt:
        print("🛑 Ctrl + C pressed — stopping")

    finally:
        cap.release()
        cv2.destroyAllWindows()

        # ---- Save CSV ----
        df = pd.DataFrame(data, columns=[
            "frame",
            "vehicle_count",
            "avg_confidence",
            "lane_offset_norm",
            "brightness"
        ])

        df.to_csv(output_csv, index=False)

        print("✅ Features saved to:", output_csv)