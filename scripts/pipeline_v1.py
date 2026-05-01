print("🚀 pipeline_v1.py is running...")

import cv2
import os

from detector import detect_vehicles, draw_boxes
from lane_detector import detect_lanes, draw_lanes


if __name__ == "__main__":
    print("✅ Main block started")

    # Get base directory (Safedrive folder)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    video_path = os.path.join(base_dir, "data", "test.mp4")

    print("📂 Video path:", video_path)

    # Check file exists
    if not os.path.exists(video_path):
        print("❌ ERROR: Video file not found")
        exit()

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ ERROR: Cannot open video")
        exit()

    print("✅ Video opened successfully")

    frame_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("⚠️ End of video or error")
            break

        frame_count += 1

        # ---- VEHICLE DETECTION ----
        count, avg_conf, boxes = detect_vehicles(frame)
        frame = draw_boxes(frame, boxes)

        # ---- LANE DETECTION ----
        lines = detect_lanes(frame)
        frame = draw_lanes(frame, lines)

        # ---- DISPLAY INFO ----
        cv2.putText(frame, f"Vehicles: {count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"Frame: {frame_count}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("SafeDrive Pipeline", frame)

        key = cv2.waitKey(1)

        # ESC or 'q' to exit
        if key == 27 or key == ord('q'):
            print("🛑 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()

    print("✅ Pipeline finished")