import cv2
import numpy as np
import os


def detect_lanes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    height, width = frame.shape[:2]

    # Region of Interest (trapezoid)
    mask = np.zeros_like(edges)
    polygon = np.array([[
        (0, height),
        (width, height),
        (int(width * 0.6), int(height * 0.6)),
        (int(width * 0.4), int(height * 0.6))
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    cropped = cv2.bitwise_and(edges, mask)

    # Hough Transform
    lines = cv2.HoughLinesP(
        cropped,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=80,
        maxLineGap=5
    )

    return lines


def draw_lanes(frame, lines):
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

    return frame


if __name__ == "__main__":
    print("🚀 Script started")

    # Get correct project path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    video_path = os.path.join(base_dir, "data", "test.mp4")

    print("📂 Trying to open:", video_path)

    # Check file exists
    if not os.path.exists(video_path):
        print("❌ File NOT found at:", video_path)
        exit()

    print("✅ File found")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Error: Cannot open video file")
        exit()

    print("✅ Video opened successfully")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("⚠️ No frames left (video ended)")
            break

        # Lane detection
        lines = detect_lanes(frame)
        frame = draw_lanes(frame, lines)

        cv2.imshow("Lane Detection", frame)

        key = cv2.waitKey(1)

        # ESC key
        if key == 27:
            print("🛑 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()

    print("✅ Done")