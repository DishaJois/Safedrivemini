from ultralytics import YOLO
import cv2
import csv
import time
import os

# Load model once
model = YOLO("yolov8n.pt")


def detect_vehicles(frame):
    results = model(frame)[0]

    vehicle_classes = [2, 3, 5, 7]  # car, bike, bus, truck
    boxes = []
    confidences = []

    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        if cls in vehicle_classes:
            boxes.append(box.xyxy[0].tolist())
            confidences.append(conf)

    vehicle_count = len(boxes)
    avg_conf = sum(confidences)/len(confidences) if confidences else 0

    return vehicle_count, avg_conf, boxes


def draw_boxes(frame, boxes):
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(frame, "Vehicle", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return frame


if __name__ == "__main__":
    # 🔧 Get correct base directory (works from any location)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    video_path = os.path.join(base_dir, "data", "test.mp4")
    csv_path = os.path.join(base_dir, "data", "detections_log.csv")

    print("Opening video:", video_path)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Cannot open video file")
        exit()

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "vehicle_count", "avg_conf"])

        frame_id = 0
        prev_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            count, avg_conf, boxes = detect_vehicles(frame)

            frame = draw_boxes(frame, boxes)

            writer.writerow([frame_id, count, avg_conf])
            frame_id += 1

            # FPS calculation
            current_time = time.time()
            fps = 1 / (current_time - prev_time)
            prev_time = current_time

            # Display info
            cv2.putText(frame, f"Vehicles: {count}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame, f"Avg Conf: {avg_conf:.2f}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Reduce console spam
            if frame_id % 10 == 0:
                print(f"Frame {frame_id}: Vehicles={count}")

            cv2.imshow("Vehicle Detection", frame)

            key = cv2.waitKey(1)
            if key == 27 or key == ord('q'):
                print("Exiting...")
                break

    cap.release()
    cv2.destroyAllWindows()

    print("Processing complete.")