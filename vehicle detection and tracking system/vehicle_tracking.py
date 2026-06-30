import cv2
import torch
import numpy as np
from sort import Sort  # DeepSORT tracking
from ultralytics import YOLO
import csv

# Load YOLOv8 model (ensure you have the trained model for vehicles)
model = YOLO('yolov8n.pt')

# Initialize SORT tracker
tracker = Sort()

# Define vehicle categories
VEHICLE_CLASSES = {2: "car", 3: "motorbike", 5: "bus", 7: "truck"}

# Line positions for counting
frame_height = 720
up_line = int(frame_height * 0.4)
down_line = int(frame_height * 0.6)

# Counters
vehicle_counts = {"up": {"car": 0, "bike": 0, "truck": 0}, "down": {"car": 0, "bike": 0, "truck": 0}}


# Load video
# Full path to the video file
video_path = r"C:\Users\suppa\Desktop\coding\data_scince\Computer_Vision\vehicle detection and tracking system\test.mp4"

# Open the video file
cap = cv2.VideoCapture(video_path)

width = int(cap.get(3))
height = int(cap.get(4))

# Output video writer
out = cv2.VideoWriter('output.avi', cv2.VideoWriter_fourcc(*'XVID'), 30, (width, height))

# Create CSV file
csv_file = open("vehicle_count.csv", "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Frame", "Direction", "Vehicle Type", "Count"])

frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    results = model(frame)
    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls in VEHICLE_CLASSES and conf > 0.4:
                detections.append([x1, y1, x2, y2, conf])

    tracked_objects = tracker.update(np.array(detections))

    for obj in tracked_objects:
        x1, y1, x2, y2, obj_id = map(int, obj[:5])
        centroid_y = (y1 + y2) // 2
        vehicle_type = VEHICLE_CLASSES.get(cls, "unknown")

        if centroid_y < up_line:
            vehicle_counts["up"][vehicle_type] += 1
            csv_writer.writerow([frame_count, "up", vehicle_type, vehicle_counts["up"][vehicle_type]])
        elif centroid_y > down_line:
            vehicle_counts["down"][vehicle_type] += 1
            csv_writer.writerow([frame_count, "down", vehicle_type, vehicle_counts["down"][vehicle_type]])

        color = (0, 255, 0) if vehicle_type == "car" else (0, 0, 255) if vehicle_type == "bike" else (255, 0, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f'ID {obj_id} {vehicle_type}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.line(frame, (0, up_line), (width, up_line), (0, 255, 255), 2)
    cv2.line(frame, (0, down_line), (width, down_line), (255, 0, 255), 2)
    
    up_text = f"Up: Cars={vehicle_counts['up']['car']} Bikes={vehicle_counts['up']['bike']} Trucks={vehicle_counts['up']['truck']}"
    down_text = f"Down: Cars={vehicle_counts['down']['car']} Bikes={vehicle_counts['down']['bike']} Trucks={vehicle_counts['down']['truck']}"
    
    cv2.putText(frame, up_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, down_text, (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    out.write(frame)
    cv2.imshow('Vehicle Tracking', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
csv_file.close()
cv2.destroyAllWindows()
