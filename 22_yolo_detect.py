"""
Stage 2, Example 3: object DETECTION (not just classification) with YOLOv8.

Goal: identify multiple objects per frame + draw bounding boxes + class labels.
      YOLOv8 knows 80 COCO classes (person, car, dog, knife, laptop, ...).

Run:    python3 22_yolo_detect.py
Try:    Swap yolov8n.pt → yolov8s.pt → yolov8m.pt. Each is more accurate but
        slower. Find the largest that still runs ≥15 FPS on your Orin Nano.

First run downloads the model (~6 MB for nano).
"""
import cv2, time
from ultralytics import YOLO

# SOURCE = 0
SOURCE = "rtsp://192.168.2.249:8554/cam"

# Model variants: yolov8n (nano, fastest), s, m, l, x (extra-large, most accurate).
# .pt = PyTorch weights. In Stage 3 we'll convert to .engine (TensorRT) for 3-4x speedup.
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise SystemExit(f"Couldn't open {SOURCE}")

frame_count, t0 = 0, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model(frame, verbose=False, device=0)
    annotated = results[0].plot()           # YOLO draws boxes + labels for you

    # FPS overlay (only after warmup)
    frame_count += 1
    if frame_count > 10:
        fps = frame_count / (time.time() - t0)
        cv2.putText(annotated, f"{fps:.1f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("yolo (q to quit)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
</content>
