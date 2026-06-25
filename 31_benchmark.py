"""
Stage 3, Example 2: benchmark PyTorch vs TensorRT engine.

Goal: prove TensorRT is worth the export step.

Run:    python3 31_benchmark.py  (requires yolov8n.engine from step 30)
Expect: TensorRT engine is 3-4x faster than the .pt model and uses less GPU memory.

Side window: open `jtop` first and watch GPU utilization during the run.
"""
import time, cv2
from ultralytics import YOLO

# Need a sample image. Use samples/test.jpg, or any 640x640 placeholder.
frame = cv2.imread("samples/test.jpg")
if frame is None:
    import numpy as np
    print("samples/test.jpg not found — using random pixels")
    frame = (255 * np.random.rand(640, 640, 3)).astype("uint8")
frame = cv2.resize(frame, (640, 640))

for name in ["yolov8n.pt", "yolov8n.engine"]:
    model = YOLO(name)

    # Warmup — first inferences include lazy init + JIT compilation
    for _ in range(10):
        model(frame, verbose=False)

    # Time 100 inferences
    t0 = time.time()
    for _ in range(100):
        model(frame, verbose=False)
    dt = time.time() - t0
    fps = 100 / dt
    print(f"{name:18s}  {fps:6.1f} FPS  ({dt * 10:.1f} ms/frame)")
</content>
