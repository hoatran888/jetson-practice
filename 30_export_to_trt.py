"""
Stage 3, Example 1: convert YOLOv8 from PyTorch to TensorRT.

Goal: produce a `.engine` file hardware-optimized for your specific Jetson GPU.
      TensorRT recompiles the network using fused ops + lower precision (FP16),
      typically yielding 3-4x speedup over PyTorch with negligible accuracy loss.

Run:    python3 30_export_to_trt.py
Wait:   ~5 minutes the first time (TensorRT explores kernels for your hardware).

Output: ./yolov8n.engine

Then run 31_benchmark.py to measure the speedup.
"""
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# half=True → FP16 (16-bit floats instead of 32-bit). 2x faster, ~0% accuracy loss.
# imgsz=640 must match what you'll feed at inference time.
# device=0 = first GPU (the Orin's iGPU).
model.export(format="engine", imgsz=640, half=True, device=0)

print("\nExported. Check: ls -lh yolov8n.engine")
print("Next: python3 31_benchmark.py")
</content>
