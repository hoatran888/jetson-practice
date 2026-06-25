"""
Stage 2, Example 2: real-time classification on a webcam or RTSP stream.

Goal: hook the pretrained model into a live feed and see predictions overlaid.

Run:    1. Plug in a USB webcam (or set SOURCE to your Pi's RTSP URL)
        2. python3 21_classify_webcam.py
        3. Press 'q' to quit.

Try:    Set SOURCE to "rtsp://192.168.2.249:8554/cam" — instant Pi+Jetson integration.
"""
import cv2, torch, urllib.request
from torchvision import models, transforms

# SOURCE = 0                                          # first USB webcam
SOURCE = "rtsp://192.168.2.249:8554/cam"            # Raspberry Pi camera

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).cuda().eval()

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
classes = urllib.request.urlopen(
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
).read().decode().splitlines()

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise SystemExit(f"Couldn't open {SOURCE}")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    x = preprocess(rgb).unsqueeze(0).cuda()
    with torch.no_grad():
        idx = model(x).argmax(1).item()
    label = classes[idx]
    cv2.putText(frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("classify (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
</content>
