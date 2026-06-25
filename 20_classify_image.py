"""
Stage 2, Example 1: ImageNet classification on a single photo with ResNet-50.

Goal: load a state-of-the-art pretrained model and classify any image in ~3 lines.

Run:    1. Drop any photo into samples/test.jpg (cat, car, dog — try several)
        2. python3 20_classify_image.py

Expect: top-5 predicted classes with confidence percentages.
Try:    Replace ResNet50 with ResNet18 (smaller/faster) or ResNet152 (bigger/slower).
"""
import torch, urllib.request
from torchvision import models, transforms
from PIL import Image

# Pretrained on ImageNet → knows 1000 categories
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).cuda().eval()

# Standard ImageNet preprocessing — match this or get garbage output
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

img = Image.open("samples/test.jpg").convert("RGB")
x = preprocess(img).unsqueeze(0).cuda()   # add batch dim, move to GPU

with torch.no_grad():                       # inference mode: no gradient bookkeeping
    logits = model(x)
probs = torch.softmax(logits, dim=1)[0]
top5 = probs.topk(5)

classes = urllib.request.urlopen(
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
).read().decode().splitlines()

print(f"Top-5 for {img.size[0]}×{img.size[1]} image:")
for prob, idx in zip(top5.values, top5.indices):
    print(f"  {prob.item():6.2%}  {classes[idx]}")
</content>
