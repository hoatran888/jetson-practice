"""
Stage 5: combined real-time pipeline.

What it does:
  - Pulls video + audio from the Pi's cam_with_audio RTSP stream.
  - Runs YOLOv8 (TensorRT) on each video frame → object detections.
  - Runs Whisper on 5-second audio chunks → speech transcripts.
  - Publishes both as JSON events to MQTT (topic prefix: picam/).

Anything subscribed to picam/# (Home Assistant, your iPhone app, a webhook,
a logging script) can react to events without knowing about cameras or AI.

Prep:
  sudo apt install -y mosquitto mosquitto-clients
  sudo systemctl enable --now mosquitto
  python3 30_export_to_trt.py     # need yolov8n.engine first

Run:
  python3 50_combined_pipeline.py

In another terminal, subscribe to see events:
  mosquitto_sub -h localhost -t 'picam/#' -v
"""
import cv2, threading, subprocess, time, json
import numpy as np
import paho.mqtt.client as mqtt
from ultralytics import YOLO
from faster_whisper import WhisperModel

RTSP_URL  = "rtsp://192.168.2.249:8554/cam_with_audio"
MQTT_HOST = "localhost"
SAMPLE_RATE = 16000
AUDIO_CHUNK_SEC = 5

# --- Models ---
print("Loading YOLO engine...")
yolo = YOLO("yolov8n.engine")           # built by 30_export_to_trt.py
print("Loading Whisper...")
whisper = WhisperModel("small", device="cuda", compute_type="int8_float16")

# --- MQTT ---
mq = mqtt.Client()
mq.connect(MQTT_HOST, 1883, 60)
mq.loop_start()

def publish(topic, payload):
    mq.publish(f"picam/{topic}", json.dumps(payload))

# --- Audio thread: ffmpeg → Whisper → MQTT ---
def audio_loop():
    ffmpeg = subprocess.Popen([
        "ffmpeg", "-i", RTSP_URL, "-vn",
        "-ar", str(SAMPLE_RATE), "-ac", "1",
        "-f", "s16le", "-loglevel", "error", "-",
    ], stdout=subprocess.PIPE)
    chunk = SAMPLE_RATE * 2 * AUDIO_CHUNK_SEC
    while True:
        data = ffmpeg.stdout.read(chunk)
        if not data:
            break
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        for seg in whisper.transcribe(audio, beam_size=1)[0]:
            text = seg.text.strip()
            if text:
                print(f"🎤  {text}")
                publish("transcript", {"ts": time.time(), "text": text})

threading.Thread(target=audio_loop, daemon=True).start()

# --- Video loop: YOLO → MQTT (de-duped) ---
print(f"Connecting to {RTSP_URL} ...")
cap = cv2.VideoCapture(RTSP_URL)
if not cap.isOpened():
    raise SystemExit(f"Couldn't open {RTSP_URL}")

last_seen = {}          # class → timestamp of last publish, for de-dup
DEDUP_SECONDS = 5

while True:
    ok, frame = cap.read()
    if not ok:
        break
    results = yolo(frame, verbose=False)
    now = time.time()
    for box in results[0].boxes:
        cls = yolo.names[int(box.cls[0])]
        conf = float(box.conf[0])
        if conf < 0.5:
            continue
        if cls in last_seen and now - last_seen[cls] < DEDUP_SECONDS:
            continue
        last_seen[cls] = now
        print(f"👁️   {cls:15s} ({conf:.0%})")
        publish("detection", {"ts": now, "class": cls, "confidence": conf})
</content>
