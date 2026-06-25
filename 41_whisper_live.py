"""
Stage 4, Example 2: live transcription of audio from the Pi's RTSP stream.

Goal: continuously transcribe what the Pi's USB mic hears.

Run:    python3 41_whisper_live.py
        Speak into the Pi's mic — see transcripts appear within a few seconds.

How it works:
  - ffmpeg pulls the RTSP stream, drops the video track, demuxes audio to raw
    16kHz mono PCM, and writes it to stdout.
  - A reader thread chunks stdout into 5-second windows and queues them.
  - The main loop pulls chunks, hands them to Whisper, prints results.

Tuning:
  - chunk_seconds (smaller → lower latency, less context, more errors).
  - model size in 40_whisper_transcribe.py guidance applies here too.
"""
import subprocess, threading, queue, time
import numpy as np
from faster_whisper import WhisperModel

RTSP_URL = "rtsp://192.168.2.249:8554/cam_with_audio"
SAMPLE_RATE = 16000
CHUNK_SECONDS = 5

model = WhisperModel("small", device="cuda", compute_type="int8_float16")
audio_q = queue.Queue()

ffmpeg = subprocess.Popen([
    "ffmpeg", "-i", RTSP_URL,
    "-vn",                                   # drop video
    "-ar", str(SAMPLE_RATE), "-ac", "1",     # 16kHz mono
    "-f", "s16le",                           # raw signed 16-bit little-endian PCM
    "-loglevel", "error",
    "-",
], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

def reader():
    bytes_per_chunk = SAMPLE_RATE * 2 * CHUNK_SECONDS   # 2 bytes per int16 sample
    while True:
        data = ffmpeg.stdout.read(bytes_per_chunk)
        if not data:
            break
        audio_q.put(data)

threading.Thread(target=reader, daemon=True).start()
print(f"Listening to {RTSP_URL} — speak into the Pi's mic.")
print("Press Ctrl-C to stop.\n")

try:
    while True:
        chunk = audio_q.get()
        # Convert int16 PCM bytes → float32 in [-1, 1] for Whisper
        audio = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = model.transcribe(audio, language=None, beam_size=1)
        for seg in segments:
            text = seg.text.strip()
            if text:
                print(f"[{time.strftime('%H:%M:%S')}] {text}")
except KeyboardInterrupt:
    pass
finally:
    ffmpeg.kill()
</content>
