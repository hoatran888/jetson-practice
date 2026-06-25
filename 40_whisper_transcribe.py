"""
Stage 4, Example 1: speech-to-text on a WAV file with faster-whisper.

Goal: see Whisper transcribe with timestamps and language auto-detection.

Prep:   Record 10-30 seconds of speech (any language) into samples/test.wav:
          arecord -f S16_LE -r 16000 -c 1 -d 15 samples/test.wav
        (Or copy any wav from elsewhere; Whisper handles any sample rate.)

Run:    python3 40_whisper_transcribe.py
Try:    Replace 'small' with 'base' (smaller, faster, less accurate) or
        'medium' (bigger, slower, more accurate). Pick the largest that
        runs in real-time for your use case.

First run downloads the model (~244 MB for small).
"""
from faster_whisper import WhisperModel

# Model sizes:  tiny (39MB)  base (74MB)  small (244MB)  medium (769MB)  large-v3 (~1.5GB)
# compute_type:
#   "int8_float16"  → quantized; smaller + faster, tiny accuracy hit. Recommended for Orin Nano.
#   "float16"       → standard FP16; more accurate, more memory.
#   "float32"       → CPU fallback if needed.
model = WhisperModel("small", device="cuda", compute_type="int8_float16")

segments, info = model.transcribe(
    "samples/test.wav",
    beam_size=5,                # higher = more accurate, slower
    word_timestamps=False,      # set True to get per-word timing
)

print(f"Detected language: {info.language} ({info.language_probability:.0%} confidence)")
print(f"Duration: {info.duration:.1f}s\n")

for seg in segments:
    print(f"[{seg.start:6.1f}s → {seg.end:6.1f}s]  {seg.text.strip()}")
</content>
