# jetson-practice

A 5-stage curriculum for learning **CUDA, PyTorch, TensorRT, computer vision, and audio AI**
on an NVIDIA Jetson Orin Nano. Plan: one example per evening, ~2 weeks total.

## Stages

| Stage | Files | Goal |
|-------|-------|------|
| 0. Sanity | `00_hello_jetson.py` | What's installed; verify CUDA |
| 1. GPU basics | `10_torch_gpu_speedup.py`, `11_cuda_kernel.py` | CPU vs GPU; write a CUDA kernel |
| 2. Vision | `20_*.py`, `21_*.py`, `22_*.py` | Classification → live → detection |
| 3. Optimization | `30_*.py`, `31_*.py` | TensorRT engine + benchmark |
| 4. Audio | `40_*.py`, `41_*.py` | Whisper on file → live stream |
| 5. Combined | `50_combined_pipeline.py` | YOLO + Whisper + MQTT events |

## Setup (one-time, on the Jetson)

```bash
# After flashing JetPack 6.x and booting into Ubuntu:
./setup.sh
```

Or follow the manual steps inside `setup.sh` line by line.

## Workflow

1. Open the file for tonight's example.
2. Read the header comment (goal + what to learn).
3. Run it: `python3 NN_name.py`.
4. Make a change (e.g., bigger matrix, different model size) and re-run.
5. Write a paragraph in `notes.md` about what surprised you.

## Required samples

Some examples need test data — drop these into `samples/`:

- `test.jpg` — any photo (cat, car, person — try a few)
- `test.wav` — 10–30 sec of speech. Capture with:
  ```bash
  arecord -f S16_LE -r 16000 -c 1 -d 15 samples/test.wav
  ```

## Pi integration

Several examples (21, 22, 41, 50) pull video/audio from the Raspberry Pi running PiCamViewer.
Set your Pi's IP in those files (search for `RTSP_URL` or `192.168.2.249`).
</content>
