"""
Stage 0: sanity check.

Goal: confirm CUDA, PyTorch, and the JetPack stack are all visible from Python.

Run:    python3 00_hello_jetson.py
Expect: prints JetPack version, CUDA toolkit version, PyTorch version,
        and `CUDA available: True` with your Orin's device name.
"""
import sys, platform, subprocess

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())

try:
    print("L4T:", open("/etc/nv_tegra_release").readline().strip())
except FileNotFoundError:
    print("L4T file not found — are you really on a Jetson?")

try:
    out = subprocess.check_output(["nvcc", "--version"], stderr=subprocess.DEVNULL).decode()
    print(out.strip().split("\n")[-1])
except Exception as e:
    print("nvcc not found:", e)

try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Device:", torch.cuda.get_device_name(0))
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Memory: {gb:.1f} GB")
except ImportError:
    print("PyTorch not installed yet — run setup.sh.")
</content>
