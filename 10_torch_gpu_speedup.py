"""
Stage 1, Example 1: see the GPU's superpower.

Goal: time a big matrix multiply on CPU vs GPU and feel the difference.

Run:    python3 10_torch_gpu_speedup.py
Expect: CPU takes seconds, GPU takes milliseconds (for N=4096+).
Try:    Change N to 256 (small) and 8192 (huge) — observe when GPU wins.
        GPUs win on big, parallel work; transfer overhead dominates for small.
"""
import torch, time

N = 4096

a_cpu = torch.randn(N, N)
b_cpu = torch.randn(N, N)
t0 = time.time()
c_cpu = a_cpu @ b_cpu
cpu_time = time.time() - t0
print(f"CPU ({N}x{N}): {cpu_time:.3f} s")

if not torch.cuda.is_available():
    print("CUDA not available — fix your PyTorch install first.")
    raise SystemExit(1)

a_gpu = a_cpu.to("cuda")
b_gpu = b_cpu.to("cuda")
torch.cuda.synchronize()           # ensure host→device transfer finished

t0 = time.time()
c_gpu = a_gpu @ b_gpu
torch.cuda.synchronize()           # GPU work is async; wait for it
gpu_time = time.time() - t0
print(f"GPU ({N}x{N}): {gpu_time:.3f} s   speedup: {cpu_time / gpu_time:.1f}x")

# Sanity: results should match within float rounding
print(f"Max diff:    {(c_cpu - c_gpu.cpu()).abs().max().item():.2e}")
</content>
