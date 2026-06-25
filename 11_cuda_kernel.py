"""
Stage 1, Example 2: write your first raw CUDA kernel via CuPy.

Goal: see what's actually happening on the GPU — thousands of threads in parallel.
      You usually use a higher-level lib (PyTorch, CuPy, TensorRT) that hides
      this, but seeing it once demystifies everything else.

Run:    python3 11_cuda_kernel.py
Expect: prints first 5 sums + 'Matches numpy: True'.
Try:    Change threads_per_block to 32, 1024 — observe behavior. CUDA blocks
        max out at 1024 threads on most GPUs.
"""
import cupy as cp

# A raw CUDA kernel as a C string. Each GPU thread computes one element.
add_kernel = cp.RawKernel(r'''
extern "C" __global__
void vec_add(const float* a, const float* b, float* c, int n) {
    // Universal CUDA "which index am I?" pattern:
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
''', 'vec_add')

n = 1_000_000
a = cp.random.rand(n, dtype=cp.float32)
b = cp.random.rand(n, dtype=cp.float32)
c = cp.zeros(n, dtype=cp.float32)

threads_per_block = 256
blocks = (n + threads_per_block - 1) // threads_per_block
print(f"Launching {blocks} blocks × {threads_per_block} threads "
      f"({blocks * threads_per_block:,} threads for {n:,} elements)")

add_kernel((blocks,), (threads_per_block,), (a, b, c, n))
cp.cuda.Stream.null.synchronize()

print("First 5 sums:", c[:5].get())
print("Matches CPU:", bool(cp.allclose(c, a + b).item()))
</content>
