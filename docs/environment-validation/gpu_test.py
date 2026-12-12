
import torch
import time

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not detected!")

print("GPU:", torch.cuda.get_device_name(0))

props = torch.cuda.get_device_properties(0)

print("Compute capability:", props.major, props.minor)
print("Total VRAM:", round(props.total_memory / 1024**3, 2), "GB")

# GPU matrix multiplication
N = 5000

A = torch.randn(N, N, device="cuda")
B = torch.randn(N, N, device="cuda")

torch.cuda.synchronize()
start = time.perf_counter()

C = A @ B

torch.cuda.synchronize()
end = time.perf_counter()

print("\n--- GEMM TEST ---")
print("Matrix shape:", C.shape)
print("Execution time:", round((end - start) * 1000, 2), "ms")
print("Output device:", C.device)
print("Output mean:", C.mean().item())

print("\nGPU memory allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 3), "GB")

print("\nCUDA GPU test successful!")

