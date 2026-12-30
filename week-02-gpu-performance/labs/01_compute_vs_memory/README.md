# Experiment 01 — Compute-bound vs Memory-bound Workloads

## Objective
Compare a memory-intensive FP32 tensor addition workload with a compute-intensive FP32 matrix multiplication workload on the NVIDIA RTX 5060 Laptop GPU.

## Environment

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- Python: 3.11.18
- PyTorch: 2.15.0+cu132
- CUDA: 13.2
- Data type: FP32
- TF32: Disabled

## Workloads

### Experiment A — Memory-bound

- Operation: `torch.add(A, B, out=C)`
- Tensor elements: 32,000,000 per tensor
- Tensor dtype: FP32
- Nominal traffic: 384,000,000 bytes per iteration (two reads and one write).

### Experiment B — Compute-bound

- Operation: `torch.matmul(A, B)`
- Matrix dimensions: 4096 × 4096
- Tensor dtype: FP32
- Approximate operations: 2 × 4096³ FLOPs per iteration.

## Benchmark methodology

- 3 warmup iterations.
- 10 measured iterations.
- `time.perf_counter()` for timing.
- CUDA synchronization before and after each timed operation.
- Average and median latency recorded.
- Peak CUDA allocated and reserved memory recorded.

## Baseline results

| Metric | FP32 addition | FP32 matrix multiplication |
|---|---|---|
| Average latency | 1.226 ms | 14.978 ms |
| Median latency | 1.224 ms | 14.829 ms |
| Effective throughput | 313.23 GB/s | 9.18 TFLOP/s |
| Peak allocated memory | 366.21 MiB | 288 MiB |
| Peak reserved memory | 372 MiB | 288 MiB |

## Interpretation
The addition workload performs relatively little arithmetic for each byte transferred, making it a useful memory-bandwidth-oriented benchmark.

Matrix multiplication reuses matrix values across many multiply-add operations, giving it much higher arithmetic intensity and making it a useful compute-throughput benchmark.

These are effective measurements for the tested operations and configurations, not guaranteed hardware peak specifications.

The workloads are designed as memory-bandwidth-oriented and compute-throughput-oriented examples, but this experiment does not independently prove their actual hardware bottlenecks through Roofline analysis.

## Reproduction
From the repository root:

```
source .venv/bin/activate
python week-02-gpu-performance/labs/01_compute_vs_memory/compute_vs_memory.py
```
Results are saved to:

`week-02-gpu-performance/results/session-01/compute_vs_memory_baseline.json`

## Limitations

- Only one tensor size and one matrix size were tested.
- Ten measured iterations provide an initial baseline, not a statistically comprehensive performance characterization.
- CUDA synchronization and Python timing measure end-to-end operation latency, not isolated GPU kernel execution time.
- Effective memory bandwidth is calculated from nominal tensor traffic; cache behaviour and actual DRAM traffic are not independently measured.
- FP32 matmul performance depends on GPU clocks, thermal conditions, library kernels and hardware execution characteristics.
