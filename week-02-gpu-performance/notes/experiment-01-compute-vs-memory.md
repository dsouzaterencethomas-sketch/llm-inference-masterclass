# Notes — Compute-bound vs Memory-bound GPU Workloads

## 1. Why GPU performance has two major dimensions
GPU workloads require both computation and data movement.

- Computation: arithmetic operations performed by GPU execution units.
- Memory movement: transferring operands and results between memory levels.
A workload can be limited primarily by either the speed of computation or the speed of data movement.

## 2. Memory-bound workloads
A memory-bound workload spends a significant proportion of its execution time moving data.

Our experiment uses:

`C = A + B`

For every FP32 element:

- Read A: 4 bytes.
- Read B: 4 bytes.
- Write C: 4 bytes.
- Total nominal traffic: 12 bytes per element.
For 32 million elements:

`32,000,000 × 12 = 384,000,000 bytes`

The benchmark achieved approximately 313.23 GB/s effective bandwidth.

The operation performs one addition per element while moving three FP32 values. Its arithmetic intensity is low.

## 3. Compute-bound workloads
A compute-bound workload performs substantial arithmetic relative to the amount of data moved.

Our experiment uses:

`C = A × B`

For square matrices of dimension N, conventional matrix multiplication performs approximately:

`2 × N³ FLOPs`

For N = 4096:

`2 × 4096³ = 137,438,953,472 FLOPs`

The measured throughput was approximately 9.18 TFLOP/s.

Matrix multiplication reuses matrix values across multiple arithmetic operations. This data reuse increases arithmetic intensity.

## 4. Arithmetic intensity
Arithmetic intensity is the ratio of arithmetic work to bytes transferred:

`Arithmetic Intensity = FLOPs / Bytes transferred`

It is commonly expressed in FLOPs per byte.

- Low arithmetic intensity: more likely to be memory-bandwidth constrained.
- High arithmetic intensity: more likely to be compute constrained.
The exact bottleneck depends on the hardware, memory hierarchy, kernel implementation and workload shape.

## 5. Roofline model
The Roofline model relates arithmetic intensity to achievable computational throughput.

The two important hardware limits are:

- Peak compute throughput.
- Peak memory bandwidth.
The performance ceiling can be approximated by:

`Attainable Performance = min(Peak Compute, Arithmetic Intensity × Peak Memory Bandwidth)`

This model helps reason about whether improving memory movement or computation is likely to provide the greater benefit.

## 6. Benchmarking lessons

- Warmup iterations reduce the impact of initial setup and GPU clock ramp-up.
- CUDA operations are asynchronous from the CPU's perspective.
- Synchronization is necessary when measuring completed GPU work with CPU timers.
- Average and median latency provide complementary views.
- Repeated runs are important because clocks, temperature and background activity can influence measurements.
- Effective bandwidth and FLOP/s are workload-level estimates, not necessarily direct hardware utilization measurements.

## 7. Experiment 01 results

| Workload | Average latency | Effective throughput |
|---|---|---|
| FP32 addition | 1.226 ms | 313.23 GB/s |
| FP32 matrix multiplication | 14.978 ms | 9.18 TFLOP/s |

## 8. Next learning objectives

- Investigate GPU memory hierarchy: registers, shared memory, L1/L2 cache and global memory.
- Understand memory coalescing.
- Measure memory bandwidth using different tensor sizes.
- Explore matrix multiplication performance as matrix dimensions change.
- Investigate how batch size affects throughput.
- Connect arithmetic intensity to the Roofline model.
