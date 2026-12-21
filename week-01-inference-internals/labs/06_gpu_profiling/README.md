# Experiment 06: GPU Performance Profiling

## Objective

Profile the GPU execution of a Transformer model during the prefill and decode stages using the PyTorch Profiler.

The experiment examines:
- CPU and CUDA operator execution.
- Matrix multiplication and attention kernels.
- CUDA kernel launch activity.
- Tensor shapes and memory activity.
- Differences between prefill and incremental decode execution.

## Environment

| Component | Configuration |
|---|---|
| Model | Qwen/Qwen2.5-0.5B |
| Precision | FP16 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| PyTorch | 2.15.0+cu132 |
| CUDA | 13.2 |
| Prompt length | 128 tokens |
| Decode profiling steps | 5 |
| Warmup runs | 3 |

## Profiling methodology

Two separate profiling sessions were performed.

### 1. Prefill

- Prepare a 128-token input prompt.
- Run three warmup forward passes.
- Profile one complete prompt forward pass.
- Capture CPU and CUDA activity, operator shapes and memory activity.
- Select the first next token using argmax.

### 2. Decode

- Prepare the prompt KV cache.
- Run three warmup iterations.
- Profile five incremental decode steps.
- Feed one token per step and reuse the KV cache.
- Extend the attention mask as the sequence grows.

## Results

### Prefill profile

| Metric | Result |
|---|---:|
| Self CPU time | 84.961 ms |
| Self CUDA time | 5.567 ms |
| `aten::mm` CUDA time | 4.207 ms |
| `aten::mm` CUDA share | 75.57% |
| `aten::addmm` CUDA time | 555.894 µs |
| Peak allocated GPU memory | 1014.04 MiB |
| Reserved GPU memory | 1030 MiB |

### Decode profile

| Metric | Result |
|---|---:|
| Self CPU time | 201.703 ms |
| Self CUDA time | 20.018 ms |
| `aten::mm` CUDA time | 15.399 ms |
| `aten::mm` CUDA share | 76.93% |
| Flash Attention CUDA time | 1.069 ms |
| `cudaLaunchKernel` calls | 1,770 |
| Peak allocated GPU memory | 977.96 MiB |
| Reserved GPU memory | 1032 MiB |

## Observations

1. Matrix multiplication (`aten::mm`) is the dominant CUDA operator in both profiles.
2. The decode profile records substantially more CPU activity and CUDA kernel launches than the single prefill forward pass.
3. Decode involves repeated small operations across Transformer layers, including projections, normalization, rotary embeddings, attention and KV-cache handling.
4. Flash Attention is present in both execution paths.
5. GPU memory allocation and reservation are different metrics. Reserved memory includes memory held by the PyTorch caching allocator.

## Interpretation and limitations

- The CPU and CUDA times are profiler-attributed operator totals. They are not end-to-end request latency measurements and should not be added together.
- Profiling introduces overhead. These results should not be compared directly with the unprofiled TTFT and TPOT benchmarks.
- The decode profile covers only five incremental steps and the prefill profile covers one 128-token prompt.
- Operator names identify framework operations or kernels, but do not by themselves establish the exact Transformer sublayer responsible for every kernel.
- Results describe this model, hardware, software environment and profiling configuration. They should not be generalized to all models or GPUs.

## Generated artifacts

The script writes the baseline JSON to:

`week-01-inference-internals/results/session-01/gpu_profiling_baseline.json`

Chrome traces and operator summaries are written to:

`/tmp/llm-inference-profiler-traces/`

Trace files are intentionally kept outside Git because they are large profiling artifacts.

Open the Chrome traces with [Perfetto](https://ui.perfetto.dev/).

## Reproduction

From the repository root, activate the virtual environment:

```bash
source .venv/bin/activate
