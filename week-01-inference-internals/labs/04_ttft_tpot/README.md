# Experiment 04 – TTFT, TPOT and Decode Performance

## Objective

Measure first-token latency, incremental decode latency and decode
throughput using a manually implemented autoregressive inference loop.

## Environment

- Model: Qwen/Qwen2.5-0.5B
- Precision: FP16
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- PyTorch: 2.15.0+cu132
- Prompt length: 16 tokens
- Output length: 20 tokens
- Warmup runs: 3
- Benchmark runs: 10

## Measurement methodology

1. Run prefill over the complete prompt.
2. Select the first output token from the final prefill logits.
3. Retain the KV cache generated during prefill.
4. Feed one token per incremental decode step.
5. Update the KV cache after every decode step.
6. Record each decode-step latency.

TTFT measures prefill plus first-token selection. Tokenization and
model loading are excluded.

TPOT is the mean incremental decode-step latency, including greedy
next-token selection.

Decode throughput is calculated from incremental decode steps and
their total measured latency. It excludes prefill and the first
output token.

CUDA synchronization is performed around each timed operation to
ensure GPU work completes before recording elapsed time. This
introduces synchronization overhead and should be considered when
comparing results with other benchmark implementations.

## Baseline results

| Metric | Result |
|---|---:|
| Tokenization latency | 8.887 ms |
| Average TTFT | 46.792 ms |
| Median TTFT | 47.613 ms |
| Average TPOT | 47.097 ms |
| Median TPOT | 46.301 ms |
| Decode throughput | 21.23 tokens/sec |
| Total inference latency | 944.991 ms |
| Peak GPU allocated memory | 979.98 MiB |
| Peak GPU reserved memory | 990.00 MiB |
