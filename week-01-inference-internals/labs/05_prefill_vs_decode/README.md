# Experiment 05 – Prefill vs Decode Performance

## 1. Objective

Measure how prompt length affects prefill and autoregressive decode
performance in a small causal language model.

This experiment investigates:

- Prefill latency and throughput.
- Incremental decode latency (TPOT).
- Decode throughput.
- Theoretical KV cache memory consumption.
- How decode latency changes as the context grows.

## 2. Experimental Environment

| Component | Configuration |
|---|---|
| Model | Qwen/Qwen2.5-0.5B |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| GPU memory | Approximately 8 GB |
| Precision | FP16 |
| PyTorch | 2.15.0+cu132 |
| CUDA | 13.2 |
| Transformers | 5.27.1 |

### Model configuration

| Parameter | Value |
|---|---:|
| Hidden size | 896 |
| Transformer layers | 24 |
| Attention heads | 14 |
| KV heads | 2 |
| Head dimension | 64 |

The model uses Grouped-Query Attention (GQA), with 14 query heads
sharing 2 key/value heads.

## 3. Benchmark Configuration

| Parameter | Value |
|---|---:|
| Prompt lengths | 16, 64, 128, 256 tokens |
| Generated tokens | 20 |
| Warmup runs | 3 |
| Benchmark runs | 10 |
| Generation strategy | Greedy decoding |
| KV cache | Enabled |

The prompts use prefixes of the same tokenized base text to maintain
consistent input content across prompt lengths.

Tokenization and model loading are excluded from the measured
prefill and decode timings.

## 4. Measurement Methodology

### Prefill

The complete prompt is passed to the model in one forward pass.

The prefill measurement includes:
- Model forward pass.
- Selection of the first generated token.
- CUDA synchronization around the measurement.

Prefill throughput is calculated as:

    Prompt tokens / Average prefill latency in seconds

### Decode

The first generated token is obtained from the prefill output.

The remaining 19 tokens are generated incrementally. Each decode
iteration receives one new token and reuses the KV cache.

TPOT is calculated as the mean latency across all measured
incremental decode steps.

Decode throughput is calculated as:

    Total incremental decode steps / Total decode time

Decode measurements include Python dispatch, synchronization,
the model forward pass, and greedy token selection. They are not
pure GPU kernel timings.

### KV cache

The theoretical KV cache memory is calculated using:

    2 × Layers × Sequence length × KV heads
      × Head dimension × Bytes per element

For this model:

    2 × 24 × Sequence length × 2 × 64 × 2

This gives 12 KiB per cached token.

The reported cache values represent the theoretical prompt
KV cache size, not total GPU memory consumption.

## 5. Results

| Prompt tokens | Prefill latency (ms) | Prefill throughput (tok/s) | TPOT (ms) | Decode throughput (tok/s) | KV cache (MiB) |
|---:|---:|---:|---:|---:|---:|
| 16 | 52.630 | 304.01 | 49.632 | 20.15 | 0.188 |
| 64 | 53.803 | 1189.54 | 47.705 | 20.96 | 0.750 |
| 128 | 54.134 | 2364.49 | 48.514 | 20.61 | 1.500 |
| 256 | 54.235 | 4720.21 | 48.342 | 20.69 | 3.000 |

## 6. Observations

### 6.1 Prefill latency

Average prefill latency increased only slightly across the tested
prompt lengths.

This does not imply that prefill computation is independent of
sequence length. For this small model and short prompts, fixed
execution overhead and measurement variability are significant.

### 6.2 Prefill throughput

Prefill throughput increased as prompt length increased.

A larger number of prompt tokens were processed in approximately
the same measured time, amortizing fixed execution overhead.

### 6.3 Decode performance

Decode throughput remained approximately 20–21 tokens per second.

Decode processes one new token per iteration. Each iteration
reuses the KV cache but must still attend to the existing context.

### 6.4 KV cache growth

The theoretical KV cache grows linearly with sequence length.

Doubling the prompt length doubles the theoretical prompt KV cache
requirement.

### 6.5 Measurement variability

Individual prefill measurements varied considerably.

Ten benchmark runs provide a useful baseline, but additional
repetitions and longer prompt lengths are needed for stronger
performance conclusions.

## 7. Limitations

- Only one model and one GPU were tested.
- Prompt lengths are limited to 256 tokens.
- The benchmark uses batch size 1.
- Decode timing includes Python and synchronization overhead.
- KV cache memory is theoretically estimated rather than measured
  directly from cache tensor storage.
- Results may vary with GPU temperature, clock frequency,
  background workloads, and runtime conditions.

## 8. Files

- `prefill_vs_decode.py` – Benchmark implementation.
- `../../results/session-01/prefill_vs_decode_baseline.json`
  – Recorded benchmark results.

## 9. Conclusion

This experiment establishes a baseline comparison of prefill and
incremental decode performance.

The measurements show that prefill throughput improves with
larger prompt sizes in this tested range, while decode throughput
remains relatively stable. The theoretical KV cache grows linearly
with the number of cached tokens.

These results provide a baseline for subsequent GPU performance,
KV cache, and attention optimization experiments.
