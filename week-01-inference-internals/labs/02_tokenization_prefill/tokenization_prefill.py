import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-0.5B"
DTYPE = torch.float16

PROMPT = (
    "Explain how a large language model processes a prompt "
    "and generates the next token."
)

RESULTS_DIR = Path(
    "week-01-inference-internals/results/session-01"
)

WARMUP_RUNS = 3
BENCHMARK_RUNS = 20


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected!")

    device = torch.device("cuda:0")

    print("=" * 65)
    print("EXPERIMENT 02: TOKENIZATION AND PREFILL")
    print("=" * 65)

    print("Model:", MODEL_ID)
    print("PyTorch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(device))
    print("Precision:", DTYPE)

    # ---------------------------------------------------------
    # Step 1: Load tokenizer and model
    # ---------------------------------------------------------

    print("\n[1] Loading tokenizer and model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=DTYPE,
        device_map="cuda:0",
        local_files_only=True,
    )

    model.eval()

    # ---------------------------------------------------------
    # Step 2: Tokenization
    # ---------------------------------------------------------

    print("\n[2] TOKENIZATION")

    print("Input prompt:")
    print(PROMPT)

    tokenization_start = time.perf_counter()

    inputs = tokenizer(
        PROMPT,
        return_tensors="pt",
    )

    tokenization_time = time.perf_counter() - tokenization_start

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    batch_size, sequence_length = input_ids.shape

    tokens = tokenizer.convert_ids_to_tokens(
        input_ids[0].tolist()
    )

    print("\nToken IDs:", input_ids.tolist())
    print("Tokens:", tokens)
    print("Batch size:", batch_size)
    print("Sequence length:", sequence_length)
    print(f"Tokenization time: {tokenization_time * 1000:.3f} ms")

    # ---------------------------------------------------------
    # Step 3: Token embeddings
    # ---------------------------------------------------------

    print("\n[3] TOKEN EMBEDDINGS")

    with torch.inference_mode():
        embeddings = model.get_input_embeddings()(input_ids)

    print("Input IDs shape:", tuple(input_ids.shape))
    print("Embedding shape:", tuple(embeddings.shape))
    print("Embedding dtype:", embeddings.dtype)
    print("Embedding device:", embeddings.device)

    # ---------------------------------------------------------
    # Step 4: Prefill forward pass
    # ---------------------------------------------------------

    print("\n[4] PREFILL FORWARD PASS")

    print("Processing the complete prompt in one forward pass...")

    torch.cuda.synchronize()

    baseline_allocated = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    prefill_times = []

    with torch.inference_mode():

        # Warmup runs
        for _ in range(WARMUP_RUNS):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )

        torch.cuda.synchronize()
        del outputs

        # Benchmark runs
        for _ in range(BENCHMARK_RUNS):
            torch.cuda.synchronize()
            start = time.perf_counter()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start
            prefill_times.append(elapsed * 1000)

    # ---------------------------------------------------------
    # Step 5: Inspect model outputs
    # ---------------------------------------------------------

    print("\n[5] MODEL OUTPUTS")

    logits = outputs.logits
    cache = outputs.past_key_values

    print("Logits shape:", tuple(logits.shape))
    print("Logits dtype:", logits.dtype)
    print("Vocabulary size:", logits.shape[-1])
    print("KV cache type:", type(cache).__name__)

    if hasattr(cache, "get_seq_length"):
        print("KV cache sequence length:", cache.get_seq_length())

    # Next-token logits are taken from the final prompt position.
    next_token_logits = logits[:, -1, :]

    print(
        "Next-token logits shape:",
        tuple(next_token_logits.shape),
    )

    # ---------------------------------------------------------
    # Step 6: Prefill performance
    # ---------------------------------------------------------

    print("\n[6] PREFILL PERFORMANCE")

    average_latency = statistics.mean(prefill_times)
    median_latency = statistics.median(prefill_times)
    minimum_latency = min(prefill_times)

    print("Warmup runs:", WARMUP_RUNS)
    print("Benchmark runs:", BENCHMARK_RUNS)
    print(f"Average prefill latency: {average_latency:.3f} ms")
    print(f"Median prefill latency:  {median_latency:.3f} ms")
    print(f"Minimum prefill latency: {minimum_latency:.3f} ms")

    if average_latency > 0:
        print(
            "Prompt processing throughput:",
            f"{sequence_length / (average_latency / 1000):.2f} tokens/sec",
        )

    # ---------------------------------------------------------
    # Step 7: GPU memory
    # ---------------------------------------------------------

    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)

    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    print("\n[7] GPU MEMORY")

    print(
        f"Allocated before prefill: {baseline_allocated / 1024**2:.2f} MiB"
    )
    print(f"Allocated after prefill:  {allocated / 1024**2:.2f} MiB")
    print(f"Reserved after prefill:   {reserved / 1024**2:.2f} MiB")
    print(f"Peak allocated:           {peak_allocated / 1024**2:.2f} MiB")
    print(f"Peak reserved:            {peak_reserved / 1024**2:.2f} MiB")

    # ---------------------------------------------------------
    # Step 8: Save results
    # ---------------------------------------------------------

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment": "02_tokenization_prefill",
        "model": MODEL_ID,
        "dtype": str(DTYPE),
        "gpu": torch.cuda.get_device_name(device),
        "prompt": PROMPT,
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "tokenization_time_ms": round(tokenization_time * 1000, 3),
        "embedding_shape": list(embeddings.shape),
        "logits_shape": list(logits.shape),
        "vocabulary_size": logits.shape[-1],
        "warmup_runs": WARMUP_RUNS,
        "benchmark_runs": BENCHMARK_RUNS,
        "average_prefill_latency_ms": round(average_latency, 3),
        "median_prefill_latency_ms": round(median_latency, 3),
        "minimum_prefill_latency_ms": round(minimum_latency, 3),
        "prompt_processing_tokens_per_second": round(
            sequence_length / (average_latency / 1000), 2
        ),
        "gpu_allocated_after_prefill_mib": round(
            allocated / 1024**2, 2
        ),
        "gpu_reserved_after_prefill_mib": round(
            reserved / 1024**2, 2
        ),
        "gpu_peak_allocated_mib": round(
            peak_allocated / 1024**2, 2
        ),
        "gpu_peak_reserved_mib": round(
            peak_reserved / 1024**2, 2
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / "tokenization_prefill_baseline.json"

    output_file.write_text(json.dumps(results, indent=4))

    print("\nResults saved to:", output_file)
    print("\nExperiment completed successfully!")


if __name__ == "__main__":
    main()
