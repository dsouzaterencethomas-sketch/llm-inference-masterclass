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

MAX_NEW_TOKENS = 20
WARMUP_RUNS = 3
BENCHMARK_RUNS = 10

RESULTS_DIR = Path(
    "week-01-inference-internals/results/session-01"
)


def run_autoregressive_inference(
    model,
    input_ids,
    attention_mask,
    device,
):
    """Measure prefill/first-token latency and incremental decode latency."""

    prompt_length = input_ids.shape[1]
    decode_step_latencies_ms = []
    generated_tokens = []

    with torch.inference_mode():

        # -----------------------------------------------------
        # Prefill + first token: TTFT
        # -----------------------------------------------------

        torch.cuda.synchronize(device)
        total_start = time.perf_counter()
        ttft_start = time.perf_counter()

        prefill_outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )

        cache = prefill_outputs.cache

        # Greedy selection of the first output token.
        current_token = prefill_outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        torch.cuda.synchronize(device)

        ttft_ms = (time.perf_counter() - ttft_start) * 1000

        generated_tokens.append(current_token)

        # -----------------------------------------------------
        # Incremental decode: remaining output tokens
        # -----------------------------------------------------

        for step in range(1, MAX_NEW_TOKENS):

            # The attention mask must cover the cached tokens
            # plus the new token being processed.
            current_attention_mask = torch.ones(
                (1, prompt_length + step),
                dtype=attention_mask.dtype,
                device=device,
            )

            torch.cuda.synchronize(device)
            step_start = time.perf_counter()

            decode_outputs = model(
                input_ids=current_token,
                cache=cache,
                attention_mask=current_attention_mask,
                use_cache=True,
            )

            # Keep the updated cache for the next decode step.
            cache = decode_outputs.cache

            # Select the next token.
            current_token = decode_outputs.logits[:, -1, :].argmax(
                dim=-1,
                keepdim=True,
            )

            torch.cuda.synchronize(device)

            step_latency_ms = (
                time.perf_counter() - step_start
            ) * 1000

            decode_step_latencies_ms.append(step_latency_ms)
            generated_tokens.append(current_token)

        torch.cuda.synchronize(device)
        total_latency_ms = (
            time.perf_counter() - total_start
        ) * 1000

    generated_ids = torch.cat(generated_tokens, dim=1)

    return {
        "ttft_ms": ttft_ms,
        "decode_step_latencies_ms": decode_step_latencies_ms,
        "total_inference_latency_ms": total_latency_ms,
        "generated_ids": generated_ids,
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected!")

    device = torch.device("cuda:0")

    print("=" * 65)
    print("EXPERIMENT 04: TTFT, TPOT AND DECODE PERFORMANCE")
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
    # Step 2: Tokenize prompt
    # ---------------------------------------------------------

    print("\n[2] Tokenizing prompt...")

    tokenization_start = time.perf_counter()

    inputs = tokenizer(
        PROMPT,
        return_tensors="pt",
    )

    tokenization_latency_ms = (
        time.perf_counter() - tokenization_start
    ) * 1000

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    prompt_length = input_ids.shape[1]
    decode_steps = MAX_NEW_TOKENS - 1

    print("Prompt:", PROMPT)
    print("Prompt tokens:", prompt_length)
    print(f"Tokenization latency: {tokenization_latency_ms:.3f} ms")
    print("Output tokens per run:", MAX_NEW_TOKENS)
    print("Incremental decode steps per run:", decode_steps)

    # ---------------------------------------------------------
    # Step 3: Warmup
    # ---------------------------------------------------------

    print("\n[3] WARMUP")

    for run in range(WARMUP_RUNS):
        _ = run_autoregressive_inference(
            model,
            input_ids,
            attention_mask,
            device,
        )

    torch.cuda.synchronize(device)

    print("Warmup runs completed:", WARMUP_RUNS)

    # ---------------------------------------------------------
    # Step 4: Benchmark
    # ---------------------------------------------------------

    print("\n[4] TTFT AND DECODE BENCHMARK")

    torch.cuda.reset_peak_memory_stats(device)

    benchmark_results = []

    for run in range(BENCHMARK_RUNS):

        result = run_autoregressive_inference(
            model,
            input_ids,
            attention_mask,
            device,
        )

        benchmark_results.append(result)

        average_step_latency = statistics.mean(
            result["decode_step_latencies_ms"]
        )

        print(
            f"Run {run + 1:02d}: "
            f"TTFT={result['ttft_ms']:.3f} ms, "
            f"TPOT={average_step_latency:.3f} ms, "
            f"Total={result['total_inference_latency_ms']:.3f} ms"
        )

    # ---------------------------------------------------------
    # Step 5: Calculate metrics
    # ---------------------------------------------------------

    print("\n[5] PERFORMANCE METRICS")

    ttft_values = [
        result["ttft_ms"]
        for result in benchmark_results
    ]

    total_latency_values = [
        result["total_inference_latency_ms"]
        for result in benchmark_results
    ]

    all_decode_latencies = [
        latency
        for result in benchmark_results
        for latency in result["decode_step_latencies_ms"]
    ]

    average_ttft = statistics.mean(ttft_values)
    median_ttft = statistics.median(ttft_values)

    average_tpot = statistics.mean(all_decode_latencies)
    median_tpot = statistics.median(all_decode_latencies)

    decode_throughput = 1000 / average_tpot

    average_total_latency = statistics.mean(
        total_latency_values
    )

    # Average latency at each decode position across all runs.
    average_latency_by_position = []

    for position in range(decode_steps):
        position_latencies = [
            result["decode_step_latencies_ms"][position]
            for result in benchmark_results
        ]

        average_latency_by_position.append(
            round(statistics.mean(position_latencies), 3)
        )

    print(f"Average TTFT: {average_ttft:.3f} ms")
    print(f"Median TTFT: {median_ttft:.3f} ms")
    print(f"Average TPOT: {average_tpot:.3f} ms")
    print(f"Median TPOT: {median_tpot:.3f} ms")
    print(f"Decode throughput: {decode_throughput:.2f} tokens/sec")
    print(
        f"Average total inference latency: "
        f"{average_total_latency:.3f} ms"
    )

    # ---------------------------------------------------------
    # Step 6: Inspect generated output
    # ---------------------------------------------------------

    print("\n[6] GENERATED OUTPUT")

    generated_ids = benchmark_results[-1]["generated_ids"]

    generated_text = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True,
    )

    print(generated_text)

    # ---------------------------------------------------------
    # Step 7: GPU memory
    # ---------------------------------------------------------

    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)

    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    print("\n[7] GPU MEMORY")

    print(f"Allocated: {allocated / 1024**2:.2f} MiB")
    print(f"Reserved: {reserved / 1024**2:.2f} MiB")
    print(f"Peak allocated: {peak_allocated / 1024**2:.2f} MiB")
    print(f"Peak reserved: {peak_reserved / 1024**2:.2f} MiB")

    # ---------------------------------------------------------
    # Step 8: Save results
    # ---------------------------------------------------------

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment": "04_ttft_tpot",
        "model": MODEL_ID,
        "dtype": str(DTYPE),
        "gpu": torch.cuda.get_device_name(device),
        "prompt": PROMPT,
        "prompt_tokens": prompt_length,
        "max_new_tokens": MAX_NEW_TOKENS,
        "incremental_decode_steps_per_run": decode_steps,
        "warmup_runs": WARMUP_RUNS,
        "benchmark_runs": BENCHMARK_RUNS,
        "tokenization_latency_ms": round(
            tokenization_latency_ms, 3
        ),
        "average_ttft_ms": round(average_ttft, 3),
        "median_ttft_ms": round(median_ttft, 3),
        "average_tpot_ms": round(average_tpot, 3),
        "median_tpot_ms": round(median_tpot, 3),
        "decode_tokens_per_second": round(
            decode_throughput, 2
        ),
        "average_total_inference_latency_ms": round(
            average_total_latency, 3
        ),
        "average_decode_latency_by_position_ms": (
            average_latency_by_position
        ),
        "ttft_definition": (
            "Prefill forward pass plus greedy first-token selection; "
            "tokenization and model loading excluded."
        ),
        "tpot_definition": (
            "Mean incremental decode-step latency, including greedy "
            "next-token selection, across all measured decode steps."
        ),
        "decode_throughput_definition": (
            "Incremental decode steps divided by their total measured "
            "latency; excludes prefill and first output token."
        ),
        "gpu_allocated_mib": round(allocated / 1024**2, 2),
        "gpu_reserved_mib": round(reserved / 1024**2, 2),
        "gpu_peak_allocated_mib": round(
            peak_allocated / 1024**2, 2
        ),
        "gpu_peak_reserved_mib": round(
            peak_reserved / 1024**2, 2
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / "ttft_tpot_baseline.json"

    output_file.write_text(
        json.dumps(results, indent=4)
    )

    print("\nResults saved to:", output_file)
    print("\nExperiment completed successfully!")


if __name__ == "__main__":
    main()
