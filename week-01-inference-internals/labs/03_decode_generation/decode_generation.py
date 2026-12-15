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


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected!")

    device = torch.device("cuda:0")

    print("=" * 65)
    print("EXPERIMENT 03: DECODE AND AUTOREGRESSIVE GENERATION")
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

    print("\n[2] Preparing prompt...")

    inputs = tokenizer(
        PROMPT,
        return_tensors="pt",
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    prompt_length = input_ids.shape[1]

    print("Prompt:", PROMPT)
    print("Prompt token count:", prompt_length)

    # ---------------------------------------------------------
    # Step 3: Warmup generation
    # ---------------------------------------------------------

    print("\n[3] WARMUP")

    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

    torch.cuda.synchronize()

    print("Warmup runs completed:", WARMUP_RUNS)

    # ---------------------------------------------------------
    # Step 4: Benchmark complete generation
    # ---------------------------------------------------------

    print("\n[4] GENERATION BENCHMARK")

    generation_times = []
    generated_token_counts = []

    for run in range(BENCHMARK_RUNS):

        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        new_tokens = generated_ids.shape[1] - prompt_length

        generation_times.append(elapsed * 1000)
        generated_token_counts.append(new_tokens)

        print(
            f"Run {run + 1:02d}: "
            f"{elapsed * 1000:.3f} ms, "
            f"{new_tokens} new tokens"
        )

    # ---------------------------------------------------------
    # Step 5: Inspect generated output
    # ---------------------------------------------------------

    print("\n[5] GENERATED OUTPUT")

    generated_text = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True,
    )

    print(generated_text)

    actual_new_tokens = generated_token_counts[-1]

    # ---------------------------------------------------------
    # Step 6: Calculate generation performance
    # ---------------------------------------------------------

    average_generation_time = statistics.mean(generation_times)
    median_generation_time = statistics.median(generation_times)

    average_generated_tokens = statistics.mean(
        generated_token_counts
    )

    generation_throughput = (
        average_generated_tokens /
        (average_generation_time / 1000)
    )

    print("\n[6] GENERATION PERFORMANCE")

    print("Warmup runs:", WARMUP_RUNS)
    print("Benchmark runs:", BENCHMARK_RUNS)

    print(
        f"Average generation latency: "
        f"{average_generation_time:.3f} ms"
    )

    print(
        f"Median generation latency: "
        f"{median_generation_time:.3f} ms"
    )

    print("Average generated tokens:", average_generated_tokens)

    print(
        f"Generation throughput: "
        f"{generation_throughput:.2f} tokens/sec"
    )

    print(
        f"Average time per generated token: "
        f"{average_generation_time / average_generated_tokens:.3f} ms"
    )

    # ---------------------------------------------------------
    # Step 7: Manually inspect KV cache growth
    # ---------------------------------------------------------

    print("\n[7] KV CACHE GROWTH")

    with torch.inference_mode():

        # Initial prefill
        prefill_outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )

        cache = prefill_outputs.cache

        print(
            "Cache after prefill:",
            cache.get_seq_length(),
        )

        # Select the first generated token
        first_next_token = prefill_outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        print(
            "First generated token ID:",
            first_next_token.item(),
        )

        # Feed only the new token into the model.
        decode_outputs = model(
            input_ids=first_next_token,
            cache=cache,
            attention_mask=torch.ones(
                (1, prompt_length + 1),
                dtype=attention_mask.dtype,
                device=device,
            ),
            use_cache=True,
        )

        updated_cache = decode_outputs.cache

        print(
            "Input shape during decode:",
            tuple(first_next_token.shape),
        )

        print(
            "Cache after first decode:",
            updated_cache.get_seq_length(),
        )

        print(
            "Decode logits shape:",
            tuple(decode_outputs.logits.shape),
        )

    # ---------------------------------------------------------
    # Step 8: GPU memory
    # ---------------------------------------------------------

    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)

    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    print("\n[8] GPU MEMORY")

    print(f"Allocated: {allocated / 1024**2:.2f} MiB")
    print(f"Reserved: {reserved / 1024**2:.2f} MiB")
    print(f"Peak allocated: {peak_allocated / 1024**2:.2f} MiB")
    print(f"Peak reserved: {peak_reserved / 1024**2:.2f} MiB")

    # ---------------------------------------------------------
    # Step 9: Save results
    # ---------------------------------------------------------

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment": "03_decode_generation",
        "model": MODEL_ID,
        "dtype": str(DTYPE),
        "gpu": torch.cuda.get_device_name(device),
        "prompt": PROMPT,
        "prompt_tokens": prompt_length,
        "max_new_tokens": MAX_NEW_TOKENS,
        "warmup_runs": WARMUP_RUNS,
        "benchmark_runs": BENCHMARK_RUNS,
        "average_generation_latency_ms": round(
            average_generation_time, 3
        ),
        "median_generation_latency_ms": round(
            median_generation_time, 3
        ),
        "average_generated_tokens": round(
            average_generated_tokens, 2
        ),
        "generation_tokens_per_second": round(
            generation_throughput, 2
        ),
        "average_time_per_generated_token_ms": round(
            average_generation_time / average_generated_tokens, 3
        ),
        "actual_generated_tokens_last_run": actual_new_tokens,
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

    output_file = RESULTS_DIR / "decode_generation_baseline.json"

    output_file.write_text(
        json.dumps(results, indent=4)
    )

    print("\nResults saved to:", output_file)
    print("\nExperiment completed successfully!")


if __name__ == "__main__":
    main()
