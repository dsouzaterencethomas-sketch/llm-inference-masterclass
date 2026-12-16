
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DTYPE = torch.float16
DEVICE = "cuda:0"

PROMPT_LENGTHS = [16, 64, 128, 256]
MAX_NEW_TOKENS = 20

WARMUP_RUNS = 3
BENCHMARK_RUNS = 10

RESULTS_PATH = Path(
    "week-01-inference-internals/results/session-01/"
    "prefill_vs_decode_baseline.json"
)

BASE_TEXT = """
Large language models process input text through a sequence
of transformer layers. Each layer contains attention and
feed forward operations. During inference, the model first
processes the input prompt and then generates new tokens
one at a time. The key value cache stores previous attention
keys and values so that they do not need to be recomputed
during every decoding step.
"""


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def synchronize():
    torch.cuda.synchronize(DEVICE)


def summarize(values):
    return {
        "average": statistics.mean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def theoretical_kv_cache_bytes(sequence_length, config, dtype):
    bytes_per_element = torch.tensor([], dtype=dtype).element_size()

    return (
        2
        * config.num_hidden_layers
        * sequence_length
        * config.num_key_value_heads
        * (config.hidden_size // config.num_attention_heads)
        * bytes_per_element
    )


# ---------------------------------------------------------
# Prompt preparation
# ---------------------------------------------------------

def build_prompt_tokens(tokenizer, required_length):
    # Use the same token sequence prefix for every prompt size.
    text = BASE_TEXT * 20

    token_ids = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
    ).input_ids

    assert token_ids.shape[1] >= required_length

    return token_ids[:, :required_length].to(DEVICE)


# ---------------------------------------------------------
# One prefill + decode run
# ---------------------------------------------------------

@torch.inference_mode()
def run_inference(model, input_ids):
    prompt_length = input_ids.shape[1]

    attention_mask = torch.ones_like(input_ids)

    # -------------------------
    # Prefill
    # -------------------------

    synchronize()
    start = time.perf_counter()

    prefill_outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
    )

    first_token = prefill_outputs.logits[:, -1, :].argmax(
        dim=-1,
        keepdim=True,
    )

    synchronize()
    prefill_latency_ms = (time.perf_counter() - start) * 1000

    cache = prefill_outputs.cache
    current_token = first_token

    # -------------------------
    # Incremental decode
    # -------------------------

    decode_latencies_ms = []

    # The first generated token came from prefill.
    # Each iteration generates one additional token.
    for step in range(1, MAX_NEW_TOKENS):

        current_attention_mask = torch.ones(
            (1, prompt_length + step),
            dtype=attention_mask.dtype,
            device=DEVICE,
        )

        synchronize()
        start = time.perf_counter()

        decode_outputs = model(
            input_ids=current_token,
            cache=cache,
            attention_mask=current_attention_mask,
            use_cache=True,
        )

        next_token = decode_outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        synchronize()

        latency_ms = (time.perf_counter() - start) * 1000
        decode_latencies_ms.append(latency_ms)

        cache = decode_outputs.cache
        current_token = next_token

    return {
        "prefill_latency_ms": prefill_latency_ms,
        "decode_latencies_ms": decode_latencies_ms,
        "generated_tokens": MAX_NEW_TOKENS,
    }


# ---------------------------------------------------------
# Benchmark one prompt length
# ---------------------------------------------------------

def benchmark_prompt_length(model, tokenizer, config, prompt_length):

    print(f"\nBenchmarking prompt length: {prompt_length}")

    input_ids = build_prompt_tokens(tokenizer, prompt_length)

    # Warmup
    for _ in range(WARMUP_RUNS):
        run_inference(model, input_ids)

    # Benchmark
    prefill_latencies = []
    decode_runs = []

    for run in range(BENCHMARK_RUNS):
        result = run_inference(model, input_ids)

        prefill_latencies.append(result["prefill_latency_ms"])
        decode_runs.append(result["decode_latencies_ms"])

        print(
            f"  Run {run + 1:02d}/{BENCHMARK_RUNS}: "
            f"prefill={result['prefill_latency_ms']:.3f} ms"
        )

    # Aggregate decode latency by token position.
    decode_positions = list(zip(*decode_runs))

    average_decode_by_position = [
        statistics.mean(position_latencies)
        for position_latencies in decode_positions
    ]

    all_decode_latencies = [
        latency
        for run in decode_runs
        for latency in run
    ]

    average_prefill_ms = statistics.mean(prefill_latencies)
    average_tpot_ms = statistics.mean(all_decode_latencies)

    total_decode_time_seconds = sum(all_decode_latencies) / 1000

    theoretical_cache_bytes = theoretical_kv_cache_bytes(
        prompt_length,
        config,
        DTYPE,
    )

    return {
        "prompt_tokens": prompt_length,
        "generated_tokens": MAX_NEW_TOKENS,
        "decode_steps": MAX_NEW_TOKENS - 1,

        "prefill_latency_ms": summarize(prefill_latencies),

        "prefill_throughput_tokens_per_second": (
            prompt_length / (average_prefill_ms / 1000)
        ),

        "decode_tpot_ms": summarize(all_decode_latencies),

        "decode_throughput_tokens_per_second": (
            len(all_decode_latencies) / total_decode_time_seconds
        ),

        "average_decode_latency_by_position_ms": (
            average_decode_by_position
        ),

        "theoretical_kv_cache": {
            "bytes": theoretical_cache_bytes,
            "kib": theoretical_cache_bytes / 1024,
            "mib": theoretical_cache_bytes / (1024 ** 2),
        },
    }


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    print("=" * 60)
    print("EXPERIMENT 05: PREFILL VS DECODE PERFORMANCE")
    print("=" * 60)

    print("Loading model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=DTYPE,
        device_map=DEVICE,
        local_files_only=True,
    )

    model.eval()
    config = model.config

    print(f"Model: {MODEL_NAME}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Precision: {DTYPE}")
    print(f"Layers: {config.num_hidden_layers}")
    print(f"KV heads: {config.num_key_value_heads}")
    print(f"Head dimension: {(config.hidden_size // config.num_attention_heads)}")

    results = {}

    for prompt_length in PROMPT_LENGTHS:
        results[str(prompt_length)] = benchmark_prompt_length(
            model,
            tokenizer,
            config,
            prompt_length,
        )

    output = {
        "experiment": "05_prefill_vs_decode",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "dtype": str(DTYPE),
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "warmup_runs": WARMUP_RUNS,
        "benchmark_runs": BENCHMARK_RUNS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_lengths": PROMPT_LENGTHS,
        "model_configuration": {
            "hidden_size": config.hidden_size,
            "layers": config.num_hidden_layers,
            "attention_heads": config.num_attention_heads,
            "kv_heads": config.num_key_value_heads,
            "head_dimension": (config.hidden_size // config.num_attention_heads),
        },
        "results": results,
        "measurement_notes": [
            "Tokenization and model loading are excluded from timings.",
            "Prefill latency includes the first-token selection.",
            "Decode latency measures each incremental forward pass "
            "and greedy token selection.",
            "CUDA synchronization is used around measured operations.",
            "Decode measurements include Python dispatch and "
            "synchronization overhead.",
            "KV cache sizes are theoretical estimates.",
        ],
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_PATH.open("w") as file:
        json.dump(output, file, indent=4)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    for length, result in results.items():
        print(f"\nPrompt length: {length}")
        print(
            "Prefill latency: "
            f"{result['prefill_latency_ms']['average']:.3f} ms"
        )
        print(
            "Prefill throughput: "
            f"{result['prefill_throughput_tokens_per_second']:.2f} "
            "tokens/sec"
        )
        print(
            "Average TPOT: "
            f"{result['decode_tpot_ms']['average']:.3f} ms"
        )
        print(
            "Decode throughput: "
            f"{result['decode_throughput_tokens_per_second']:.2f} "
            "tokens/sec"
        )
        print(
            "Theoretical KV cache: "
            f"{result['theoretical_kv_cache']['mib']:.3f} MiB"
        )

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

