import json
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

PROMPT_LENGTH = 128
DECODE_PROFILE_STEPS = 5
WARMUP_RUNS = 3

TRACE_DIR = Path("/tmp/llm-inference-profiler-traces")
RESULTS_PATH = Path(
    "week-01-inference-internals/results/session-01/"
    "gpu_profiling_baseline.json"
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


def build_prompt_tokens(tokenizer):
    token_ids = tokenizer(
        BASE_TEXT * 20,
        return_tensors="pt",
        add_special_tokens=True,
    ).input_ids

    assert token_ids.shape[1] >= PROMPT_LENGTH

    return token_ids[:, :PROMPT_LENGTH].to(DEVICE)


def prepare_decode_cache(model, input_ids):
    attention_mask = torch.ones_like(input_ids)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
    )

    first_token = outputs.logits[:, -1, :].argmax(
        dim=-1,
        keepdim=True,
    )

    return outputs.cache, first_token


def memory_snapshot():
    synchronize()

    return {
        "allocated_mib": (
            torch.cuda.memory_allocated(DEVICE) / (1024 ** 2)
        ),
        "reserved_mib": (
            torch.cuda.memory_reserved(DEVICE) / (1024 ** 2)
        ),
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved(DEVICE) / (1024 ** 2)
        ),
    }


def profiler_table(profiler, sort_by):
    return profiler.key_averages().table(
        sort_by=sort_by,
        row_limit=20,
    )


# ---------------------------------------------------------
# Profiling phases
# ---------------------------------------------------------

@torch.inference_mode()
def profile_prefill(model, input_ids):

    print("\nProfiling PREFILL...")

    attention_mask = torch.ones_like(input_ids)

    # Warmup outside the profiler.
    for _ in range(WARMUP_RUNS):
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )

    synchronize()
    torch.cuda.reset_peak_memory_stats(DEVICE)

    memory_before = memory_snapshot()

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profiler:

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )

        first_token = outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

    synchronize()

    TRACE_DIR.mkdir(parents=True, exist_ok=True)

    trace_path = TRACE_DIR / "prefill_trace.json"
    profiler.export_chrome_trace(str(trace_path))

    memory_after = memory_snapshot()

    cpu_table = profiler_table(
        profiler,
        "self_cpu_time_total",
    )

    cuda_table = profiler_table(
        profiler,
        "self_cuda_time_total",
    )

    (TRACE_DIR / "prefill_cpu_operators.txt").write_text(cpu_table)
    (TRACE_DIR / "prefill_cuda_operators.txt").write_text(cuda_table)

    print("\nTop CPU operators:")
    print(cpu_table)

    print("\nTop CUDA operators:")
    print(cuda_table)

    print("\nPrefill memory:")
    print(json.dumps({
        "before": memory_before,
        "after": memory_after,
    }, indent=2))

    return {
        "trace": str(trace_path),
        "prompt_tokens": input_ids.shape[1],
        "memory_before": memory_before,
        "memory_after": memory_after,
        "cpu_operator_table": str(
            TRACE_DIR / "prefill_cpu_operators.txt"
        ),
        "cuda_operator_table": str(
            TRACE_DIR / "prefill_cuda_operators.txt"
        ),
    }


@torch.inference_mode()
def profile_decode(model, input_ids):

    print("\nProfiling DECODE...")

    # Warmup with fresh caches.
    for _ in range(WARMUP_RUNS):
        cache, current_token = prepare_decode_cache(
            model,
            input_ids,
        )

        for step in range(1, 3):
            attention_mask = torch.ones(
                (1, PROMPT_LENGTH + step),
                dtype=torch.long,
                device=DEVICE,
            )

            outputs = model(
                input_ids=current_token,
                cache=cache,
                attention_mask=attention_mask,
                use_cache=True,
            )

            cache = outputs.cache
            current_token = outputs.logits[:, -1, :].argmax(
                dim=-1,
                keepdim=True,
            )

    # Prepare a fresh cache outside the profiling window.
    cache, current_token = prepare_decode_cache(
        model,
        input_ids,
    )

    synchronize()
    torch.cuda.reset_peak_memory_stats(DEVICE)

    memory_before = memory_snapshot()

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profiler:

        for step in range(1, DECODE_PROFILE_STEPS + 1):

            attention_mask = torch.ones(
                (1, PROMPT_LENGTH + step),
                dtype=torch.long,
                device=DEVICE,
            )

            outputs = model(
                input_ids=current_token,
                cache=cache,
                attention_mask=attention_mask,
                use_cache=True,
            )

            cache = outputs.cache

            current_token = outputs.logits[:, -1, :].argmax(
                dim=-1,
                keepdim=True,
            )

    synchronize()

    TRACE_DIR.mkdir(parents=True, exist_ok=True)

    trace_path = TRACE_DIR / "decode_trace.json"
    profiler.export_chrome_trace(str(trace_path))

    memory_after = memory_snapshot()

    cpu_table = profiler_table(
        profiler,
        "self_cpu_time_total",
    )

    cuda_table = profiler_table(
        profiler,
        "self_cuda_time_total",
    )

    (TRACE_DIR / "decode_cpu_operators.txt").write_text(cpu_table)
    (TRACE_DIR / "decode_cuda_operators.txt").write_text(cuda_table)

    print("\nTop CPU operators:")
    print(cpu_table)

    print("\nTop CUDA operators:")
    print(cuda_table)

    print("\nDecode memory:")
    print(json.dumps({
        "before": memory_before,
        "after": memory_after,
    }, indent=2))

    return {
        "trace": str(trace_path),
        "decode_steps": DECODE_PROFILE_STEPS,
        "memory_before": memory_before,
        "memory_after": memory_after,
        "cpu_operator_table": str(
            TRACE_DIR / "decode_cpu_operators.txt"
        ),
        "cuda_operator_table": str(
            TRACE_DIR / "decode_cuda_operators.txt"
        ),
    }


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("EXPERIMENT 06: GPU PERFORMANCE PROFILING")
    print("=" * 65)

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

    input_ids = build_prompt_tokens(tokenizer)

    print(f"\nModel: {MODEL_NAME}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Precision: {DTYPE}")
    print(f"Prompt length: {PROMPT_LENGTH}")
    print(f"Decode profiling steps: {DECODE_PROFILE_STEPS}")

    results = {
        "experiment": "06_gpu_profiling",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "dtype": str(DTYPE),
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "prompt_tokens": PROMPT_LENGTH,
        "decode_profile_steps": DECODE_PROFILE_STEPS,
        "warmup_runs": WARMUP_RUNS,
        "profiling_configuration": {
            "activities": ["CPU", "CUDA"],
            "record_shapes": True,
            "profile_memory": True,
            "with_stack": False,
        },
        "results": {},
        "trace_directory": str(TRACE_DIR),
    }

    results["results"]["prefill"] = profile_prefill(
        model,
        input_ids,
    )

    results["results"]["decode"] = profile_decode(
        model,
        input_ids,
    )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    RESULTS_PATH.write_text(
        json.dumps(results, indent=4)
    )

    print("\n" + "=" * 65)
    print("PROFILING COMPLETED")
    print("=" * 65)

    print("Results:", RESULTS_PATH)
    print("Chrome traces:", TRACE_DIR)

    print("\nOpen the Chrome traces at:")
    print("https://ui.perfetto.dev/")


if __name__ == "__main__":
    main()
