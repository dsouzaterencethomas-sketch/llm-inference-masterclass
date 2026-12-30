"""Compare memory-bound FP32 addition with compute-bound FP32 matmul on CUDA."""

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


SEED = 2026
WARMUP_ITERATIONS = 3
MEASURED_ITERATIONS = 10
MEMORY_ELEMENTS = 32_000_000
MATMUL_SIZE = 4096
DEVICE = torch.device("cuda:0")
DTYPE = torch.float32
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "session-01"
    / "compute_vs_memory_baseline.json"
)


def synchronize() -> None:
    """Wait for all queued CUDA work so timing measures completed GPU work."""
    torch.cuda.synchronize(DEVICE)


def measure_operation(operation, warmup_iterations: int, measured_iterations: int):
    """Run warmups, then return synchronized individual latencies in seconds."""
    for _ in range(warmup_iterations):
        synchronize()
        operation()
        synchronize()

    latencies = []
    for _ in range(measured_iterations):
        synchronize()
        start = time.perf_counter()
        operation()
        synchronize()
        latencies.append(time.perf_counter() - start)

    return latencies


def summarize_latencies(latencies):
    average_seconds = statistics.fmean(latencies)
    median_seconds = statistics.median(latencies)
    return {
        "average_latency_ms": average_seconds * 1000,
        "median_latency_ms": median_seconds * 1000,
        "individual_measured_latencies_ms": [
            latency * 1000 for latency in latencies
        ],
    }


def memory_snapshot():
    """Capture peak allocator statistics for the current experiment."""
    synchronize()
    return {
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved() / (1024 ** 2)
        ),
    }


def benchmark_memory_bound():
    """Benchmark torch.add(A, B, out=C) using 32 million FP32 elements."""
    torch.cuda.reset_peak_memory_stats()
    a = torch.randn(MEMORY_ELEMENTS, dtype=DTYPE, device=DEVICE)
    b = torch.randn(MEMORY_ELEMENTS, dtype=DTYPE, device=DEVICE)
    c = torch.empty(MEMORY_ELEMENTS, dtype=DTYPE, device=DEVICE)

    def operation():
        torch.add(a, b, out=c)

    latencies = measure_operation(
        operation,
        WARMUP_ITERATIONS,
        MEASURED_ITERATIONS,
    )
    memory = memory_snapshot()

    # A and B are read and C is written, so each operation moves 3 tensors.
    bytes_per_iteration = 3 * MEMORY_ELEMENTS * DTYPE.itemsize
    average_seconds = statistics.fmean(latencies)
    median_seconds = statistics.median(latencies)
    average_gbps = bytes_per_iteration / average_seconds / 1_000_000_000
    median_gbps = bytes_per_iteration / median_seconds / 1_000_000_000

    result = summarize_latencies(latencies)
    result.update(
        {
            "effective_average_gbps": average_gbps,
            "effective_median_gbps": median_gbps,
            "bytes_per_iteration": bytes_per_iteration,
            "calculation": (
                "3 * 32_000_000 elements * 4 bytes = "
                "384_000_000 bytes per iteration; decimal GB/s = "
                "bytes / seconds / 1_000_000_000"
            ),
            "cuda_memory": memory,
        }
    )

    del c, b, a
    torch.cuda.empty_cache()
    return result


def benchmark_compute_bound():
    """Benchmark FP32 square matrix multiplication with TF32 disabled."""
    torch.cuda.reset_peak_memory_stats()
    a = torch.randn(MATMUL_SIZE, MATMUL_SIZE, dtype=DTYPE, device=DEVICE)
    b = torch.randn(MATMUL_SIZE, MATMUL_SIZE, dtype=DTYPE, device=DEVICE)
    result_tensor = None

    def operation():
        nonlocal result_tensor
        result_tensor = torch.matmul(a, b)

    latencies = measure_operation(
        operation,
        WARMUP_ITERATIONS,
        MEASURED_ITERATIONS,
    )
    memory = memory_snapshot()

    # A square GEMM performs N^3 multiply-add pairs, or 2*N^3 FLOPs.
    approximate_flops = 2 * (MATMUL_SIZE ** 3)
    average_seconds = statistics.fmean(latencies)
    median_seconds = statistics.median(latencies)
    average_tflops = (
        approximate_flops / average_seconds / 1_000_000_000_000
    )
    median_tflops = (
        approximate_flops / median_seconds / 1_000_000_000_000
    )

    result = summarize_latencies(latencies)
    result.update(
        {
            "approximate_flops_per_iteration": approximate_flops,
            "approximate_average_tflops": average_tflops,
            "approximate_median_tflops": median_tflops,
            "calculation": (
                "2 * 4096^3 FLOPs per iteration; decimal TFLOP/s = "
                "FLOPs / seconds / 1_000_000_000_000"
            ),
            "cuda_memory": memory,
        }
    )

    del result_tensor, b, a
    torch.cuda.empty_cache()
    return result


def print_summary(memory_result, compute_result) -> None:
    print("\nGPU Compute vs Memory Baseline")
    print(
        f"{'Workload':<18} {'Avg ms':>12} {'Median ms':>12} "
        f"{'Effective GB/s / TFLOP/s':>24}"
    )
    print("-" * 58)
    print(
        f"{'FP32 add':<18} "
        f"{memory_result['average_latency_ms']:>12.3f} "
        f"{memory_result['median_latency_ms']:>12.3f} "
        f"{memory_result['effective_average_gbps']:>10.2f} GB/s"
    )
    print(
        f"{'FP32 matmul':<18} "
        f"{compute_result['average_latency_ms']:>12.3f} "
        f"{compute_result['median_latency_ms']:>12.3f} "
        f"{compute_result['approximate_average_tflops']:>10.2f} TFLOP/s"
    )
    print(
        "\nEffective add throughput in decimal GB/s uses average latency; "
        "matmul throughput in decimal TFLOP/s uses approximate 2*N^3 FLOPs."
    )
    print(
        "Individual measured latencies (ms):\n"
        f"  FP32 add:   {memory_result['individual_measured_latencies_ms']}\n"
        f"  FP32 matmul: {compute_result['individual_measured_latencies_ms']}"
    )
    print(
        "CUDA peak memory:\n"
        f"  FP32 add:   "
        f"{memory_result['cuda_memory']['peak_allocated_mib']:.2f} MiB allocated, "
        f"{memory_result['cuda_memory']['peak_reserved_mib']:.2f} MiB reserved\n"
        f"  FP32 matmul: "
        f"{compute_result['cuda_memory']['peak_allocated_mib']:.2f} MiB allocated, "
        f"{compute_result['cuda_memory']['peak_reserved_mib']:.2f} MiB reserved"
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")

    torch.cuda.set_device(0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    memory_result = benchmark_memory_bound()
    compute_result = benchmark_compute_bound()

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "gpu_name": torch.cuda.get_device_name(DEVICE),
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "python_version": __import__("sys").version,
            "tensor_dtype": str(DTYPE),
            "tf32_matmul_enabled": (
                torch.backends.cuda.matmul.allow_tf32
            ),
            "tf32_cudnn_enabled": torch.backends.cudnn.allow_tf32,
        },
        "configuration": {
            "random_seed": SEED,
            "warmup_iterations": WARMUP_ITERATIONS,
            "measured_iterations": MEASURED_ITERATIONS,
            "memory_elements": MEMORY_ELEMENTS,
            "matmul_size": MATMUL_SIZE,
            "timing_method": "time.perf_counter()",
            "cuda_synchronization": (
                "torch.cuda.synchronize() before and after each timed operation"
            ),
        },
        "experiments": {
            "memory_bound_fp32_add": memory_result,
            "compute_bound_fp32_matmul": compute_result,
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as output:
        json.dump(results, output, indent=2)
        output.write("\n")

    print_summary(memory_result, compute_result)
    print(f"\nStructured results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
