import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-0.5B"
DTYPE = torch.float16

RESULTS_DIR = Path(
    "week-01-inference-internals/results/session-01"
)

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected!")

    device = torch.device("cuda:0")

    print("=" * 60)
    print("EXPERIMENT 01: MODEL LOADING")
    print("=" * 60)

    print("Model:", MODEL_ID)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(device))

    # Step 1: Download or locate cached model files.
    print("\n[1] Downloading / locating model files...")

    start = time.perf_counter()

    model_path = snapshot_download(
        repo_id=MODEL_ID
    )

    download_time = time.perf_counter() - start

    print("Model files:", model_path)
    print("Download / cache resolution time:",
          f"{download_time:.2f} seconds")

    # Step 2: Capture GPU baseline.
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    baseline_allocated = torch.cuda.memory_allocated(device)
    baseline_reserved = torch.cuda.memory_reserved(device)

    torch.cuda.reset_peak_memory_stats(device)

    print("\n[2] GPU memory before model loading")
    print(f"Allocated: {baseline_allocated / 1024**2:.2f} MiB")
    print(f"Reserved:  {baseline_reserved / 1024**2:.2f} MiB")

    # Step 3: Load model directly onto GPU.
    print("\n[3] Loading model onto GPU...")

    torch.cuda.synchronize()
    start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=DTYPE,
        device_map="cuda:0",
        local_files_only=True,
    )

    torch.cuda.synchronize()
    load_time = time.perf_counter() - start

    model.eval()

    # Step 4: Measure model parameters.
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )

    # Step 5: Capture GPU memory.
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)

    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    print("\n[4] MODEL INFORMATION")
    print("Model parameters:", f"{total_parameters:,}")
    print("Parameter memory:", f"{parameter_bytes / 1024**2:.2f} MiB")
    print("Parameter dtype:", next(model.parameters()).dtype)

    print("\n[5] GPU MEMORY")
    print(f"Allocated:      {allocated / 1024**2:.2f} MiB")
    print(f"Reserved:       {reserved / 1024**2:.2f} MiB")
    print(f"Peak allocated: {peak_allocated / 1024**2:.2f} MiB")
    print(f"Peak reserved:  {peak_reserved / 1024**2:.2f} MiB")

    print("\n[6] TIMING")
    print(f"Download/cache resolution: {download_time:.2f} seconds")
    print(f"Model loading:             {load_time:.2f} seconds")

    # Step 6: Save experiment results.
    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_ID,
        "dtype": str(DTYPE),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "parameters": total_parameters,
        "parameter_memory_mib": round(parameter_bytes / 1024**2, 2),
        "download_cache_resolution_seconds": round(download_time, 3),
        "model_loading_seconds": round(load_time, 3),
        "gpu_baseline_allocated_mib": round(
            baseline_allocated / 1024**2, 2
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

    output_file = RESULTS_DIR / "model_loading_baseline.json"

    output_file.write_text(
        json.dumps(results, indent=4)
    )

    print("\nResults saved to:", output_file)
    print("\nExperiment completed successfully!")


if __name__ == "__main__":
    main()
