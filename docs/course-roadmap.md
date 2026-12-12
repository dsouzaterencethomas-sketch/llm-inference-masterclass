# LLM Inference Engineering Masterclass – Course Roadmap

## Week 1 – Understanding LLM Inference Internals
- Transformer architecture and inference execution
- Tokenization and embeddings
- Attention mechanism and self-attention
- Prefill versus Decode
- Autoregressive generation
- GPU compute versus memory-bound operations
- TTFT, TPOT, latency and throughput

## Week 2 – GPU Performance Optimization
- Compute-bound versus memory-bound workloads
- Memory bandwidth and arithmetic intensity
- GPU occupancy, SMs, warps and thread blocks
- Tensor Cores
- FP32, FP16, BF16 and FP8
- CUDA memory management
- Kernel launch overhead
- Operator fusion

## Week 3 – KV Cache and Attention Optimization
- KV Cache fundamentals and memory requirements
- MHA, MQA and GQA
- FlashAttention
- PagedAttention
- KV Cache fragmentation
- Prefix caching

## Week 4 – Quantization and Model Compression
- Quantization fundamentals
- FP16, INT8 and INT4
- Weight-only and activation quantization
- GPTQ and AWQ
- GGUF and llama.cpp
- BitsAndBytes
- Accuracy and performance trade-offs

## Week 5 – High-Performance Inference Engines
- Hugging Face Transformers
- llama.cpp
- vLLM
- Continuous and dynamic batching
- Speculative decoding
- Tensor and pipeline parallelism
- Multi-GPU inference

## Week 6 – Advanced Optimization and Capstone
- Speculative decoding in depth
- CUDA Graphs
- Fused GPU kernels
- Custom attention kernels
- TensorRT-LLM
- Nsight Systems and Nsight Compute
- Inference benchmarking
- Cost per million tokens
- Latency versus throughput optimization

## Final Capstone
Build an Optimized LLM Inference Server with:
- Streaming generation
- KV Cache
- Quantized execution
- Configurable batching
- Concurrent requests
- Performance monitoring
- Benchmarking and reporting
