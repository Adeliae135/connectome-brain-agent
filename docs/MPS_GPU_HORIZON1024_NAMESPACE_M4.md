# M4 Pro virtual: 1,024-step competitive training

Doubling the Metal chunk from 256 to 512 raised throughput from **2,186.05 to 2,926.99 steps/s** on one virtual M4 Pro. This is a full-learning benchmark, not fixed-weight inference.

| Chunk size | Chunks in 1,024 steps | Median elapsed | Throughput |
|---:|---:|---:|---:|
| 256 | 4 | 468.43 ms | 2,186.05 steps/s |
| 512 | 2 | 349.85 ms | 2,926.99 steps/s |

Both arms used the same unchanged kernel, 65,536 neurons and 1,048,576 directed edges; timing included streamed GPU input generation. The ratio of median throughput improved **33.89%**; the median paired gain was **35.12%**, with 512 faster in all five alternating pairs. Each arm matched all 67,108,864 spike positions and passed independent analog tolerances and checkpoint restoration. Both final native checkpoints agreed exactly, including sign bits. All 839,325 changed edges were non-inhibitory.

The actual allocated guest reported Apple M4 Pro (Virtual), 6 vCPUs and 14 GB RAM. Metal returned `Apple Paravirtual device`; PyTorch 2.16.0 reported MPS available. No CPU fallback or fast math was enabled. The memory admission threshold was unchanged. GPU memory figures in the raw report were sampled at workload boundaries, not continuous peaks.

The 512-step arm matches the nominal size, horizon, chunk size and competitive input recipe of [the CUDA long-horizon comparison](CUDA_BUDGET_IDENTITY_LONG.md). That comparison prebuilds its input and changes the budget-update implementation rather than chunk size. The two timing numbers do **not** isolate a hardware-only speed difference or show biological fidelity.

[Unmodified benchmark source](https://github.com/Adeliae135/connectome-brain-agent/blob/82ece5473929d02eee1e6ec0b980a4bca775741b/evaluation/native_metal_gpu_horizon1024.py) · [Raw report](../evaluation/results/native_metal_gpu_horizon1024_namespace_m4.json) · [Source, hardware and cleanup manifest](../evaluation/results/native_metal_gpu_horizon1024_namespace_m4.manifest.json)

To reproduce on separately verified, free MPS hardware with sufficient measured memory, check out the pinned commit and use the existing [workflow tests and output gates](https://github.com/Adeliae135/connectome-brain-agent/blob/82ece5473929d02eee1e6ec0b980a4bca775741b/.github/workflows/native-metal-gpu-horizon1024.yml). No new run is needed to verify the archived report: the accompanying CPU-only evidence tests check integrity and arithmetic without allocating hardware.
