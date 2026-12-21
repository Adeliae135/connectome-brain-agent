# Repeated Sensory Projection Benchmark Results — 2026-12-21

## Run provenance

- Workflow: [GitHub Actions run 50814711375](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/50814711375)
- Main commit: `7959dd9ec01f9e5e11dba52531c30ea2aa953534`
- Workflow result: Linux CPU and Apple Silicon jobs completed successfully.
- Workload: 4 projection shapes × 4 anatomical connectivity densities × 4 input activity levels = 64 cases per device.
- Shapes: 128×256, 256×256, 512×512, 1024×1024.
- Connectivity densities: 10%, 25%, 50%, 100%.
- Input activity: 1%, 5%, 20%, 100%.
- Repetitions: 5 fresh Python processes; 3 warmups and 15 timed iterations per case in each process.
- Summary statistic: median of per-process timing medians; MAD is computed across those process medians.
- The benchmark compares mathematically equivalent Dense, CSR, and active-feature-gather paths with the same masked weights, input, and bias.

## Environment

| Device | Runner architecture | OS release | PyTorch | Logical CPUs | PyTorch threads |
|---|---|---|---|---:|---:|
| Linux CPU | x86_64 | Linux 7.0.0-1021-aws | 2.16.0+cpu | 4 | 2 |
| Apple Silicon CPU | arm64 | Darwin 24.6.0 | 2.16.0 | 3 | 3 |
| Apple Silicon MPS | arm64 | Darwin 24.6.0 | 2.16.0 | 3 | 3 |

These are GitHub-hosted CI runners. The Apple Silicon result is **not** a measurement on the project's owner's M1 Max machine.

## Results

### Wins against Dense across all 64 cases

| Device | CSR faster than Dense | Active-feature gather faster than Dense |
|---|---:|---:|
| Linux CPU | 0 / 64 | 0 / 64 |
| Apple Silicon CPU | 0 / 64 | 21 / 64 |
| Apple Silicon MPS | Unsupported in this benchmark | 0 / 64 |

Median per-case slowdown ratio (alternative latency divided by Dense latency):

| Device | CSR / Dense | Active gather / Dense |
|---|---:|---:|
| Linux CPU | 5.89× | 3.48× |
| Apple Silicon CPU | 7.87× | 1.53× |
| Apple Silicon MPS | Unsupported | 3.34× |

### Median latency by projection shape

Values are milliseconds, aggregated as the median across the 16 density/activity conditions for each shape.

| Device | Shape | Dense | CSR | Active-feature gather |
|---|---:|---:|---:|---:|
| Linux CPU | 128×256 | 0.00440 | 0.02255 | 0.01334 |
| Linux CPU | 256×256 | 0.00470 | 0.03497 | 0.01709 |
| Linux CPU | 512×512 | 0.00709 | 0.05960 | 0.03688 |
| Linux CPU | 1024×1024 | 0.03787 | 0.28305 | 0.18805 |
| Apple Silicon CPU | 128×256 | 0.00433 | 0.05087 | 0.01369 |
| Apple Silicon CPU | 256×256 | 0.01865 | 0.09813 | 0.01727 |
| Apple Silicon CPU | 512×512 | 0.04098 | 0.26973 | 0.04848 |
| Apple Silicon CPU | 1024×1024 | 0.10519 | 0.81327 | 0.13840 |
| Apple Silicon MPS | 128×256 | 0.43471 | Unsupported | 1.46873 |
| Apple Silicon MPS | 256×256 | 0.44800 | Unsupported | 1.51050 |
| Apple Silicon MPS | 512×512 | 0.47075 | Unsupported | 1.53465 |
| Apple Silicon MPS | 1024×1024 | 0.54106 | Unsupported | 1.65673 |

### A notable Apple CPU condition

At 1024×1024, 10% anatomical connectivity, and 1% input activity:

- Dense median: 0.119709 ms (MAD 0.022959 ms).
- Active-feature gather median: 0.023875 ms (MAD 0.001250 ms).
- Active-feature gather was about 5.0× faster in this one condition.

This is a real signal worth investigating, but it does not establish a general dispatch rule: across all 64 Apple CPU cases, active-feature gather won only 21, and its median latency ratio across cases remained 1.53× Dense.

## Interpretation and implementation decision

1. **Keep Dense as the production default.** No alternative demonstrated a consistent cross-platform advantage.
2. **Do not enable CSR.** It lost every supported CPU case and is unsupported on the measured MPS path.
3. **Do not add an automatic active-gather threshold yet.** Its wins are conditional and the current method performs `nonzero`, input gathering, and weight-column gathering on every forward pass.
4. **Treat the sparse-activity workload as synthetic.** The benchmark constructs dense input tensors containing controlled zeros. The current sensory coordinator projects dense embeddings; this experiment does not show that real trained vision/audio embeddings have the tested activity distribution.
5. **Measure the owner's actual M1 Max separately.** CI Apple Silicon runners have different CPU/GPU resources and are not substitutes for the target machine.
6. **Next evidence needed:** collect real activation distributions from trained sensory encoders and repeat the benchmark on the target M1 Max. Only then consider a sparse event representation or hardware-specific dispatch.

## Reproduction

From the repository root:

```bash
python -m evaluation.repeated_sparse_sensory_projection_benchmark --device cpu --repetitions 5 --warmup 3 --runs 15
python -m evaluation.repeated_sparse_sensory_projection_benchmark --device mps --repetitions 5 --warmup 3 --runs 15
```

The MPS command requires Apple Silicon and an available PyTorch MPS backend. Add `--threads N` only when intentionally controlling CPU thread counts; the recorded full CI run used the default thread configuration.
