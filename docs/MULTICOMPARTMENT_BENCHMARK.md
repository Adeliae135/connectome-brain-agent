# Multi-compartment execution benchmark

Run:

```bash
python -m evaluation.multicompartment_benchmark --device cpu --compartments 1,2,4,8,16
```

The benchmark builds deterministic synthetic chain morphologies, applies the
same seeded current workload for each morphology size, performs warm-up runs,
synchronizes CUDA/MPS around timed regions, and reports median/minimum wall
time, neuron-steps/s, compartment-updates/s, spike count, and CUDA peak
allocated memory where available.

## Interpretation

- Results are specific to the machine, PyTorch version, device, dtype, and
  workload. Do not treat them as universal Macro/Meso/Micro costs.
- The current multi-compartment implementation contains Python-level loops
  over time steps and morphology edges. These measurements help expose their
  scaling cost; they do not prove an optimized implementation.
- CUDA memory is reported when available. CPU and MPS memory are not currently
  measured by this script.
- Run multiple configurations and preserve runtime metadata externally when
  comparing hardware. This first benchmark is a throughput baseline, not an
  energy measurement or a biological accuracy evaluation.
