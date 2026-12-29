# Actual delay-maximum cache CPU screen (run 52530800049)

**Completed small CPU screen; exact numerical and checkpoint gates passed.
All 24 retained paired timings favored the isolated cache candidate.
No default or large-scale speed claim.**

## Evidence provenance

The [manual screen](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52530800049)
was dispatched once from public main (attempt 1, workflow 472970897,
sole job [162523471998](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52530800049/job/162523471998)).
The workflow commit is `6ef432cb6c25d90be9ab75d8ae78b92e56ade897`;
the workflow blob is `b29b2d5406203a2dd6f34a9c2553ecbf24efa419`.
The reviewed measurement checkout is `be1a62c3fc76284b36f5cfeaffb6736bb52a5a44`,
tree `b3367b867f7fcbf1f0f621088cc155add949b2f7`; the raw receipt retains
the distinct historical source base and source-byte pins. These are file
pins, not a complete transitive machine specification.

[Exact raw receipt](../evaluation/results/prepared_delay_max_cache_screen_52530800049.json)
is 38,717 bytes, SHA-256
`1f4e86306fd24740961baf710522575651b918e8a4a7ebadb6927249ca0da8d0`.
It was recovered from the 19 numbered base64/gzip log marker chunks;
the compressed 6,955 bytes matched SHA-256
`ca4a60538c4c653458faea610b3c8f693e29651f0c87420a566ca7e46b268790`.
The original public runner was successful; artifact count zero. A separate
isolated stdlib-only validator, using the exact four hash-pinned pure modules
and the workflow's validator definition, returned
`VALIDATED_DELAY_MAX_CACHE_SCREEN_V1` without loading engine modules or Torch.
[Derived provenance](../evaluation/results/prepared_delay_max_cache_screen_52530800049_provenance.json)
records these facts; it does not include logs or personal identifiers.

## Measured conditions and outcome

Linux x86-64 standard `ubuntu-latest` CPU, CPU model unknown, Python
3.12.16, Torch 2.16.0+cpu, NumPy 2.6.0, FP32, one intra-op and four inter-op
threads. No CUDA or HIP build. Compare only original
`PreparedLearningCircuit` versus isolated `DelayMaxCacheLearningCPU`,
in fused active CSR i32, competitive full learning, eager dynamics and
learning, reference validation. No compact/scratch stacking. Synthetic
batch one, 16 directed edges per neuron, 0.2 ms outer step, two substeps.
Each row used shared 8-step prefix, 16 timed outer steps split into two
8-step chunks, two discarded warmups per arm and six retained alternating
paired repetitions. Across the four rows, 1,504 predeclared outer steps,
24 pairs and all 48 durations completed under the predeclared
180s internal / 240s external command limits.

| Neurons | Edges | Drive | Baseline median steps/s | Candidate median steps/s | Change in separate medians | Paired median ratio | Wins |
|---:|---:|---|---:|---:|---:|---:|---:|
| 128 | 2,048 | Stress | 1,265.39 | 1,295.66 | +2.39% | 1.02755 | 6/6 |
| 128 | 2,048 | Sparse | 1,282.76 | 1,320.97 | +2.98% | 1.02871 | 6/6 |
| 1,024 | 16,384 | Stress | 601.14 | 670.44 | +11.53% | 1.11351 | 6/6 |
| 1,024 | 16,384 | Sparse | 636.94 | 714.09 | +12.11% | 1.12598 | 6/6 |

The percentage from separate median rates differs from the median paired
duration ratio. The raw receipt retains every duration, including two
slower baseline samples in the 1,024-neuron sparse row. No selection,
significance claim, pooled speedup or extrapolation. The single preparation
measurements were slower in each candidate; preparation, decoding,
independent reference and untimed instrumentation were excluded from the
timed continuation. No end-to-end setup-inclusive speed claim.

## Correctness and scope

- Full same-mode traces, checkpoints, split checkpoints, cross-restores,
  inhibitory weights and original graph guard exact. The independent
  reference passed its previously defined floating-point tolerances.
  36,864 spike and 147,456 analog positions checked, exact same-mode.
- In separate untimed diagnostic circuits, original tuple scans per
  continuation chunk were six, cached candidate scans zero with six cache
  hits. Over two chunks, logical source-level entries visited decreased
  from `12 * edges` to zero. Not physical memory reads, allocator
  calls or learner-wide counts.
- Four-category retained tensor backing was identical (104,964 bytes for
  128, 839,684 for 1,024); removed backing bytes zero. No total model RAM,
  peak memory, RSS, allocator or traffic measurement.

This is a positive small-screen result for one original unstacked
CPU cache candidate. Larger matched continuation and prep-inclusive tests
would be needed before considering any default promotion. It does not
establish biological fidelity, CUDA/MPS performance or LLM-scale capability.
