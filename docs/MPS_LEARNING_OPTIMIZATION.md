# Native Metal recurrent learning throughput

The experiments here are opt-in full circuit FP32 learning, not fixed-weight
inference, neuron-only arithmetic, or evidence of biological fidelity or
semantic cognition. The AdEx timestep, delayed emission-time mutable weights,
local arrival-timed plasticity, validity predicates, trace and checkpoint
contracts are retained. No production default was changed.

## Initial actual MPS experiment (#438)

Public standard macOS-15 arm64 runner, PyTorch 2.16.0, actual MPS with CPU
fallback and fast math disabled. Tested exact PR head
`5b138dcf5971428626eeee14ac221a7b70fecfc6` and synthetic merge
`77199483aa7479fb7702747ad955a8de2a35dacc`, [workflow 51753584525](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51753584525).
11 actual tests passed (8.11 s, no skips). Raw artifact 17835714593 ZIP
SHA256 `1500b5617ed6b0235189865746dea3f776e33dd06dc758a1d382eb304651f62f`;
[raw report](../evaluation/results/native_metal_learning_65k64_qc.json)
4744 bytes SHA256 `9c6578bca2e24dcc09e4be2030ad7762fcd5f08e5f4df4e1fcc84d897cb08b0e`.

65,536 neurons / 1,048,576 synapses, competitive stress, horizon64,
chunk32, FP32 full analog trace and batch one.

| Method | Median steps/s |
|---|---:|
| Prepared dense eager | 80.5905 |
| Prepared compact active eager | 87.4154 |
| Native Metal learning | 198.4726 |

Native median paired ratios 2.4627 vs dense and 2.3422 vs compact; all three
pairs faster against both. 480,598 identical spikes, 839,325 changed edges,
no inhibitory changes, full reference checkpoint and restored continuation
passed. Max native voltage error 3.8147e-6 mV; threshold 29,126 spikes exact
and zero voltage difference. Native 256 warm/measured steps in eight
chunks, last 101 dispatches. Native 13.007M neuron-steps/s. This is a
matched result, not a cross-hardware speed comparison or universal default.

## Longer recurrent chunks

Hold 65,536 neurons, 1,048,576 synapses and 256 outer steps constant.
Direct native Metal chunks 32, 64 and 128, and a compact eager control
with chunk128. Measure five paired warm repetitions, same full stress
and signed reward, direct reference for each chunk plus serialized
checkpoint restoration. No change to shader or numerical bounds.
Preflight measured unified-memory headroom; the 10M learner-state
limit is unchanged. Actual MPS result #439: tested HEAD `9bd81f97a24752ffa5e680489fcc5bfd88ae043e`,
synthetic merge `22b82b1ab3a8dc063a85b1283d5eb47cfcde0c2f`, [workflow
51755062326](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51755062326).
Actual two tests passed (51.20s, no skips). Raw artifact 17837125184 ZIP SHA256
`7253c2e2e4bf230e18326a0fc4204958d51d1d5c4091833eb02c1b853a0268b6`;
[raw report](../evaluation/results/native_metal_learning_65k256_qc.json)
7375 bytes SHA256 `b0a5db9af839d3514e7fa2b78b0a2cb38a0cacfbfc50e8ced0ea1766a919434b`.

| Method | Median steps/s |
|---|---:|
| compact128 | 96.4828 |
| native32 | 201.9689 |
| native64 | 286.9954 |
| native128 | 367.3887 |

Paired medians native64/native32 1.4010, native128/native64 1.2709,
native128/native32 1.7469, native128/compact128 3.7785; all 5/5 faster.
Full reference/restore, 1,878,699 identical spikes and 839,325 changed
edges, threshold 29,126 exact with zero voltage error. All 4 paths retained
full trace and canonical checkpoints; no default changed.

### 512-step extension

Explicit `--steps 512` compares compact256 and native128/256 with
identical 512-step workload and signed reward. Existing 256-step default
remains selectable. The conservative unified-memory headroom estimate is
at least 3 GiB; failed preflight is a blocked measurement, not a performance result.
No changes to native kernel, precision, timestep, or checkpoint limits.
Five paired samples and restored checkpoint gates retained.

### Future reusable kernel library

After CUDA and Metal learning kernels stabilize and their exact numerical
contracts are established on real hardware, consider extracting shared
neuron/synapse kernels into an independent library with a versioned backend
interface, feature detection, pinned dependency in Connectome Brain Agent,
cross-backend checkpoint/reference tests, reproducible benchmarks, and
license/attribution review. Do not migrate or create a new repository until
the runtime interface is stable; this is a later architectural direction,
not part of the current performance experiment.
