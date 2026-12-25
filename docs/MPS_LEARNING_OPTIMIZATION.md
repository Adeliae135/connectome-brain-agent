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
limit is unchanged. Pending actual hardware outcome.
