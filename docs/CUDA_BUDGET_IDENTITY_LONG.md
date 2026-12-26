# CUDA identity-budget long-horizon validation

**Status:** a new opt-in bounded screening harness, not new GPU results.
No native wrapper, learning policy, precision, or production default is
changed. Requires exact #522 wrapper Git blob
`230c1a831b5d4b47cf229a6de1998c5031e1eba5` and generic active CUDA
emission on both sides. Never stack the unqualified #521 projection
experiment with this benchmark.

## Current evidence and the reason to extend the horizon

The completed [#522 free Tesla T4 report](../evaluation/results/native_cuda_budget_identity_t4_qc.json)
measured 65,536 neurons / 1,048,576 synapses / 256 steps / 128-step
chunks, full competitive FP32:
762.377692 to 808.002584 steps/s (+5.98% median throughput,
+5.65% median paired, 5/5 faster). Both variants passed full native
signed output/checkpoint equality, independent reference and restoration,
threshold and native dispatch checks. The separate untimed diagnostic
recorded 82.289505% identity target applications and 80.272886%
degree-weighted logical identity edge visits over all 32 rewarded steps.
The raw report is 9,733 bytes, SHA-256
`1a125c2b908ea50dae83c1cfec5b7a1e76cc64793ef5004d22f8007ce616b98b`.

The diagnostic is not stationary: at global step 5, 65,535 of 65,536
targets used identity; at positive-reward step 245, only 10,366 did
(114,878 of 1,048,576 corresponding edges). Negative-reward step 253
returned to all targets identity. A longer-trained graph may have a very
different identity fraction, active fraction and speed. Do not extrapolate
the 256-step gain. The prior #435 65K/1.05M 1,024/512 native record was
1,062.686 steps/s, but is not a matched baseline for this new run.

## One bounded matched screen

Only on an **already verified free** NVIDIA CUDA environment with compatible
compiler and no paid/shared usage, choose one screen per confirmed free
allocation. No automatic retries or GPU provisioning.

Recommended first screen: 65K/1.05M, **1,024 steps / 512-step chunks**.
The shorter 512-step/256-chunk 65K option is a separate fallback when
the remaining free runtime cannot support a 1,024-step run. Do not infer
the longer result from the shorter one.

```sh
python -m evaluation.native_cuda_budget_long_benchmark --output identity-long-t4.json
# If there is enough verified free time for the additional untimed compile:
python -m evaluation.native_cuda_budget_long_benchmark --profile --output identity-long-profile-t4.json
# Shorter separately selected screen; no automatic retry:
python -m evaluation.native_cuda_budget_long_benchmark --steps 512 --output identity-512-t4.json
```

The 131K/2.1M path is **not recommended until the 65K experiment completes**,
and requires an explicit separate `--neurons 131072 --steps 512 --allow-131k`
selection with its own verified free resource availability. 131K/1,024
is deliberately unsupported to avoid repeating the earlier costly timeout.
The elapsed-time budget defaults to a maximum 900 seconds for 65K and
600 seconds for 131K; an authorized caller can lower it via
`--deadline-seconds`. Checks at compilation/chunk/tile/sample boundaries
stop work and preserve a partial `blocked_time_budget` report. They are
not a hard timeout inside a native call or compiler: the free runtime
must also enforce its independent external allocation/time bound.

## Validation and resource admission

Keep the exact original deterministic full-horizon drive and reward
sequence and prebuild it before both timings. Native chunk size is the
same in both arms. Compare all four analog traces and spikes exactly
(including signed zero) in 64-step comparison tiles and canonical
checkpoints at each native boundary; restore both native states
independently at the first boundary and compare again after continuation.

For independent reference, compute **one** chronological trajectory in
64-step tiles with the unchanged repository thresholds
(`rtol=1e-4, atol=2e-3`, exact spikes), never using a native state.
The reference is compared to the original native path at every trace
position and canonical chunk checkpoint. The candidate's independent
reference agreement follows **only after full exact native equivalence**
at that same boundary; any native mismatch prevents qualification.
Release the second native trace before reference tiles to limit live
trace memory. Keep original 10M plasticity-element cap, existing
threshold check for both paths, inhibitory-weight immutability, learned
weights and actual exact dispatch counts. Compiled source names and
the wrapper hash are checked against the validated independent variants.

Retain the existing conservative long-horizon reservation in full.
Add explicit reserves for the second static layout, another complete
native trace, reference tile, and 1 GiB extra headroom (2 GiB at 131K).
Check measured available host memory (and finite cgroup v2 limit where
present) and actual **free** CUDA memory after emptying unused cache;
do not assume allocator-reclaimable bytes, theoretical GPU capacity or
provider quotas. Refuse missing/inadequate memory. This remains a
conservative estimate, not a measured memory peak.

Run five alternating paired **warm uninstrumented** timings. Require
at least 5% median paired speed gain and 4/5 wins in this exact condition,
or preserve the candidate as an opt-in unqualified long screen. Longer
speed is not established until hardware measurement; no automatic
default promotion is performed. Partial/failed reports never qualify.

## Optional untimed complete-horizon identity diagnostic

The distinct #522 profile binary is optionally run after all timed
samples. It replays the entire stimulus/reward horizon against the
generic native baseline in 32-step chunks, separately admits actual
memory, records every rewarded target/edge identity marker, exact
native trace/checkpoint parity and its own restored continuation.
Also compare canonical checkpoints at the original long-partition
boundaries (512/1,024 for the recommended screen). This is diagnostic
under the 32-step replay partition, not throughput. Report target and
degree-weighted edge fractions separately; neither is physical memory
traffic or proof of a timing effect. The separate diagnostic is
optional, and must not be run when free compilation/time budget is
unverified or tight.

CPU-only tests validate bounded plans, deadlines, unchanged state cap,
actual-free-memory admission, refusal of stacked binary or tampered
evidence, complete 32-step profile counting and exact reference
control flow (mock tensors, not a hardware result):
`python -m unittest discover -s tests -p test_native_cuda_budget_long_plan.py`.
