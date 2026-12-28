# Synthetic-only mixed-precision numerical qualification

This report describes one bounded, separately frozen CPU research fixture.
It does not modify or validate the live simulation, fit empirical parameters,
infer actual synapses, or demonstrate biological activity. The earlier
pure-float32-state numerical abstention remains preserved separately and
unchanged.

## Result

The new fixture uses float64 coefficients, state and current arithmetic in
both test arms. Inputs and sampled conductance/current have the declared
float32 or float64 output dtype. Its checkpoint identifies both precisions
and the contract version; internal state and sampled output restore exactly
in the tested cases. It preserves the previous synthetic event convention,
time grid, numerical tolerances, conservative representability bounds and
invalid-input refusal.

All seven test methods and both complete sets of predeclared arms passed:
18/18 overlapping-event convolution arms and 18/18 isolated-impulse arms,
across the same three time-constant pairs, three step sizes and two output
precisions as the earlier frozen test. All conductance and current
comparisons met the original allclose criteria: float32 outputs rtol 1e-5
and atol 1e-6, float64 outputs rtol 1e-10 and atol 1e-12. The convolution
tests covered 33,636 conductance and 33,636 current elements. The impulse
tests covered 16,818 first-channel response elements, 16,818 quiet-channel
exact comparisons and 18 finite-grid-area checks. The test receipt records
pass/fail, not observed worst-case numerical error estimates.

Python 3.12.16, NumPy 2.3.5, one CPU: unittest time 2.157 s, runner elapsed
2.254806914000028 s, maximum RSS 30,375,936 bytes. The predeclared 30 s and
512 MiB caps passed. These measurements are resource checks for an isolated
unit-test suite, not performance or throughput measurements of a neural
runtime. No empirical recording or dataset was used.

## Meaning and limitations

The old float32-state failure is not overturned: the new successful arm
is explicitly float64-state with float32 output. **It does not qualify a
pure float32 recurrence.** Keeping two float64 state scalars instead of
two float32 scalars doubles their storage from 8 to 16 bytes per channel;
coefficients likewise increase in size. Conversions and arithmetic cost
at realistic scale or on accelerators remain unmeasured. This opt-in fixture
does not integrate voltage, use learning or participate in default dispatch.

The positive onset-to-peak shape establishes only numerical expressiveness
under the synthetic peak-marker convention. It is not a biological receptor
time constant, clamp response fit, or proof of brain connectivity/function.
The live immediate-jump conductance and delay contract were not modified.
A future measured synaptic model requires separately authorized, matched
recordings with verified units, effective holding and reversal potentials,
recording filters, direction and response timing, QC and independent
held-out observations.

## Audit trail

- Historical abstention: SYNTHETIC_BIEXPONENTIAL_CONDUCTANCE_NUMERICAL_ABSTENTION.md
  and its immutable inert v1 archive.
- Frozen mixed-state protocol: SYNTHETIC_BIEXPONENTIAL_MIXED_PRECISION_FIXTURE.md.
- Exact v2 freeze manifest, inert one-shot runner and machine receipt:
  archive/synthetic_biexponential_mixed_v2. The freeze manifest identifies
  exact historical source/test/protocol blobs; future legitimate research
  edits are not prohibited by the archive.
- The nonidentifying summary gives passed arm counts and denominators as
  determined from the frozen loops. The original complete output/tool
  receipt is retained privately. No failed v1 fixture was rerun.
