# Prepared CPU page bitmap continuation gate

This additive correctness-only evaluation follows the exact, opt-in checkpoint
adapter from PR #617. The canonical manager, checkpoint schema, runtime defaults,
graph, and learning implementation are not modified. Source pins and a scoped
checkout-byte rule preserve the reviewed implementation.

The predeclared tiny synthetic workload has 13 neurons, 39 edges, two batches,
and 48 steps at 0.2 ms. It compares dense and active CSR prepared eager CPU
projection, with pair STDP and three-factor learning (configured excitatory budget).
Artificial high drive and signed rewards are not biological calibration.

Five fixed split points exercise canonical, V1, and page-frame manager save/load
and continuation with separately constructed engines. The same-mode complete
trace and checkpoint must match bitwise. An independent reference trajectory
must also match with exact spike bits and the existing 1e-5 absolute/relative
floating comparison. Require nonzero learned weight changes before and after
splits, arrival/post/history, pending excitation and inhibition, and eligibility
for the reward mode. The configured budget is not evidence of active clipping.

Only after every check passes are occupancy, frame bytes, immutable base plus
frame bytes, and serialized payload byte counts emitted for each split. The tiny
fixture may be larger than the baseline because of framing overhead. The
proposed bound is at most 2,800 numerical trajectory steps; no large benchmark
or new workflow is required. The ordinary three-OS tests must execute the four
cases without a skip. This test does not measure elapsed time, live RSS, or a
memory/speed benefit. Such claims need a separately frozen matched experiment
including graph construction and serializer overhead. There is no default
promotion or claim of real-time or 10B-scale capability.
