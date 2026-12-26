# Optional exact global emission activity flag (fixed inference)

The prior matched scale benchmark #482 confirms that fixed-weight
throughput is not independent of total graph size. The existing
single-pass SELL still visits packed keys and reads source spike history
for every valid delay/polarity group, even if no neuron emitted in that
timestep. Existing sparse tensor/cohort prototypes regressed; this
experiment keeps all arithmetic and data traversal order intact.

The candidate allocates one private zeroed int32 per timestep within
each native chunk. The unchanged binary spike output is accompanied by
an atomic store of 1 only when a neuron emits. Each incoming group
already checks its emitted timestep; use the stored activity bit at
that existing group boundary, omitting individual source-history
reads when it is zero. Completed dispatches precede future delayed
reads. The pending reconstruction shares the same flag buffer and
original seed handling. All existing group-to-seed additions remain in
original order, including +0; exact active sums, output and checkpoint
format are unchanged. Gate all inputs to the existing fixed-weight
contract and 1..8 checked delays. The flag is private, not a replacement
for canonical spike history. The tested path uses four delay steps.

The extra zero initialization and atomic stores may reduce throughput,
especially during bursts. No default promotion or claimed speed gain
before actual measurements. The kernel still visits packed keys, so
this is not graph-size-independent sparse execution.

Test identical flags against the full spike output on actual Metal,
including separated bursts, silent steps, pending carry, canonical
restoration, near-threshold conditions, and empty incoming rows. Exact
native traces and every boundary state must match the baseline.

Free public GitHub Mac runs compare 4,096 and 65,536 neurons, degree16,
fixed FP32 full analog, 512 steps and chunks of 256, sparse/stress,
five paired timings. All exact previous independent reference and
memory checks retained; add a 2,048-byte logical reservation for two
chunk flag buffers. Record actual zero-emission steps and valid versus
empty delay-step pairs, not measured memory transactions or graph
group counts. Any refused conditions have no timing.
