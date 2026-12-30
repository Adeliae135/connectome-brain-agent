# Four-delay CPU arrival slot mask (correctness-only)

This isolated opt-in candidate preserves the original eager learned circuit,
FP32 arithmetic, canonical graph, history gather, delay semantics, local
learning, reward/competition, checkpoint format and boundary validation.
It changes per-edge signed integer remainder for history slot addressing
only when the original CPU int64 layout has four delay slots: (phase-delay)
bitwise AND 3 equals nonnegative remainder modulo four. A source AST
witness requires the exact original local-step body except this guarded
assignment. Other admitted depths retain original remainder. No per-phase
table, alternate learner state, production change, default, or combination
with another optimization is introduced.

The bounded profile is CPU FP32 eager pair or three-factor learning,
fused-active CSR-i32, reference validation, original zero-reward behavior,
1–2,048 neurons, at most 32,768 directed edges and one to four delay slots.
The restricted constructor uses original owned preparation and learner
superclass validation. Canonical prepared/default entry points are unchanged.

Source reviewed against main a01b3ee3266c8db34fbb2c78f0987fe62a8efd52.
The existing 29-source manifest has exact blob
6592d7e7c55d7aa5f8ade4b70f9cdd02cf4b1a2e; all 29 inputs and their scoped
-text attributes were independently checked. The manifest test checks
actual checkout byte identity on Linux, macOS and Windows, while AST
comparison is independent of line-ending representation.

Correctness fixtures cover all phases, fallback depths 1–3, duplicate
canonical edges, noncontiguous history, two batch rows, signed zeros,
full independent reference traces and bitwise same-mode checkpoints,
both restore directions, unchanged inhibition, nonzero learning and
malformed checkpoint/static graph rejection. A five-delay profile refuses.
The deterministic 4-neuron/16-edge two-batch 16-step fixture is designed for
10 spikes and nonzero delayed E/I events across its midpoint. These are
prospective expected outcomes, not an execution receipt. Torch-absent runs
check only the manifest and report dynamic skips; no parity success is
inferred from a skip.

No timing was executed or claimed. The earlier #374 structural profile
identified local delayed delta as 25.37% of a large CPU synchronized scope;
that is not specific modulo attribution or a performance prediction. Prior
#363 static flattened gather and #375 dynamic flattened gather are distinct
experiments; this candidate retains original advanced history indexing.
A speed comparison requires a separately frozen same-host full prepared
workload with warm/fresh totals, exact reference/checkpoint parity and
resource caps. No default promotion.
