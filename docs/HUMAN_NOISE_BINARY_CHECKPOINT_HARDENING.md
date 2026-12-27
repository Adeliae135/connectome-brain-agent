# Synthetic binary checkpoint witness hardening (v2)

**Synthetic-only contract update, no external durable backend or actual
storage.** Preserve prior v1 result blob
5f6568948922b09876fb968f0f3b4cf165fe18f3 and all original evidence
unchanged; this is an additive adversarial review receipt and revision
of the test-only code. Old code/test blobs:
5c9118bf760e2ce4a82a11105cfefbb749500683 /
7039c06d181ac5fbe384edd38106f02b79fa8c4c.
The original transport-lost 19s attempt remains incomplete, and is not
retried. No real data, solver rerun, numerical threshold change or
model promotion.

## Gap and precise changes

The prior active finer reserve and claim transitions froze binary
candidate array bytes and the global ledger, but did not independently
freeze completed candidate receipt SHA and candidate-budget metadata.
An otherwise correctly recomputed aggregate receipt with altered
candidate-budget values could pass the part/hash consistency checks
and replace the witness metadata. A hash establishes consistency
with presented content, not authorization to change it.

Version the mock checkpoint schema to v2; no migration or resume of
unverified v1 snapshots. All finer transitions (reserve, claim,
native commit, terminal unknown lease) now require identical candidate
sections, immutable candidate receipt SHA and immutable candidate
budget snapshot. Candidate completion to finer also verifies same
candidate data, receipt and budget. The previous trusted head,
generation, owner and full frozen pin set remain mandatory.

Add immutable initial_state SHA pin computed over original synthetic
generation-zero live V/w, events and common voltage sections' bytes
and lengths. Generation-zero and any next_bin-zero snapshot must
match this pin; finer initialization therefore must reproduce the same
original initial state/common sample and empty event prefix, not
silently start from an arbitrary state. Compare that pin again at
candidate completion to finer transition; pin cannot change.
This is **binding to the originally presented synthetic initial
state**, not proof those bytes match authenticated external fixture
metadata, a real recording, parameters, or an actual numerical solver.
That remains a distinct future trusted adapter requirement.

Strengthen wall-clock and lease accounting. Cumulative RHS, wall,
CPU and last-wall values cannot decrease; original caps, start and
deadline cannot change. Active/complete snapshots cannot claim more
charged wall duration than original elapsed clock. Reservation
records its immutable started_wall_ns; reserve starts at current
ledger wall, claim preserves it, active claim/commit must occur within
original reservation and global deadline, and a nonempty committed
native range must charge strictly positive RHS/wall within actual
elapsed lease wall and reservation. This numerical witness interface
does not execute a solver or independently prove reported CPU/RHS;
an authorized runner must faithfully supply those measurements.

A reserved or running UNKNOWN lease can transition only to explicit
abstained state with terminal_reason lost_pending_lease and exact
lost lease record (including reserved/running status and start wall).
No pending continuation, no changed binary prefix/metadata, no
fabricated CPU, exact full reserved RHS/wall charged. Charge is a
conservative terminal reservation debit, not a claim about actual
elapsed computation; it may exceed elapsed wall at early loss but
cannot exceed original cap. Clock rollback rejects; pending remains
unresolved rather than allowing a resume. Terminal snapshot cannot
continue. The finer candidate metadata freeze applies here too.

Keep previous exact binary shape/checksum, bounded partition and CAS
rules; safe section membership checks fail closed. Actual durable
witness backend is still absent: public API admits only in-memory
synthetic mock; production_continuation fails. Independent durable
private authorized head/receipt storage and readback outside volatile
VM remains mandatory, with real access/identity and runner integrity
review. This mock neither demonstrates provider persistence nor
certifies an adversary who can replace the original trusted head.

## Actual adversarial tests

11 discoverable synthetic in-memory tests passed (0.076s): original
7 tests retained and adapted to explicit v2 metadata; 4 new tests
include multiple distinct malicious transitions.

- Recompute valid candidate receipt with changed candidate budget,
  preserving all binary arrays; reserve, claim, commit and terminal
  unknown lease on finer each reject it before state advancement.
- Finer initial V/w or common sample changed while original pin
  fixed, and generation-zero wrong initial common sample, reject.
- Attempt to alter lease start wall, claim after reservation expiry,
  charge nonelapsed wall, or change global start/deadline: reject.
- Both reserved and running unknown lease statuses preserved exactly,
  wrong terminal lease status or fabricated CPU rejected; full
  reservation charged and terminal, clock rollback rejected.

No actual storage, raw/human data, checkpoint resume of the historical
19s run, long computational replay, or numerical solver modification
was performed. The original v1 receipt remains accurate for the earlier
tests and should not be overwritten by the v2 receipt.
