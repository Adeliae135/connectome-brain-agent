# Prospective scalable binary checkpoint and durable-witness contract

**Synthetic design and in-memory mock tests only.** This packet does not
implement or authorize external storage, upload a source, run the
950,000-bin solver, or recover the transport-lost 19s attempt. Original
numerical/biological gates, real data access and model remain unchanged.
The prior native-boundary checkpoint prototype evaluated exact state
parity only on small synthetic inputs; its hex JSON format has a 2MB
bound unsuitable for full-length multi-profile arrays.

## Scalable exact representation

Retain the native-bin boundary semantics: absolute next bin, exact
V/w, ordered event prefix and common-grid voltage prefix for live
profile, complete candidate sections when finer starts. Encode each
array as finite contiguous raw little-endian IEEE float64, not
decimal JSON, preserving exact bit pattern including signed zero.
Canonical JSON manifest records logical synthetic owner namespace,
schema/generation/previous head, frozen source/fixture/command/profile/
parameter hashes, native bins and stage, global budget ledger,
pending lease, candidate receipt and frozen candidate budget. Each
named section has dtype, shape, length, full SHA256 and ordered
element-aligned immutable parts with offset/length/SHA256. No
unexpected extra parts, section, trailing bytes, nonfinite arrays
or fabricated source identity. Maximum 256 KiB per part, 256 section
parts, 40 MiB array total, 128 KiB manifest, one bounded candidate
aggregate receipt. Check size/shape before allocation, reconstruct
exact bytes and re-encode canonical manifest to detect inconsistencies.
Part geometry cannot silently change between generations.

At 950,000 native bins and 190,000 common 0.1-ms samples:
- Two complete float64 voltage arrays: 3,040,000 bytes.
- Two 210-event lists plus each V/w pair: representative 3,043,392
  total array bytes, about 2.9 MiB. 210 events is a size illustration,
  not a new numerical outcome or expected result for future fixtures.
- With the existing bound two events per native bin and two profiles,
  worst allowable event arrays 30,400,000 bytes; all arrays
  33,440,032 bytes and at most 130 section parts (58+6+1 per
  profile). This fits bounded 40 MiB, unlike the old hex JSON cap.
No actual long arrays were constructed in this design. Fixed part
offsets permit content-addressed deduplication: committed complete
parts remain unchanged, the unfinished tail changes, and candidate
completion parts can be referenced under candidate names rather than
duplicated in storage.

Prospective bounded local staging (NOT implemented/tested here): use
authorized private mode-0700 directory, regular mode-0600 files,
no-follow creation, unique temp file per part, fsync before atomic
rename, directory fsync and exact length/hash readback. Use lock/CAS
manifest head and trusted expected generation. Limit private staging
space to two bounded snapshots plus manifests/receipts (conservative
<82 MiB for declared arrays); account existing parts, verify free disk
first, stop on orphan/quota growth or missing refs. Garbage collect
only after durable witness verifies the current and previous head,
and confirm no other active owner or candidate receipt refers to
the content. Local atomic staging protects a surviving filesystem,
not a managed cloud VM snapshot. No actual storage writer/GC was run.

## Independent witness contract

Future production requires independently authorized private durable
storage with access control verified independently of the VM and
an externally retained trusted head/generation per logical owner.
Do NOT use a public repository or third-party backend for raw,
individual, noncommercial or private human data without explicit
authorization and data-use review. This implementation deliberately
accepts only the exact in-memory synthetic witness class in tests;
production_continuation raises, and no actual backend, credentials,
network or storage upload exists.

Witness protocol: check owner, prior exact head/generation, source/
fixture/command/profile/parameter pins and previous native boundary.
Stage immutable content-addressed parts and candidate aggregate
receipt, verify length/SHA and exact readback for each; only then
compare-and-swap the canonical manifest head. CAS is atomic on expected
head; return exact manifest and entire referenced part readback.
A stale/missing expected witness, wrong owner/generation/pin,
partition change, CAS conflict, extra unreferenced part or changed
completed prefix rejects before progression. Candidate completion
receipt contains only aggregate event count, frozen candidate budget
and section hashes, no array values; the private complete state stays
in named sections. A transition to finer requires previously
committed candidate completion, unchanged receipt bytes independently
read back, unchanged global caps/deadline/usage and identical
candidate data referenced under candidate section names. Do not
reset budget to initial values for new profile/process.

Reserve then claim pending native-range lease with separate atomic
witness head CAS before computing; only the running lease can commit
its exact stop boundary, with RHS/wall charge within reserved caps
and unchanged previously committed prefixes. Another claim on a
stale head must fail before work. A pending reserved/running lease
discovered after interruption cannot be treated as a committed
checkpoint; terminalize unknown work and charge entire reserved RHS/
wall, leave actual lost CPU unknown, do not fabricate a finer result
or reexecute possibly completed work. Resume only a committed
boundary with no pending lease, matching trusted durable head and
budget/clock. The clock and original absolute deadline must be
trusted and monotonic; actual production runner requires hard
external timeout and independent liveness verification. No storage
protocol grants new compute or access permissions.

A SHA chain alone cannot protect against an actor able to replace
all data AND the trusted external head. The witness trust anchor,
private access control, actual durability and atomic semantics must
be established independently. A local file, memory mock or fsync
is not proof that provider VM rollback cannot erase recent state.
If externally authorized durable head/receipt cannot be read back,
no continuation. The previously interrupted 19s run remains
transport-lost and is not retried.

## Actual development tests

Seven discoverable fresh small purely synthetic in-memory tests all
passed (0.034s): little-endian exact bitwise binary roundtrip including
signed zero and bounded part geometry; candidate receipt verified
before finer, frozen candidate arrays and global budget; missing/
stale head, owner/generation/fixture pin refusal; corrupt part
length/hash and extra unreferenced part refusal; unknown pending
lease charged terminal, no duplicate; element partition bounds
and non-synthetic origin refusal; modifying completed prefix or
part geometry rejected. These are representation/state-transition
tests, not solver tests or actual network/filesystem durability.
No long numerical execution, human/raw data, actual witness storage,
external authorization, or model change. Future production requires
separate independently reviewed durable backend and local persistence
implementation/tests before any long execution.
