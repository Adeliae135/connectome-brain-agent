# Independent contiguous target-major budget traversal (experimental)

**Status:** independent opt-in candidate, no measured actual MPS speed.
This does not change the original Metal wrapper or its default/public
profile. Based on `de278dfef81711be1d571b42aade9f3db267d06f` (#532).
The original wrapper's complete Git blob remains
`13334e7425f590549846c9d47a72f3869233382d` (78,695 B; SHA-256
`1f7a21e3d818f28e33472a9baeabdd792dbaecf8dbac3e7c71eed4295cc5550c`).
The separate module rejects any changed source before construction.

## Mechanism and scope

The original target-major permutation and budget row layout both use
stable argsort of the same canonical target array. Their remapping
therefore makes every budget row exactly `rows[j] == j`. The original
budget kernel nevertheless reads this table twice (ordered reduction
and any scaled targets' second pass).

`NativeMetalContiguousBudgetCircuit` exposes only an explicit opt-in
constructor for the exact original scalar dictionary/competitive budget
profile, with a positive edge count, square four-delay recurrent graph,
at most 131,072 neurons and 2,097,152 edges. Inheriting from the original
wrapper, it constructs the existing checked layout using the actual
original constructor. Only after every element of the actual private
int32 row table is proved identity does it compile a separate library
and assign it **on this instance only**. The old library/cache, parent
class, other circuits and default profiles remain untouched. No
monkeypatch, second simulation implementation, precision change or
new mutable global state. The extension depends on the original
private ABI; any wrapper-byte change requires deliberate re-review.

The source builder composes the original pinned shader transformation
functions in the same order as the parent builder for the selected
profile. It introduces no second copy of the arithmetic kernels.
Actual generated parent shader text is byte-equal to the original
builder for all checked test combinations across graph sizes and
intrinsic table counts. The only source replacement is the two
`int row=rows[j];` expressions in the exact hash-pinned budget kernel,
now `int row=j;`. The original argument layout, bounds, membership,
FP32 reduction/scaling, validity, canonical checkpoint and dispatch
remain unchanged. The original row tensor is still bound and its
original clone still checked on every chunk before gathers. The
one-time proof never replaces this guard.

For degree16 the first pass could avoid 4,194,304 logical row-index
bytes per rewarded budget dispatch at 65K, or 8,388,608 at 131K.
Near 65K/512 steps with 64 rewarded budget dispatches, that is
268,435,456 logical bytes plus the variable scaled-target second
pass. Not a measured physical bandwidth or timing improvement.
No persistent memory reduction claim. The original 3,355,443,200-byte
admission floor remains, with the CPU identity proof's row-copy and
scratch reserve added to the ledger. Previous #339 stage-marker
durations motivate the experiment but are not predictions.

## Correctness and qualification

The new workflow first runs CPU source/profile and executable C++
FP32 proof, and actual MPS 4K degree16 correctness (128-step native and
reference, exact checkpoints, 64-step restore, deliberate private row
mutation rejected before native dispatch with both original guard modes,
then valid execution restored). It also runs the existing direct-bool
and learning correctness tests. No new large GPU benchmark runs on
GitHub. The original direct-bool workflow, its own archive policy,
all existing required checks and base wrapper are untouched.

**The new external-qualification job intentionally fails until complete
actual 65K evidence is independently observed and reviewed.** Small CI
alone is not a merge-ready result. Do not reuse the earlier #526 capture,
small fixture, CPU-only proof, unfinished timing or an earlier tree as
qualification. On an authorized free actual M4 Pro/MPS host with
sufficient memory, prepare a fresh exact checkout with the virtual
environment and report outside the repo. Record both before and after:
```sh
git rev-parse HEAD
git rev-parse 'HEAD^{tree}'
git status --porcelain=v1 --untracked-files=all --ignore-submodules=none
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
python -m evaluation.native_metal_contiguous_budget_benchmark --neurons 65536 \
  --output /tmp/native-metal-contiguous-budget-65k.json
```
The command must finish normally with complete original full parity,
threshold, independent reference and restore checks and five paired
timings. It retains baseline unless both throughput and paired-median
ratios are at least 1.05 and at least 4/5 timings win. A completed
negative result is valid evidence of non-qualification and must be
preserved, but the external-qualification CI remains failed and the
candidate unmerged. The prototype remains explicit opt-in even if the
measurement qualifies.

After independently verifying the clean source observations, exact
exit status and raw bytes, copy the original report unchanged to
`evaluation/results/native_metal_contiguous_budget_65k_qc.json`.
Add only its manifest
`evaluation/results/native_metal_contiguous_budget_65k_manifest.json`
on top of the measured commit. The manifest schema and required fields
are:
```json
{
  "schema": "native_metal_contiguous_budget_external_capture_v1",
  "source": {"commit": "<measured commit>", "tree": "<measured tree>"},
  "capture": {
    "before_checkout": {"commit": "<same>", "tree": "<same>", "status_porcelain": ""},
    "after_checkout": {"commit": "<same>", "tree": "<same>", "status_porcelain": ""},
    "status_argv": ["git", "status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none"],
    "exit_code": 0,
    "observed_actual_mps": true,
    "fallback": "0",
    "fast_math": "0",
    "provider": "<observed provider>",
    "hardware": "<observed virtual hardware>",
    "external_output": "/tmp/native-metal-contiguous-budget-65k.json",
    "argv": ["python", "-m", "evaluation.native_metal_contiguous_budget_benchmark", "--neurons", "65536", "--output", "/tmp/native-metal-contiguous-budget-65k.json"]
  },
  "report": {
    "path": "evaluation/results/native_metal_contiguous_budget_65k_qc.json",
    "bytes": "<actual integer byte count>",
    "sha256": "<actual SHA-256>"
  }
}
```
Values above are placeholders, not a capture. The verifier requires the
full original report validator, qualifying selection and actual MPS metadata, exact raw
bytes, exact source commit/tree, ancestry and a clean **tested** checkout
whose complete tree can differ from that measured source only by the
two new regular evidence files. The raw report digest is pinned by the
capture manifest and its reviewed digest can be recorded outside Git;
no verifier, test, executable code or workflow is amended after the
measurement. This avoids a circular commit/hash dependency. It fails closed on any other changes
(including newer unrelated base changes), missing evidence, or malformed
source. Manifest metadata is a reviewed external observation, not a
signed provider attestation; source observation and raw byte provenance
must independently be verified by the publication reviewer before use.
If the source cannot be verified or the actual check is blocked, retain
the candidate unmerged. Do not relax any guard, floor or criterion.
