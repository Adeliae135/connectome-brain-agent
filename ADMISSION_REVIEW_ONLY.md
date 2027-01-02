# Paired OU candidate — one-use admission requirements

This is a source-only package, not an authorization or a reserved run. No
reservation, workflow install, PR, GitHub dispatch or hardware access has
occurred under this proposal. No replay of #674. Standard free public macos-15
only, distinct workflow id/path.

## External coordinator before dispatch

1. Independently inspect exact new source/workflow hashes and blob IDs, all
   existing source pin rows from immutable 19ff95f..., the official #674
   16-wheel filename/hash lock and actual 143260952-byte prior wheel set.
   Verify repository public, owner/repo ID 1499208929, exact main head, reviewed
   workflow path/ID and exact registered revision, current default branch,
   no conflicting open PR/ protected changes, ordinary CI completion, and no
   prior matching workflow dispatch. Independently verify current free standard
   macos-15 arm64 availability and account/organization restrictions. No paid
   upgrade, no larger runner. V2 Linux CPU smoke receipt is engineering-only
   evidence; V3 is source-only narrow import-role correction with 12/12 pure
   tests. Darwin native RSS remains unqualified until one actual job.
2. Prepare admission JSON from the exact schema in launch_paired.py:
   scope, repo, repo_id, event_sha, target_commit, ref, workflow_path,
   workflow_sha256, workflow_blob, launcher_sha256, source_pins (exact map
   of the V3 core, source pins, both test files, wheel lock), wheel_bytes,
   cpu_smoke_receipt_sha256, run_limit=1, retry_allowed=false,
   runner=macos-15, job_timeout_minutes=8, worker_timeout_seconds=45,
   claim_nonce (64 lowercase hex), workflow_id (actual registered positive ID).
   No placeholders, no private data, no credentials. Serialize sorted
   keys, ASCII, compact separators, no NaNs. Hash exact bytes. Validate
   independently. Mark admission external durable reservation **consumed
   before first dispatch attempt** using atomic unique scope/workflow/ref
   reservation. Store exact inputs/hash and review record; reject if previously
   consumed, scope collision or any uncertain state. Workflow has additional
   gates, but neither run_attempt nor concurrency prevents a new manual
   dispatch, and public admission JSON is not secret or authority itself.
3. Dispatch once only after independent admission, using exact main ref,
   dispatch_revision = reviewed event SHA, admission_json bytes and its digest.
   Any ambiguous tool result consumes the reservation: reconcile using a
   single run/event inspection, no retry, no substitution. No native MPS
   fallback.
4. After an event, independent postflight checks one matching workflow run,
   no rerun (attempt=1), correct event head/main/ref/repo/workflow id, one
   macos-15 job, no skips/failure, zero artifacts, exact worker aggregate
   receipt and bounded resources. Recompute ratio from the 12 ordered paired
   times and ensure receipt digest and every predeclared limit match; preserve
   exact source and output/hardware identities for reuse. Publish only a
   bounded component-only result, no bare-metal/M4/learning/bio/FIT claim.

Candidate v2 additionally rejects any missing/extra candidate directory entry,
import-relevant `__pycache__` / `*.pyc` and root shadow names in both checked-out
trees. Candidate `source_pins` and `paired_ou` are loaded from explicit validated
source bytes, never through candidate directory path search or bytecode caches.
The original checked-out reference is not added to sys.path: the supervisor
copies only the 8 exact pinned files to an exclusive isolated closure, and
the worker rechecks its exact file/directory roster and uses explicit pinned
module origins. The isolated official wheel root is appended after stdlib.
These are import-admission changes, not workload or acceptance changes.

Worker hard deadline is 45 seconds enforced by a parent subprocess timeout
and an 8-minute Actions job cap. Per-arm invocation caps and measured peak
process RSS rejection are independent guards; RSS is not an operating-system
process-tree or GPU-memory guarantee. Binary download file size has a shell
per-file limit and exact byte total is checked before offline install; this
is not a hard aggregate in-flight download quota. No action artifact upload.
No CI/PR mutation is authorized from this draft.
