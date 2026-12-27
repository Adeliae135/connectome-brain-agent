# Review-only bounded acquisition transport and private cache

Status: isolated offline engineering candidate, **no new acquisition**. No
DANDI requests, no alternate access route, no credential/account or source
substitution, no change to the biological validation thresholds. The earlier
five-file human L1 cohort is still ineligible for another acquisition attempt:
the preserved record says two of five files (about 79.47 MB) were collected
and hash-verified before an access-policy refusal; the original refusal's
HTTP status/body and exact policy layer were not preserved. Do not use that
record to infer provider account restrictions, identify a host-wide policy,
or justify another attempt. The separate Dryad new-account limitation remains
a real provider denial; this code does not address or bypass it.

## Existing implementation and reviewed gaps

Pinned repository main e557d5db85cfba32d3b80251523dfd964706c077, tree
0b7bfb7821ffaad3c40171fe741d95492fc48cd4. The existing
data/empirical/human_patchseq/acquire.py already validates immutable asset
size and SHA256, open access and NWB encoding, exact allowlisted content host,
exclusive temporary file and digest, and removes its own failed partial.
Keep those controls and the frozen source/biological protocols.

The current _read_json returns only parsed JSON, so metadata HTTP success
and subsequent raw refusal are not represented as independent observations.
The current raw loop has byte/hash bounds but not an explicit final 200,
content-length and unencoded-transfer gate. Exceptions may include URLs or
local filenames. The 60-second urllib operation timeout is not a bounded
whole transaction. The cache directory may be created with default mode;
private ownership, free disk for the remaining cohort, stale partial policy,
symlink resistance, on-disk roundtrip and durable no-clobber publication
are not all verified. In particular, Path.rename can replace a competing
final file on POSIX.

A read-only Dot cloud workspace eligibility check found roughly 19.38 GB
free at the time of measurement and the previously selected private leaf
directory mode 0700. Older named pilot workspace directories were absent;
this is not proof that other authorized copies do or do not exist. No
waveforms, prior private cache files or participant records were opened.
Cloud scratch persistence across machine replacements is not guaranteed.

## Additive candidate

The proposed transport_diagnostics.py module does not invoke a network API
by default. acquire_once requires an injected opener and cache, a validated
byte/digest plan and a separately verified access-state prerequisite. This is
not an authorization service. An unknown or previously refused access state
stops before preflight or any request. It must not be integrated into a
production caller until independent review verifies that caller's actual
provider authorization, original source pins, and durable prior-refusal
record. The original downloader and raw experiment entry point are unchanged.

1. **Distinct evidence.** Each receipt records whether metadata and raw
   requests were started; their separately observed HTTP statuses; current
   stage (preflight, metadata, cache, raw, cache_write, verify or commit);
   metadata verification, expected/received bytes, digest and cache commit,
   and fixed diagnostic reason/evidence origin. An observed HTTP error
   means the HTTP response was seen; it does not alone prove that a provider,
   intermediary, cloud policy, account restriction or bot filter caused it.
   Only an explicit trusted typed policy refusal is labeled as such.
   Generic PermissionError/URLError/timeout/DNS/TLS/connection errors
   remain unattributed, and local writes receive a separate stage.
2. **Bounded source identity.** Use existing _safe_url and _is_open controls.
   A stage-specific redirect handler inherits the existing restricted
   redirect implementation and rejects cross-stage hosts before opening them.
   Caller must construct the injected opener using that handler and a real
   per-I/O timeout; the candidate does not include a live opener. Metadata
   and file each require an observed 200, no content encoding, exact
   allowlisted final host, bounded streamed response bytes, and the declared
   source encoding/open-access/size/digest identity. Content-Length, when
   available, must match; the raw reader reads at most pinned size plus a
   single oversize sentinel byte. No partial 206, URL alternatives, Range,
   proxy, replaced asset, credential or retry path.
3. **Stop rather than loop.** Any HTTP 401/403/407/429/451 or typed policy
   refusal stops the source; other errors stop the run. Retry-After parses
   only standard seconds or date, keeps unknown/oversized values unknown,
   never schedules retries. The receipt carries no URLs, hosts, asset IDs,
   filenames, hashes, opaque server body, credentials or ordinary exception
   text. The caller should persist its fixed-format JSON next to the private
   source plan before any subsequent source action; event scheduling is
   outside this module. No automatic retry or resume, including on
   explicitly denied mid-stream transfers. A partial from an interrupted
   earlier process is not read, deleted, resumed, or used as a fresh source.
4. **Private atomic cache.** Require existing absolute non-aliased POSIX
   owner-only directory mode 0700 with anchored nofollow directory fd and
   available space >= remaining-cohort bound plus 64 MiB reserve. Private
   regular final files require mode 0600, correct owner/link count, size,
   bounded on-disk SHA256 and stable inode/timestamps. Start only an
   exclusive newly created mode-0600 nofollow partial. Validate streaming
   bytes/digest, flush, fsync, verify bounded on-disk checksum, then hard-link
   a complete file with no-clobber semantics and revalidate complete link,
   fsync directory, remove own partial, fsync again. A competing final is
   never overwritten; a created complete link is preserved if later
   durability is uncertain, with commit verification false and explicit
   failure receipt. Delete only own newly allocated partial. Never publish
   or fit from an unverified/cache-collision/partial state. Unsupported
   POSIX facilities or aliases fail closed; no relaxation for Windows,
   macOS or other filesystems and no modification of existing runtime paths.
5. **Time and persistence.** Validate finite operation and whole-run budget,
   enforce injected per-I/O timeout and monotonic deadline checks around
   response reads; a deadline cannot interrupt a blocking external read
   earlier than its actual I/O timeout. No claim of hard cancellation.
   Cache integrity provides local crash/no-clobber safety, not durability
   across cloud replacement. Keep exact completed-source receipts and
   verified caches in separately approved persistent private storage where
   permitted; no automatic upload or backup of raw human recordings.
   If storage persistence or source access authorization cannot be verified,
   pause actual acquisition instead of reacquiring lost raw material.

## Test evidence and next review

Eighteen deterministic injected-response tests **passed** using the exact
pinned acquire.py helpers, in-memory module import and unittest discovery
on Dot CPU. They cover independent metadata/raw status and request flags,
observed HTTP refusal, typed policy vs unknown permission/network cause,
Retry-After, no request after prior refusal/preflight/identity failure,
stage-restricted redirect, bounded streamed metadata and file mismatch,
no Range/resume, mid-stream policy refusal and owned-part cleanup, local
write failure, verified cache vs stale-part stop, deadlines, commit collision
and uncertain durability, and absence of sensitive error strings in receipts.

Seven additional actual private-filesystem fixtures cover real atomic
verified cache reuse, directory permissions/aliases, stale partial
preservation, bad existing cache preservation, symlink rejection, final
collision preservation and owned partial cleanup on HTTP denial. An
independent writable Dot POSIX review passed all **25/25** targeted synthetic
transport and actual-filesystem tests. The intentionally insecure directory
fixture now explicitly sets 0755 even under a private umask; production
permission gates remain unchanged. These tests use invented payloads only;
no actual DANDI source read, network request, human waveform or model fit
was performed by this candidate. Check existing acquire and first-event
validation regressions separately before integration.
