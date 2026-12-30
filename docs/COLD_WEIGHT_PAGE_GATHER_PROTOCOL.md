# Exact cold weight-page gather (correctness-only)

This additive evaluation helper screens a file-backed immutable snapshot for
frozen inference transport. It does not alter the engine, checkpoint format,
learning or accumulation order, default device, or original domain guards.

The upstream fully admitted page-frame reader is pinned at blob
`be1c66ba8131840122bbd363492dd1c891f4baef` and reference storage codec
`3ac9540d4adcba46d52675a29fcd9f7546f8dd10`. Their unchanged source bytes
are checked in tests. The existing storage codec remains raw-exact. For
the reader, a Git checkout verifies its exact committed blob and accepts
only identical LF bytes or the complete CRLF checkout representation.
Isolated non-Git staging requires exact LF bytes; no attribute or old pin
changes are made. The reader itself remains bounded to 65,536 slots;
the new independent cold transport container admits up to 1,048,576 slots,
not a larger admitted upstream checkpoint.

The dense cold file contains a fixed magic/version, slot count, step,
namespace, whole-field SHA-256, an ordered per-page digest table, and
contiguous little-endian absolute FP32 bytes. Its length is exactly
`HEADER.size + 32*ceil(T/4096) + 4*T`. The caller obtains the receipt
from a trusted published snapshot; checksums detect corruption, not an
untrusted or caller-forged receipt. The writer requires a previously
fully admitted canonical page iterator. It fsyncs the complete temporary
file and publishes via same-directory atomic no-clobber hard link. An
unsupported hard link fails closed; directory crash durability is not claimed.

The single-owner reader opens a read-only regular file, checks binding and
exact length, then stream-admits every page plus the complete payload digest
before serving any output. Every cache-miss page is revalidated against
the receipt-bound digest. A cached immutable valid page remains the exact
snapshot even if backing bytes are later changed. Gather validates all row IDs
before loading pages, preserves order including repeats, and returns no
partial vector if a page is corrupted. The empty request is valid.

At most two 16 KiB pages are retained in cache; a request has at most
256 stable row IDs. Digest metadata, transient output/return bytes, Python
object overhead, and OS cache are separate. The reader never creates a
full dense weight field in its process. The writer and upstream base/frame
are separate, and not claimed to have decreased memory usage.
  
Six isolated synthetic correctness tests passed locally: exact cross-page
and repeated rows, LRU bounds, upstream source pins, all-ID prevalidation,
publication refusal, corruption and post-admission mutation. Synthetic
signed zero and NaN bit patterns test storage fidelity only, not valid
learning state. Repository-wide three-platform CI is required before
merging. No runtime integration, actual model state, human data, timing, or
accelerator run is claimed by the correctness tests.

A separate Linux synthetic reader working-set measurement completed four
retained matched fresh-process pairs after one discarded pair. Both arms
read the same immutable 1,048,576-word dense file on ext4 (4,202,580
bytes including container metadata), validated every page and the full
payload, and produced identical output for 128×64 requests per child.
Dense retained weight bytes fell from 4,194,304 to 32,768 (99.21875%),
with 256 misses, 7,936 hits and 254 cache evictions; all retained
pairs had 4,177,920–4,182,016 fewer bytes of peak process RSS. Traced
allocation peaks were 4,215,112 versus 54,377 bytes. This qualifies only
the tested synthetic reader working set, not engine or system RAM.

Future separate qualification may compare the same group order and FP32
transport against the original in a bounded frozen-inference experiment,
then measure fresh-reader working-set peak in paired child processes.
The file stores 4*T independent weight bytes plus metadata: no compression,
total-system RAM reduction, SSD throughput, live training, or 10B-scale
operation is established by these results.
