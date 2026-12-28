# Fish1 TEN full-query structural evidence sensitivity (actual CPU result)

## Provenance and qualification

This is the previously acquired, generation-pinned Fish1 TEN analysis archive
([paper-data release](https://fish1-release.storage.googleapis.com/paper.html),
[data policy](https://fish1-release.storage.googleapis.com/data_policy.html),
[associated preprint](https://doi.org/10.1101/2025.06.10.658982)).
The source is larval zebrafish, not human. Provider policy permits scientific
analysis with citation; do not infer the archive's license from the paper.
The original archive remains owner-private. No new acquisition, source
provider request, external model, GPU, or shared compute was used.

The [prospective protocol](../data/empirical/fish1_static/ten_full_query_research_archive/PROTOCOL.md)
was frozen before this source run. The actual experiment rechecked the exact
prior [pair comparison](FISH1_TEN_PAIR_CROSSCHECK.md) as admission, then used
all 720 eligible outgoing-query vertices. This is a different question from
the [two-vertex recurrent model](FISH1_TEN_RECURRENT_REFERENCE.md) and
[HMI one-step transport screen](FISH1_HMI_PACKED_FRONTIER_ACTUAL.md); the prior
experiment's 64-vertex selection cap and outcomes remain unchanged. No new
selection, no topology modification and no physiological parameter.

- Source TEN ZIP: 3,487,626 bytes, object generation 1777086199106112,
  SHA-256 `fa18e512cdf4eaceb195ae0ee4b9812ec0c85b3a0a20969a085ac38b2da4fe92`.
  The exact input's SHA/MD5 and its private storage container's integrity
  were rechecked before and after; no changes occurred.
- Prior aggregate SHA-256
  `166cb0b9705673fc4a9ce993e08cc5cacf51b5c94a67f7f395ea36c61167a72d`.
- The exact [public actual receipt](../data/empirical/fish1_static/ten_full_query_sensitivity_actual.json)
  is 8,089 bytes, SHA-256
  `dc1e59600cbade3d588b6ebfb1d6b5c438ec7a06b0b75fa7be2d9871a6c91e03`.
  The public receipt includes only pooled counts, source-level integrity
  pins, software/runtime and resource records. Source graph, raw identifiers,
  per-edge counts, exact private graph/slot bindings and private container
  identities are not published.

## Actual source-structural evidence

Both arms use the same 720 exact eligible-query vertices, including any
induced isolates. Strict A requires the exact positive directed pair in both
same-archive tables and equal literal row multiplicity. Supported B includes
all directionally supported internal pairs, retaining the source-view
count discrepancy as provenance, never as a numerical synaptic weight.

| Internal ordered-pair source category | Pairs | Outgoing entries | Size rows |
| --- | ---: | ---: | ---: |
| Both-positive equal multiplicity (strict A) | 1,411 | 2,101 | 2,101 |
| Both-positive unequal multiplicity (B minus A) | 37 | 69 | 123 |
| All both-positive supported (B) | 1,448 | 2,170 | 2,224 |
| Outgoing-only positive | 0 | 0 | 0 |
| Size-only positive, excluded from both arms | 698 | 0 | 909 |
| Neither positive observed | 516,254 | 0 | 0 |

All categories conserve 518,400 potential ordered internal pairs, including
720 self pairs (none positively observed), without combining the two source
multiplicities. **Neither positive observed is not anatomical absence.**
The 89 missing-query rows are excluded identities, not filled with empty
rows. Of 12,169 original outgoing positives, 10,721 remain positive boundary
pairs outside the internal population: 189 target missing-query identities,
10,532 target identities not listed as query rows. Those observations are
preserved in boundary counters, not silently omitted as negative edges, and
the 698 size-only internal observations are not used to fill the graph.

## Actual structural sensitivity and transport exactness

Run on the same full vertex set in both evidence arms. Independent directed
set BFS measures the shortest **positive** hop path, including an explicit
cycle return to the starting vertex rather than counting zero-length identity.
The three SCC partitions (iterative Kosaraju, SciPy SCC, mutual reachability)
and transpose reference agree exactly. Every sorted destination vector and
new frontier matches for active CSR, prepared hybrid, packed and true dense
Boolean transport. A hop is one abstract observed-edge traversal, not a
millisecond, physiological delay, firing step, or inference token.

| Metric | Strict A | Supported B |
| --- | ---: | ---: |
| Directed pairs | 1,411 | 1,448 |
| Strong components | 628 | 618 |
| Nontrivial components | 4 | 4 |
| Largest strongly connected component | 90 | 95 |
| Vertices with observed positive return | 96 | 106 |
| Positive reachable ordered pairs | 44,464 | 48,623 |
| Positive reachable nonself pairs | 44,368 | 48,517 |
| Max positive shortest hop | 18 | 18 |
| All deterministic seeds checked | 720 | 720 |
| Frontier expansions | 3,804 | 3,881 |
| Exact method comparisons | 15,216 | 15,524 |
| Method mismatches | 0 | 0 |

The 37 unequal-count but directionally supported edges change observed
reachability materially: **4,159 additional positive reachable ordered
pairs, of which 4,149 are nonself and ten positive returns**. This is a 9.35%
increase relative to the strict graph's 44,464 positive reachable pairs.
On the common set, 2,602 shortest positive hops decrease, 41,862 stay equal,
and none increase. Twelve strict SCCs participate in merges into two
supported SCCs; no strict SCC splits. Ten additional vertices enter
nontrivial SCCs while the largest component grows from 90 to 95. These
numbers quantify sensitivity to retaining a count-discrepant positive stratum,
not evidence of independently validated new biological connections.

All 30,740 executed method comparisons and 5,776 empty/full/disconnected
control comparisons are exact; no difference hidden by a tolerance or
selection. The source views share the same archive and likely upstream
provenance. An independent numerical algorithm is not independent
anatomical or functional evidence. The results do not qualify physiological
signs, efficacy, physical delays, recurrence of biological neural activity,
production AdEx, learning, cognition or human inference. No model or runtime
default was changed.

## Reproducibility and review scope

The actual source run completed once on a free Dot CPU (Linux x86-64, Python
3.12.16, NumPy 2.3.5, SciPy 1.17.0); the exact receipt records the package
metadata pins. The child wall time was approximately 3.24 s, full supervised
run approximately 3.91 s, peak observed process RSS/HWM 79,773,696 bytes,
with no watchdog stop. This is resource accounting only, not a performance
benchmark. The one-shot supervisor enforced a 180 s total wall budget,
a sampled 1 GiB RSS/HWM hard-stop and a 2 GiB address-space cap; the child
also checked peak RSS. The owner-private exact code-only freeze and private
actual binding receipt preserve the supervisor, launch and before/after
integrity checks. Private container identities and actual launch paths are
not part of this repository.

The exact [historical implementation](../data/empirical/fish1_static/ten_full_query_research_archive/fish1_ten_full_query_sensitivity.py.txt)
and [historical synthetic fixture](../data/empirical/fish1_static/ten_full_query_research_archive/test_fish1_ten_full_query_sensitivity.py.txt)
are archived verbatim as inert text files, not installed scripts, and are
bound to the prospective protocol. They depend on a precisely pinned
Linux CPU package environment and use Linux resource accounting, so they
are intentionally not imported on Windows or macOS or used by production
runtime. Their SHA-256 values are respectively
`ba90a22f5bc861f1315fa5b250ecd52643c35e60a7e65a1613cd6be6e783533a` and
`d58859a1939154251045d5278abe3b14326791a9ff1a2e6c7e8d867ea5a15dc6`.
The only publicly committed executable check for this result is the small,
portable, standard-library archive guard. It independently verifies
exact report/source-archive bytes, pooled denominators, monotonic nesting,
zero mismatches, immutable scope and nonpromotion flags. Twenty-five local
synthetic checks (including supervisor safeguards) passed before the one
actual source run. The public archive guard does not access any source
archive, execute the inert historical files, or perform a second real
experiment.

```sh
python -m unittest discover -s tests -p test_fish1_ten_full_query_actual_report.py
```

A new functional proof would require independently provenance-matched
anatomical and measured neural response evidence with qualified physiological
parameters; the current evidence supports only source-view structural
sensitivity and exact unsigned research transport.
