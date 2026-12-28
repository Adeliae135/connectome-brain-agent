# H01 directed laminar evidence query

**Structural evidence only; not a neural circuit or a physiological projection
prior.** This query adapter operates on the existing
[H01 source soma-layer evidence quotient](H01_LAMINAR_EVIDENCE_QUOTIENT.md).
It does not access new raw files, add graph connections, alter the anatomical
schema or activate the runtime. The original source attribution, provenance
and failed spatial-control qualification remain unchanged.

## Directed evidence lookup

A consumer can request one ordered pair of soma-layer labels in exactly one
fold, on either the original six-label source axis or the existing five-label
anatomical schema axis. In source resolution, L2 and L3 remain distinct. In
schema resolution, the explicit L2+L3 quotient uses L2/3.

The query reuses the original exact source-byte and imported-schema verification
before reading a count. It returns:

- The fold, resolution, pre-soma layer and post-soma layer of the requested
  direction; observed directed segmentation-pair count and site-pair annotation
  record count are separate.
- Exact contributing original fine bins, including zero values. Endpoint
  participant counts describe sample segments, not population sizes.
- For positive **schema-resolution** bins, a reference to the existing typed
  derived evidence-only connection and its two layer bucket IDs. Fine bins
  never inherit a coarse connection ID.
- The full fold coverage ledger and unlocalized count totals, separate from the
  selected bin. No unknown-endpoint, excluded-component or cross-fold counts
  are redistributed.

Three statuses distinguish a positive observation, an unobserved aggregate bin
with both endpoint labels represented, and a zero bin whose endpoint layer is
unrepresented. Neither kind of zero establishes anatomical absence. No
connection or physiological sign, efficacy, delay, synapse count, population
size, connection probability or region registration is inferred. Opposite
directions are separate aggregate observations, not proof of reciprocal
individual synapses; aggregate self-bins do not establish neuronal self-loops.
Mixed source/schema labels, unknown-label requests, invalid folds and changed
source provenance are refused.

## Reproduce on published aggregates

```sh
python -m data.microconnectome.h01_laminar_query --fold A --resolution source --pre L2 --post L3
python -m data.microconnectome.h01_laminar_query --fold A --resolution source --pre L3 --post L2
python -m data.microconnectome.h01_laminar_query --fold B --resolution schema --pre L2/3 --post L4
python -m unittest discover -s tests -p test_h01_laminar_query.py -v
```

The Python entry point is
`query_verified(repo_root, fold=..., resolution=..., pre_layer=..., post_layer=...)`.
It is a read-only inspection API, not a runtime compiler or an instruction to
alter the current connectome routing.

For the exact original public aggregates:

| Fold | Resolution | Pre | Post | Directed segment pairs | Site-pair records |
|---|---|---|---|---:|---:|
| A | Source | L2 | L3 | 31 | 32 |
| A | Source | L3 | L2 | 11 | 11 |
| B | Source | L2 | L3 | 28 | 28 |
| A | Schema | L2/3 | L2/3 | 167 | 171 |
| B | Schema | L2/3 | L2/3 | 163 | 164 |
| B | Schema | L2/3 | L4 | 10 | 10 |

In fold B, source L2→L4 is unobserved (0/0); the 10/10 schema-bin
observations come from L3→L4. Source L1→L4 is also 0/0, but L1 has no
participating source segments. Those zeros must not be treated as identical
biological evidence.

The tests independently enumerate all 122 ordered source/schema bins across
both folds against the original matrices and the published quotient, checking
the exact contribution list, direction, fold, denominator and derived
connection reference. They also check refusal, immutable provenance, unknown
physiology, detached reports and the distinction between unobserved and
unrepresented bins. This is deterministic structural bookkeeping over the
existing aggregate, not new H01 raw replay, source-level validation, physiological
validation, cross-specimen inference or model promotion.

The next functional integration still requires separate verified region
registration, cell identity, synaptic physiology and held-out activity.
