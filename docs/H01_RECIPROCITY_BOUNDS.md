# H01: what do layer counts say about reciprocal segment pairs?

A count in each direction between two soma layers does not show that the
directions have the same endpoints. For example, fold A has 31 observed
L2→L3 directions and 11 L3→L2 directions. The two sets could share anywhere
from zero to 11 *unordered segment pairs* from those bin counts alone.
Here a **reciprocated dyad** means two distinct segments for which **both**
directions were observed in the retained export. It is not a physiological
feedback loop.

| Within-fold published counts | A | B |
| --- | ---: | ---: |
| Distinct directions with both soma layers known | 268 | 256 |
| Directions omitted from the labelled matrix (one or both unknown) | 13 | 6 |
| Matrix-only interval, six fine layers | 0–118 | 0–115 |
| Matrix-only interval, five layers (L2/L3 merged) | 0–130 | 0–124 |
| Upper bound for reciprocal dyads across *all* retained directions | 24 | 19 |
| **Fully labelled reciprocal dyads after the endpoint-count bound** | **0–23** | **0–18** |

The coarse matrix preserves the direction count but loses information. Knowing
how many segments are actually endpoints tightens the interval much more here.
The final intervals are necessary bounds, not estimates or confidence intervals.
Their endpoints need not be attainable after other source constraints. In
particular, zero as a lower bound is **not** an observation of zero reciprocity.

## Derivation

For different layers with `n_i,n_j` participating segments, `K=n_i*n_j`
possible unordered pairs support `a` forward and `b` reverse directions.
Their intersection has size `max(0,a+b−K)..min(a,b)`. Within a layer,
`K=n_i*(n_i−1)/2` excludes self-pairs. Among `d` observed directions the
possible reciprocated-dyad count is `max(0,d−K)..floor(d/2)`. Add the
bounds over the disjoint unordered layer bins; do not combine folds.

With `E` distinct directions, `R` reciprocated dyads cover only `E−R`
distinct unordered pairs. If all `V` counted vertices participate, they
require at least `ceil(V/2)` pairs. For the fully labelled projection, let
`L` be the number of labelled participants, `B` the labelled→labelled
directions and `S` the number with exactly one labelled endpoint. Those
`S` directions cover at most `S` distinct labelled participants, leaving
at least `max(0,L−S)` to cover with the `B` directions. Thus the labelled
reciprocity count is no more than `B−ceil(max(0,L−S)/2)` and cannot exceed
the all-direction or fine-matrix upper bound. For A: `L=500, B=268, S=11`
gives 23. For B: `L=477, B=256, S=2` gives 18.

## Source and scope

This is offline arithmetic over the [published aggregate](../data/empirical/h01/h01_disjoint_soma_layer_summary.json),
reusing the [verified ledger](H01_LAMINAR_EVIDENCE_QUOTIENT.md). The
[intake code](../data/microconnectome/h01_disjoint_soma_layers.py) counts
participating vertices as the union of endpoints in each retained fold.
The pinned source has zero self-directions in both folds; changing its pin
requires reassessing that premise. Use distinct directed segment pairs, **not**
site-pair annotation multiplicity. [Upstream attribution and limitations](H01_DISJOINT_SOMA_LAYERS.md)
still apply: the disjoint folds come from one partial human sample; an unobserved
reverse direction in a shard is not biologically absent. The bounds do not
establish single-neuron identity, synapse location, sign, weight, delays,
functional recurrence, or readiness to activate an agent circuit.

```sh
python -m data.microconnectome.h01_reciprocity_bounds
python -m pytest -q tests/test_h01_reciprocity_bounds.py
```

The tests enumerate the 4,096 fabricated simple directed graphs on four
vertices, verify all 225 count tables for a two-by-two vertex partition,
check endpoint bounds with missing-layer labels, and freeze the two aggregate
results. No downloads, raw rows, new subjects or simulation are involved.
