# Human cortical neuronal morphology pilot

## Source and permitted scope

NeuroMorpho.Org (RRID:SCR_002145), release 8.8 (2026-11-20) as observed
2026-12-23, Allen Cell Types archive, public standardized CNG SWC records
NMO_102399, NMO_102400, NMO_102401, NMO_102402.
The record-listed reference is Koch & Jones (2016),
[Big Science, Team Science, and Open Science for Neuroscience](https://doi.org/10.1016/j.neuron.2016.10.019).
Required repository attribution: Tecuatl C, Ljungquist B, Ascoli GA (2024),
[Accelerating the continuous community sharing of digital neuromorphology data](https://doi.org/10.1096/fba.2024-00048),
FASEB BioAdvances 6(7):207–221.
[NeuroMorpho Terms of Use](https://neuromorpho.org/useterm.jsp)
identify CC BY 4.0 and require use of their API/direct SWC URLs with proper
citation. [Allen terms](https://alleninstitute.org/legal/terms-of-use)
also apply to source research; limit our pilot to noncommercial
research. No raw SWC redistribution or model training is undertaken.

The BIL L1 collection [10.35077/g.606](https://doi.org/10.35077/g.606)
metadata was reachable, but four public download directories returned
HTTP 503; no BIL traces were obtained. This pilot uses the independent
public NeuroMorpho.Org source instead. First four human results of the
documented API query (page 0, size 4) fixed before opening coordinates,
no substitution. These are distinct reconstruction IDs, not necessarily
distinct donors. Their source annotations identify human neocortex;
we did not inspect or retain individual demographics.

Reacquisition uses only four explicit numeric IDs and the documented
[standardized CNG path](https://neuromorpho.org/myfaq.jsp?id=qr14),
with an identified user agent, no retries or redirects, and at most
2 MB per file / 4 MB total. Source metadata, exact byte counts, and
locally computed SHA-256 are checked. These are **locally established**
content pins, not hashes provided by the archive. The observed release
label is not an immutable API version; changed content will fail closed.
No original/raw file or log endpoints are used.

## Actual result (2026-12-23)

All four files were retrieved and validated. A standardized SWC is a
rooted tree of traced samples, with micrometre coordinates and radii
([SWC specification](https://github.com/INCF/swc-specification),
[NeuroMorpho standardization](https://neuromorpho.org/StdSwc1.21.jsp)).
Preserve the declared unit scale of 1; require a unique soma root,
finite positions, positive finite radii, unique node IDs, known types,
and parent ID smaller than child ID (which excludes cycles).
Every parent must exist, and all soma nodes must connect through soma.
Lengths are sums of Euclidean parent-to-child segments with non-soma
child, including soma-to-neurite segments. Branch nodes are non-soma
nodes with at least two children; terminal nodes have no children.
These definitions are our measured tracing metrics, not provider
L-Measure output.

| NMO ID | SWC nodes | Tree edges | Branch nodes | Terminal nodes | Neurite length (µm) |
|---|---:|---:|---:|---:|---:|
| 102399 | 1,498 | 1,497 | 15 | 18 | 1,674.334519 |
| 102400 | 10,451 | 10,450 | 69 | 79 | 13,121.273445 |
| 102401 | 17,992 | 17,991 | 105 | 113 | 21,365.381528 |
| 102402 | 17,159 | 17,158 | 120 | 125 | 20,480.675672 |
| Total | 47,100 | 47,096 | 309 | 335 | 56,641.665164 |

Total verified bytes: 1,931,061. Zero zero-length edges and zero
non-soma neurite-type transitions. All four SWC trees contain traced
axon and basal dendrite, three contain apical dendrite. In the source
metadata the first two have complete dendrites and incomplete axons;
the other two have moderate dendritic and axonal integrity. This
sample is not representative of the human cortex, and these geometry
segments are **not synapses**, nor do they connect separate neurons.
CNG coordinates are standardized, not native spatial brain registration.
No claim of specimen correspondence with DANDI or WHB taxonomy,
physiological parameters, inferred neurotransmitter sign, or model
integration.

## Reproduce

```sh
python -m data.empirical.human_morphology.verify_swc \
  --noncommercial-research --output artifacts/human-morphology.json
```

Standard-library implementation. The targeted public CI independently
reacquires just these four pinned reconstructions and compares the
aggregate result to the registry. Only derived metrics are uploaded,
never the original traces or demographic records.
