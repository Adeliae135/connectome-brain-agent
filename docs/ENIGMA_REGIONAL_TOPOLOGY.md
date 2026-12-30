# Regional support in the ENIGMA HCP group connectome

This is a description of **one 82-region group matrix** distributed by the
ENIGMA Toolbox, not a reconstruction of an individual's brain. Of 3,321
possible unordered region pairs, **1,190** have positive support under the
source's existing processing. Positive support means that the published
transformed strength is greater than zero; a zero does not establish
anatomical absence.

## Data and counting rule

The input was the Desikan–Killiany cortex plus subcortex structural matrix
from [ENIGMA Toolbox v3.0.1](https://github.com/MICA-MNI/ENIGMA/tree/4f4ff060aed4ce66e181988116385d5a21b47cd8),
derived from HCP diffusion tractography using SIFT2 weighting, distance-dependent
thresholding and a log transform. The exact log transform and strength units
were not established. No magnitudes were fitted, no threshold was selected,
and no missing connection was imputed. The admitted matrix was symmetric,
nonnegative, finite and had a zero diagonal. Matrix symmetry makes the
representation undirected; by itself it says nothing about bilateral
anatomical symmetry.

The frozen plan counted all positive non-self pairs once. LC and RC are the
34 left and 34 right cortical regions; LS and RS are the seven left and seven
right subcortical regions. The source order and exact contralateral label
suffixes determined the matching.

| Blocks | Positive pairs | Possible pairs |
|:---|---:|---:|
| LC–LC | 254 | 561 |
| LC–RC | 195 | 1,156 |
| LC–LS | 147 | 238 |
| LC–RS | 54 | 238 |
| RC–RC | 248 | 561 |
| RC–LS | 65 | 238 |
| RC–RS | 151 | 238 |
| LS–LS | 20 | 21 |
| LS–RS | 35 | 49 |
| RS–RS | 21 | 21 |
| **Total** | **1,190** | **3,321** |

Within-hemisphere pairs account for 841/1,640 positive/possible, and
between-hemisphere pairs for 349/1,681. The corresponding counts by tissue
are cortex–cortex 697/2,278, cortex–subcortex 417/952 and
subcortex–subcortex 76/91. All 82 vertices belong to one component, with no
isolates. Degree ranges from 6 to 59 (median 26, mean 2,380/82 = 29.0244).
The degree sum of 2,380 counts each positive pair twice.

## Paired support and the exact control denominator

The contralateral mapping exchanges partners in both directions. Of 3,321
slots, **41** map to themselves: exactly one slot per homolog pair. They
are excluded from mirror scoring; 29 are positive. The remaining 3,280
slots form **1,640 two-slot orbits**, not 3,280 independent comparisons.
Among these orbits there are 459 double-positive, 938 double-zero and 243
discordant. Thus:

- Support Jaccard: **459/(459 + 243) = 0.653846**.
- Agreement: **(459 + 938)/1,640 = 0.851829**. This includes double zeros.
- Positive-pair accounting: **2 × 459 + 243 + 29 = 1,190**.

The controls independently rotate the ordered right cortical and right
subcortical partner lists; left region order stays fixed. Enumerating all
34 × 7 combinations except the identity gives **237 alternative pairings**.
Each excludes its *own* 41 self-mapping slots (4–28 positives depending on
the shift) and compares its own 1,640 nontrivial orbits.

| Score | Actual labels | Control min / median / max | Below / tied / above actual |
|:---|---:|:---|:---|
| Support Jaccard | 0.653846 | 0.245243 / 0.292308 / 0.582313 | 237 / 0 / 0 |
| Agreement | 0.851829 | 0.564634 / 0.605488 / 0.812805 | 237 / 0 / 0 |

Both scores were defined for all 237 controls. The limited shift family
preserves hemisphere and broad tissue class. These are not 237 subjects,
a random permutation null, a p-value, or evidence of independent replication.

## What this does and does not establish

The observations describe support in this thresholded group atlas only.
They do not establish neuron-to-neuron links, axon or synapse counts, direction,
excitation/inhibition, conductance, delay, causality or measured activity.
They do not validate a neural circuit, a learning rule, a predictive model
or an individual-level or population-level effect.

`evaluation.enigma_regional_topology.summarize_support` exposes the counting
step only. It accepts an already-admitted boolean support matrix and ordered
labels, with at most 34 cortical and seven subcortical pairs. It rejects
strengths, non-boolean entries, asymmetry, self-loops and inconsistent
labels. It cannot perform acquisition, verify an upstream raw source, or
promote a new observation to the status of this result. The code uses the
actual number of excluded fixed slots in its explanatory text; the original
runner's wording hard-coded 41, correct only for the full atlas. Zero-union
Jaccard stays undefined. Integer numerator/denominator pairs are preserved.
Unit tests use invented labels and edges only. The port was also compared
with the frozen counting code on 214 fabricated graphs; no actual source
matrix was reread or rerun for this integration.

## Attribution and use conditions

Source: Larivière et al., [The ENIGMA Toolbox: multiscale neural
contextualization of multisite neuroimaging datasets](https://doi.org/10.1038/s41592-021-01186-4);
see the [ENIGMA HCP connectivity documentation](https://enigma-toolbox.readthedocs.io/en/latest/pages/05.HCP/).
The group derivative is based on Human Connectome Project data provided by
the WU-Minn Consortium (David Van Essen and Kamil Ugurbil, principal
investigators; award 1U54MH091657), with support from the NIH Blueprint
for Neuroscience Research and the McDonnell Center for Systems Neuroscience
at Washington University.

Use of HCP-derived data remains subject to the
[WU-Minn HCP Open Access Data Use Terms](https://humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms):
observe applicable institutional requirements, do not attempt to identify or
contact participants, retain required acknowledgments and cite relevant methods,
and pass on the applicable terms when sharing derivatives. The toolbox's
software license does not replace the data-use terms. This repository
addition contains aggregate counts and summaries only, not the source
matrix, its individual edge values, subject data or credentials.
