# Hemibrain v1.2: observed convergence outside KC/MBON

**Evidence class: observed structural adjacency, not physiological or cognitive validation.** This report records a single completed, bounded offline analysis of the same already validated Janelia FlyEM Hemibrain static traced-adjacency export v1.2 documented in [the structural intake report](HEMIBRAIN_V12_STRUCTURAL.md). The source is adult Drosophila, not human anatomy. Attribution and release identity are given in [HEMIBRAIN_V12_STRUCTURAL.md](HEMIBRAIN_V12_STRUCTURAL.md): Scheffer et al., *A connectome and analysis of the adult Drosophila central brain*, eLife 9:e57443 (2020); Janelia identifies Hemibrain as CC-BY.

The original prospective protocol was frozen before source interpretation. Exact previously validated source/roster identity and prior global unique-pair structural QC were checked before accepting the result. Literal case-sensitive source type prefixes PAM and PPL1 identified two disjoint labeled groups, satisfying the prespecified roster gate. **Every** KC or MBON prefix vertex was excluded as source and target, not merely the earlier selected 80-vertex subset. This is a descriptive label-based classification; it does not imply measured neurotransmitter sign, biological class accuracy, or representative/independent samples.

## Frozen measured result

| Roster measure | Count |
|---|---:|
| All distinct roster vertices | 21,739 |
| PAM-prefix sources | 301 |
| PPL1-prefix sources | 16 |
| Excluded KC-prefix vertices | 1,927 |
| Excluded MBON-prefix vertices | 68 |
| Other non-KC/MBON vertices | 19,427 |
| Total eligible non-KC/MBON target vertices (includes eligible source groups) | 19,744 |
| Original full-source distinct positive directed rows | 3,550,403 |
| Original full-source contacts (literal multiplicity) | 14,329,229 |

| Source-label stratum | Eligible positive directions | Eligible contacts | Distinct source vertices with eligible support | Boundary directions into excluded KC/MBON | Boundary contacts |
|---|---:|---:|---:|---:|---:|
| PAM | 11,567 | 24,864 | 301 | 57,440 | 126,077 |
| PPL1 | 8,165 | 42,228 | 16 | 9,528 | 50,548 |

The eligible direction counts sum to 19,732. Boundary counts were retained separately and never admitted to the convergence graph.

| Mutually exclusive eligible target category | Count |
|---|---:|
| PAM positive observed support only | 278 |
| PPL1 positive observed support only | 1,738 |
| **Positive observed support from both** | **1,282** |
| Neither group has observed positive support in this export | 16,446 |

These four categories sum to 19,744. Of the 1,282 common targets, 704 had at least two distinct positive presynaptic identities from each source group: a subset, not additional targets. The total cross-class distinct presynaptic source-pair–target incidence count is 36,477. It is the sum of products of the distinct source counts at each eligible target, not a count of independent neurons/synapses or statistical samples. Repeated contact multiplicity does not increase the distinct source-pair incidence.

The sole actual direction CSV interpretation validated all positive row endpoints, reproduced the full source denominators, independently rejected duplicate eligible directions, and cross-checked the two class-specific streaming counts against separately accumulated target-to-source sets for all 19,744 eligible vertices. All 301 PAM and 16 PPL1 labeled sources had some eligible positive outgoing support. Six original fabricated roster checks and eight original fabricated graph checks passed before the actual interpretation. The frozen actual CPU run completed in 7.626 seconds at peak RSS 63,892 KiB under its prespecified 120-second and 160-MiB resource caps. These are historical measurements of that run, not performance results for the extracted portable module.

## Portable arithmetic extraction

The new [evaluation module](../evaluation/hemibrain_convergence.py) accepts caller-provided CSV text iterators and prior expected roster, direction and contact denominators. It returns aggregate counts only and performs no file access, source acquisition, network operation, raw export, or execution on import. It preserves the original membership and exact tally arithmetic, including:
- literal positive ASCII decimal fields, expected column headers and row extents;
- roster gates, disjoint source prefixes and scope over all non-KC/MBON targets;
- complete endpoint and positive row/contact accounting;
- independent duplicate refusal for eligible pairs; per-target class counts checked against separately collected source sets;
- separate boundary counts and explicit neither-observed states.

The original actual-source admission, byte and global uniqueness checks and platform-specific process limits were performed separately. They are not replaced by this portable arithmetic function. On arbitrary caller-provided CSV it cannot establish provenance or global uniqueness (especially outside the eligible subgraph). It reports `source_provenance_verified: false`; the historical accepted source result remains distinct. The portable implementation adds early bounded input counts and a cooperative monotonic wall deadline (at most 120 seconds), checking it through roster, direction and target iteration. It cannot interrupt a blocked caller iterator and does not impose a portable process-level RSS or CPU quota. Callers remain responsible for independently qualifying exact source bytes, confirming prior global unique-pair evidence, and bounding I/O and process resources. There is no source-admission CLI.

All 7 new independent fabricated unit tests passed locally in the standard-library fixture environment. They verify tally conservation, positive-row multiplicity, every excluded prefix, eligible source-to-source targets, empty support, roster admission order, invalid endpoints/duplicates/denominators, and cap refusal. CI must run only fabricated inputs. The actual qualified source was not read or interpreted again while preparing this extraction.

## Limits

Contact counts are exact observed multiplicities and not conductances, synaptic efficacy, delays or physiology. Neither-observed means there was no matching positive support in this export; it does not establish anatomical absence or no causal influence. The unequal source population sizes must be retained in any future analysis. The result establishes literal observed structural convergence in this bounded adult fly export, not a biological convergence function, neural response, neurotransmitter sign, plasticity, whole-brain coverage, human-like reasoning, runtime integration, or model promotion. No previous gate or negative result is reclassified.
