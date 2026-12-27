# Human AAL rank-affinity holdout: actual normalized-only receipt

## Exact source and scope

Root ran the frozen three-training/two-held-out protocol on the five
previously verified original normalized human AAL probabilistic
tractography matrices and ordered 90-region atlas labels. Data DOI
10.17605/OSF.IO/YW5VF; paper DOI 10.1038/s41597-022-01596-9, CC BY 4.0.
The original manifest, corrected parser, and prior aggregate acquisition
QC were checked exactly. Normalized descriptive QC was unchanged;
zero raw Count, MRI, clinical or demographic files were opened.
The original raw-count integer-semantic failure and lack of
raw-count/probability equivalence remain unchanged.

The actual aggregate receipt is
`data/empirical/osf_human_aal/rank_affinity_holdout_actual.json`,
8,477 bytes, SHA-256
`67f2db9526855d4737de67f14c162482c591a59c6d3e0b599dc38b78b70dfbbe`,
Git blob `a890b405d55b438d78ac63a3496fc3f4877287b1`.
The exact protocol source script blob is
`3a795ddb396a19c1396c5107d74243c6dfbddde7`. The frozen private
training-template membership digest is
`fb6ca9135d393b787e8ae4dcd88e84cf5d03e89f2723cc3d0b646d05898ccefb`.
The train-only template was frozen before accessing slots 4 and 5;
no post-held-out adjustment or tie-breaking was applied.
No region membership lists, raw matrices or demographic data are published.

## Actual eligibility and conditional comparison

The 3 training matrices, exact median consensus, and both held-out
matrices each had 90 individually eligible rows for their positive
nonself top-five memberships. **However, the global popularity baseline
had an exact cutoff tie on 84 of 90 source rows.**
Those rows were excluded by the predeclared protocol, not assigned an
arbitrary target or counted as misses. Therefore only **6/90 rows
(6.67%)** per held-out matrix are jointly comparable between both
predictors and the held-out target membership. The measures below have
a denominator of 6 rows × 5 targets = 30 target slots per held-out,
not 90 × 5.

| Reserved manifest slot | Common eligible rows | Consensus shared targets | Popularity shared targets | Consensus hit fraction | Popularity hit fraction | Consensus more overlap |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 6/90 | 24/30 | 1/30 | 80.00% | 3.33% | 6/6 rows |
| 5 | 6/90 | 23/30 | 2/30 | 76.67% | 6.67% | 6/6 rows |

The analytic uniform nonself chance is 25/89 expected shared targets
per row, or 5/89 = 5.62% expected hit fraction. It is not a
degree-matched biological null. Consensus mean Jaccard over the same
six common rows was 44/63 (0.6984) and 337/504 (0.6687), against
popularity 1/54 (0.0185) and 1/27 (0.0370), respectively.

These positive descriptive directions apply **only to the six common
eligible rows** in each reserved matrix, not the other 84 rows,
all 90 regions, the population, or an independent external sample.
The two held-out positions belong to one small, first-five convenience
sample of the source cohort. The fixed split and baseline tie rule
were applied as specified; no baseline tie-breaking or alternative
threshold is retroactively fitted to these disclosed held-outs. An
independent prospective comparison with a properly qualified wider
baseline and additional source observations would be needed to support
a broader claim.

## Qualification

This is a narrowly conditional, same-cohort regional rank-affinity
diagnostic, not measured axons, directional physical pathways, synapses,
physiological weights, inference ability, or a human microconnectome.
The directional comparison describes sampling seed→visited-region
tractography membership. Matrices were not symmetrized, renormalized,
or repaired. No model integration or biological validation is
established, and defaults remain unchanged.

Ten protocol synthetic tests passed before root's actual run. The
exact actual aggregate receipt guard
`tests/test_osf_aal_rank_affinity_actual_report.py` passed four
receipt-only CPU tests: exact byte pin, arithmetic reconstructed from
the overlap histograms, rational chance/Jaccard/hit fractions, narrow
denominator and raw-count-failure invariants, and tamper refusal.
This is a verification of the recorded receipt, not a second biological
measurement.
