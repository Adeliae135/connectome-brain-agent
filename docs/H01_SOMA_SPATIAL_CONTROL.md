# H01 soma-layer contrast under a conditional spatial control

This is a follow-up diagnostic on **previously disclosed** H01 soma-layer results, not a fresh specimen, holdout, anatomical proof or model upgrade. The prespecified [protocol](H01_SOMA_SPATIAL_CONTROL_PROTOCOL.md) fixed case selection, matching, qualification and interpretation before inspecting source soma coordinates. H01 public release (Google Research and Lichtman Laboratory, Harvard University; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) was reused from its already acquired, source-pinned local files. Raw site, segmentation and soma identifiers, coordinates and individual case-control assignments stay private.

We independently reran the preceding two-fold raw-source analysis and reproduced its complete aggregate SHA-256 `6591fd38b9816df2612539adb3d366af3d914642be2fa090500c1677e0ec20ae`. The spatial script then reparsed both original Avros, verified original source extents, hashes, unique site pairs, exact prior component selection and each complete fold summary before joining each exact source soma row. No processed edge cache, new endpoint access or raw data export was used.

## Coordinate boundary and control design

The cached C3 viewer and synapse metadata each state axis units (8, 8 and 33 nm) for their own coordinate space. They do **not** explicitly establish the soma CSV's coordinate units or a shared transformation to those spaces. Therefore no physical distances, coordinates in micrometers, atlas registrations or cortical distances are claimed. The control uses only absolute separation ratios **within the same CSV columns**. On a common frame with unknown but fixed positive per-axis scales, constraining each coordinate-axis ratio to [0.75, 4/3] also constrains its Euclidean-norm ratio to that interval, without assigning units. It does not prove the shared frame, account for nonlinear distortions or equalize orientations, cortical depth, axon length, arbor overlap, or true geodesic distances.

For each observed directed pair, the control retains its exact presynaptic segment, morphology of the postsynaptic endpoint, and fold membership; it selects a different target without a direction observed in either pinned shard. A control pair is **not a verified biological nonconnection**. Matching uses only these identities, coordinate separations and availability of unambiguous layer labels, not the values of those labels. Each ordered control direction is used at most once; individual vertices can recur. The algorithm is deterministic, candidate-count-first, and nearest by the preregistered log-ratio cost with fixed tie-breaks. The test suite checks invariance to input order and layer-label renaming.

## Actual results

**The preregistered matching coverage gate failed in both folds.** All 524 prior labeled nonself observed directions had finite, noncoincident soma triples and matched the exact original identity. Yet only 101 cases had a suitable control using the frozen eligibility rules. No control assignment was lost to competition in this dataset. Both folds passed the coordinate completeness, residual within-axis balance, and matching invariance checks; neither achieved at least 100 matches and 50% case coverage.

| Conditional within-CSV diagnostic | A | B |
| --- | ---: | ---: |
| Coordinate-complete observed direction cases | 268 / 268 | 256 / 256 |
| Matched case-control directions | 48 (17.9%) | 53 (20.7%) |
| No geometric candidate | 220 | 203 |
| Mean signed log ratios x/y/z | 0.04270 / 0.00661 / −0.01530 | 0.03055 / −0.00010 / 0.00140 |
| Median absolute log ratios x/y/z | 0.14184 / 0.09435 / 0.10272 | 0.11394 / 0.12376 / 0.08004 |
| Both same layer / both cross-layer | 12 / 15 | 22 / 13 |
| Case only same layer / control only same layer | 6 / 15 | 3 / 15 |
| Observed matched cases with same layer | 18/48 (37.5%) | 25/53 (47.2%) |
| Matched unobserved controls with same layer | 27/48 (56.3%) | 37/53 (69.8%) |
| Case − control contrast, descriptive only | −18.75 percentage points | −22.64 percentage points |
| Gate outcome | **Insufficient** | **Insufficient** |

The negative contrast in the small, selected subset is disclosed, not promoted as evidence of a reverse preference. The earlier morphology-conditioned permutation result is not overturned, but **residual same-layer enrichment after controlling spatial separation was not established**. There is no justified inferential conclusion in either direction. No thresholds, matching tolerances or strata were altered after inspection. Both the low matching coverage and the absence of certified physical-coordinate semantics are concrete limitations. Aggregate SHA-256 `bdaeafa70dec4f911862c78d160c46c71f053d17a873f551787bf8250bbe7d87`.

The comparison does not produce inferential significance, a connection probability, a tissue-wide law, or validated electrophysiology. Even a qualified positive diagnostic would be conditional on partial source coverage and coordinate-frame assumptions. The known prior unavailable/discrepant relationships and uncertain physiological signs remain unresolved. Physical or region-specific spatial validation requires a verified coordinate/axis convention for the exact soma table and a registered release-matched transform including uncertainty. If the matched sample is too sparse to support the diagnostic, retain the negative qualification rather than relaxing the criteria on these data.

## Reproduction (offline CPU)

First execute the earlier `h01_disjoint_soma_layers` raw-source CLI exactly as in [its documentation](H01_DISJOINT_SOMA_LAYERS.md), using a new output path `previous-replay.json`. Then use:

```sh
python -m data.microconnectome.h01_soma_spatial_control \
  --first /local/H01/export000000000000 --second /local/H01/export000000000001 \
  --somas /local/H01/somas.csv --previous-selection /local/H01/component-cache/target-local.json \
  --previous-replay previous-replay.json --viewer /local/H01/c3_library.json \
  --syn-info /local/H01/synapses-info.json --output /tmp/h01_previous_soma_spatial_summary.json
python -m pytest -q tests/test_h01_soma_spatial_control.py
```

Use the exact original pinned source generation files, historical local receipt and previous public aggregate. Stop if any pin or aggregate differs; do not reacquire from a blocked source or use an inferred coordinate transform. No real raw data are required for the small synthetic tests.
