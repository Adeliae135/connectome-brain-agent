# Quiet-span exact CPU screen: negative outcome (close this variant)

## Decision

**Do not promote or extend the quiet-span replay candidate.** The exact #550 bounded screen was correct but had no admission opportunity on the driven engineering workloads. All nine existing Architecture Verification jobs completed 10/10 cases and five timing pairs per case. All actual chronological trace, final state, disk checkpoint restore and active E/I re-entry parity flags were true; no case met the predeclared timing qualification. Every job returned `no_driven_workload_opportunity_stop`.

This is repeated execution of the same tiny predeclared engineering cases across the three existing OS jobs/events, not 90 distinct biological workloads, a full model benchmark, or evidence about GPU/production speed. No new hardware or extra benchmark is proposed. The #549 engineered fixed-point correctness result remains valid; its narrow opportunity does not support adoption.

## Measured outcome

| Scope across all nine jobs | Cases | Windows certified / observed | Logical steps replayed / observed | Timing-qualified cases |
|---|---:|---:|---:|---:|
| All cases | 90 | 81/288 | 972/4608 | 0 |
| Representative (non-engineered) | 72 | 27/234 | 324/3744 | 0 |
| Driven (sparse and active) | 36 | 0/126 | 0/2016 | 0 |

Each job certified only the three default-rest FP32 representative windows (3/26, replayed 36/416 steps); neither default displaced nor FP64 default rest certified. All driven windows were refused: nonzero external drive, or stored nonzero conductance on the sparse quiet windows. In aggregate 117 silent representative windows were refused, including 36 driven-case quiet windows: no observed spikes did not establish an admissible full stationary span. Engineered controls certified all 54/54 windows (648 logical steps replayed), but did not qualify for timing either. All 450 measured paired comparisons retain their raw durations in the compact evidence.

Ratio below is chronological median time divided by attempt-plus-fallback median time, on the exact small CPU CI boundary from the original protocol; greater than one is faster. Full certificate source-hash reads, validation, witness, replay/fallback, state and trace assembly were included. Qualification required both median ratios >=1.05 plus >=4/5 paired wins. The ranges are the observed min/max of the nine per-scenario medians, not an average or hardware ranking.

| Scenario | FP32 ratio min–max | FP64 ratio min–max |
|---|---:|---:|
| default_rest | 0.542–0.829× | 0.564–0.659× |
| default_displaced | 0.567–0.684× | 0.559–0.661× |
| default_sparse | 0.785–0.952× | 0.866–0.954× |
| default_active | 0.694–0.990× | 0.866–1.024× |
| engineered_stationary | 0.443–0.601× | 0.455–0.592× |

The one single full disk checkpoint/re-entry pair per case is retained as an observation, not a disk-speed qualification; payload hashes are per serialization, not an assumption that serialized files have identical bytes. Complete suite elapsed range 5.416–11.953 seconds on these existing CI jobs. These timings are not extrapolated beyond the small reference workloads.

## Provenance and independently auditable record

Producer pins: original proof `d8a9edaae643e5eae632fb8df8f3157aa014d491`, opportunity runner `35043d4a273ff34448ac059e13b141f2d184bb9d`, original actual test `0763e406f3a9341379577ee65400d66a788a3c46`. The 21 original core source blobs are retained explicitly in the evidence. All three producer blobs were checked on the branch push, PR merge checkout, and final main commit; all 21 core source pins were checked at final main. Architecture Verification runs and all nine job identities/statuses were verified via GitHub.

| Event / run ID | Reported exact checkout commit |
|---|---|
| Branch push / 52122661242 | `0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614` |
| Pull request / 52122682667 | `84bf1472714c6d782489f3fc9e78101142b72d7b` (PR merge checkout of branch head `0019eb74…`) |
| Main push / 52123466851 | `1b0044797feeb6f617799dc56ae0298e22f3c7f8` (#550) |

The source files held separately are exact **parsed CI marker receipt bytes**, not raw job log bytes and not signed execution artifacts. They contain every original runner case and summary marker, including raw timing pairs. The following pins identify precisely those retained source files, named `quiet-span-opportunity-ci-<job>.json`:

| Job ID / OS | Parsed bytes | SHA-256 of parsed receipt |
|---|---:|---|
| 161170908272 / macos-15 | 34,331 | `c8850feec6289feb95b33e40852d2e4f37c68e0b5d5b0d9590e8589d4016bdfd` |
| 161170908954 / ubuntu-latest | 34,388 | `5cca382bf7d4498c6765b487bf48ac546955245b510c1976904c9d7297472251` |
| 161170909052 / windows-latest | 34,097 | `0f462c6613efd3fd40024a9c5ede459f92b7e193aedc710045e3f2ccb7d5ac97` |
| 161170977082 / windows-latest | 34,080 | `f83a51f458ffeea17ae36aa7d23dcc176aa8f32465731384ba60d14a17eed9b4` |
| 161170977467 / ubuntu-latest | 34,395 | `c48cfb4662cfc4457ddbe249491a4e01595b524dbc45aa3a118c5d04fb589c12` |
| 161170977506 / macos-15 | 34,334 | `ee92adb448ac2c2f248ae20c7733ca0625626c9994801e64536a1fb734f8ac90` |
| 161173459380 / ubuntu-latest | 34,377 | `b17adee648686e42f5abaab16a8d10774fef4f759e65917d2329bb6fdd8264a7` |
| 161173459741 / windows-latest | 34,123 | `d2edd8f572cbd57f01f18f4c6adfe82a33f89e17a76a105e62e6475993d84252` |
| 161173459818 / macos-15 | 34,354 | `505da9c27d47a68581b0189bcb4d0e989a7ae04ebe7ec280ecfa5531bf3438c2` |

The compact machine record `benchmarks/results/quiet_span_opportunity_negative_ci.json` contains every case ratio, raw timing-pair durations/ratio/parity, all opportunity metrics and per-window reasons/flags, actual parity and checkpoint flags, single disk observation and exact source/job provenance. Its compact row column lists define the array order. The standard-library historical guard independently recomputes timing, opportunity, case/aggregate totals and the predeclared stop verdict; requires all nine receipt identities; refuses changed reason/qualification/parity/count/source identity. A frozen canonical JSON digest binds the full compact data independently of checkout line endings. It does not pretend to regenerate unknown raw logs: the optional offline reproducer requires the nine separately retained exact parsed receipts and verifies each receipt byte pin before rebuilding the aggregate.

    python -m unittest discover -s tests -p test_quiet_span_opportunity_negative_evidence.py -v
    python tests/test_quiet_span_opportunity_negative_evidence.py --receipts /path/to/retained/parsed-receipts --output reproduced.json

An optional `--source-root` points to the exact historical producer checkout for a raw source-byte audit. Normal historical record verification does not run Torch or freeze future core changes beyond the actual producer tests’ own existing source pins. It is an evidence-only regression, not a new engine run or default.
