# Human L1 first-event evaluation execution

This is the execution adapter for the [frozen first-event protocol](HUMAN_L1_FIRST_EVENT_PROTOCOL.md). The protocol and immutable metadata-only five-file manifest must be merged before any raw file is opened. This implementation is tested only with synthetic fixtures; it adds no new biological results and changes no deployed model.

## Scope and fail-closed behavior

- DANDI 000630 v0.230915.2257 ([source and license](https://doi.org/10.48324/dandi.000630/0.230915.2257)), five pinned files, total 230,571,781 bytes, at most 80 MB per file. The normalized manifest SHA-256 is hard-pinned. Reproduce the full metadata selection and license/access/path/size/digest checks before acquisition. Verify source metadata again on acquisition, restrict the existing downloader to allowlisted public endpoints, and check cached bytes and SHA-256 before each read. Never discover replacements.
- Use the existing human NWB, paired-series unit/electrode/protocol/time-axis, square window, qualified event, negative passive, and prospective recording-dropout checks. In addition, require a single intracellular electrode referenced by all clamp series in each scored file. This is a conservative file-level cell-identity proxy, **not proof of independent human donors**.
- Original command-level split is unchanged; rejected 1 s commands remain in the split, and missing train or heldout levels preclude fitting. Non-1 s and out-of-range active conditions remain explicitly excluded. Native 1 s samples and event lists are checked again before first-event scoring; incomplete sweeps are never labeled silent.
- Report failed or unattested source, passive, coverage, and split states rather than dropping the source. A changed checksum, license, metadata pin, post-lock QC inventory or forecast archive aborts the experiment. Numerical or installation errors are execution failures, not biological results. No overwrite of a prior report or audit.
- Empty/insufficient dense scopes remain insufficient. All-bracketed results are descriptive. The original deterministic criteria (count, 5 ms event match, 10 ms latency, subthreshold voltage, parameter-bound and count-gain checks) run on the entire accepted heldout scope, independently of the forecast gate. Never promote a model based on forecast loss.

## Two-pass isolation

1. Read one checksum-verified source at a time. Source QC necessarily sees observed signals, but only the predeclared quality/status split enters eligibility. The passive fitter receives negative commands only, and the voltage-aware active fitter receives positive training levels only. Heldout query objects have only sweep ID, command, pre-step holding current and initial voltage. The first-event CDF uses training events only.
2. Write the **private** audit of all five cells' split, fit, eligibility, and forecasts to a new restricted-permission file before computing any heldout score. It contains no heldout event times, responses or waveform arrays. Recheck its SHA-256, source binding and policy ID. Discard raw waveform arrays after each source to limit memory.
3. Reload the locked audit and each eligible source from cache one at a time; reverify bytes, QC fingerprint, and heldout coverage. Score the archived forecasts, do not refit. Compare original AdEx point prediction presence/timing with the locked point forecast, use the existing deterministic comparison and acceptance implementation, and aggregate first-event loss equally per level and then per scorable cell/file. Include all five files and their reasons/results. Check the lock again before publishing the aggregate report.
4. Public output contains per-file aggregate QC and fit metrics, forecast losses, firing/silent coverage, abstentions and gate decisions; it does not include the private per-sweep prediction archive or native recordings. No subject identifier, free-form parser exception, or waveform is published.

## Run after the metadata/protocol PR lands

The normal architecture test workflow executes the synthetic tests. A separate actual-source run requires Python with the repository's existing NWB dependencies (NumPy, SciPy and PyNWB). No paid GPU or API is needed. Use an authorized, free Dot cloud environment with the approved provider access; keep the downloaded files and forecast archive outside the working tree.

```sh
python -m pytest -q tests/test_human_first_event_forecast.py tests/test_human_l1_first_event_experiment.py
python -m data.empirical.human_patchseq.l1_first_event_experiment \
  --after-pins-published \
  --forecast-lock /tmp/human-l1-first-event-private-lock.json \
  --output /tmp/human-l1-first-event-results.json
```

The default ephemeral cache is bounded to the five files; an explicit existing local cache can be supplied with `--cache-dir` to avoid repeated transfer if authorized. Neither the forecast archive nor report may already exist. The invocation flag records the operator's prerequisite confirmation; it does not waive any identity or provider check. Before publishing a result, check the audit digest, all source and coverage denominators, the primary and secondary decisions, and unchanged deterministic criteria. No independent fit or donor-independence claim follows from these synthetic tests.
