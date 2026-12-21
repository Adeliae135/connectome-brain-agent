# Allen Staged AdEx Parameter Fit Workflow

The workflow **Allen Staged AdEx Parameter Fit** is a manual, reproducible
runner for the per-specimen fitting module.

## Run

1. Open the repository's GitHub Actions tab.
2. Select **Allen Staged AdEx Parameter Fit**.
3. Choose **Run workflow**.
4. Set `acquisition_run_id` to the run that created the
   `allen-mouse-pilot-derived-data` artifact. The current pilot acquisition
   run is `50823836282`.
5. Keep `maxiter=8` and `popsize=5 initially. Increase them only after
   inspecting the baseline candidate and held-out metrics.
6. Download the `allen-adex-staged-parameter-fit` artifact when the run
   completes.

The workflow verifies that all four specimen manifest/NPZ pairs exist,
executes `evaluation.allen_adex_parameter_fit`, and uploads only the JSON
calibration report. It does not commit the input arrays, raw NWB recordings,
or candidate parameters to the repository.

## Data and licensing

The acquisition artifact is retained for seven days, so this workflow must be
run before it expires or against a newer acquisition run. The acquisition
manifests record Allen Institute terms as noncommercial research only unless
written permission is obtained. This workflow is manual to avoid unintended
data processing or recurring use.
