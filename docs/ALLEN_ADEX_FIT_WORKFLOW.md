# Allen Staged AdEx Parameter Fit Workflow

The workflow **Allen Staged AdEx Parameter Fit** is a manual or explicit-request, reproducible
runner for the per-specimen fitting module.

## Run

1. Open the repository's GitHub Actions tab.
2. Select **Allen Staged AdEx Parameter Fit**.
3. Choose **Run workflow**.
4. Set `acquisition_run_id` to the run that created the
   `allen-mouse-pilot-derived-data` artifact. The current pilot acquisition
   run is `51237373193` (independent VISp cohort); original pilot run was `50823836282`.
5. Keep `maxiter=8` and `popsize=5` initially. Increase them only after
   inspecting the baseline candidate and held-out metrics.
6. Download the `allen-adex-staged-parameter-fit` artifact when the run
   completes.

The workflow verifies the four specimen manifest/NPZ pairs, validates the NPZ SHA-256 hashes and sweep arrays with the characterization module, uploads that descriptive JSON report and a compact input-provenance summary separately, then executes `evaluation.allen_adex_parameter_fit`, and uploads only the JSON
calibration report. It does not commit the input arrays, raw NWB recordings,
or candidate parameters to the repository.

## Data and licensing

The acquisition artifact is retained for seven days, so this workflow must be
run before it expires or against a newer acquisition run. The acquisition
manifests record Allen Institute terms as noncommercial research only unless
written permission is obtained. A push to main triggers fitting only when `data/empirical/allen_cell_types/fit_request.json` changes. The request pins an acquisition run, four expected specimen IDs and bounded optimizer settings. No routine push, schedule, or discovery run automatically starts fitting. A manual run can select an acquisition run separately. The workflow uses environment variables for inputs, validates numeric ranges and rejects mismatched cohort IDs before analysis. The independent cohort is fitted per specimen using within-cell current-level splits; this is not a cross-cell transfer test and does not change model defaults.
