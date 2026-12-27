# Prospective synthetic AdEx training-only search adequacy

This is a new controlled engineering experiment following the mechanistic diagnostic, not a retry on either previously disclosed truth or heldout response. No human data, model default changes, new valid human fitting result or relaxed strict gates.

## Frozen hypotheses and source

The previous isolated mechanistic experiment showed the fixed original optimizer selected loss .32103 although exact realizable oracle loss was zero; one full-event timing gate failed despite exact counts and <=.7 ms first latency. Test a narrower optimization hypothesis: keeping the **same original training loss, six-parameter bounds, global bank, seed and total evaluator candidate count**, replace the single random local refinement with a fixed deterministic pattern of adaptive-coordinate refinements. No model dynamics or loss change.

Use the exact pinned reference functions from merged `769079b1b17ce27b69c729f49a86e4fc30f02a69` and private review preservation of the synthetic diagnostic; use Python NumPy CPU only. No additional acquisition or compute provider. Source blob pins (additional_active.py, l1_voltage_calibration.py, l1_active_calibration.py) are identical to the mechanistic diagnostic.

## Fixed synthetic grid and split

All six new truth vectors in original parameter order (VT, Delta, reset, a, tauw, b), different from both previously disclosed truths:
1. (-56, 1.0, -70, .7, 60, 15)
2. (-48, 3.1, -60, 3.2, 210, 55)
3. (-53, 2.7, -59, .4, 275, 10)
4. (-59, .8, -72, 4.1, 80, 70)
5. (-46, 3.6, -64, 1.6, 340, 90)
6. (-52, 1.8, -67, 2.6, 145, 45)

Physical constants (C,g,EL)=(50 pF,3 nS,-65mV), holding0, soma initial -65mV, adaptation0, 0.1ms Euler, 1000ms duration, exact original cutoff -20. Fixed new commands 15,25,...,125 pA. Train (15,45,55,85,95,125), validation (25,65,105), test (35,75,115). Evaluate every planned truth; if prior training mask/QC fails, retain insufficiency, no replacement or retuning. This is a controlled realizable synthetic dataset, not measured physiological prevalence, variability or raw human waveform. Generate training responses only first. No previously disclosed synthetic or human response used in candidate selection.

## Frozen equal-budget comparison

Control uses exact original `fit_voltage`: original default+256 uniform global candidates (seed 20261223), one 128-random-offset refinement around the training winner and incumbent repeat (129). Candidate recomputes the identical 257-vector global bank and selects the same training-only winner. Instead of 128 random offsets, execute eight rounds of sixteen proposals (128 total) with fixed fractional steps (.15,.10,.075,.05,.025,.0125,.00625,.003125) of each original parameter's range. In each round, generate twelve ± single-axis moves and four sign-pair diagonal moves in a fixed cyclic parameter pair (VT/Delta; reset/b; a/tauw). Clip to original interior bounds as control. Freeze pre-round incumbent, score all sixteen through exact original voltage-training loss. Accept only strict lower loss, stable lowest index tie-break, no novel selection by heldout or truth vector. Re-evaluate final incumbent once (129th reference refinement evaluation) to match the original total 386 candidate-sweep evaluations. Retain repeated proposals, do not use them to increase search budget. Equal candidate count is not equal elapsed time; no speed claim. Both methods use the exact old model and weighted voltage/count/bin/latency loss. Oracle training score is a diagnostic of realizability only, never passed to either optimizer. Never add a new truth vector or refine around known ground truth.

Stage 1: both methods fit all training cases. Freeze parameters, candidate count and training loss, assess strict original per-sweep engineering gates on training data (diagnostic only). Training qualification requires complete all-six evaluations, strictly lower final training loss in at least four cases with nonzero control loss, and no increased training loss in any case (1e-12 numerical tolerance). If not, report failure and do not generate validation/test responses. Freeze all choices once, no repeated attempt.

Stage 2 only if qualified: generate validation responses once and score every truth and command via exact original comparison and acceptance. Compare aggregate strict spiking-sweep passes, full-event F1 mean on spiking sweeps, missed firing, false firing, count/voltage gate successes; preserve all individual synthetic cases and silence separately. Validation qualification requires strictly more spiking strict passes and higher mean spiking event F1 than control, no increase in missed/false firing, and no reduction in count/voltage gate successes. No parameters, split or search settings are adjusted from validation. If not qualified, **test responses remain ungenerated**, no test or adoption claim.

Stage 3 if qualified: generate the predeclared test responses once, evaluate frozen parameters and same qualification. No biological conclusion even on a pass; broader synthetic replication and genuinely independent human raw data needed. Preserve all failures; no optimization on either validation or test.

Exact unchanged per-sweep gates: count absolute error <=max(2,20% actual), first latency <=10ms (both silent N/A), chronological ±5ms event F1>=.5, subthreshold RMSE<=5mV with coverage>=.5. Earlier biological requirement of count gain over both default AdEx/frozen LIF and non-bound-touched model not evaluated in this optimizer-only synthetic experiment; no biological pass or promotion. 


## Actual result (negative qualification)

Pinned merged implementation base: `769079b1b17ce27b69c729f49a86e4fc30f02a69`. Source blobs:
- `data/empirical/human_patchseq/additional_active.py` = `bb6b15afc97e8516ae1d06f8b1acd501cce7a962`
- `data/empirical/human_patchseq/l1_voltage_calibration.py` = `a8ccdc480a68bb276f49639bf617912c577f79be`
- `data/empirical/human_patchseq/l1_active_calibration.py` = `0a870d761e540c31f684c1557d4f86260b43c62c`
- prior independent diagnostic isolated review commit `cb07ca429ed263a5218f13e513e58f899aefd582` (document blob `f3f034f6684b9f165f7bcea4ee3802b5275c99d0`).

All six planned training cases could be evaluated, all known realizable oracle losses zero. Each method evaluated 386 candidate vectors per case (excluding separate oracle and training-report replays), using exact unchanged training loss. Four deterministic helper tests passed (Python 3.12.16, NumPy 2.3.5, Dot CPU). No external data access or human waveform.

| Truth case | Original loss | Pattern loss | Relative change | Outcome |
|---|---:|---:|---:|---|
| 1 | .652487 | .494678 | -24.19% | lower |
| 2 | .458467 | .294357 | -35.80% | lower |
| 3 | .850360 | .816683 | -3.96% | lower |
| 4 | .715593 | .744693 | +4.07% | regression |
| 5 | 1.002471 | .884730 | -11.75% | lower |
| 6 | .564014 | .675958 | +19.85% | regression |
| Equal-case mean | .707232 | .651850 | -7.83% | descriptive only |

Four strict loss wins, two regressions. **Training qualification failed**, because the preregistered no-loss-regression constraint is not met; a lower average is insufficient. Training-only strict passes were 14/36 original and 17/36 pattern; spiking-only 6/28 and 9/28; these are in-sample diagnostics, not independent validation. No misses or false firing for either set of training predictions. The two regressing scalar-loss cases do not establish a worse biological model; they are enough to reject this predeclared candidate. **No validation or test waveform was generated or scored**, no parameter or objective change after the result, no adoption/default change.

The [aggregate synthetic result](../evaluation/results/human_adex_pattern_search.json) includes each fixed truth, oracle/control/candidate training losses, frozen fitted parameters, all round decisions, training gate aggregates, qualification status, and explicit ungenerated heldout response status. The actual run used exactly pinned reference text, AST extraction and bounded CPU simulation; no project data-acquisition import. This independent negative result preserves existing loss/strict gates, without claiming that the mean improvement transfers to fresh cells. For future optimizer research, predeclare another distinct limited strategy and new synthetic grid rather than retune these six or open their ungenerated test outcomes.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -B scripts/human_adex_pattern_search.py --self-test
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -B scripts/human_adex_pattern_search.py --reference-root .
```
