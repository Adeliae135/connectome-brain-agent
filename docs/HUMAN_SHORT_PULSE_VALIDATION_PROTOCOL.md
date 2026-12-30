# Prospective short-pulse train validation protocol (proposal only)

This document is for independent review, not an adopted gate, experimental authorization, or model promotion. Existing #601 repeatability protocol (blob 6c9bea726611caba648d95a05e6250408bb20ca0) and #616 repeat-calibrated passive protocol (e7389787274e10d16b6b6f83c2f9d3cda21d53e5) remain unchanged. Legacy 10 ms latency, ±5 ms event matching, counts, voltage and numerical gates remain reported. Track F (scoped functional fidelity) and Track P (physical identification) are separate. Short-pulse qualification never substitutes for other stimulus strata, or for population validation.

## Rationale and existing evidence

Repeated identical stimuli need not yield identical spike events. Existing exploratory TRAIN-only results show different first-event timing under common command/history; the middle epoch in one L3 cell spans 106–130.1 ms, so a common deterministic prediction cannot satisfy both endpoints at ±10 ms. That is not a universal irreducible noise floor. Short intervals also exhibit inherited pre-pulse voltage and earlier subsequent events; the approximately 14 ms same-cell passive time constant is consistent with residual voltage but does not identify an active mechanism. Ordinary stochastic TRAIN composite improved from .20133 to .13602, while strict numerical count/timing/coverage gates failed. No held-out biological pass or promotion. Current held spacing groups have only three repeats per group: they do not qualify under this proposal and remain sealed.

## Independent source and observation contract

Before waveform/response metadata access, freeze source/asset identity, digest, access/license, prior exclusions, complete command/holding/initial-state definition, units, sampling alignment, QC, TRAIN/HOLDOUT roles, event detector and endpoints. Role lock applies to entire verified identical-command groups, not individual selected repeats. Require finite aligned native axes, attested units and provenance, complete baseline and recovery, and actual command repeat identity. Missing recordings are not silence. At least four TRAIN spacings each ≥3 independently and physically repeated whole trials, and exactly three held spacings each ≥4 independently and physically repeated whole trials (one spacing each in short ≤20 ms, intermediate >20–100 ms, long >100 ms), with exact roles and spacing choices fixed before responses. Do not bootstrap or resample the previous three trials to claim four. A within-cell result is descriptive; ≥3 independently scorable cells support exploratory multi-cell analysis, not donor-level inference. Population claims require prospective donor-level design; file uniqueness is not donor independence. Equal weight repeats→groups→cells→donors when known. Freeze all model/control parameters, weights, seeds, solver, forecasts, code, role allowlist and one-shot held-access marker before any held response.

## Separate short-pulse endpoints

For a new command family min interval ≥8 ms, declare W_i=[onset_i,onset_i+8ms), common half-open pulse windows. Freeze full horizon from first onset through recording recovery, separately partition prebaseline, three pulse windows, nonoverlapping gaps and recovery. Explicit terminal endpoint ownership; every event counted once, no per-pulse reset/reinitialization, no temporal shifting except the frozen empirical comparator. Structural zero-length gap distinct from missing. Report full legacy event metrics, including outside events. For every pulse assess presence, first event (censor at complete horizon only), count, eight 1ms count bins. Prebaseline/gaps/recovery presence and count separately. Optional last-1ms pre-onset mean minus independent quiet baseline with frozen applicability, AP-overlap and missingness denominators and conditioning probability. No observed state injection.

## Numerical judgment: retain old and add prospective support diagnostic

Keep old union ±2 ms exclusion-mask implementation unchanged. Define M_AB as the retained support after the union of both exclusion sets (the intersection of M_AA and M_BB self-retained supports), with coverage equal to retained native samples divided by the original native-window sample count. Compare M_AB and self masks using identical sample-edge convention, denominators, excluded intervals, RMSE and separate count/ownership/timing result. M_AB is a subset of both self masks; if either self coverage <.5, union cannot pass even with identical partner to that self trace; report insufficient support, not a pass. Both self coverage ≥.5 with union <.5 is cross-only loss. No pooling across failing windows.

Supplement: same model/current/initial state and complete native grid with fixed independently finer reference R. Exact ordered count and complete half-open partition ownership. Same original maximum paired timing .02/.005 ≤.5 ms and .01/.005 ≤.1 ms. Let S={V_R≤−40mV}, O={cumulative event count coarse equals R using right-continuous reset}. Evaluate same-time voltage error on S∩O; never discard coarse V>−40, no alignment. Every fixed nonempty window requires ≥20 samples and ≥.5 original coverage, RMSE ≤.1 mV for .02/.005 ms and ≤.05 mV for .01/.005 ms. Count right-continuously at the same native timestamps. Owner discord is confined to exact half-open intervals [min(t_i,t_j),max(t_i,t_j)) for corresponding events, with exact total and partition counts. Report maximum discord duration. Structural zero-length gaps are N/A, not a pass. Report full-grid RMS including discontinuities, reference-only support, max error and owner discord intervals; verify discord only between paired event times. Independent fabricated DOP853 gates exact count/ownership, max latency error .05 ms, voltage RMSE .02 mV, pre-reset w .02 pA, existing masks unchanged. Native .005 ms refinement is not an independently implemented actual-current reference. Before any prospective actual response access, independently resolve events under the actual frozen current, with pinned sample-held discontinuity semantics, exact numerical reset/remnant and adaptation, initial state and each frozen model/control/latent atom; freeze independent reference algorithm, convergence evidence, exact input/output receipts and comparison rules. Compare the finest native path with that separately implemented high-accuracy reference by the frozen gates without recorded voltages. Abstain from a scope if independent actual-current comparison is infeasible. Synthetic-reference qualification alone proves no actual waveform parity. Future diffusion models require a common frozen driving path with resolution-consistent bridging; this proposal concerns fixed trial-level latent atoms. Insufficient support is unassessable, not pass. Only separately reviewed future short-pulse claim may use this supplement when legacy failure is solely proven self-mask coverage; no legacy reclassification or old candidate unlock. Counts, ownership, timing and scorable voltage failures still block.

## Proper scores, controls and scope

One trial-level latent atom is sampled once per whole sweep; no observed repeat-specific atom or per-pulse independent assignment. A deterministic trajectory is a point mass. Normalize integrated Brier over complete horizon, terminal presence Brier and count CRPS (E|X−y|−.5E|X−X'|). Proposed primary P equal mean pulse scores .5 IBS + .25 presence + .25 count CRPS/1; T same weights complete-train CRPS/3; G equal mean nonempty gap/pre/post .5 presence+.5 count CRPS/3. L=.6P+.25T+.15G. Report components, misses, conditional latency denominators and every gap event. Joint feature vector contains per pulse presence, censored normalized latency, count and eight 1ms bins; nonempty gap/pre/post presence/count divided by three. Each block normalized by sqrt(dim); energy score E||X−y||−.5E||X−X'||; proper for declared feature vector, not full point-process law. Reuse compatible merged #621 helper after review; verify feature differences rather than duplicate. Descriptive variogram p=.5 on pulse-pair counts/latencies and fixed bins [0,.25), [.25,.5), [.5,.75), [.75,1] with counts/weights.

Controls frozen before held: deterministic same central parameters and empirical nearest TRAIN log-spacing (tie lower) whole-repeat atoms. Pulse windows shift by target onset, other nonempty segments map relative time linearly from TRAIN to target; no dropping events on zero-length target (unassessable comparator). Equal repeats→groups→cells; no score-driven nearest choice. Report all unordered within-command repeat pairs ±5ms F1, presence, conditional latency/count with denominators; LOO empirical reference descriptive only. Proposed separate functional gate against both nonzero controls: ≥10% improvement group-balanced L, strict majority (at least 2 of exactly 3 held spacings) wins vs each, each endpoint Brier, count CRPS, gap and joint energy noninferior to each control under a pre-reviewed margin (proposed zero margin plus fixed numerical tolerance 1e−12). A zero control loss cannot establish relative improvement; report absolute loss and abstain from the relative claim. Insufficient group/comparator/support abstains. Original legacy metrics remain unchanged. Functional score improvement does not identify physiology or authorize a default.

## Sequence and tests

Review proposal and #621 compatibility; fabricate metric arithmetic and refusal tests (silence vs dropout, all boundaries/off-gap events, zero-length gap, self mask vs cross mask, reference-only support, whole-sweep coupling identical marginals/different joint energy, held-role/forecast freeze). Independently qualify solver. On new authorized untouched cohort freeze metadata/current/QC/roles and passive transfer, TRAIN fitting then frozen candidate and all prospective forecasts, one-shot held access; report all results and exclusions. No retroactive selection, bypass, held rerun, replacement after outcome, or automatic promotion.

## Primary rationale (not sources for numerical engineering gates)

- Mainen & Sejnowski (1995), stimulus-dependent cortical precision: https://doi.org/10.1126/science.7770778
- Jolivet et al. (2008), predictive spike benchmark: https://doi.org/10.1016/j.jneumeth.2007.11.006
- Schreiber et al. (2003), spike reliability: https://doi.org/10.1016/S0925-2312(02)00838-X
- Brette & Gerstner (2005), effective AdEx: https://doi.org/10.1152/jn.00686.2005
- Hansel et al. (1998), numerical time-step artefacts: https://doi.org/10.1162/089976698300017845
- Morrison et al. (2007), continuous spike times in a class of IF models: https://doi.org/10.1162/neco.2007.19.1.47
- Gneiting & Raftery (2007), proper scores: https://doi.org/10.1198/016214506000001437
- Scheuerer & Hamill (2015), variogram scores: https://doi.org/10.1175/MWR-D-14-00269.1

The proposed numeric margins, support threshold, spacing groups, repeat minima, weighting and horizon are reviewable engineering choices, not established human physiological standards.

## Descriptive evidence only

The observed three-repeat groups in the currently acquired human cells
cannot meet the new four-repeat minimum. They remain sealed for model
selection and may only be considered for a separately reviewed descriptive
within-cell experiment that is frozen before accessing any remaining
responses, with the original legacy labels and no new qualification
claim. Do not use technical admissibility or a changed numerical support
definition to unlock or retrospectively promote the historical candidate.
No eligible fresh four-repeat source has been verified.

IBS for a pulse integrates over its fixed 8 ms window and for the train
over its fixed first-onset-to-recovery horizon. A complete event-free
horizon is censored, with presence scored separately. Count CRPS scaling
by one or three is fixed weighting, not clipping or physiological capacity.
Conditional recovery features, calibration bin counts and dependence scores
have explicit denominators; they do not establish mechanism identity.

## Subsequent independent numerical screen (not biological validation)

A new independent compiled physical-time/inverse-voltage DOP853 reference
passed 18/18 fresh fabricated path comparisons against its separately
implemented high-order control. On four fixed TRAIN-only human current
commands, 20/24 independent profile paths completed and 9/12 strict
comparisons passed. Across ten completed comparisons all count, owner,
event timing and voltage tolerances passed (maximum event difference
1.89e-10 ms). One comparison failed solely due to the unchanged union
mask support (minimum 0.295); two comparisons did not complete under
the frozen 235 s internal limit. This is partial agreement between two
reference profiles, not independent agreement with the native solver,
not a legacy pass, and not observed biological prediction accuracy.
No response or held data was accessed, fitted parameters were unchanged,
and no score was recomputed. Preserve the terminal result and all
existing failed gates; do not rerun the consumed packet.
