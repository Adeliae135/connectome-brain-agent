# Raw visual-motion transfer: SNN evaluation candidate

**Status: UNEXECUTED neural experiment.** This is a preregistered synthetic control targeting learned representations, not demonstrated cognition. The v2 data split and independent standard-library fixtures were checked locally; Torch was absent. There are no neural learning, motion-classification, retention, or transfer scores to report. An independent component fixture is prepared for Torch-enabled CI and was skipped locally. No production configuration or brain-data score is changed.

## Why a different experiment

The roadmap's Phase 3 exit criteria require measured learning, local-versus-fixed and gradient/other baselines, and retention. Phases 5 and 6 require held-out representation transfer and grounded tasks. Earlier PRs #623 and #625 supplied a discrete factorization and planning algorithm, #627 supplied a hypothesis grammar, and #634 established affine and finite local-table controls. Those results did not evaluate a learned neural representation. The new experiment supplies only paired raw binary image frames to the learned arms and evaluates whether an existing spiking dynamics and synaptic learning mechanism contributes to a small, unseen-morphology motion task.

Two source components are pinned:
- `core/dynamics/neuron_dynamics.py` (LIFNeuron), Git blob `e9ae3a27b5de4c5f57a67decdbb4dacb05ab030b`.
- `core/plasticity/synaptic_plasticity.py` (PairSTDP), Git blob `5a096c64e84ed4c38090d63c1a5881cdd636843a`.

The neural encoder uses those implementations, not a hand-coded symbolic transition classifier. The decoder is a supplied supervised ridge readout, not a learned recurrent reasoning or autonomous planning module. PairSTDP is combined with explicitly engineered global competitive WTA and row normalization; these are not claimed as measured biological mechanisms. The fixed-sparse arm supplies the decisive paired same-capacity/observations/readout counterfactual, learned-dense quantifies decoding competition, raw pixel ridge is a larger-feature supervised reference, and the known centroid method is a deliberately strong no-training reference. There is no recurrent state across episodes.

## Verified input lock and execution state

| Cohort | Raw pairs | Purpose |
|---|---:|---|
| A train | 64 | First-stage train |
| B train | 48 | New training stage |
| A held | 48 | Frozen old assessment probe, at both checkpoints |
| B held | 32 | Separate frozen new assessment probe, at both checkpoints |
| C1 held | 80 | Unseen shape families and anchors, original displacement scale |
| C2 held | 20 | Same unseen shape families, two-pixel held displacement |

All **292** rendered image pairs are exactly unique; the **17** canonical shape orbits have **90** distinct transformed shapes in total; support and held joint-translation-normalized signatures number **28** and **60** with **zero intersection**. Orbit sets are disjoint between the five morphology strata, with C1/C2 deliberately sharing shape orbits to isolate displacement magnitude. Every cohort is class-balanced. These verified facts concern data generation only.

Split SHA-256: `5502b03263f6bc78b043c02867b44b6141681238c6facc0a5a7a57d0ce07b3ee`  
Metadata SHA-256: `91ead8bda51dbde1782a5f8c547c763caa6f60d65882028e616605ee489d2c25`

The original v1 registration is retained below, followed by the v2 amendment. The amendment changed only cohort allocation and integrity/representation diagnostics before any neural execution, to rule out translated train/held duplicates even for retention probes. No score selection occurred. Five independent data/interface fixtures passed under Python 3.12.16; the tiny Torch component fixture was discovered but skipped. Its independent three-pixel input/seed is outside the registered five-pixel experiment; normal CI with Torch must verify actual LIF spikes, equal initial feature observations, PairSTDP weight updates, unchanged fixed-arm weights, and frozen readout prediction state. No unit test runs the complete benchmark.

## What future outcomes would mean

All frozen arms are reported, including failures, insufficient coverage, and an empty/collapsed representation. A perfect score on these authored translations can be attained by a known geometric rule; even a positive SNN comparison gate would not establish human-like reasoning. A negative fixed-vs-learned result would be informative: the sparse code may collapse, plasticity may emphasize common pixels rather than motion, or the readout may degrade as its accumulated statistics retain outdated features. The test intentionally does not tune those problems away. More complex natural-task transfer, longer sequences, unsupervised credit assignment, neural architecture comparisons, and independent task families would remain to be investigated.

Capacity per SNN arm: 2,352 hidden weight values and 100 readout coefficients, plus 5,800 bytes of FP64 ridge sufficient statistics. The raw pixel reference has 396 readout coefficients and 81,576 bytes of FP64 ridge statistics. These are declared named arrays, not total memory or performance estimates. Actual spike counts, sparsity, feature collapse, learning and inference cost remain unmeasured.

Explicit bounded CPU reproduction, only if Torch is already present and source pins match (do **not** schedule from unit tests):

```sh
python -m evaluation.snn_visual_motion_transfer > snn_visual_motion_receipt.json
```

The full suite is not run on import and is not invoked by unit tests. No external data, APIs, GPU, package installation, or additional shared credits are needed. Report the exact environment and receipt; preserve all negative outcomes. The code checks its two scientific component source pins before running. The actual benchmark is intentionally held until that environment is ready.

## Archived v1 protocol (verbatim; superseded in the sections identified by v2)

# Preregistered bounded SNN visual-motion transfer, v1

Status: registered before any learning, test scores, model selection, or training. This is an engineering-only fabricated input-family control for Phase 3 plasticity/retention and Phase 5/6 representation transfer, not human cognition/AGI, real sensory, actual connectome, or biological fidelity. #623 and #625 supply factorization and planning; #627/#634 establish grammar/affine/table controls, not neural capabilities. They are unchanged.

## Data lock
Raw two-frame 7×7 binary images are the only feature input. Each motif has exactly five ON pixels within a 3×3 box spanning all three rows/columns. Enumerate all 5-of-9 combinations, keep those with full 3×3 bounds, take the lexicographically minimum of their eight dihedral transforms; sort the 17 unique canonical motifs. Fixed family split by index: A 0–5 (old train), B 6–10 (adaptation train), C 11–16 (never-seen morphology). Shapes from different splits are disjoint even under rotation/reflection. Actual images use only the canonical shape orientation. Anchor set S=(1,1),(1,3),(3,1),(3,3); H=(1,2),(2,1),(2,3),(3,2). For every motif and anchor generate directions U,D,L,R in that order, frame 2 displaced by one pixel. A and B support use S; old A and new B retention/generalization tests and C test use H. Extra C test uses centered anchor (2,2) and a two-pixel displacement, never present in either training stage. Therefore A train96, B train80, old A test96, B test80, C1 test96, C2 test24. All labels balanced; support and held image pairs must have no duplicates. Shape/anchor/motion are generator metadata only, never inputs, except the explicit centroid baseline. No hidden layouts, primitive symbolic actions or transitions used in a learner. Movement relation is the same in training and transfer; C2 changes displacement magnitude, not novel dynamics. No distractors, occlusion, or natural imagery.

## Arms and capacity
Seeds 86301, 86302, 86303. One-shot locked evaluation per seed. CPU FP64. Two frame channels flattened row-major (98 binary currents), 24 LIF units, top-6 positive-spike neurons (count descending, first-spike time ascending, neuron index ascending). Same exact initial 24×98 nonnegative weights from random.Random(seed).uniform(.01,.11), each row L1-normalized to 6.0. LIF uses the existing pinned LIFNeuron defaults, persistent membrane only within an episode, constant input current 1200 pA × W @ x for 12 one-ms steps; no hidden factorization. For each example after one full trace, competition selects up to six spiking neurons; each selected neuron's actual spike train is retained, others masked. Sparse feature is selected units' spike count / 12; dense ablation is all 24 counts / 12. Empty representation yields abstention.
- SNN STDP-sparse: adapt hidden weights from raw training episodes, no labels. For each episode reset PairSTDP traces while keeping weights; one ON-event input at t0 followed by the 12 masked post spike vectors, 1ms dt. PairSTDP defaults except a_plus=.02. After the episode, normalize each hidden input row to L1 mass 6.0; all weights must remain finite and bounded [0,1]. This global competitive selection and per-neuron normalization are explicit engineering additions, not biological attribution. Pair rule primarily accumulates potentiation at these lags; not a test of full LTD/structural learning.
- Fixed SNN sparse: exact same initialization and 24 cells, competition, feature and readout; no updates to hidden weights. Run the same observation schedule and same feature calls. This isolates learned representation from random sparse expansion.
- Learned dense-readout ablation: use the exact learned hidden weights and unmasked 24 rate features for labeled exposure and tests, same readout parameter count. It is not a separate unsparsified training mechanism; only decode competition is removed.
- Raw pixel ridge reference: same labels, no LIF, 98 features; larger readout capacity is explicitly acknowledged, not a capacity-matched learning baseline.
- Centroid-displacement oracle: deterministic no-train ceiling, uses known two-frame centroid difference, never available to learners. Output chance baseline 25% because labels balanced.
Readout for all learned arms: same supervised ridge normal-equation rule, 24 features (+ intercept) ×4 learned outputs in each SNN arm, 98 (+1)×4 in raw reference, lambda=.1 on all coefficients, output class argmax only if top-two margin >=.05 and some nonzero feature. No labels enter hidden learning, no held feedback, no threshold/parameter tuning.

## Continual schedule
For each seed generate an A support presentation order and B support presentation order by random.Random(seed+100), one shuffled pass through each. Stage A: one unlabeled adaptation pass (fixed arm same observations, no change), then one labeled pass using stage-A frozen hidden snapshot; each readout forms G=sum(z z^T), R=sum(z y^T), z includes intercept. Solve (G+.1I)W=R for that checkpoint. Stage B: one unlabeled adaptation pass using only B, no replay or reset of hidden weights; then B labeled pass on B snapshot. Accumulate *the same* readout G,R from stage A plus new B contributions, no old raw replay and no re-encoding old data. Such summary statistics consume memory and may preserve stale codes; report them. Record old retention at A/B, new B and C1/C2 both checkpoints before any additional learning. Do not update during evaluation. Report actual per-arm parameter counts, statistics bytes, sample presentations, hidden change norm, spikes, sparsity, exact repeated snapshot hashes, per-family micro counts and per-seed counts correct/wrong/abstain, chance and centroid ceiling. No confidence interval claim from three seeds. Exact coverage and correct/total primary; conditional accuracy supplementary. Preregistered evidence gate: across all three seeds learned-sparse C1 correct/total exceeds fixed-sparse by >=5 percentage points at B, learned-sparse C2 not below fixed-sparse in aggregate; old A decline from learned A to B <=5 percentage points; learned-sparse pooled held coverage >=80% at B; each seed separately disclosed. Otherwise no positive representation-transfer claim. Even a pass is toy family transfer only, not independent validation of a cognitive module. Both neural and raw comparisons remain reported regardless.

## Execution boundary
Use existing exact source pins for LIFNeuron and PairSTDP, PyTorch CPU only. No install, no external resources, no prior benchmark rerun. Unit fixtures may verify split counts and small independent mechanics without running the suite. If Torch is absent, mark main evaluation UNEXECUTED, do not simulate a substitute or ascribe outcomes. Preserve exact implementation/docs/tests and this protocol in private notes. Main benchmark is opt-in, not CI or import side effect. Before later actual execution verify pins and record Python, torch, CPU, seed, FP64, one-thread settings. No model or default promotions.

## v2 preregistration amendment (verbatim, prior to any learning)

# SNN visual-motion transfer v2 amendment (before any neural outcome)

The v1 registration is preserved. Parent review now specifies no translated support/held duplicates even in retention probes. In v1 the old A/B held positions repeated the same shape and displacement under translation; this would test spatial invariance but is weaker than requested. No neural trial, score, selected model, or evaluation label access occurred. Replace only the data cohort allocation and integrity diagnostics as follows; all other v1 model, arm, seed, budget, training, metric, and acceptance rules remain frozen.

- Fixed canonical orbit allocation: A-train indices 0–3 (64 images); B-train indices 4–6 (48 images); old A-held 7–9 (48 images); B-held 10–11 (32 images); C-held 12–16 (80 one-pixel motions; same five completely novel orbits also provide 20 two-pixel motions). The labels and 4-way motion categories remain the same. Old A-held and B-held blocks are distinct frozen morphology-assessment strata; they are not rotated or translated copies of either support block. There is no semantic claim that index order defines different abstract rules. C1/C2 share held shape orbits on purpose to isolate displacement magnitude, not independent replicates.
- Audit every support and held sample pair for exact raw pixel duplication and overlap after joint translation normalization: subtract the minimum row and column of frame 1 from all ON coordinates in both frames, then compare the pair of sorted coordinate tuples. Assert disjoint support/held normalized signatures; duplicate signatures within training positions are intended repeated observations and remain identical across arms. Audit all eight dihedral transforms of every canonical motif for disjoint orbit sets across the five shape strata (C1/C2 treated as one morphology stratum). Assert balanced four classes.
- Report feature usage per arm, seed, checkpoint and held block: unique machine representations, empty representations, per-unit positive-activation counts and whether all examples have the same feature code. If learned-sparse C1 has one code or fewer for any seed at stage B, final toy gate also fails (reported collapse). Record exposure counts and digests of both exact rendered split (including label) and metadata. No use of held scores to alter data or model.
- Source code revision v2 retains only the above changes. Data-construction and independent fixture verification are not neural training/results. No dependencies installed; unexecuted main experiment remains unexecuted until authorized CPU Torch and matching pin availability.
