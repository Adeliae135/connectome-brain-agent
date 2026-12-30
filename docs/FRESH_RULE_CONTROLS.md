# Fresh toy transition-identification controls

**Evidence class: deterministic synthetic controls, not neural-network performance or biological validation.** This is a separate follow-up to the latent-rule benchmark (#627), not a revision or rerun of its frozen result. It asks whether a depth-four composition genuinely requires novel mechanism discovery and whether a local transition model can transfer to new board layouts.

One CPU-only run was performed after freezing the protocol below, using Python 3.12.16. All nine original mechanism and receipt checks passed. The source and the private, complete canonical JSON receipt were archived before repository integration. Receipt: 50,474 bytes (UTF-8, final LF included), SHA-256:

```
b68f908773b5d67e651e5c3f0d0c741dc75bfe3be5d88d53abf2b2fc26993513
```

The raw receipt is intentionally not committed. The following tables were derived from that frozen result, without rerunning it.

## Nine-lamp display: affine control

Depth counts (0 to 4): 1, 6, 24, 93, 355.

| Examples / world | Augmented ranks (worlds 1–4) | Depth ≤3 | Depth ≤4 | Unnamed affine | Exact recall | Nearest recall |
|---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0 | 0, 0, 0, 0 | 0/0/256 | 0/0/256 | 0/0/256 | 0/0/256 | 0/0/256 |
| 1 | 1, 1, 1, 1 | 29/41/186 | 138/0/118 | 0/0/256 | 0/0/256 | 0/256/0 |
| 4 | 4, 4, 4, 4 | 36/28/192 | 228/0/28 | 1/0/255 | 0/0/256 | 0/256/0 |
| 8 | 7, 7, 8, 7 | 36/28/192 | 228/0/28 | 34/0/222 | 0/0/256 | 0/256/0 |
| 10 | 9, 9, 9, 8 | 0/0/256 | 256/0/0 | 104/0/152 | 0/0/256 | 0/256/0 |
| 16 | 10, 10, 10, 10 | 0/0/256 | 256/0/0 | 256/0/0 | 0/0/256 | 0/256/0 |
| 32 | 10, 10, 10, 10 | 0/0/256 | 256/0/0 | 256/0/0 | 0/0/256 | 0/256/0 |

Each score is correct / wrong / abstained over **256** held input-world pairs at each budget. The worlds share a fixed held set across budgets, so these rows are not independent replicates.

### Per-world version-space size and affine rank

| Examples / world | Consistent shallow maps (worlds 1–4) | Consistent depth≤4 maps (worlds 1–4) |
|---:|:---|:---|
| 0 | 124, 124, 124, 124 | 479, 479, 479, 479 |
| 1 | 1, 5, 0, 0 | 4, 10, 1, 1 |
| 4 | 0, 1, 0, 0 | 1, 2, 1, 1 |
| 8 | 0, 1, 0, 0 | 1, 2, 1, 1 |
| 10 | 0, 0, 0, 0 | 1, 1, 1, 1 |
| 16 | 0, 0, 0, 0 | 1, 1, 1, 1 |
| 32 | 0, 0, 0, 0 | 1, 1, 1, 1 |

## Grid robot: held-layout results

The next table reports direct held transitions and downstream navigation separately. In each table cell, **transitions** = correct / wrong / abstain; **goals** = success / failure / abstain. Each triplet totals 16.

| World | Unique masks | Unary: transitions; goals | Affine: transitions; goals | Empirical table: transitions; goals | Oracle: transitions; goals |
|:--|---:|:--|:--|:--|:--|
| A | 3 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 | 12/0/4; 16/0/0 | 16/0/0; 16/0/0 |
| A | 4 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 |
| not B | 3 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 | 12/0/4; 16/0/0 | 16/0/0; 16/0/0 |
| not B | 4 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 |
| and | 3 | 12/4/0; 0/0/16 | 12/4/0; 0/0/16 | 12/0/4; 0/0/16 | 16/0/0; 16/0/0 |
| and | 4 | 0/0/16; 0/0/16 | 0/0/16; 0/0/16 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 |
| or | 3 | 0/0/16; 0/0/16 | 12/4/0; 16/0/0 | 12/0/4; 16/0/0 | 16/0/0; 16/0/0 |
| or | 4 | 0/0/16; 0/0/16 | 0/0/16; 0/0/16 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 |
| nand | 3 | 12/4/0; 12/4/0 | 12/4/0; 12/4/0 | 12/0/4; 16/0/0 | 16/0/0; 16/0/0 |
| nand | 4 | 0/0/16; 0/0/16 | 0/0/16; 0/0/16 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 |
| A and not B | 3 | 12/4/0; 8/8/0 | 12/4/0; 8/8/0 | 12/0/4; 16/0/0 | 16/0/0; 16/0/0 |
| A and not B | 4 | 0/0/16; 0/0/16 | 0/0/16; 0/0/16 | 16/0/0; 16/0/0 | 16/0/0; 16/0/0 |
| layout parity | 3 | 0/0/16; 0/0/16 | 0/0/16; 0/0/16 | 0/0/16; 0/0/16 | 16/0/0; 16/0/0 |
| layout parity | 4 | 0/0/16; 0/0/16 | 0/0/16; 0/0/16 | 0/0/16; 0/0/16 | 16/0/0; 16/0/0 |

## Interpretation and limitations

- With 16 examples per world, all augmented input designs had rank 10 (nine lamp bits and one constant). The depth-four grammar and the unnamed affine learner both achieved 256/256 held predictions. Depth three abstained on every held input. At a lower budget of ten examples, the affine learner correctly emitted 104 predictions and abstained on 152; the grammar prior was more sample-efficient on these selected affine worlds. At one, four, and eight examples, the shallow grammar also made some errors because the true table was outside its hypothesis class.
- All four depth-four targets are compositions of the six supplied **affine** operations. Recovering a table outside the depth-three search, by any learner, is not discovering a new transition mechanism. Exact and nearest recall cannot predict an unseen output merely by returning an observed output on bijective maps with disjoint held inputs. They are intentionally weak negative controls rather than evidence of superiority to equally capable baselines.
- At the three-mask budget, all observed masks in the AND world keep the door closed. The empirical table correctly predicts twelve of sixteen held gate transitions, but unknown gate settings prevent a predicted path to any held goal. In the OR world, affine predictions can be wrong at a held local switch state without failing any selected goal, because the plan need not visit that state. NAND and A AND NOT B have concrete goal failures at the three-mask budget in the unary and affine arms. These differences invalidate treating transition prediction and navigation success as interchangeable.
- At the four-mask budget, the empirical table succeeds on 64/64 direct held transitions and 64/64 goals in the four nonlinear worlds outside **both** unary and affine families. This is transfer to different layouts after observing the entire four-element local input space. It is not extrapolation to unseen local configurations or learner discovery of geometry, a transition factorization, or a planning algorithm. The interface, represented state, known movement/toggle functions, and breadth-first search are supplied to every learned comparison.
- In the layout-dependent mechanism, observations disagree for the same local mask. The three learned models abstain on all sixteen held transitions and all sixteen held goals, at both budgets. The known-rule oracle succeeds. This is a deliberately failing transfer control exposing missing representational state, not a hidden-rule discovery success.
- These authored finite worlds do not establish performance on unseen natural problems, general reasoning, AGI, a biological circuit, or an inference/learning speed advantage. Counts are descriptive; repeated budgets and overlapping authored mechanisms are not independent statistical trials.

## Reproducibility

The repository integration changes module paths/imports and adds an independent fabricated-fixture test suite. It does not rerun the archived experiment or alter any world, seed, learner, budget, held set, scoring rule, or original check. The source runner uses only the standard library when invoked directly:

```sh
python3 -B evaluation/run_fresh_controls.py > receipt.json
```

That command explicitly repeats the whole fixed synthetic suite for a deliberate reproduction. It is **not** part of unit-test discovery, CI, import, or routine monitoring, and was not used to produce a new receipt during integration. The usual repository test environment can instead exercise only independent small fixtures:

```sh
python3 -m unittest discover -s tests -p test_fresh_rule_controls.py
```

The repository's pre-existing evaluation package initializer imports a Torch-based benchmark; the direct script path preserves standalone standard-library use without invoking that package initializer.

## Frozen pre-run protocol (verbatim)

Protocol source SHA-256: `b1a87df2cb78bbe2a1e33704fa3c20cecc75805527b53f40faf938d23ad4c934`.

# Preregistered toy rule controls, version 1

Purpose: test toy transition identification and across-layout reuse. This is a new nine-lamp display and a tiny grid robot. Neither is project neural inference, human data, general reasoning, AGI, or a rerun of PR #627. The old experiment stays frozen.

A. Nine-lamp panel (512 states instead of the former 256). Six known primitive wirings: cyclic left rotation by one, exchange bits 0 and 1, invert the low four, invert the high four, toggle bit 5 when bit 2 is on, and reverse the nine positions. Deduplicate tables over all inputs; choose four distinct maps whose minimum expression length in this explicit grammar is exactly four. Rank by SHA256 of ASCII "fresh-panel-v1:" concatenated with 512 little-endian 16-bit outputs. Take first four without conditioning on scores. Worlds sorted in that fixed order use random.Random(63011 + world_index).sample(range(512), 512). Training uses nested first k when k in {0, 1, 4, 8, 10, 16, 32}; the last 64 distinct inputs are locked test for all budgets. Compare consensus among consistent programs of depth <=3 and <=4; unrestricted affine maps of nine binary lamp bits plus intercept inferred by elementary elimination without seeing primitive names; exact recall; and first-in-training among nearest Hamming neighbors. No plurality fallback. A version space may abstain on some inputs. The affine learner abstains on inconsistency or if the augmented test vector is outside the augmented training row span. Report affine rank out of 10, number of consistent grammar maps, correct/wrong/abstain/total by world and budget. Exact and nearest memory are expected incapable of producing new output labels for a bijection and are only negative controls, not serious matched capacity baselines.

B. Five-action, fully observable finite grid robot with static walls, two labeled floor switches, and a single doorway that separates left-side starts from right-side goals. The robot knows geometry, the toggle action update, ordinary moves, and that gating happens on entry. It is not taught the actual gate predicate. Two TRAIN boards T0 and T1 have even/odd doorway rows represented; four different TEST boards H0-H3 with different geometry or placement and new goals. Layout tuple (width,height,wallX,doorY,plateA,plateB):
T0=(6,5,2,1,(0,0),(1,3)), T1=(7,5,3,2,(0,4),(2,0)); H0=(6,5,2,2,(1,0),(0,3)), H1=(7,5,3,1,(0,2),(2,4)), H2=(7,6,3,3,(1,5),(0,0)), H3=(8,6,4,4,(3,2),(1,4)). World effects: A and NOT B (named unary positives); AND, OR, NAND, A AND NOT B (four nonlinear effects absent from named unary grammar); and one mismatch world A on even doorway rows, NOT A on odd rows (layout-dependent). No learned model is given the target identity. Every learner observes exactly the same gate attempts from the cell immediately left of the door for light masks 0,1,2 at low budget and 0,1,2,3 at full budget on each TRAIN board. Held outcomes never tune parameters or select rules.
Compare: (1) named unary gate family {always closed/open,A,B,NOT A,NOT B}, unanimous among all consistent candidates, otherwise abstain; (2) GF(2)-affine map of the two lamp bits with intercept, abstains if inconsistent or undefined; (3) empirical local effect table over the two observed lamp bits, abstains if unseen or conflicting; (4) true-model BFS, ceiling only. Each receives the same supplied factorization of gate state; no blind chance comparison masquerades as an equally informed learner. Check all 16 held (layout,mask) gate-entry transitions per world. Also pre-generate 16 navigation tasks per world: the same four held layouts times four initial light masks. For layout index i draw start on the far-left column and goal on the far-right column using random.Random(64200 + i), one distinct start-row/goal-row pair per initial mask, without using the hidden rule or observing responses. Run deterministic shortest-path BFS on predicted transitions with fixed U,D,L,R,TOGGLE ordering, skipping unknown edges; execute a chosen plan once under the real rule without replanning. No plan = abstain; a plan ending off-goal = failure. Score success/failure/abstention separately per world in addition to direct held transitions. No claim of general mechanism induction: the full-table arm interpolates all four states of a supplied local interface, and only transfers across these prepared layouts. The mismatched mechanism tests limits of that interface. Tasks use toy object-state transitions only and are not neural.
Predefined integrity checks: train/held input and layout disjointness; identity/affinity/bijection of lamp primitives; fixtures for linear rank deficiency, inconsistency and unanimity; rule that partial outputs never count as full wins; verified matching test conditions for geometry, switch usefulness, mandatory doorway crossing and a reachable oracle plan with multiple moves. Never suppress failed controls or silently retune. Run each complete suite once on the Dot's CPU, no network or paid services, preserving exact source, tests, output, and source/receipt digests. This record was frozen before observing experimental outcomes.
