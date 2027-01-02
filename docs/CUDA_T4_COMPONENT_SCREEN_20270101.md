# Recorded CUDA T4 component screen (2027-01-01)

This is an **evidence-only** record of three historical, one-use CUDA
experiments conducted through Compiler Explorer's public CUDA C++
environment. The three exact CUDA source files are retained under
`evaluation/evidence/ce_t4_20270101/`. The machine-readable aggregate
receipt summary is
`evaluation/results/ce_t4_component_screen_20270101.json`. This
integration does not execute CUDA, change any runtime path, adopt any
fitted parameter, or authorize another experiment.

## Actual recorded outcomes

| Historical screen | Exact reported result | Scope |
| --- | --- | --- |
| Native learning-rule component | PASS_COMPONENT_ONLY | 7 rule steps and 2 target-budget cases, dyadic finite manufactured fixture |
| Active-emission projection component | PASS_ACTIVE_EMISSION_COMPONENT_ONLY | 35 neurons, 10 edges, 4 delay slots; two launches compared against scalar ring/validity oracle |
| Temporal-order SNN toy | TOY_SCREEN_NEGATIVE | Three fixed seeds, four SNN arms and two nonlearning baselines, no positive-screen qualification |

Each archived console output reported successful assembly compilation,
execution build and program exit (all return codes zero). Program exit
zero is a technical screen result and is not a positive learning result.
The negative toy outcome is preserved as negative.

### Native learning component

The source is a standalone CUDA C++ component diagnostic for an
(N=4,E=5,D=2) finite manufactured fixture. It compares the selected
pair and eligibility/reward rule steps, state traces, inherited
validity, invalid-source behavior and two target-budget cases with an
independent scalar fixture oracle using exact finite payload equality.
The recorded output identifies a Tesla T4 with CUDA runtime value
12080. The source guards the GPU family and compute capability 7.5.
This verifies the tested component fixture only: it is not full native
learning integration, scientific fitting, biological plasticity,
checkpoint, model behavior or protected-PR qualification.

### Active-emission projection component

The exact source compares full and active emission projection on a
manufactured (N=35,E=10,D=4) fixture with its scalar reference.
It covers exact excitatory/inhibitory ring bits, stable addition order,
signed-zero and absent-group behavior, invalid row handling and a
prior cumulative false validity flag. The two launches reported
component parity. The source checks Tesla T4 / compute capability 7.5;
the output does not separately print a runtime version. The fixture
also checks that changing the device-weight buffer after emission
does not change the already emitted rings. This is neither a learning
nor checkpoint-restore proof. No timing or performance measurement
was made.

### Temporal-order toy: negative screen

Three fixed manufactured seeds were used. Each SNN arm has 64 training
examples per seed; each of six evaluated arms has 32 evaluation examples
per seed. There are 18 seed-by-arm scoring cells and 576 scored outcomes
across arms (96 outcomes per arm). They are not 576 independent examples:
the arms share the manufactured evaluation inputs. The two nonlearning
baselines are raw input and centroid.

| Arm | Correct / 96 | Ties |
| --- | ---: | ---: |
| Learned | 96 | 0 |
| Fixed | 16 | 48 |
| Zero | 16 | 48 |
| Shuffled-label | 64 | 16 |
| Raw input | 96 | 0 |
| Centroid | 96 | 0 |

The original positive gate required learned accuracy of at least 24/32
on **each** seed, at least two more correct outcomes than each of fixed,
zero and shuffled-label controls on each seed, and aggregate advantage
of at least 10 across 96 against each control, in addition to actual
updates, changed weights, nonzero outputs and technical qualification.

The aggregate advantages of the learned arm are +80, +80 and +32 over
fixed, zero and shuffled-label respectively. However, the shuffled-label
control ties the learned arm on seeds 20270102 and 20270103, violating
the per-seed advantage gate. Raw input and centroid each achieve the
same aggregate score as learned. The result therefore remains
`TOY_SCREEN_NEGATIVE`. There is no inference of generalized learning,
biological learning, native-project parity or autonomous cognition.

The toy's recorded device line reports Tesla T4, compute capability 7.5,
driver value 13000, runtime value 12080, and compiling NVCC value
12.8.93. The requested compiler label was NVCC 12.8.1; the reported
compiler value is retained separately rather than inferred for the
other two experiments.

## Evidence boundary

The three `.cu` files are byte-for-byte source readbacks from the
recorded experiment packages; their SHA-256 and sizes are listed in the
aggregate JSON. The JSON holds aggregate class counts, ties and
control comparisons only, not the raw per-example prediction or
ground-truth strings. The static test checks evidence integrity and
the arithmetic of the original decision rule. It does not import a
CUDA runtime, compile or run a kernel, or generate new experimental
observations.

No measured throughput, training efficiency, CPU/GPU comparison,
whole-graph, protected-PR, live-agent, scientific alignment or biological
learning claim follows from these component screens. Positive component
results do not promote a kernel or change defaults. No experiment is
replayed.
