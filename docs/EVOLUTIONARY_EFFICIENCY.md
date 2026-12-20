# Constraint-Aware Evolutionary Efficiency Foundation

## Purpose

The evolutionary foundation separates three concerns:

1. **Biological fidelity:** agreement with explicitly selected anatomical,
   connectivity, and physiological reference criteria.
2. **Cognitive quality and stability:** performance on fixed task suites,
   held-out tasks, continual-learning tests, and robustness checks.
3. **Execution cost:** measured latency, operation count, peak memory, and,
   when available, energy.

This first stage is an evaluation and selection layer. It does not mutate,
train, or automatically rewrite neural architectures.

## Implemented API

The evolution efficiency module provides:

- EvolutionMetrics: immutable measured metrics with validation.
- EvolutionConstraints: hard minimum thresholds for cognitive score,
  biological fidelity, and stability.
- EvolutionCandidate: immutable generation record with parent lineage,
  evaluation-suite identity, environment fingerprint, and source revision.
- EvolutionArchive: comparable-candidate archive, feasibility filtering,
  Pareto-front extraction, and stable elite selection.

Candidates in one archive must use the same evaluation-suite identifier and
environment fingerprint. Energy must either be measured for all candidates
or omitted for all candidates. This prevents accidental comparisons across
different tasks, devices, or measurement availability.

## Selection policy

Quality metrics are maximized; execution costs are minimized. Candidates that
violate any configured quality floor are excluded before Pareto selection.
The archive does not collapse objectives into an arbitrary weighted scalar:
it preserves non-dominated trade-offs for a later deployment policy.

A high numeric biological-fidelity score is not proof of biological
faithfulness. The evaluator must document reference datasets, coverage,
uncertainty, and scoring method. Latency and energy must be measured on a
recorded hardware/software environment; theoretical operation counts must not
be presented as wall-clock speedups.

## Required protocol for future generations

1. Freeze a versioned task suite and held-out task split.
2. Freeze the biological reference set and scoring rubric.
3. Record hardware, OS, runtime backend, precision, thread count, and source
   revision in experiment metadata.
4. Evaluate candidates with matched data, seeds, warmups, and repetitions.
5. Keep a baseline candidate and reject candidates that breach quality floors.
6. Preserve parent IDs and candidate artifacts for reproducibility.
7. Re-evaluate apparent improvements across independent seeds and workloads.

## Explicit limitations

- No mutation, crossover, neurogenesis, or topology search is implemented.
- No biological-fidelity evaluator is implemented.
- No cognitive benchmark aggregation is implemented.
- No energy measurement backend is implemented.
- Pareto dominance is meaningful only within a matched evaluation suite and
  environment.
- This foundation does not establish human-level cognition, consciousness,
  or brain-level energy efficiency.
