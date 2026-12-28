"""Frozen, tiny paired CPU storage measurement designs; stdlib only."""
from dataclasses import dataclass
import statistics

BASE_COMMIT = "2a043b0dfacc6fdaedbf4d11f4bf13fd9993fa38"
BASE_TREE = "5275b2bb8c0910653ecee6d274f54fb69ef3a895"
SEED = 20261223
PREFIX, STEPS, CHUNK, EDGES_PER_CELL, THREADS, TILE = 8, 16, 8, 16, 1, 4096
COMPARISONS = (
    ("active_csr_group_copies", "active_csr", 12),
    ("fused_i32_endpoint_guards", "fused_active_csr_i32", 8),
)
BASELINE, CANDIDATE = "baseline", "candidate"


@dataclass(frozen=True)
class Plan:
    name: str
    sizes: tuple[int, ...]
    regimes: tuple[str, ...]
    warmups: int
    repeats: int
    internal_seconds: int
    max_simulated_outer_steps: int
    measurement_claim_allowed: bool


def plan(name):
    if name == "screen":
        return Plan(name, (128, 1024), ("stress", "sparse"), 2, 6, 180, 2656, True)
    if name == "smoke":
        return Plan(name, (32,), ("stress",), 2, 2, 90, 408, False)
    raise ValueError("unknown frozen storage measurement plan")


def ordered_pairs(count, offset=0):
    if type(count) is not int or count not in (2, 6) or type(offset) is not int or offset not in (0, 1):
        raise ValueError("unreviewed repetition/order schedule")
    return tuple((BASELINE, CANDIDATE) if (i+offset) % 2 == 0 else (CANDIDATE, BASELINE)
                 for i in range(count))


def distribution(samples_ns):
    if (len(samples_ns) not in (2, 6) or
            any(type(t) is not int or t <= 0 for t in samples_ns)):
        raise ValueError("require all measured positive nanosecond samples")
    median = statistics.median(samples_ns)
    return {"samples_ns": list(samples_ns), "median_ns": median,
            "min_ns": min(samples_ns), "max_ns": max(samples_ns),
            "median_absolute_deviation_ns":
                statistics.median(abs(t-median) for t in samples_ns),
            "median_steps_per_second": STEPS*1e9/median}


def paired_distribution(baseline_ns, candidate_ns):
    a, b = distribution(baseline_ns), distribution(candidate_ns)
    if len(baseline_ns) != len(candidate_ns):
        raise ValueError("paired samples differ")
    ratios = [x/y for x, y in zip(baseline_ns, candidate_ns, strict=True)]
    return {BASELINE: a, CANDIDATE: b, "paired_baseline_over_candidate": ratios,
            "paired_median_ratio": statistics.median(ratios),
            "candidate_wins": sum(x > y for x, y in zip(baseline_ns, candidate_ns, strict=True)),
            "candidate_slower": sum(x < y for x, y in zip(baseline_ns, candidate_ns, strict=True)),
            "ties": sum(x == y for x, y in zip(baseline_ns, candidate_ns, strict=True))}
