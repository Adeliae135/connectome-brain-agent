"""Attribute one isolated CUDA extension call from its Kineto Chrome trace.

No torch dependency. Durations describe this profiled native GPU interval only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import math
import re
from statistics import median

STAGES = ("integrate_step", "emit_project", "update_edge", "advance_post_history", "apply_budget")
MAX_STEPS = 128
MAX_EVENTS = 25000
_KERNEL_NAME = re.compile(
    r"(?:void\s+)?(" + "|".join(STAGES) + r")(?:\([^()]*\))?"
)


def _id(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid CUDA {name}")
    return value


def _us(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("non-finite, negative or missing timestamp/duration")
    # The trace exports microseconds; retain its decimal precision when
    # subtracting epoch-sized timestamps. No guessed units or timing residuals.
    return Decimal(str(value))


def plan(reward_steps, *, edges, budget):
    """Expected exact kernel order for independent per-step nonzero reward flags."""
    if type(reward_steps) not in (list, tuple) or not 1 <= len(reward_steps) <= MAX_STEPS:
        raise ValueError("expected 1..128 explicit reward flags")
    if any(type(x) is not bool for x in reward_steps):
        raise ValueError("non-boolean reward flag")
    if type(edges) is not int or edges < 0 or type(budget) is not bool:
        raise ValueError("invalid connectivity/budget")
    names = []
    for rewarded in reward_steps:
        names.extend(STAGES[:2])
        if edges:
            names.append(STAGES[2])
        names.append(STAGES[3])
        if budget and rewarded:
            names.append(STAGES[4])
    return names


def attribute(trace, reward_steps, *, edges, budget, device):
    """Fail closed on unknown kernels, lost/extra/reordered events or multiple streams."""
    expect = plan(reward_steps, edges=edges, budget=budget)
    _id(device, "device")
    ev = trace.get("traceEvents") if isinstance(trace, dict) else None
    if not isinstance(ev, list) or len(ev) > MAX_EVENTS:
        raise ValueError("missing or oversize trace")
    seen = []
    streams = set()
    for x in ev:
        if not isinstance(x, dict):
            raise ValueError("invalid trace event")
        cat = x.get("cat")
        if cat in ("gpu_memcpy", "gpu_memset"):
            raise ValueError("unexpected GPU copy/memset inside isolated call")
        if cat != "kernel":
            continue  # CPU/runtime launch events are not device execution.
        args = x.get("args")
        if x.get("ph") != "X" or not isinstance(args, dict):
            raise ValueError("incomplete CUDA kernel event")
        match = _KERNEL_NAME.fullmatch(str(x.get("name", "")).strip())
        if match is None:
            raise ValueError("unknown CUDA kernel inside isolated call")
        if _id(args.get("device"), "device") != device:
            raise ValueError("unexpected CUDA device")
        streams.add(_id(args.get("stream"), "stream"))
        start, duration = _us(x.get("ts")), _us(x.get("dur"))
        if not duration:
            raise ValueError("zero-duration kernel cannot be attributed")
        seen.append((start, duration, match.group(1)))
    seen.sort(key=lambda v: v[0])
    if not seen or len(streams) != 1 or [name for _, _, name in seen] != expect:
        raise ValueError("missing/multiple streams or kernel schedule mismatch")
    grouped, gaps = defaultdict(list), []
    stop = seen[0][0]
    for i, (start, duration, name) in enumerate(seen):
        if start < stop:
            raise ValueError("overlapping CUDA kernels on declared single stream")
        if i:
            gaps.append(start - stop)
        grouped[name].append(duration)
        stop = start + duration
    elapsed = stop - seen[0][0]
    busy = sum(sum(values) for values in grouped.values())
    if busy + sum(gaps) != elapsed:
        raise ValueError("inconsistent native interval accounting")
    counts = Counter(expect)
    return {
        "device": device, "stream": streams.pop(), "steps": len(reward_steps),
        "kernel_count": len(seen), "first_start_to_last_end_us": float(elapsed),
        "device_kernel_total_us": float(busy), "inter_kernel_gap_total_us": float(sum(gaps)),
        "inter_kernel_gap_median_us": float(median(gaps)) if gaps else None,
        "stages": {name: {
            "launches": counts[name], "total_us": float(sum(grouped[name])),
            "median_us": float(median(grouped[name])) if counts[name] else None,
            "fraction_of_native_window": float(sum(grouped[name]) / elapsed),
        } for name in STAGES},
    }
