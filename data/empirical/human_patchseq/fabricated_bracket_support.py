"""Data-free upper bounds on the retained sample count; never an admission test."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FabricatedGrid:
    label: str
    start: int
    step: int
    n: int


@dataclass(frozen=True)
class Bound:
    certainly_excluded: int
    retained_upper_bound: int
    denominator: int
    finding: str


def support_bound(grid, brackets, *, radius, edge):
    """Bound support using guaranteed brackets, not outward error envelopes.

    Grid points and bracket endpoints are exact integer coordinates in a
    common arbitrary unit. The latent event position may be real. Only
    synthetic inputs are supported, not historical or biological scopes.
    """
    if (type(grid) is not FabricatedGrid or type(grid.label) is not str
            or not grid.label.startswith("fabricated/") or not grid.label[11:]
            or len(grid.label) > 128 or grid.label.strip() != grid.label):
        raise ValueError("expected a named fabricated grid")
    if (type(grid.start) is not int or type(grid.step) is not int or grid.step < 1
            or type(grid.n) is not int or not 1 <= grid.n <= 10**12
            or type(radius) is not int or radius < 0
            or type(edge) is not str or edge not in ("closed", "open")):
        raise ValueError("invalid exact grid, radius or edge convention")
    if type(brackets) is not tuple or len(brackets) > 4096:
        raise ValueError("expected bounded tuple of event brackets")

    excluded = []
    for span in brackets:
        if (type(span) is not tuple or len(span) != 2
                or any(type(v) is not int for v in span) or span[0] > span[1]):
            raise ValueError("invalid guaranteed-event bracket")
        low, high = span
        # Grid times AND the core endpoints are integer coordinates.
        # This adjustment does not discretize the unknown event inside a bracket.
        trim = int(edge == "open")
        lower_time, upper_time = high - radius + trim, low + radius - trim
        left = max(0, -((grid.start - lower_time) // grid.step))
        right = min(grid.n, 1 + (upper_time - grid.start) // grid.step)
        if left < right:
            excluded.append((left, right))

    count = end = 0
    for left, right in sorted(excluded):
        count += max(0, right - max(left, end))
        end = max(end, right)
    upper = grid.n - count
    return Bound(count, upper, grid.n, "half_support_impossible" if 2 * upper < grid.n
                 else "inconclusive")


def execute_actual(*args, **kwargs):
    raise RuntimeError("unconditional refusal: fabricated-only preflight")
