"""Exact structural validation for canonical-row active CSR projection.

Pure helpers intentionally do not import Torch or run a simulation.
"""
from __future__ import annotations


def validate_canonical_tile(rows, expected_sources, actual_sources, flags, delays,
                            key, edge_count, previous=(-1, -1)):
    """Validate one bounded CSR tile; carry (source, row) across tile boundaries."""
    if not (len(rows) == len(expected_sources) == len(actual_sources) == len(flags)):
        raise ValueError("canonical CSR tile lengths differ")
    last_source, last_row = previous
    for row, source, actual, flag in zip(rows, expected_sources, actual_sources, flags, strict=True):
        if (type(row) is not int or not 0 <= row < edge_count
                or type(source) is not int or source < 0 or source < last_source
                or (source == last_source and row <= last_row)
                or type(actual) is not int or type(flag) is not bool
                or actual != source or (delays[row], flag) != key):
            raise ValueError("invalid canonical CSR row membership or order")
        last_source, last_row = source, row
    return last_source, last_row


def validate_canonical_layout(pre, flags, delays, n_pre, groups):
    """Require a disjoint, complete stable partition of canonical edge IDs.

    Each group is ((delay, inhibitory), global_order, pointer).  For each
    source interval, row IDs must be strictly increasing.  Membership in
    the canonical key and source plus exact total coverage proves there are
    no duplicates, omissions or foreign rows, without a retained edge map.
    """
    if type(n_pre) is not int or n_pre < 1:
        raise ValueError("invalid source population")
    edge_count = len(pre)
    if len(flags) != edge_count or len(delays) != edge_count:
        raise ValueError("canonical field lengths differ")
    if any(type(v) is not int or not 0 <= v < n_pre for v in pre):
        raise ValueError("invalid canonical source")
    if any(type(v) is not bool for v in flags):
        raise ValueError("invalid canonical polarity")
    if any(type(v) is not int or v < 1 for v in delays):
        raise ValueError("invalid canonical delay")
    expected = sorted(set(zip(delays, flags, strict=True)))
    index = 0
    covered = 0
    for key, order, ptr in groups:
        if (index >= len(expected) or type(key) is not tuple
                or len(key) != 2 or type(key[0]) is not int
                or type(key[1]) is not bool or key != expected[index]):
            raise ValueError("missing, duplicate or unordered group key")
        index += 1
        size = len(order)
        if (size < 1 or len(ptr) != n_pre + 1 or ptr[0] != 0 or ptr[-1] != size
                or any(type(v) is not int or not 0 <= v <= size for v in ptr)):
            raise ValueError("invalid CSR pointer extent")
        previous = (-1, -1)
        for source, (start, stop) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
            if start > stop:
                raise ValueError("nonmonotonic CSR pointer")
            # The pure oracle checks independent half-open pointer intervals.
            # Use the production tile predicate on each bounded fixture.
            rows = order[start:stop]
            if any(type(row) is not int or not 0 <= row < edge_count for row in rows):
                raise ValueError("invalid canonical CSR row membership or order")
            previous = validate_canonical_tile(rows, [source] * len(rows),
                                                [pre[row] for row in rows],
                                                [flags[row] for row in rows],
                                                delays, key, edge_count, previous)
        covered += size
    if index != len(expected) or covered != edge_count:
        raise ValueError("canonical CSR partition does not cover every edge exactly")
    return covered


def removed_group_payload_bytes(edge_count):
    """Conditional tensor-payload difference, not whole-process memory."""
    if type(edge_count) is not int or edge_count < 0:
        raise ValueError("invalid edge count")
    # Three int64 group arrays (row, source, target), one FP32 weight array.
    return 28 * edge_count
