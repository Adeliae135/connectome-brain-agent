"""Source-level allocation-request plan for an optional CPU guard scratch."""
from evaluation.compact_graph_guard_plan import MAX_EDGES, MAX_TILE


def plan_reused_widen_requests(edges, tile):
    """Normal contiguous endpoint, one check only. Not measured allocator/traffic."""
    if (type(edges) is not int or not 0 <= edges <= MAX_EDGES
            or type(tile) is not int or not 1 <= tile <= MAX_TILE):
        raise ValueError("outside original compact endpoint guard probe bounds")
    old = (edges + tile - 1)//tile
    # Small public cases always keep the exact original comparator, even
    # when a caller chose a smaller legal tile. Special views also fallback.
    new = old if edges <= MAX_TILE else 1
    return {"edges": edges, "tile": tile, "old_explicit_widen_requests": old,
            "prospective_explicit_scratch_requests": new,
            "logical_widen_payload_bytes": 8*edges,
            "max_explicit_local_widen_bytes": 8*min(edges,tile),
            "retained_extra_backing_bytes": 0}
