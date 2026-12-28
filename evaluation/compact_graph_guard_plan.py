"""Exact logical-byte plan for a CPU int32 *guard-copy* experiment only."""

INT32_MAX = (1 << 31) - 1
MAX_NEURONS = 4096
MAX_EDGES = 65536
MAX_TILE = 4096


def endpoint_population_fits_i32(population):
    # Original endpoint IDs range from zero to population-1 inclusive.
    return type(population) is int and 1 <= population <= INT32_MAX + 1


def plan_guard_storage(n_pre, n_post, edges, tile):
    """FP32 guard/graph backing bytes, not an allocator or live peak bound.

    The original private guard has two int64 index copies, FP32 weight copy,
    bool polarity copy and bool sign guard; compact only the endpoint guard.
    """
    if (not endpoint_population_fits_i32(n_pre) or not endpoint_population_fits_i32(n_post)
            or n_pre > MAX_NEURONS or n_post > MAX_NEURONS
            or type(edges) is not int or not 0 <= edges <= MAX_EDGES
            or type(tile) is not int or not 1 <= tile <= MAX_TILE):
        raise ValueError("outside compact CPU graph guard fixture bounds")
    dense = 22*edges
    compact = 14*edges
    canonical = 21*edges
    return {"n_pre": n_pre, "n_post": n_post, "edges": edges, "tile": tile,
            "canonical_graph_bytes": canonical, "old_guard_bytes": dense,
            "new_guard_bytes": compact, "removed_guard_bytes": dense-compact,
            "old_graph_plus_guard_bytes": canonical+dense,
            "new_graph_plus_guard_bytes": canonical+compact,
            "max_single_int64_widen_tile_logical_bytes": 8*min(edges,tile),
            "source_and_new_endpoint_guard_coexistence_bytes": dense+8*edges}
