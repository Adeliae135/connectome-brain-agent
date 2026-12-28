"""Logical bytes of a tightly bounded private active_csr CPU layout probe."""

MAX_NEURONS = 4096
MAX_EDGES = 65536
MAX_GROUP_LAYOUT_BYTES = 16 * 1024**2


def plan_group_storage(neurons, edges, groups):
    """Contiguous independent backing bytes, not an allocator/RSS estimate.

    For FP32 learning active_csr, all original edge rows are partitioned once.
    Baseline per group: row IDs, pre IDs, post IDs, fixed FP32 weights;
    outgoing stable order and N+1 int64 pointers. Omit only private pre/fixed
    weights; canonical graph, guard and actual all learned state unchanged.
    """
    if (any(type(x) is not int for x in (neurons, edges, groups))
            or not 1 <= neurons <= MAX_NEURONS or not 0 <= edges <= MAX_EDGES
            or not 0 <= groups <= edges or (edges == 0) != (groups == 0)):
        raise ValueError("outside compact active learning CPU fixture bounds")
    rows = edges * 8
    pre = edges * 8
    post = edges * 8
    fixed = edges * 4
    outgoing_order = edges * 8
    outgoing_ptr = groups * (neurons+1) * 8
    old = rows + pre + post + fixed + outgoing_order + outgoing_ptr
    new = rows + post + outgoing_order + outgoing_ptr
    if old > MAX_GROUP_LAYOUT_BYTES:
        raise ValueError("baseline fixture projection layout byte reserve exceeded")
    return {"neurons": neurons, "edges": edges, "groups": groups,
            "row_ids_bytes": rows, "pre_copy_bytes": pre, "post_copy_bytes": post,
            "fixed_weight_copy_bytes": fixed, "outgoing_order_bytes": outgoing_order,
            "outgoing_ptr_bytes": outgoing_ptr, "old_group_storage_bytes": old,
            "new_group_storage_bytes": new, "removed_group_storage_bytes": old-new}
