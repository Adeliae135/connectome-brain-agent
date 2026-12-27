"""Narrow opt-in indexed-to-contiguous traversal of checked target-major budget rows."""
import hashlib

import numpy as np

BUDGET_SHADER_SHA256 = "790fca6aaeab0c42dcd3fcc331d9282034b14325b6f830a84a781f4c953fa71b"
MAX_EDGES = 2**21


def checked_contiguous_budget_rows(rows, e):
    """Prove that replacing rows[j] by j is exact before compiling the shader.

    The normal private rows tensor and its guard remain in the circuit; this
    one-time CPU proof does not replace any per-chunk check.
    """
    if (type(e) is not int or not 1 <= e <= MAX_EDGES
            or not isinstance(rows, np.ndarray)
            or rows.dtype != np.dtype(np.int32) or rows.shape != (e,)
            or not rows.flags.c_contiguous):
        raise ValueError("contiguous budget row proof requires bounded int32 identity map")
    # Bounded scratch even at 131K x 16. Check every element, not a checksum.
    for start in range(0, e, 65536):
        end = min(e, start + 65536)
        if not np.array_equal(rows[start:end], np.arange(start, end, dtype=np.int32)):
            raise ValueError("target-major budget row map is not exact identity")


def contiguous_budget_source(source):
    """Transform only the pinned FP32 budget-identity shader, not its validation."""
    key = "kernel void apply_budget("
    if source.count(key) != 1:
        raise RuntimeError("budget kernel anchor changed")
    index = source.index(key)
    before, budget = source[:index], source[index:]
    if hashlib.sha256(budget.encode("utf-8")).hexdigest() != BUDGET_SHADER_SHA256:
        raise RuntimeError("budget identity shader differs from reviewed source")
    old = "int row=rows[j];"
    if budget.count(old) != 2:
        raise RuntimeError("budget rows traversal anchor changed")
    # Preserve the binding ABI, all bounds/membership checks, evaluation
    # order, FP32 additions, clip, and existing budget identity behavior.
    return before + budget.replace(old, "int row=j;")


# Full original #532 wrapper, not merely a function fingerprint. Re-review
# this experimental private extension on any change to its parent source.
BASE_WRAPPER_SHA256 = "1f7a21e3d818f28e33472a9baeabdd792dbaecf8dbac3e7c71eed4295cc5550c"


def verify_base_wrapper(raw):
    if len(raw) != 78695 or hashlib.sha256(raw).hexdigest() != BASE_WRAPPER_SHA256:
        raise RuntimeError("contiguous budget extension requires exact reviewed parent wrapper")


def dictionary_shader_source(base, n, d, count):
    """Compose only existing, pinned shader transformations in original order.

    No alternate layout or math is implemented here. The base constructor
    prepares and verifies all layouts and owns the unchanged dispatch path.
    """
    if (type(n) is not int or not 1 <= n <= 131072 or d != 4 or type(d) is not int
            or type(count) is not int or not 1 <= count <= 4096):
        raise ValueError("unsupported contiguous budget dictionary source domain")
    bits = max(1, (n - 1).bit_length())
    source = base.packed_edge_source(base.METAL_SOURCE)
    source = base.single_pass_projection_source(source)
    source = base.post_factor_source(source)
    source = base.budget_identity_source(source)
    source = base.target_block_edge_source(source, (bits, 2))
    source = base.projection_word_source(source, (bits, 3))
    source = base.aggregate_edge_validity_source(source)
    return base.compact_neuron_parameter_source(source, count)
