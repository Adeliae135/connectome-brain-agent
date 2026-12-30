"""Exact ordered shader substitutions for new opt-in evaluation variants.

No compilation, backend imports, normalization, ABI construction or changes
to historical variant implementations.
"""
from __future__ import annotations


def apply_checked_replacements(
    source: str,
    replacements: tuple[tuple[str, str, int], ...],
    *,
    anchor_error: str,
) -> str:
    """Return a new source only if every intermediate anchor count matches.

    Python's str.count/str.replace use non-overlapping occurrences. The order
    is part of the recipe: a substitution can introduce or remove a later
    anchor. Preserve the complete string, including line endings, outside
    the declared replacements. The caller supplies the existing anchor-error
    message or a new variant's own diagnostic. Invalid recipe shape raises
    ValueError; an anchor mismatch raises RuntimeError with that message.
    """
    if type(source) is not str or type(replacements) is not tuple:
        raise ValueError("exact source string and replacement tuple required")
    if type(anchor_error) is not str or not anchor_error:
        raise ValueError("nonempty anchor error required")
    for rule in replacements:
        if type(rule) is not tuple or len(rule) != 3:
            raise ValueError("invalid replacement record")
        old, new, expected = rule
        if (type(old) is not str or not old or type(new) is not str
                or type(expected) is not int or expected <= 0):
            raise ValueError("invalid replacement anchor/count")

    result = source
    for old, new, expected in replacements:
        if result.count(old) != expected:
            raise RuntimeError(anchor_error)
        result = result.replace(old, new)
    return result
