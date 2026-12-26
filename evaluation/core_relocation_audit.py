"""Prove a core package relocation without accepting implementation changes.

The normal performance-improvement gate remains the default. A separate
layout-only gate is eligible only for exact source-blob moves, inert package
initializers and known compatibility aliases. Unknown changes fail closed.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess


_GROUPS = frozenset({
    "anatomy", "memory", "dynamics", "connectivity", "plasticity",
    "execution", "multiscale", "state", "cognition", "cortical",
    "runtime_support",
})
_ROOT = re.compile(r"core/([a-z_][a-z0-9_]*)\.py")
_POLICY_FILES = frozenset({
    "evaluation/compare_realtime_profiles.py",
    "evaluation/core_relocation_audit.py",
    "tests/test_compare_realtime_profiles.py",
    "tests/test_core_relocation_audit.py",
    "tests/test_core_package_organization.py",
})
_EMPTY_BLOB = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def _alias(name, group):
    return (
        f'"""Compatibility alias for the historical core.{name} import."""\n'
        "from importlib import import_module as _import_module\n"
        "import sys as _sys\n\n"
        f'_sys.modules[__name__] = _import_module("core.{group}.{name}")\n'
    ).encode()


def _inert_initializer(content):
    try:
        body = ast.parse(content).body
    except (SyntaxError, ValueError):
        return False
    return not body or (
        len(body) == 1 and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    )


def exact_relocation(baseline, candidate, read_candidate):
    """Compare Git blob identities (mode, SHA); return an auditable result."""
    changed = {p for p in baseline.keys() | candidate.keys()
               if baseline.get(p) != candidate.get(p)}
    removed = sorted(p for p in changed if p not in candidate and _ROOT.fullmatch(p))
    moves, covered = [], set()
    def reject(reason):
        return {"exact_relocation": False, "reason": reason, "moves": moves}
    if not removed:
        return reject("no removed top-level core module")
    groups = set()
    for old in removed:
        name = _ROOT.fullmatch(old).group(1)
        if name == "__init__":
            return reject("core package initializer removed")
        alias = f"core/_legacy/{name}.py"
        if name == "init":
            if baseline[old] != ("100644", _EMPTY_BLOB) or candidate.get(alias) != baseline[old] or alias in baseline:
                return reject("historical init is not an exact empty-blob relocation")
            moves.append({"old": old, "new": alias, "sha": baseline[old][1]})
            covered.update((old, alias))
            continue
        destinations = [(group, f"core/{group}/{name}.py") for group in sorted(_GROUPS)
                        if f"core/{group}/{name}.py" not in baseline
                        and candidate.get(f"core/{group}/{name}.py") == baseline[old]]
        if len(destinations) != 1 or baseline[old][0] != "100644":
            return reject(f"not one exact source-blob move: {old}")
        group, new = destinations[0]
        if alias in baseline or candidate.get(alias, (None,))[0] != "100644" or read_candidate(alias) != _alias(name, group):
            return reject(f"compatibility alias differs: {alias}")
        groups.add(group)
        covered.update((old, new, alias))
        moves.append({"old": old, "new": new, "sha": baseline[old][1]})
    for group in groups:
        init = f"core/{group}/__init__.py"
        if init not in candidate:
            return reject(f"missing owning package initializer: {init}")
        if init in changed:
            if init in baseline or candidate[init][0] != "100644" or not _inert_initializer(read_candidate(init)):
                return reject(f"non-inert package initializer: {init}")
            covered.add(init)
    for path in sorted(changed - covered):
        if path in _POLICY_FILES:
            continue
        if path.startswith("docs/") and path.endswith(".md"):
            continue
        if path.startswith(".github/workflows/") and path.endswith((".yml", ".yaml")):
            continue
        return reject(f"non-relocation change: {path}")
    return {"exact_relocation": True, "reason": "all core implementation moves are exact blobs", "moves": moves}


def _tree(repo):
    raw = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-r", "-z", "HEAD"])
    result = {}
    for record in raw.split(b"\0"):
        if not record:
            continue
        info, path = record.split(b"\t", 1)
        mode, kind, sha = info.decode().split()
        result[path.decode()] = (mode, sha)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-repo", type=Path, required=True)
    parser.add_argument("--candidate-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = exact_relocation(
        _tree(args.baseline_repo), _tree(args.candidate_repo),
        lambda path: subprocess.check_output(
            ["git", "-C", str(args.candidate_repo), "show", f"HEAD:{path}"]
        ),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
