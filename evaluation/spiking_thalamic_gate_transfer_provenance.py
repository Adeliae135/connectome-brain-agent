"""Pre-outcome exact-checkout and import-provenance guards.

This standard-library file may be loaded independently by file path before
any package import. No checkout, import trace or platform qualification is
attested by importing the file or exercising invented fixtures. The transfer
worker remains disabled; a separate external supervisor must establish the
actual clean checkout and complete loader/environment receipt.
"""
from __future__ import annotations

from hashlib import sha1, sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


_SCHEMA = "spiking-transfer-final-checkout-v1"
_REQUIRED_MODULES = {
    "evaluation", "evaluation.spiking_thalamic_gate_transfer",
    "evaluation.spiking_thalamic_gate_transfer_cases",
    "evaluation.spiking_thalamic_gate_transfer_provenance",
    "core.connectivity.sparse_connectivity",
    "core.dynamics.adaptive_dynamics", "core.dynamics.heterogeneous_adex",
    "core.dynamics.heterogeneous_adex_circuit", "perception.contracts",
    "perception.sensory_cortex", "perception.sensory_agent",
    "perception.spiking_thalamic_gate", "perception.thalamus_gate",
}
# The exact base contains compatibility shims. The independent loader
# ledger may identify their pinned real implementation rather than the shim.
_KNOWN_LEGACY_ROUTES = {
    "core.connectivity.sparse_connectivity": "core/_legacy/sparse_connectivity.py",
    "core.dynamics.adaptive_dynamics": "core/_legacy/adaptive_dynamics.py",
    "core.dynamics.heterogeneous_adex": "core/_legacy/heterogeneous_adex.py",
    "core.dynamics.heterogeneous_adex_circuit": "core/_legacy/heterogeneous_adex_circuit.py",
}
_LOCAL_PREFIXES = frozenset(("evaluation", "core", "perception"))
_CANDIDATE_PATHS = frozenset((
    "evaluation/spiking_thalamic_gate_transfer.py",
    "evaluation/spiking_thalamic_gate_transfer_cases.py",
    "evaluation/spiking_thalamic_gate_transfer_provenance.py",
    "tests/test_spiking_thalamic_gate_transfer.py",
    "docs/SPIKING_THALAMIC_GATE_TRANSFER_PROTOCOL.md",
))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def seal(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(data).hexdigest()


def _hex(value, size=40):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{%d}" % size, value) is not None


def _relative(name):
    require(type(name) is str and name and "\\" not in name and "\0" not in name,
            "invalid repository path")
    p = PurePosixPath(name)
    require(not p.is_absolute() and p.as_posix() == name and
            all(v not in (".", "..", ".git") for v in p.parts) and p.parts,
            "noncanonical repository path")
    return name


def blob_id(payload):
    return sha1(f"blob {len(payload)}\0".encode("ascii") + payload).hexdigest()


def parse_tree(raw):
    """Canonical metadata for the complete recursively enumerated Git tree."""
    require(type(raw) is bytes and raw.endswith(b"\0"), "incomplete tree response")
    result = {}
    for line in raw[:-1].split(b"\0"):
        header, name = line.split(b"\t", 1)
        mode, kind, oid = header.split(b" ")
        path = _relative(name.decode("utf-8"))
        mode, kind, oid = mode.decode("ascii"), kind.decode("ascii"), oid.decode("ascii")
        require(path not in result and _hex(oid), "duplicate path or invalid object")
        require((mode, kind) in (("100644", "blob"), ("100755", "blob"),
                                  ("120000", "blob"), ("160000", "commit")), "unsupported Git entry")
        result[path] = [mode, kind, oid]
    require(result, "empty tree")
    return result


def verify_clean_inventory(tree, index_raw, status_raw):
    """No dirty, ignored, untracked, assume-unchanged or sparse-index paths."""
    require(status_raw == b"", "checkout dirty or contains untracked/ignored paths")
    require(type(index_raw) is bytes and index_raw.endswith(b"\0"), "incomplete index response")
    paths = []
    for row in index_raw[:-1].split(b"\0"):
        # ls-files -v emits lowercase for assume-unchanged, S for skip-worktree.
        require(row.startswith(b"H "), "nonordinary index entry")
        paths.append(_relative(row[2:].decode("utf-8")))
    require(len(paths) == len(set(paths)) and set(paths) == set(tree), "index/tree path disagreement")
    require(all(item[1] == "blob" for item in tree.values()), "submodule checkout not admitted")


def verify_receipt(receipt, approved_sha256, tree):
    """Bind an externally approved receipt; these checks cannot issue one."""
    keys = {"schema", "commit", "tree", "tree_inventory_sha256", "candidate_blobs",
            "repo_module_blobs", "repo_namespace_dirs", "environment_sha256",
            "observed_loader_receipt_sha256"}
    require(type(receipt) is dict and set(receipt) == keys, "incomplete final checkout receipt")
    require(_hex(approved_sha256, 64) and seal(receipt) == approved_sha256,
            "separate admission receipt digest mismatch")
    require(receipt["schema"] == _SCHEMA and _hex(receipt["commit"]) and _hex(receipt["tree"]),
            "invalid final identity")
    require(receipt["tree_inventory_sha256"] == seal(tree), "complete tracked-tree inventory mismatch")
    candidates = receipt["candidate_blobs"]
    require(type(candidates) is dict and set(candidates) == _CANDIDATE_PATHS, "candidate inventory mismatch")
    for name, oid in candidates.items():
        entry = tree.get(name)
        require(_hex(oid) and entry == ["100644", "blob", oid], "candidate tracked blob mismatch")
    require(_hex(receipt["environment_sha256"], 64) and
            _hex(receipt["observed_loader_receipt_sha256"], 64), "external environment/loader seal missing")
    modules, namespaces = receipt["repo_module_blobs"], receipt["repo_namespace_dirs"]
    require(type(modules) is dict and type(namespaces) is dict and
            _REQUIRED_MODULES.issubset(modules) and not set(modules).intersection(namespaces),
            "observed repository import inventory incomplete")
    for name, item in modules.items():
        require(type(name) is str and name and type(item) is list and len(item) == 2,
                "malformed observed module")
        path, oid = item
        _relative(path)
        entry = tree.get(path)
        require(_hex(oid) and entry is not None and entry[0] in ("100644", "100755") and
                entry[1:] == ["blob", oid] and path.endswith(".py"),
                "observed repository module is not exact regular tracked Python source")
    for name, dirs in namespaces.items():
        require(type(name) is str and name and type(dirs) is list and dirs and
                dirs == sorted(set(dirs)), "malformed namespace inventory")
        for path in dirs:
            _relative(path)
            require(any(p.startswith(path + "/") for p in tree), "namespace outside tracked tree")
    for name in _REQUIRED_MODULES:
        expected = name.replace(".", "/") + ("/__init__.py" if name == "evaluation" else ".py")
        require(modules[name][0] in (expected, _KNOWN_LEGACY_ROUTES.get(name)),
                "required module shadow or unexpected source")
    return seal(receipt)


def _git(root, *args):
    # Local read-only object/index metadata, never a fetch or provider request.
    # A separate admitted supervisor must provide a fresh immutable checkout,
    # clean Git/Python process environment and disable bytecode/cache writes.
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-c", "core.fsmonitor=false",
         "-c", "core.untrackedCache=false", "-C", str(root), *args],
        stderr=subprocess.PIPE, timeout=15,
    )


def _file_pin(root, path, oid):
    p = root / _relative(path)
    require(p.resolve() == p and p.is_file(), "source symlink, missing file or path escape")
    require(blob_id(p.read_bytes()) == oid, "working-tree source bytes mismatch")


def verify_checkout(root, admission_receipt, approved_sha256, selected_pins):
    """Future admitted preflight: exact final tree plus source bytes.

    Call independently BEFORE any repository package import, then at the
    worker boundary and final receipt. A live checkout has not been verified
    by this release. The external supervisor, not this parser, must establish
    the authenticity/completeness of the observed loader trace and environment.
    """
    root = Path(root).resolve(strict=True)
    top = Path(_git(root, "rev-parse", "--show-toplevel").decode("utf-8").rstrip("\n")).resolve()
    require(top == root, "not the exact checkout root")
    commit = _git(root, "rev-parse", "HEAD").decode("ascii").strip()
    tree_oid = _git(root, "rev-parse", "HEAD^{tree}").decode("ascii").strip()
    require(type(admission_receipt) is dict and _hex(commit) and _hex(tree_oid) and
            commit == admission_receipt.get("commit") and tree_oid == admission_receipt.get("tree"),
            "checkout HEAD/tree does not equal independently approved final identity")
    tree = parse_tree(_git(root, "ls-tree", "-r", "-z", "--full-tree", commit))
    verify_receipt(admission_receipt, approved_sha256, tree)
    verify_clean_inventory(tree, _git(root, "ls-files", "-v", "-z"),
                           _git(root, "status", "--porcelain=v1", "-z",
                                "--untracked-files=all", "--ignored=matching"))
    for path, oid in {**admission_receipt["candidate_blobs"], **selected_pins}.items():
        entry = tree.get(path)
        require(entry is not None and entry[0] in ("100644", "100755") and
                entry[1:] == ["blob", oid], "specified source pin not in final tree")
        _file_pin(root, path, oid)
    for path, oid in admission_receipt["repo_module_blobs"].values():
        _file_pin(root, path, oid)
    return tree


def verify_active_repo_modules(root, receipt, tree, *, complete=False):
    """Check live module origins against the admitted, complete-tree ledger.

    sys.modules is a checkpoint, not a complete loader trace. The external
    supervisor must independently observe eager/transitive and later imports,
    including aliases/removed modules and external dependency origins.
    """
    root = Path(root).resolve(strict=True)
    ledger, namespaces = receipt["repo_module_blobs"], receipt["repo_namespace_dirs"]
    seen, seen_ns = set(), set()
    for name, mod in tuple(sys.modules.items()):
        if mod is None:
            continue
        raw = getattr(mod, "__file__", None)
        local_name = name.split(".", 1)[0] in _LOCAL_PREFIXES or name in ledger or name in namespaces
        if raw is not None:
            origin = Path(raw)
            if not origin.is_absolute():
                origin = Path.cwd() / origin
            origin = origin.resolve()
            if origin.is_relative_to(root):
                relative = origin.relative_to(root).as_posix()
                actual_entry = tree.get(relative)
                require(actual_entry is not None and name in ledger and
                        ledger[name] == [relative, actual_entry[2]], "unadmitted repository module origin")
                _file_pin(root, relative, actual_entry[2])
                spec = getattr(mod, "__spec__", None)
                if spec is not None and spec.origin is not None:
                    require(Path(spec.origin).resolve() == origin, "module loader/file origin disagreement")
                seen.add(name)
            else:
                require(not local_name, "repository module shadowed outside exact checkout")
        elif hasattr(mod, "__path__"):
            dirs = tuple(Path(x).resolve() for x in mod.__path__)
            inside = [p.relative_to(root).as_posix() for p in dirs if p.is_relative_to(root)]
            if inside or local_name:
                require(len(inside) == len(dirs) and sorted(inside) == namespaces.get(name),
                        "unadmitted or mixed repository namespace")
                seen_ns.add(name)
        else:
            require(not local_name, "unobservable repository module origin")
    if complete:
        require(_REQUIRED_MODULES.issubset(seen), "required live imports absent from checkpoint")
    return {"source_module_names": sorted(seen), "namespace_names": sorted(seen_ns),
            "external_loader_verification_required": True}
